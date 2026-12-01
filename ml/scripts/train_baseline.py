"""Train the frozen MobileNetV2 V2 baseline on the frozen Track 1 split.

Only the 148 training groups and 32 validation groups are loaded. The custom
test and official test manifests are never read or evaluated.

Usage (repository root):

    .\\ml_env\\Scripts\\python.exe ml\\scripts\\train_baseline.py
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import PIL  # noqa: E402
import torch  # noqa: E402
import torchvision  # noqa: E402

from identityguard_ml import config  # noqa: E402
from identityguard_ml.config import rel_to_repo  # noqa: E402
from identityguard_ml.manifest import load_manifest_csv  # noqa: E402
from identityguard_ml.split import compute_split_hash  # noqa: E402
from identityguard_ml.stats import summarize_rows  # noqa: E402
from identityguard_ml.training import (  # noqa: E402
    average_precision_score,
    create_mobilenet_backbone,
    extract_backbone_features,
    feature_cache_filename,
    load_feature_cache,
    preprocessing_spec,
    roc_auc_score,
    score_summary,
    select_threshold,
    subgroup_metrics,
    train_classifier_head,
)
from identityguard_ml.utils import (  # noqa: E402
    read_json,
    sha256_canonical,
    sha256_file,
    utc_now_iso,
    write_json_atomic,
)

DEFAULT_OUTPUT_DIR = config.ML_OUTPUTS_DIR / "checkpoints" / "baseline_mobilenetv2_224"
DEFAULT_CACHE_DIR = config.ML_OUTPUTS_DIR / "features"


def verify_frozen_artifacts(manifest_path: Path, split_path: Path) -> tuple[str, dict]:
    """Abort unless manifests and the frozen split still match their hashes."""
    manifest_sha = sha256_file(manifest_path)
    meta_path = manifest_path.with_suffix(".meta.json")
    if not meta_path.is_file():
        raise RuntimeError(f"Manifest metadata missing: {meta_path}")
    meta = read_json(meta_path)
    if meta.get("manifest_sha256") != manifest_sha:
        raise RuntimeError(
            "Training manifest hash does not match its metadata; refusing to train."
        )

    split_document = read_json(split_path)
    if split_document.get("manifest_sha256") != manifest_sha:
        raise RuntimeError(
            "Frozen split is not bound to the current training manifest; refusing to train."
        )

    recomputed = compute_split_hash(
        split_document["seed"],
        split_document["manifest_sha256"],
        split_document["assignments"],
        split_document["target_group_counts"],
    )
    if split_document.get("split_sha256") != recomputed:
        raise RuntimeError("Frozen split hash does not reproduce; refusing to train.")

    sidecar = split_path.with_suffix(".sha256")
    if sidecar.is_file():
        recorded = sidecar.read_text(encoding="utf-8").split()[0]
        if recorded != recomputed:
            raise RuntimeError("Frozen split sidecar hash does not match; refusing to train.")
    return manifest_sha, split_document


def select_rows(rows: list[dict], assignments: dict[str, str]) -> tuple[list[dict], list[dict]]:
    missing = sorted({row["group_id"] for row in rows} - set(assignments))
    if missing:
        raise RuntimeError(f"Groups without split assignments: {missing[:5]}")
    train_rows = [row for row in rows if assignments[row["group_id"]] == "train"]
    val_rows = [row for row in rows if assignments[row["group_id"]] == "val"]
    return train_rows, val_rows


def validate_split_counts(train_rows: list[dict], val_rows: list[dict]) -> None:
    expected = {
        "train": config.TARGET_GROUP_COUNTS["train"] * config.IMAGES_PER_GROUP,
        "val": config.TARGET_GROUP_COUNTS["val"] * config.IMAGES_PER_GROUP,
    }
    if len(train_rows) != expected["train"] or len(val_rows) != expected["val"]:
        raise RuntimeError(
            f"Unexpected split sizes: train={len(train_rows)} val={len(val_rows)} "
            f"expected={expected}"
        )
    for name, rows, group_target in (
        ("train", train_rows, config.TARGET_GROUP_COUNTS["train"]),
        ("val", val_rows, config.TARGET_GROUP_COUNTS["val"]),
    ):
        groups = {row["group_id"] for row in rows}
        if len(groups) != group_target:
            raise RuntimeError(
                f"Unexpected {name} group count: {len(groups)} != {group_target}"
            )
        attacks = sum(1 for row in rows if row["is_attack"])
        if attacks == 0 or attacks == len(rows):
            raise RuntimeError(f"{name} split lacks one class; refusing to train.")


def _labels_tensor(rows: list[dict]) -> torch.Tensor:
    return torch.tensor(
        [1.0 if row["is_attack"] else 0.0 for row in rows], dtype=torch.float32
    ).unsqueeze(1)


def _cache_payload(
    manifest_sha: str,
    split_sha: str,
    preprocess_sha: str,
    train_data: dict,
    val_data: dict,
) -> dict:
    return {
        "manifest_sha256": manifest_sha,
        "split_sha256": split_sha,
        "preprocess_sha256": preprocess_sha,
        "weights": "IMAGENET1K_V2",
        "feature_dim": int(train_data["features"].shape[1]),
        "train": {
            "features": train_data["features"],
            "labels": train_data["labels"],
            "image_paths": list(train_data["image_paths"]),
            "group_ids": list(train_data["group_ids"]),
        },
        "val": {
            "features": val_data["features"],
            "labels": val_data["labels"],
            "image_paths": list(val_data["image_paths"]),
            "group_ids": list(val_data["group_ids"]),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(config.TRAIN_MANIFEST_CSV))
    parser.add_argument("--split", default=str(config.SPLIT_JSON))
    parser.add_argument("--dataset-dir", default=str(config.DATASET_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--feature-cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--feature-batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--pos-weight", type=float, default=0.5)
    parser.add_argument("--min-specificity", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    overall_started = time.perf_counter()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    manifest_path = Path(args.manifest)
    split_path = Path(args.split)
    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir)
    cache_dir = Path(args.feature_cache_dir)

    print("=" * 72)
    print("IdentityGuard baseline: frozen MobileNetV2 IMAGENET1K_V2")
    print("=" * 72)

    manifest_sha, split_document = verify_frozen_artifacts(manifest_path, split_path)
    split_sha = split_document["split_sha256"]
    print(f"Manifest verified : {manifest_sha}")
    print(f"Split verified    : {split_sha}")

    rows = load_manifest_csv(manifest_path)
    train_rows, val_rows = select_rows(rows, split_document["assignments"])
    validate_split_counts(train_rows, val_rows)
    train_summary = summarize_rows(train_rows)
    val_summary = summarize_rows(val_rows)
    print(
        f"Train             : {len(train_rows)} images / {train_summary['groups']} groups "
        f"({train_summary['bonafide']} bonafide, {train_summary['attack']} attack)"
    )
    print(
        f"Validation        : {len(val_rows)} images / {val_summary['groups']} groups "
        f"({val_summary['bonafide']} bonafide, {val_summary['attack']} attack)"
    )
    print("Test sets         : not loaded, not evaluated")

    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise RuntimeError(
            f"Output directory is not empty: {output_dir}. Use --overwrite to replace it."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    preprocess = preprocessing_spec()
    preprocess_sha = sha256_canonical(preprocess)

    print("\n[1/4] Loading pretrained backbone")
    weights_started = time.perf_counter()
    try:
        model, weights_name = create_mobilenet_backbone(device="cpu")
    except RuntimeError as exc:
        print(f"BLOCKED: {exc}")
        return 2
    weights_seconds = time.perf_counter() - weights_started
    print(f"      {weights_name} loaded in {weights_seconds:.1f}s")

    print("\n[2/4] Frozen feature extraction")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / feature_cache_filename(manifest_sha, split_sha)
    train_labels = _labels_tensor(train_rows)
    val_labels = _labels_tensor(val_rows)
    cached = None
    if not args.no_cache:
        cached = load_feature_cache(
            cache_path,
            manifest_sha256=manifest_sha,
            split_sha256=split_sha,
            preprocess_sha256=preprocess_sha,
            train_paths=[row["image_path"] for row in train_rows],
            val_paths=[row["image_path"] for row in val_rows],
            train_labels=train_labels,
            val_labels=val_labels,
        )

    if cached is not None:
        train_features = cached["train"]["features"]
        val_features = cached["val"]["features"]
        feature_seconds = 0.0
        cache_hit = True
        print(f"      cache hit: {rel_to_repo(cache_path)}")
    else:
        feature_started = time.perf_counter()
        print("      extracting training features")
        train_data = extract_backbone_features(
            model,
            train_rows,
            dataset_dir,
            batch_size=args.feature_batch_size,
            log=print,
        )
        print("      extracting validation features")
        val_data = extract_backbone_features(
            model,
            val_rows,
            dataset_dir,
            batch_size=args.feature_batch_size,
            log=print,
        )
        feature_seconds = time.perf_counter() - feature_started
        cache_hit = False
        train_features = train_data["features"]
        val_features = val_data["features"]
        payload = _cache_payload(
            manifest_sha, split_sha, preprocess_sha, train_data, val_data
        )
        temporary = cache_path.with_name(cache_path.name + ".tmp")
        torch.save(payload, temporary)
        os.replace(temporary, cache_path)
        print(f"      cached features: {rel_to_repo(cache_path)}")

    if not torch.equal(train_labels, cached["train"]["labels"] if cached else train_data["labels"]):
        raise RuntimeError("Training labels changed unexpectedly")
    if not torch.equal(val_labels, cached["val"]["labels"] if cached else val_data["labels"]):
        raise RuntimeError("Validation labels changed unexpectedly")
    print(
        f"      features: train={tuple(train_features.shape)} "
        f"val={tuple(val_features.shape)} in {feature_seconds:.1f}s"
    )

    print("\n[3/4] Training classifier head")
    training_started = time.perf_counter()
    result = train_classifier_head(
        train_features,
        train_labels,
        val_features,
        val_labels,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        pos_weight=args.pos_weight,
        seed=args.seed,
        log=print,
    )
    head_seconds = time.perf_counter() - training_started

    y_val = val_labels.numpy().ravel()
    scores = np.asarray(result["best_scores"], dtype=np.float64).ravel()
    roc_auc = roc_auc_score(y_val, scores)
    pr_auc = average_precision_score(y_val, scores)
    threshold_result = select_threshold(y_val, scores, args.min_specificity)
    threshold = threshold_result["threshold"]
    threshold_metrics = threshold_result["metrics"]
    subgroups = subgroup_metrics(val_rows, scores, threshold)
    scores_summary = score_summary(y_val, scores)

    print("\n[4/4] Saving artifacts")
    model.classifier.load_state_dict(result["state_dict"])
    model.eval()
    checkpoint_payload = {
        "state_dict": model.state_dict(),
        "architecture": "mobilenet_v2",
        "pretrained_weights": weights_name,
        "backbone_frozen": True,
        "classifier": "Dropout(0.2)+Linear(1280,1)",
        "input_size": list(preprocess["input_size"]),
        "preprocess_sha256": preprocess_sha,
        "manifest_sha256": manifest_sha,
        "split_sha256": split_sha,
        "threshold": threshold,
    }
    torch.save(checkpoint_payload, output_dir / "model.pt")

    write_json_atomic(output_dir / "preprocess.json", preprocess)
    write_json_atomic(
        output_dir / "train_config.json",
        {
            "run_id": output_dir.name,
            "created_at": utc_now_iso(),
            "seed": args.seed,
            "device": "cpu",
            "torch_threads": args.threads,
            "architecture": "mobilenet_v2",
            "pretrained_weights": weights_name,
            "backbone_frozen": True,
            "classifier": "Dropout(0.2)+Linear(1280,1)",
            "input_size": list(preprocess["input_size"]),
            "preprocessing_version": preprocess["version"],
            "preprocess_sha256": preprocess_sha,
            "manifest_path": rel_to_repo(manifest_path),
            "manifest_sha256": manifest_sha,
            "split_path": rel_to_repo(split_path),
            "split_sha256": split_sha,
            "train": train_summary,
            "validation": val_summary,
            "hyperparameters": {
                "epochs": args.epochs,
                "patience": args.patience,
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
                "dropout": args.dropout,
                "pos_weight": args.pos_weight,
                "min_specificity": args.min_specificity,
            },
            "feature_cache": rel_to_repo(cache_path),
            "feature_cache_hit": cache_hit,
            "feature_batch_size": args.feature_batch_size,
            "environment": {
                "python": sys.version.split()[0],
                "torch": torch.__version__,
                "torchvision": torchvision.__version__,
                "numpy": np.__version__,
                "pillow": PIL.__version__,
            },
            "test_sets_used": False,
            "test_sets_note": "Custom test and official test were not loaded or evaluated.",
        },
    )
    write_json_atomic(
        output_dir / "val_metrics.json",
        {
            "best_epoch": result["best_epoch"],
            "epochs_run": result["epochs_run"],
            "best_val_loss": result["best_val_loss"],
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "threshold": threshold,
            "threshold_policy": {
                "min_specificity": args.min_specificity,
                "rule": "maximize sensitivity subject to specificity >= min_specificity",
                "eligible": threshold_result["eligible"],
            },
            "confusion_matrix": {
                "true_positive": threshold_metrics["true_positive"],
                "false_positive": threshold_metrics["false_positive"],
                "true_negative": threshold_metrics["true_negative"],
                "false_negative": threshold_metrics["false_negative"],
            },
            "metrics_at_threshold": threshold_metrics,
            "score_summary": scores_summary,
            "validation_subgroups": subgroups,
            "history": result["history"],
            "timing_seconds": {
                "weights_load": weights_seconds,
                "feature_extraction": feature_seconds,
                "head_training": head_seconds,
                "total": time.perf_counter() - overall_started,
            },
            "test_sets_used": False,
            "test_sets_note": "Custom test and official test were not loaded or evaluated.",
        },
    )

    total_seconds = time.perf_counter() - overall_started
    print(f"      model.pt          : {rel_to_repo(output_dir / 'model.pt')}")
    print(f"      preprocess.json   : {rel_to_repo(output_dir / 'preprocess.json')}")
    print(f"      train_config.json : {rel_to_repo(output_dir / 'train_config.json')}")
    print(f"      val_metrics.json  : {rel_to_repo(output_dir / 'val_metrics.json')}")

    print("\n" + "=" * 72)
    print("Baseline validation results (actual, validation split only)")
    print("=" * 72)
    print(f"Best epoch          : {result['best_epoch']} / {result['epochs_run']}")
    print(f"Validation loss     : {result['best_val_loss']:.6f}")
    print(f"ROC-AUC             : {roc_auc:.6f}")
    print(f"PR-AUC              : {pr_auc:.6f}")
    print(
        f"Threshold           : {threshold:.6f} "
        f"(target specificity >= {args.min_specificity:.2f})"
    )
    print(
        f"Sensitivity         : {threshold_metrics['sensitivity']:.6f}\n"
        f"Specificity         : {threshold_metrics['specificity']:.6f}\n"
        f"Precision (PPV)     : {threshold_metrics['precision']:.6f}\n"
        f"NPV                 : {threshold_metrics['negative_predictive_value']:.6f}\n"
        f"F1                  : {threshold_metrics['f1']:.6f}\n"
        f"Balanced accuracy   : {threshold_metrics['balanced_accuracy']:.6f}"
    )
    print(
        "Confusion matrix    : "
        f"TP={threshold_metrics['true_positive']} "
        f"FP={threshold_metrics['false_positive']} "
        f"TN={threshold_metrics['true_negative']} "
        f"FN={threshold_metrics['false_negative']}"
    )
    print(f"Feature extraction  : {feature_seconds:.1f}s (cache_hit={cache_hit})")
    print(f"Head training       : {head_seconds:.1f}s")
    print(f"Total training time : {total_seconds:.1f}s")
    print("Test sets           : UNTOUCHED (not loaded or evaluated)")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
