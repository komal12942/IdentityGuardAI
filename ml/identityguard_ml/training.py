"""Frozen MobileNetV2 baseline: letterbox preprocessing, features, metrics.

This module contains the single preprocessing implementation used for both
training-time feature extraction and any future inference. The exact
specification is emitted by :func:`preprocessing_spec` and saved next to the
checkpoint as ``preprocess.json``.
"""

from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from .utils import sha256_canonical

INPUT_SIZE = (224, 224)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PADDING_COLOR = (0, 0, 0)
WEIGHTS_NAME = "IMAGENET1K_V2"


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
def preprocessing_spec() -> dict:
    """Complete, JSON-serialisable preprocessing contract."""
    return {
        "version": "letterbox-v1",
        "input_size": list(INPUT_SIZE),
        "input_layout": "NCHW",
        "color_space": "RGB",
        "resize": {
            "mode": "proportional_fit",
            "rule": "scale = min(target_width / width, target_height / height)",
            "rounding": "round to nearest integer, clamped to [1, target]",
            "interpolation": "bicubic",
            "antialias": True,
            "reducing_gap": 3.0,
        },
        "padding": {
            "mode": "constant",
            "position": "centered",
            "color_rgb": list(PADDING_COLOR),
        },
        "normalization": {
            "value_scale": "1/255",
            "mean": list(IMAGENET_MEAN),
            "std": list(IMAGENET_STD),
        },
        "output_dtype": "float32",
        "aspect_ratio_preserved": True,
        "center_crop": False,
        "notes": (
            "Images are letterboxed, not stretched. Padding is applied after "
            "resizing and before normalization. The same function must be "
            "used for training and inference."
        ),
    }


def letterbox_image(
    image: Image.Image,
    size: tuple[int, int] = INPUT_SIZE,
    padding_color: tuple[int, int, int] = PADDING_COLOR,
) -> tuple[Image.Image, dict]:
    """Resize proportionally to fit inside ``size`` and center on a padded canvas."""
    image = image.convert("RGB")
    target_w, target_h = size
    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size: {image.size}")

    scale = min(target_w / width, target_h / height)
    new_w = max(1, min(target_w, int(round(width * scale))))
    new_h = max(1, min(target_h, int(round(height * scale))))

    resized = image.resize(
        (new_w, new_h),
        resample=Image.Resampling.BICUBIC,
        reducing_gap=3.0,
    )
    canvas = Image.new("RGB", (target_w, target_h), padding_color)
    left = (target_w - new_w) // 2
    top = (target_h - new_h) // 2
    canvas.paste(resized, (left, top))
    metadata = {
        "original_size": [width, height],
        "scale": scale,
        "resized_size": [new_w, new_h],
        "offset": [left, top],
    }
    return canvas, metadata


def preprocess_image(
    image: Image.Image,
    size: tuple[int, int] = INPUT_SIZE,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> torch.Tensor:
    """Letterbox + ImageNet normalization. Returns a float32 CHW tensor."""
    canvas, _metadata = letterbox_image(image, size=size)
    array = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
    mean_tensor = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    std_tensor = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean_tensor) / std_tensor


# ---------------------------------------------------------------------------
# Backbone and feature extraction
# ---------------------------------------------------------------------------
def create_mobilenet_backbone(device: str = "cpu") -> tuple[nn.Module, str]:
    """Load frozen ImageNet MobileNetV2 V2 and replace the classifier head.

    Raises ``RuntimeError`` if the pretrained weights cannot be loaded. Never
    falls back to randomly initialised weights.
    """
    try:
        model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V2)
    except Exception as exc:  # pragma: no cover - network dependent
        raise RuntimeError(
            "Pretrained MobileNetV2 IMAGENET1K_V2 weights are unavailable. "
            "Refusing to train an uninitialized model. Check network access or "
            "place the checkpoint in the torch hub cache."
        ) from exc

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, 1),
    )
    model.to(device)
    model.eval()
    return model, WEIGHTS_NAME


def extract_backbone_features(
    model: nn.Module,
    rows: Sequence[dict],
    dataset_dir: Path | str,
    batch_size: int = 32,
    device: str = "cpu",
    log=None,
) -> dict:
    """Run the frozen backbone and return pooled 1280-d features."""
    dataset_dir = Path(dataset_dir)
    model.eval()
    features: list[torch.Tensor] = []
    labels: list[float] = []
    image_paths: list[str] = []
    group_ids: list[str] = []
    batch: list[torch.Tensor] = []
    started = time.perf_counter()

    def flush() -> None:
        stacked = torch.stack(batch).to(device)
        with torch.inference_mode():
            output = model.features(stacked)
            output = torch.nn.functional.adaptive_avg_pool2d(output, (1, 1))
            output = torch.flatten(output, 1)
        features.append(output.cpu())
        batch.clear()

    for index, row in enumerate(rows, start=1):
        image_path = dataset_dir / row["image_path"]
        try:
            with Image.open(image_path) as image:
                tensor = preprocess_image(image)
        except Exception as exc:
            raise RuntimeError(f"Failed to preprocess {row['image_path']}") from exc
        batch.append(tensor)
        labels.append(1.0 if row["is_attack"] else 0.0)
        image_paths.append(row["image_path"])
        group_ids.append(row["group_id"])
        if len(batch) == batch_size:
            flush()
        if log is not None and (index % 200 == 0 or index == len(rows)):
            elapsed = time.perf_counter() - started
            rate = index / elapsed if elapsed else 0.0
            log(
                f"      {index}/{len(rows)} images | {elapsed:.1f}s | "
                f"{rate:.2f} img/s"
            )
    if batch:
        flush()

    if not features:
        raise ValueError("No rows supplied for feature extraction")

    return {
        "features": torch.cat(features, dim=0),
        "labels": torch.tensor(labels, dtype=torch.float32).unsqueeze(1),
        "image_paths": image_paths,
        "group_ids": group_ids,
    }


def feature_cache_filename(manifest_sha256: str, split_sha256: str) -> str:
    return (
        "mobilenetv2_imagenet1k_v2_letterbox_224_"
        f"{manifest_sha256[:12]}_{split_sha256[:12]}.pt"
    )


def load_feature_cache(
    path: Path | str,
    *,
    manifest_sha256: str,
    split_sha256: str,
    preprocess_sha256: str,
    train_paths: Sequence[str],
    val_paths: Sequence[str],
    train_labels: torch.Tensor,
    val_labels: torch.Tensor,
) -> dict | None:
    """Return a validated cache payload, or ``None`` if missing/incompatible."""
    path = Path(path)
    if not path.is_file():
        return None
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return None

    try:
        if payload.get("manifest_sha256") != manifest_sha256:
            return None
        if payload.get("split_sha256") != split_sha256:
            return None
        if payload.get("preprocess_sha256") != preprocess_sha256:
            return None
        if payload.get("weights") != WEIGHTS_NAME:
            return None
        for key, paths, labels in (
            ("train", train_paths, train_labels),
            ("val", val_paths, val_labels),
        ):
            block = payload[key]
            if list(block["image_paths"]) != list(paths):
                return None
            if not torch.equal(block["labels"].cpu(), labels.cpu()):
                return None
            if block["features"].ndim != 2 or block["features"].shape[0] != len(paths):
                return None
        if payload["train"]["features"].shape[1] != payload["val"]["features"].shape[1]:
            return None
        return payload
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Metrics and threshold selection
# ---------------------------------------------------------------------------
def _safe_divide(numerator: float, denominator: float) -> float | None:
    return float(numerator / denominator) if denominator else None


def roc_auc_score(y_true, scores) -> float | None:
    y = np.asarray(y_true, dtype=np.int64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None

    order = np.argsort(s, kind="mergesort")
    sorted_scores = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    index = 0
    while index < len(s):
        end = index
        while end + 1 < len(s) and sorted_scores[end + 1] == sorted_scores[index]:
            end += 1
        average_rank = (index + 1 + end + 1) / 2.0
        ranks[order[index : end + 1]] = average_rank
        index = end + 1

    rank_sum = float(ranks[y == 1].sum())
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def average_precision_score(y_true, scores) -> float | None:
    y = np.asarray(y_true, dtype=np.int64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return None

    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    s = s[order]
    true_positive = false_positive = 0
    previous_recall = 0.0
    average_precision = 0.0
    index = 0
    while index < len(y):
        end = index
        while end + 1 < len(y) and s[end + 1] == s[index]:
            end += 1
        group_true = int(y[index : end + 1].sum())
        group_size = end - index + 1
        true_positive += group_true
        false_positive += group_size - group_true
        recall = true_positive / n_pos
        precision = _safe_divide(true_positive, true_positive + false_positive)
        if precision is not None:
            average_precision += (recall - previous_recall) * precision
        previous_recall = recall
        index = end + 1
    return float(average_precision)


def binary_metrics_at_threshold(y_true, scores, threshold: float) -> dict:
    y = np.asarray(y_true, dtype=np.int64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    predictions = (s >= float(threshold)).astype(np.int64)

    true_positive = int(((predictions == 1) & (y == 1)).sum())
    false_positive = int(((predictions == 1) & (y == 0)).sum())
    true_negative = int(((predictions == 0) & (y == 0)).sum())
    false_negative = int(((predictions == 0) & (y == 1)).sum())

    sensitivity = _safe_divide(true_positive, true_positive + false_negative)
    specificity = _safe_divide(true_negative, true_negative + false_positive)
    precision = _safe_divide(true_positive, true_positive + false_positive)
    negative_predictive = _safe_divide(true_negative, true_negative + false_negative)
    f1 = (
        2 * precision * sensitivity / (precision + sensitivity)
        if precision is not None and sensitivity is not None and (precision + sensitivity)
        else None
    )
    balanced_accuracy = (
        (sensitivity + specificity) / 2.0
        if sensitivity is not None and specificity is not None
        else None
    )
    accuracy = _safe_divide(true_positive + true_negative, len(y))

    return {
        "threshold": float(threshold),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "negative_predictive_value": negative_predictive,
        "f1": f1,
        "balanced_accuracy": balanced_accuracy,
        "accuracy": accuracy,
        "predicted_positive_rate": _safe_divide(int(predictions.sum()), len(y)),
    }


def select_threshold(
    y_true,
    scores,
    min_specificity: float = 0.95,
) -> dict:
    """Maximise sensitivity subject to specificity >= ``min_specificity``."""
    y = np.asarray(y_true, dtype=np.int64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    candidates = np.unique(s)[::-1]
    best = None
    for candidate in candidates:
        metrics = binary_metrics_at_threshold(y, s, float(candidate))
        specificity = metrics["specificity"]
        sensitivity = metrics["sensitivity"]
        if specificity is None or specificity + 1e-12 < min_specificity:
            continue
        key = (
            sensitivity if sensitivity is not None else -1.0,
            specificity,
            float(candidate),
        )
        if best is None or key > best[0]:
            best = (key, float(candidate), metrics)

    if best is None:
        threshold = float(np.max(s) + 1e-6)
        metrics = binary_metrics_at_threshold(y, s, threshold)
        return {
            "threshold": threshold,
            "metrics": metrics,
            "eligible": False,
            "min_specificity": min_specificity,
        }
    return {
        "threshold": best[1],
        "metrics": best[2],
        "eligible": True,
        "min_specificity": min_specificity,
    }


def score_summary(labels, scores) -> dict:
    y = np.asarray(labels, dtype=np.int64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    positive = s[y == 1]
    negative = s[y == 0]
    return {
        "minimum": float(s.min()),
        "maximum": float(s.max()),
        "mean": float(s.mean()),
        "mean_positive": float(positive.mean()) if len(positive) else None,
        "mean_negative": float(negative.mean()) if len(negative) else None,
        "std": float(s.std()),
    }


def subgroup_metrics(
    rows: Sequence[dict],
    scores,
    threshold: float,
    keys: Sequence[str] = ("family", "device", "country", "attack_type", "face_db"),
) -> dict:
    """Validation-only subgroup diagnostics (not used for model selection)."""
    result: dict[str, dict] = {}
    scores = np.asarray(scores, dtype=np.float64).ravel()
    for key in keys:
        grouped: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for row, score in zip(rows, scores):
            grouped[str(row.get(key, ""))].append((1 if row["is_attack"] else 0, float(score)))
        group_result = {}
        for value, pairs in sorted(grouped.items()):
            labels = np.asarray([pair[0] for pair in pairs], dtype=np.int64)
            group_scores = np.asarray([pair[1] for pair in pairs], dtype=np.float64)
            metrics = binary_metrics_at_threshold(labels, group_scores, threshold)
            group_result[value] = {
                "n": len(pairs),
                "bonafide": int((labels == 0).sum()),
                "attack": int((labels == 1).sum()),
                "mean_score": float(group_scores.mean()),
                "rate_above_threshold": float((group_scores >= threshold).mean()),
                "roc_auc": roc_auc_score(labels, group_scores),
                "sensitivity": metrics["sensitivity"],
                "specificity": metrics["specificity"],
            }
        result[key] = group_result
    return result


# ---------------------------------------------------------------------------
# Head training
# ---------------------------------------------------------------------------
def train_classifier_head(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    val_features: torch.Tensor,
    val_labels: torch.Tensor,
    *,
    epochs: int = 100,
    patience: int = 15,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-3,
    dropout: float = 0.2,
    pos_weight: float = 0.5,
    seed: int = 0,
    log=None,
) -> dict:
    """Train the linear head on cached frozen features."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    in_features = int(train_features.shape[1])
    head = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, 1))
    optimizer = torch.optim.AdamW(head.parameters(), lr=learning_rate, weight_decay=weight_decay)
    loss_function = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], dtype=torch.float32)
    )

    train_features = train_features.float()
    val_features = val_features.float()
    train_labels = train_labels.float()
    val_labels = val_labels.float()

    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    best_val_loss = float("inf")
    best_pr_auc = -1.0
    best_scores: np.ndarray | None = None
    history: list[dict] = []
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        head.train()
        generator = torch.Generator().manual_seed(seed + epoch)
        permutation = torch.randperm(len(train_features), generator=generator)
        total_loss = 0.0
        total_count = 0

        for start in range(0, len(train_features), batch_size):
            indices = permutation[start : start + batch_size]
            batch_features = train_features[indices]
            batch_labels = train_labels[indices]
            optimizer.zero_grad(set_to_none=True)
            logits = head(batch_features)
            loss = loss_function(logits, batch_labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
            total_count += len(indices)

        head.eval()
        with torch.inference_mode():
            val_logits = head(val_features)
            val_loss = float(loss_function(val_logits, val_labels))
            val_scores = torch.sigmoid(val_logits).squeeze(1).cpu().numpy()

        train_loss = total_loss / total_count if total_count else float("nan")
        val_pr_auc = average_precision_score(val_labels.numpy(), val_scores)
        val_roc_auc = roc_auc_score(val_labels.numpy(), val_scores)
        entry = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_roc_auc": val_roc_auc,
            "val_pr_auc": val_pr_auc,
        }
        history.append(entry)

        improved = val_pr_auc is not None and val_pr_auc > best_pr_auc + 1e-12
        if improved:
            best_pr_auc = float(val_pr_auc)
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {
                key: value.detach().clone() for key, value in head.state_dict().items()
            }
            best_scores = val_scores.copy()
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if log is not None and (epoch == 1 or epoch % 10 == 0 or improved):
            marker = " *" if improved else ""
            log(
                f"      epoch {epoch:3d} | train_loss={train_loss:.4f} "
                f"val_loss={val_loss:.4f} roc_auc={val_roc_auc:.4f} "
                f"pr_auc={val_pr_auc:.4f}{marker}"
            )

        if patience > 0 and epochs_without_improvement >= patience:
            if log is not None:
                log(f"      early stopping after {epoch} epoch(s)")
            break

    if best_state is None or best_scores is None:
        raise RuntimeError("Head training produced no validation improvement")

    return {
        "state_dict": best_state,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_pr_auc": best_pr_auc,
        "best_scores": best_scores,
        "history": history,
        "epochs_run": len(history),
    }
