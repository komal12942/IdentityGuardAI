"""Export the frozen MobileNetV2 baseline checkpoint to ONNX and verify parity.

The checkpoint is never retrained and no evaluation data is loaded. The script
only rebuilds the architecture named in the checkpoint, loads the saved
weights, exports a fixed 224x224 graph with a dynamic batch axis, and proves
that ONNX Runtime reproduces the PyTorch outputs.

Parity checks (all must pass, otherwise the script exits non-zero and no ONNX
file is published):

1. ``torch`` vs ``onnxruntime`` on random NCHW tensors (batch sizes 1 and 3).
2. ``torch`` vs ``onnxruntime`` on ``backend/sample_id.jpg``.
3. The torch-free backend preprocessing re-implementation
   (``backend/app/ai_modules/attack_indicator.py``) vs
   ``identityguard_ml.training.preprocess_image`` on the same sample.

Threshold comparisons use a numerical tolerance instead of exact float
equality.

Usage (repository root):

    .\\ml_env\\Scripts\\python.exe ml\\scripts\\export_onnx.py
    python ml/scripts/export_onnx.py

Outputs (next to the checkpoint):

    ml_outputs/checkpoints/baseline_mobilenetv2_224/model.onnx
    ml_outputs/checkpoints/baseline_mobilenetv2_224/model.onnx.meta.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "ml"))

import numpy as np  # noqa: E402
import PIL  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torchvision  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision.models import mobilenet_v2  # noqa: E402

from identityguard_ml.training import (  # noqa: E402
    INPUT_SIZE,
    preprocess_image,
    preprocessing_spec,
)
from identityguard_ml.utils import sha256_canonical  # noqa: E402

DEFAULT_CHECKPOINT_DIR = REPO_ROOT / "ml_outputs/checkpoints/baseline_mobilenetv2_224"
PARITY_TOLERANCE = 1e-4
PREPROCESS_TOLERANCE = 1e-6
OPSET_VERSION = 17
SAMPLE_DOCUMENT = REPO_ROOT / "backend/sample_id.jpg"
BACKEND_MODULE = REPO_ROOT / "backend/app/ai_modules/attack_indicator.py"


class ParityError(RuntimeError):
    """Raised when a parity gate fails."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ProbabilityWrapper(nn.Module):
    """Expose ``sigmoid(logit)`` so the graph returns a calibrated probability."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return torch.sigmoid(self.model(inputs))


def build_model(checkpoint: dict) -> nn.Module:
    """Rebuild the exported architecture and load the checkpoint weights."""
    architecture = checkpoint.get("architecture")
    if architecture != "mobilenet_v2":
        raise SystemExit(f"Unsupported architecture in checkpoint: {architecture!r}")

    if tuple(checkpoint.get("input_size") or ()) != INPUT_SIZE:
        raise SystemExit(
            f"Checkpoint input size {checkpoint.get('input_size')!r} does not "
            f"match the training input size {list(INPUT_SIZE)!r}."
        )

    # weights=None: the full state dict is in the checkpoint, so exporting must
    # never depend on downloading ImageNet weights.
    model = mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(in_features, 1))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return model


def export_model(model: nn.Module, output_path: Path) -> None:
    wrapper = ProbabilityWrapper(model).eval()
    dummy = torch.zeros(1, 3, *INPUT_SIZE, dtype=torch.float32)
    arguments = dict(
        input_names=["input"],
        output_names=["probability"],
        opset_version=OPSET_VERSION,
        do_constant_folding=True,
        dynamic_axes={
            "input": {0: "batch"},
            "probability": {0: "batch"},
        },
        export_params=True,
    )
    try:
        torch.onnx.export(wrapper, (dummy,), str(output_path), dynamo=False, **arguments)
    except TypeError:
        # Older/newer exporters may not accept ``dynamo``.
        torch.onnx.export(wrapper, (dummy,), str(output_path), **arguments)


def preprocess_with_backend(image: Image.Image) -> np.ndarray:
    """Run the backend's torch-free letterbox-v1 implementation."""
    spec = importlib.util.spec_from_file_location("_iga_attack_indicator", BACKEND_MODULE)
    if spec is None or spec.loader is None:
        raise ParityError(f"Could not import {BACKEND_MODULE}")
    module = importlib.util.module_from_spec(spec)
    # Register before execution so dataclasses can resolve module globals.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module.preprocess_for_model(image)


def run_parity_checks(
    model: nn.Module, onnx_path: Path, checkpoint: dict, sample_path: Path
) -> dict:
    import onnx
    import onnxruntime

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    input_shape = [dim.dim_value or dim.dim_param for dim in onnx_model.graph.input[0].type.tensor_type.shape.dim]

    session = onnxruntime.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    threshold = float(checkpoint["threshold"])
    wrapper = ProbabilityWrapper(model).eval()

    def onnx_scores(batch: np.ndarray) -> np.ndarray:
        return np.asarray(
            session.run([output_name], {input_name: batch.astype(np.float32)})[0]
        ).reshape(-1)

    def torch_scores(batch: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            return wrapper(torch.from_numpy(batch.astype(np.float32))).numpy().reshape(-1)

    # --- 1. Random inputs, two batch sizes -------------------------------
    generator = np.random.default_rng(1234)
    random_report = {}
    max_random_diff = 0.0
    for batch_size in (1, 3):
        batch = generator.standard_normal((batch_size, 3, *INPUT_SIZE), dtype=np.float32)
        expected = torch_scores(batch)
        actual = onnx_scores(batch)
        diff = float(np.max(np.abs(expected - actual)))
        max_random_diff = max(max_random_diff, diff)
        if diff > PARITY_TOLERANCE:
            raise ParityError(
                f"Random-input parity failed for batch size {batch_size}: "
                f"max abs diff {diff:.8f} > {PARITY_TOLERANCE}."
            )
        random_report[str(batch_size)] = {
            "max_abs_diff": diff,
            "torch_scores": [float(value) for value in expected],
            "onnx_scores": [float(value) for value in actual],
        }

    # --- 2. Sample document ----------------------------------------------
    if not sample_path.is_file():
        raise ParityError(f"Sample document is missing: {sample_path}")

    with Image.open(sample_path) as image:
        tensor = preprocess_image(image).unsqueeze(0)
        backend_array = preprocess_with_backend(image)

    torch_batch = tensor.numpy()
    preprocess_diff = float(np.max(np.abs(torch_batch[0] - backend_array)))
    if preprocess_diff > PREPROCESS_TOLERANCE:
        raise ParityError(
            "Backend preprocessing diverges from identityguard_ml.training."
            f"preprocess_image: max abs diff {preprocess_diff:.8f} > "
            f"{PREPROCESS_TOLERANCE}."
        )

    torch_document = float(torch_scores(torch_batch)[0])
    onnx_document = float(onnx_scores(torch_batch)[0])
    document_diff = abs(torch_document - onnx_document)
    if document_diff > PARITY_TOLERANCE:
        raise ParityError(
            "Sample-document parity failed: "
            f"|{torch_document:.8f} - {onnx_document:.8f}| = {document_diff:.8f} "
            f"> {PARITY_TOLERANCE}."
        )
    if (torch_document >= threshold) != (onnx_document >= threshold):
        raise ParityError(
            "Sample-document threshold decision disagrees: "
            f"torch {torch_document:.8f} vs onnx {onnx_document:.8f} "
            f"at threshold {threshold:.8f}."
        )

    # --- 3. Fixed input shape / dynamic batch ----------------------------
    declared = session.get_inputs()[0].shape
    if [str(item) for item in declared[1:]] != ["3", "224", "224"]:
        raise ParityError(
            f"Exported input shape must be [batch, 3, 224, 224], got {declared!r}."
        )

    return {
        "random_inputs": {
            "batch_sizes": sorted(int(key) for key in random_report),
            "max_abs_diff": max_random_diff,
            "tolerance": PARITY_TOLERANCE,
            "details": random_report,
        },
        "sample_document": {
            "path": str(sample_path.relative_to(REPO_ROOT).as_posix()),
            "torch_score": torch_document,
            "onnx_score": onnx_document,
            "abs_diff": document_diff,
            "threshold": threshold,
            "threshold_margin": onnx_document - threshold,
            "above_threshold": onnx_document >= threshold,
            "decision_agrees": True,
            "tolerance": PARITY_TOLERANCE,
        },
        "backend_preprocessing": {
            "module": str(BACKEND_MODULE.relative_to(REPO_ROOT).as_posix()),
            "max_abs_diff": preprocess_diff,
            "tolerance": PREPROCESS_TOLERANCE,
            "matches_training_spec": True,
        },
        "graph": {
            "input_name": input_name,
            "output_name": output_name,
            "declared_input_shape": [str(item) for item in input_shape],
            "opset": OPSET_VERSION,
            "dynamic_axes": {"input": {"0": "batch"}, "probability": {"0": "batch"}},
            "onnx_checker": "ok",
            "providers": session.get_providers(),
        },
        "onnxruntime_version": onnxruntime.__version__,
        "onnx_version": onnx.__version__,
    }


def load_validation_summary(checkpoint_dir: Path) -> dict:
    metrics_path = checkpoint_dir / "val_metrics.json"
    if not metrics_path.is_file():
        return {}
    with metrics_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    at_threshold = payload.get("metrics_at_threshold", {})
    return {
        "source": str(metrics_path.relative_to(REPO_ROOT).as_posix()),
        "split": "validation (official and custom test sets were never used)",
        "best_epoch": payload.get("best_epoch"),
        "roc_auc": payload.get("roc_auc"),
        "pr_auc": payload.get("pr_auc"),
        "threshold": payload.get("threshold"),
        "sensitivity": at_threshold.get("sensitivity"),
        "specificity": at_threshold.get("specificity"),
        "precision": at_threshold.get("precision"),
        "f1": at_threshold.get("f1"),
        "true_positive": at_threshold.get("true_positive"),
        "true_negative": at_threshold.get("true_negative"),
        "false_positive": at_threshold.get("false_positive"),
        "false_negative": at_threshold.get("false_negative"),
        "taxonomy": (
            "trained on the face-text manipulation family of the internal "
            "training split; other edit types were never seen"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=DEFAULT_CHECKPOINT_DIR,
        help="Directory containing model.pt (default: the frozen baseline).",
    )
    parser.add_argument(
        "--sample",
        type=Path,
        default=SAMPLE_DOCUMENT,
        help="Document image used for the end-to-end parity check.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing model.onnx (default: fail instead of overwriting).",
    )
    args = parser.parse_args()

    checkpoint_dir = args.checkpoint_dir.resolve()
    checkpoint_path = checkpoint_dir / "model.pt"
    output_path = checkpoint_dir / "model.onnx"
    meta_path = checkpoint_dir / "model.onnx.meta.json"

    if not checkpoint_path.is_file():
        raise SystemExit(f"Checkpoint not found: {checkpoint_path}")
    if output_path.exists() and not args.overwrite:
        raise SystemExit(
            f"{output_path} already exists; pass --overwrite to re-export it."
        )

    started = time.perf_counter()
    print(f"[1/4] Loading checkpoint {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    preprocess_file = checkpoint_dir / "preprocess.json"
    with preprocess_file.open("r", encoding="utf-8") as handle:
        preprocess = json.load(handle)
    canonical = sha256_canonical(preprocess)
    if canonical != checkpoint.get("preprocess_sha256"):
        raise SystemExit(
            "preprocess.json does not match the checkpoint's preprocess_sha256: "
            f"{canonical} != {checkpoint.get('preprocess_sha256')}"
        )
    if sha256_canonical(preprocessing_spec()) != canonical:
        raise SystemExit(
            "identityguard_ml.training.preprocessing_spec() no longer matches "
            "the checkpoint's frozen preprocessing contract."
        )
    print(f"      preprocessing {preprocess['version']} sha256 {canonical}")

    print("[2/4] Rebuilding MobileNetV2 and loading weights")
    model = build_model(checkpoint)

    print(f"[3/4] Exporting ONNX (opset {OPSET_VERSION}, fixed 224x224)")
    temporary_path = output_path.with_suffix(".onnx.tmp")
    export_model(model, temporary_path)

    print("[4/4] Verifying parity against ONNX Runtime")
    parity = run_parity_checks(model, temporary_path, checkpoint, args.sample.resolve())
    temporary_path.replace(output_path)

    meta = {
        "format": "onnx",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_checkpoint": str(checkpoint_path.relative_to(REPO_ROOT).as_posix()),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "onnx_sha256": sha256_file(output_path),
        "onnx_bytes": output_path.stat().st_size,
        "run_id": checkpoint_dir.name,
        "architecture": checkpoint.get("architecture"),
        "pretrained_weights": checkpoint.get("pretrained_weights"),
        "backbone_frozen": checkpoint.get("backbone_frozen"),
        "classifier": checkpoint.get("classifier"),
        "input_size": list(INPUT_SIZE),
        "input_layout": "NCHW",
        "opset": OPSET_VERSION,
        "dynamic_axes": {"input": {"0": "batch"}, "probability": {"0": "batch"}},
        "threshold": float(checkpoint["threshold"]),
        "output_semantics": "sigmoid(logit): attack-indicator score in [0, 1]",
        "preprocessing_version": preprocess["version"],
        "preprocess_sha256": canonical,
        "preprocess_spec": preprocess,
        "parity": parity,
        "evaluation": load_validation_summary(checkpoint_dir),
        "limitations": [
            "Experimental attack indicator, not a genuine/forged classifier.",
            "Validation sensitivity is 28.1% at the saved threshold, so most "
            "manipulations are missed.",
            "Trained only on the face-text manipulation family; other edit "
            "types were not part of the training data.",
            "Official and custom test sets were never loaded or evaluated.",
            "A score below the threshold is not evidence that a document is "
            "authentic or unaltered.",
            "EXIF orientation is not applied, matching training-time loading.",
        ],
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "pillow": PIL.__version__,
            "numpy": np.__version__,
            "onnx": parity["onnx_version"],
            "onnxruntime": parity["onnxruntime_version"],
        },
        "export_seconds": round(time.perf_counter() - started, 3),
    }
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, sort_keys=True)
        handle.write("\n")

    print("\nParity gate passed")
    print(f"  random inputs   max |diff| = {parity['random_inputs']['max_abs_diff']:.3e}")
    print(
        "  sample document torch "
        f"{parity['sample_document']['torch_score']:.6f} vs onnx "
        f"{parity['sample_document']['onnx_score']:.6f} "
        f"(threshold {parity['sample_document']['threshold']:.6f}, "
        f"above={parity['sample_document']['above_threshold']})"
    )
    print(
        "  backend preproc max |diff| = "
        f"{parity['backend_preprocessing']['max_abs_diff']:.3e}"
    )
    print(f"  model  {output_path}")
    print(f"  meta   {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
