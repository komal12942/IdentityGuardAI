"""Tests for app/ai_modules/tampering.py using SYNTHETIC images only.

No real identity documents, no pretrained models, no internet access and no
external datasets: every image is generated in memory with Pillow/NumPy.

Run from the backend/ directory:

    cd backend
    python -m pytest tests/test_tampering.py -v

Dependencies: pytest, Pillow, NumPy, OpenCV (already used by Modules 1 and 2).
"""

import io
import json

import numpy as np
import pytest
from PIL import Image

from app.ai_modules.preprocessing import PreprocessingConfig, preprocess_image
from app.ai_modules.tampering import (
    AnalysisStatus,
    AnomalyRegion,
    DocumentTamperingAnalyzer,
    ELAResult,
    LocalAnomalyResult,
    TamperingAnalysisResult,
    TamperingConfig,
    TamperingConfigError,
    TamperingDecodeError,
    TamperingFormatError,
    TamperingInputError,
    TamperingPipeline,
    TamperingResult,
    TamperingSizeError,
    analyze_consistency,
    analyze_ela,
    analyze_local_anomalies,
    analyze_tampering,
    prepare_document,
)

# An injected "pasted" noisy patch inside the 640x420 synthetic document.
# (x0, y0, x1, y1) in pixels.
NOISE_PATCH = (300, 90, 420, 190)


# --------------------------------------------------------------------------
# Synthetic image helpers
# --------------------------------------------------------------------------
def make_document(
    width: int = 640,
    height: int = 420,
    *,
    text: bool = True,
    noise_std: float = 0.0,
    noise_patch=None,
    seed: int = 11,
) -> np.ndarray:
    """A synthetic ID-card-like RGB image: light card, dark text rows, optional
    Gaussian noise and optional injected random-noise patch."""
    rng = np.random.default_rng(seed)
    image = np.full((height, width, 3), 236, dtype=np.uint8)

    if text:
        for index, y in enumerate(range(40, height - 30, 26)):
            x_end = max(60, width - 80 - 30 * (index % 3))
            image[y : y + 2, 60:x_end] = 32

    if noise_std > 0:
        noisy = image.astype(np.float32) + rng.normal(0.0, noise_std, image.shape)
        image = np.clip(noisy, 0, 255).astype(np.uint8)

    if noise_patch is not None:
        x0, y0, x1, y1 = noise_patch
        image[y0:y1, x0:x1] = rng.integers(
            0, 256, size=(y1 - y0, x1 - x0, 3), dtype=np.uint8
        )

    return image


def encode(array: np.ndarray, fmt: str = "PNG", quality: int = 95) -> bytes:
    """Encode an RGB array to bytes in the requested format."""
    buffer = io.BytesIO()
    image = Image.fromarray(array)
    if fmt == "JPEG":
        image.save(buffer, format="JPEG", quality=quality)
    else:
        image.save(buffer, format=fmt)
    return buffer.getvalue()


@pytest.fixture(scope="module")
def jpeg_document() -> bytes:
    return encode(make_document(), "JPEG")


# --------------------------------------------------------------------------
# Happy path and result envelope
# --------------------------------------------------------------------------
def test_jpeg_envelope_is_ok(jpeg_document):
    out = analyze_tampering(jpeg_document)

    assert isinstance(out, TamperingAnalysisResult)
    assert out.ok is True
    assert out.status == "ok"
    assert out.error is None
    assert out.assessment in {
        AnalysisStatus.NO_SIGNIFICANT_ANOMALIES.value,
        AnalysisStatus.POTENTIAL_ANOMALIES.value,
        AnalysisStatus.ANALYSIS_INCONCLUSIVE.value,
    }
    assert isinstance(out.result, TamperingResult)
    assert out.notice


def test_result_has_all_techniques_and_limitations(jpeg_document):
    result = analyze_tampering(jpeg_document).result

    assert isinstance(result.ela, ELAResult)
    assert isinstance(result.local_anomalies, LocalAnomalyResult)
    assert result.consistency.indicators
    assert result.limitations
    assert any("does not prove" in item.lower() or "no result" in item.lower()
               for item in result.limitations)
    assert result.elapsed_ms >= 0.0
    assert result.config is not None


def test_assessment_never_returns_binary_verdict(jpeg_document):
    result = analyze_tampering(jpeg_document).result

    assert result.assessment in (
        AnalysisStatus.NO_SIGNIFICANT_ANOMALIES,
        AnalysisStatus.POTENTIAL_ANOMALIES,
        AnalysisStatus.ANALYSIS_INCONCLUSIVE,
    )
    assert result.status == result.assessment

    payload = result.to_dict()
    assert payload["assessment"] in {item.value for item in AnalysisStatus}
    assert "is_forged" not in payload
    assert "verdict" not in payload


# --------------------------------------------------------------------------
# Error Level Analysis
# --------------------------------------------------------------------------
def test_ela_applicable_for_jpeg_bytes(jpeg_document):
    result = analyze_tampering(jpeg_document).result
    ela = result.ela

    assert ela.applicable is True
    assert ela.reason is None
    assert ela.quality == 90
    assert ela.heatmap is not None
    assert ela.heatmap.dtype == np.uint8
    assert ela.heatmap.shape == (
        result.image_info.height,
        result.image_info.width,
    )
    assert result.ela_heatmap is ela.heatmap
    assert ela.mean is not None and ela.mean >= 0.0
    assert ela.high_activity_ratio is not None
    assert 0.0 <= ela.high_activity_ratio <= 1.0
    assert ela.block_scores is not None
    assert ela.block_scores.shape == (
        result.image_info.height // 16,
        result.image_info.width // 16,
    )


def test_ela_not_applicable_for_png():
    out = analyze_tampering(encode(make_document(), "PNG"))
    result = out.result

    assert result.ela.applicable is False
    assert result.ela.heatmap is None
    assert result.ela.reason is not None
    assert "JPEG" in result.ela.reason
    assert any("ELA" in warning for warning in result.warnings)
    # Local analysis still runs on non-JPEG images.
    assert result.local_anomalies.analyzed is True


def test_ela_not_applicable_for_bmp():
    result = analyze_tampering(encode(make_document(), "BMP")).result
    assert result.ela.applicable is False
    assert result.ela.heatmap is None


def test_ela_not_applicable_for_raw_array():
    result = analyze_tampering(make_document()).result

    assert result.image_info.source_kind == "numpy"
    assert result.image_info.source_format is None
    assert result.ela.applicable is False
    assert result.ela.heatmap is None
    assert "provenance" in (result.ela.reason or "").lower()


def test_ela_quality_changes_residual(jpeg_document):
    image, _, _ = prepare_document(jpeg_document)

    high_quality = analyze_ela(
        image, TamperingConfig(ela_quality=95), source_format="JPEG"
    )
    low_quality = analyze_ela(
        image, TamperingConfig(ela_quality=40), source_format="JPEG"
    )

    assert high_quality.applicable and low_quality.applicable
    # Re-compressing an image that was stored at quality 95 produces a much
    # larger residual at quality 40 than at quality 95.
    assert low_quality.mean > high_quality.mean


def test_ela_disabled_by_config():
    config = TamperingConfig(use_ela=False)
    result = analyze_tampering(encode(make_document(), "JPEG"), config).result

    assert result.ela.applicable is False
    assert "disabled" in (result.ela.reason or "").lower()
    assert any("disabled" in warning for warning in result.warnings)


# --------------------------------------------------------------------------
# Local anomaly analysis
# --------------------------------------------------------------------------
def test_uniform_image_has_no_local_anomalies():
    uniform = np.full((240, 320, 3), 255, dtype=np.uint8)
    result = analyze_tampering(encode(uniform, "PNG")).result

    assert result.local_anomalies.analyzed is True
    assert result.local_anomalies.regions == []
    assert result.assessment == AnalysisStatus.NO_SIGNIFICANT_ANOMALIES


def test_clean_text_document_has_no_local_anomalies():
    result = analyze_tampering(encode(make_document(), "PNG")).result

    assert result.local_anomalies.analyzed is True
    assert result.local_anomalies.regions == []
    assert result.assessment == AnalysisStatus.NO_SIGNIFICANT_ANOMALIES


def test_injected_noise_patch_is_detected():
    data = encode(make_document(noise_patch=NOISE_PATCH), "PNG")
    result = analyze_tampering(data).result

    assert result.assessment == AnalysisStatus.POTENTIAL_ANOMALIES
    assert result.local_anomalies.regions

    top = result.local_anomalies.regions[0]
    assert isinstance(top, AnomalyRegion)
    assert top.score > float(result.local_anomalies.z_threshold)
    assert top.direction == "higher_noise"
    assert top.occupancy > 0.5
    assert top.mean_residual > 20.0
    assert top.label == "potential_local_anomaly"

    # The detected box must overlap most of the injected patch.
    x0, y0, x1, y1 = NOISE_PATCH
    overlap_width = max(0, min(x1, top.x + top.width) - max(x0, top.x))
    overlap_height = max(0, min(y1, top.y + top.height) - max(y0, top.y))
    patch_area = (x1 - x0) * (y1 - y0)
    assert overlap_width * overlap_height / patch_area >= 0.5


def test_region_coordinates_are_inside_the_image():
    result = analyze_tampering(
        encode(make_document(noise_patch=NOISE_PATCH), "PNG")
    ).result
    height, width = result.image_info.height, result.image_info.width

    for region in result.local_anomalies.regions:
        assert 0 <= region.x < width
        assert 0 <= region.y < height
        assert region.width > 0 and region.height > 0
        assert region.x + region.width <= width
        assert region.y + region.height <= height
        assert region.score > 0.0
        assert 0.0 <= region.edge_density <= 1.0
        assert 0.0 <= region.occupancy <= 1.0
        assert region.bounds == (
            region.x,
            region.y,
            region.x + region.width,
            region.y + region.height,
        )


def test_region_cap_is_respected():
    config = TamperingConfig(anomaly_max_regions=1)
    result = analyze_tampering(
        encode(make_document(noise_patch=NOISE_PATCH), "PNG"), config
    ).result

    assert len(result.local_anomalies.regions) <= 1


def test_analyze_local_anomalies_direct_call():
    result = analyze_local_anomalies(
        make_document(noise_patch=NOISE_PATCH), TamperingConfig()
    )

    assert isinstance(result, LocalAnomalyResult)
    assert result.analyzed is True
    assert result.window is not None and result.window % 2 == 1
    assert result.regions


# --------------------------------------------------------------------------
# Consistency analysis
# --------------------------------------------------------------------------
def test_analyze_consistency_direct_call():
    result = analyze_consistency(make_document(), TamperingConfig())

    expected = {
        "mean_intensity",
        "contrast",
        "dynamic_range",
        "saturation_ratio",
        "distinct_levels",
        "noise_level",
        "noise_heterogeneity",
        "blockiness",
        "edge_density",
    }
    assert expected <= set(result.indicators)
    assert all(isinstance(value, float) for value in result.indicators.values())
    assert all(np.isfinite(value) for value in result.indicators.values())
    assert result.notes


def test_noisy_image_has_higher_noise_indicator():
    clean = analyze_consistency(make_document(), TamperingConfig())
    noisy = analyze_consistency(
        make_document(noise_std=12.0), TamperingConfig()
    )

    assert noisy.indicators["noise_level"] > clean.indicators["noise_level"]


def test_indicators_are_floats(jpeg_document):
    result = analyze_tampering(jpeg_document).result

    assert result.indicators
    assert all(isinstance(value, float) for value in result.indicators.values())
    assert "ela_high_activity_ratio" in result.indicators
    assert result.indicators["local_anomaly_count"] == float(
        len(result.local_anomalies.regions)
    )


# --------------------------------------------------------------------------
# Input compatibility
# --------------------------------------------------------------------------
def test_path_input(tmp_path, jpeg_document):
    path = tmp_path / "document.jpg"
    path.write_bytes(jpeg_document)

    result = analyze_tampering(str(path)).result
    assert result.image_info.source_kind == "path"
    assert result.image_info.source_format == "JPEG"
    assert result.ela.applicable is True

    result_pathlib = analyze_tampering(path).result
    assert result_pathlib.image_info.source_kind == "path"


def test_pil_input_without_format():
    image = Image.fromarray(make_document())
    result = analyze_tampering(image).result

    assert result.image_info.source_kind == "pillow"
    assert result.ela.applicable is False


def test_pil_jpeg_image_keeps_its_format():
    image = Image.open(io.BytesIO(encode(make_document(), "JPEG")))
    result = analyze_tampering(image).result

    assert result.image_info.source_kind == "pillow"
    assert result.image_info.source_format == "JPEG"
    assert result.ela.applicable is True


def test_grayscale_png_is_accepted():
    buffer = io.BytesIO()
    Image.fromarray(make_document()).convert("L").save(buffer, format="PNG")

    result = analyze_tampering(buffer.getvalue()).result
    assert result.image_info.channels == 3
    assert result.image_info.width == 640


def test_rgba_png_is_flattened_onto_white():
    base = make_document(320, 240)
    alpha = np.zeros((240, 320, 1), dtype=np.uint8)
    alpha[40:200, 40:280] = 255
    rgba = np.dstack([base, alpha])

    buffer = io.BytesIO()
    Image.fromarray(rgba).save(buffer, format="PNG")

    result = analyze_tampering(buffer.getvalue()).result
    assert result.image_info.mode == "RGBA"
    assert result.image_info.channels == 3


def test_two_dimensional_array_is_accepted():
    result = analyze_tampering(np.full((200, 300), 180, dtype=np.uint8)).result

    assert result.image_info.channels == 3
    assert result.image_info.width == 300


def test_preprocessing_result_compatibility():
    data = encode(make_document(640, 420), "JPEG")
    preprocessed = preprocess_image(data)

    out = analyze_tampering(preprocessed)
    assert out.ok is True
    result = out.result

    assert result.image_info.source_kind == "preprocessing"
    assert result.image_info.source_format == "JPEG"
    assert result.image_info.width == preprocessed.processed_size[0]
    assert result.image_info.height == preprocessed.processed_size[1]
    assert result.image_info.source_scale_factor == pytest.approx(
        preprocessed.scale_factor
    )
    # Not resized -> the pixels still carry the JPEG history, so ELA applies.
    assert result.ela.applicable is True


def test_resized_preprocessing_result_disables_ela():
    config = PreprocessingConfig(max_long_side=400)
    preprocessed = preprocess_image(
        encode(make_document(900, 600), "JPEG"), config
    )
    assert preprocessed.scale_factor < 1.0

    result = analyze_tampering(preprocessed).result

    assert result.ela.applicable is False
    assert "scale_factor" in (result.ela.reason or "")
    assert any("scale_factor" in warning for warning in result.warnings)
    # The local/consistency techniques still run on the processed image.
    assert result.local_anomalies.analyzed is True


def test_preprocessing_like_mapping_is_supported():
    array = make_document(400, 300)
    stub = {
        "color_bgr": array[:, :, ::-1],
        "source_format": "JPEG",
        "scale_factor": 1.0,
        "warnings": ["upstream note"],
    }

    result = analyze_tampering(stub).result

    assert result.image_info.source_kind == "preprocessing"
    assert result.ela.applicable is True
    assert any("upstream note" in warning for warning in result.warnings)


def test_prepare_document_returns_rgb_array(jpeg_document):
    image, info, warnings = prepare_document(jpeg_document)

    assert image.dtype == np.uint8
    assert image.ndim == 3 and image.shape[2] == 3
    assert image.shape == (420, 640, 3)
    assert info.is_jpeg is True
    assert info.source_format == "JPEG"
    assert warnings == []


# --------------------------------------------------------------------------
# Expected errors (structured envelope)
# --------------------------------------------------------------------------
def test_empty_bytes_returns_error_envelope():
    out = analyze_tampering(b"")

    assert out.status == "error"
    assert out.ok is False
    assert out.result is None
    assert out.error is not None
    assert out.error.code == "corrupt_image"
    assert out.error.message


def test_empty_bytes_raises_from_analyzer():
    with pytest.raises(TamperingDecodeError):
        DocumentTamperingAnalyzer().analyze(b"")


def test_random_bytes_are_rejected():
    out = analyze_tampering(b"this is definitely not an image" * 20)

    assert out.status == "error"
    assert out.error.code == "corrupt_image"


def test_truncated_jpeg_is_rejected(jpeg_document):
    out = analyze_tampering(jpeg_document[: len(jpeg_document) // 3])

    assert out.status == "error"
    assert out.error.code == "corrupt_image"


def test_unsupported_format_is_rejected():
    buffer = io.BytesIO()
    Image.fromarray(make_document(320, 240)).save(buffer, format="GIF")

    out = analyze_tampering(buffer.getvalue())

    assert out.status == "error"
    assert out.error.code == "unsupported_format"
    assert isinstance(
        TamperingFormatError("x"), TamperingDecodeError
    )


def test_missing_path_is_rejected(tmp_path):
    out = analyze_tampering(tmp_path / "does_not_exist.jpg")

    assert out.status == "error"
    assert out.error.code == "invalid_input"


def test_none_input_is_rejected():
    out = analyze_tampering(None)

    assert out.error.code == "invalid_input"
    assert isinstance(TamperingInputError("x"), Exception)


def test_unsupported_object_is_rejected():
    class NoImage:
        pass

    out = analyze_tampering(NoImage())
    assert out.error.code == "invalid_input"


def test_empty_array_is_rejected():
    out = analyze_tampering(np.zeros((0, 0, 3), dtype=np.uint8))

    assert out.status == "error"
    assert out.error.code == "corrupt_image"


def test_too_small_image_is_rejected():
    out = analyze_tampering(encode(np.full((8, 8, 3), 200, dtype=np.uint8), "PNG"))

    assert out.status == "error"
    assert out.error.code == "invalid_dimensions"
    assert isinstance(TamperingSizeError("x"), TamperingInputError)


def test_too_many_pixels_are_rejected():
    config = TamperingConfig(max_image_pixels=1000)
    out = analyze_tampering(encode(make_document(80, 60), "PNG"), config)

    assert out.status == "error"
    assert out.error.code == "invalid_dimensions"


def test_file_size_limit_is_enforced():
    config = TamperingConfig(max_input_bytes=64)
    out = analyze_tampering(encode(make_document(320, 240), "PNG"), config)

    assert out.status == "error"
    assert out.error.code == "invalid_dimensions"


def test_unexpected_errors_are_wrapped(monkeypatch):
    def explode(*args, **kwargs):
        raise RuntimeError("simulated internal failure")

    monkeypatch.setattr(
        DocumentTamperingAnalyzer, "analyze", explode
    )
    out = TamperingPipeline().process(b"anything")

    assert out.status == "error"
    assert out.error.code == "unexpected_error"


# --------------------------------------------------------------------------
# Configuration validation
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "kwargs",
    [
        {"ela_quality": 0},
        {"ela_quality": 101},
        {"ela_amplification": 0},
        {"ela_activity_threshold": 5},
        {"anomaly_window": 4},
        {"anomaly_stride": 40},
        {"anomaly_median_kernel": 4},
        {"anomaly_median_kernel": 1},
        {"anomaly_z_threshold": -1},
        {"anomaly_abs_floor": 2.0},
        {"anomaly_min_region_pixels": 0},
        {"min_image_side": 0},
        {"max_image_pixels": 0},
        {"max_input_bytes": -5},
        {"allowed_formats": "JPEG"},
        {"allowed_formats": frozenset()},
        {"array_color_order": "hsv"},
    ],
)
def test_invalid_config_is_rejected(kwargs):
    with pytest.raises(TamperingConfigError):
        TamperingConfig(**kwargs)


def test_config_error_is_a_value_error():
    assert issubclass(TamperingConfigError, ValueError)


def test_invalid_override_is_rejected(jpeg_document):
    with pytest.raises(TamperingConfigError):
        analyze_tampering(jpeg_document, ela_quality=500)

    with pytest.raises(TamperingConfigError):
        analyze_tampering(jpeg_document, not_a_setting=1)


def test_analyzer_rejects_non_config_object():
    with pytest.raises(TamperingConfigError):
        DocumentTamperingAnalyzer(config={"ela_quality": 90})


def test_overrides_are_applied(jpeg_document):
    out = analyze_tampering(jpeg_document, ela_quality=40)
    assert out.result.ela.quality == 40


# --------------------------------------------------------------------------
# Degenerate configurations and images
# --------------------------------------------------------------------------
def test_all_techniques_disabled_is_inconclusive():
    config = TamperingConfig(
        use_ela=False,
        use_local_anomalies=False,
        use_consistency=False,
    )
    result = analyze_tampering(encode(make_document(), "PNG"), config).result

    assert result.assessment == AnalysisStatus.ANALYSIS_INCONCLUSIVE
    assert result.warnings


def test_inconclusive_when_only_global_indicators_are_available():
    tiny = np.full((6, 6, 3), 180, dtype=np.uint8)
    config = TamperingConfig(min_image_side=4)

    result = analyze_tampering(encode(tiny, "PNG"), config).result

    assert result.local_anomalies.analyzed is False
    assert result.assessment == AnalysisStatus.ANALYSIS_INCONCLUSIVE


def test_small_but_valid_image_is_analysed():
    small = make_document(64, 48)
    out = analyze_tampering(encode(small, "PNG"))

    assert out.ok is True
    assert out.result.image_info.width == 64
    assert out.result.local_anomalies.analyzed is True


# --------------------------------------------------------------------------
# Determinism and serialisation
# --------------------------------------------------------------------------
def test_analysis_is_deterministic(jpeg_document):
    first = analyze_tampering(jpeg_document).result
    second = analyze_tampering(jpeg_document).result

    assert first.assessment == second.assessment
    assert first.indicators == pytest.approx(second.indicators)
    assert first.ela.mean == pytest.approx(second.ela.mean)
    assert first.ela.maximum == pytest.approx(second.ela.maximum)
    assert np.array_equal(first.ela.heatmap, second.ela.heatmap)
    assert [
        (region.x, region.y, region.width, region.height, region.score)
        for region in first.local_anomalies.regions
    ] == [
        (region.x, region.y, region.width, region.height, region.score)
        for region in second.local_anomalies.regions
    ]


def test_to_dict_is_json_serialisable(jpeg_document):
    payload = analyze_tampering(jpeg_document).to_dict()

    encoded = json.dumps(payload)  # must not raise
    assert encoded
    assert payload["status"] == "ok"
    assert payload["error"] is None
    assert payload["result"]["ela"]["heatmap"] is None
    assert payload["result"]["ela"]["heatmap_shape"] == [420, 640]
    assert payload["result"]["config"]["allowed_formats"]


def test_to_dict_can_include_the_heatmap(jpeg_document):
    out = analyze_tampering(jpeg_document)
    payload = out.to_dict(include_heatmap=True)

    heatmap = payload["result"]["ela"]["heatmap"]
    assert isinstance(heatmap, list)
    assert len(heatmap) == out.result.image_info.height
    assert len(heatmap[0]) == out.result.image_info.width
    json.dumps(payload)


def test_error_envelope_is_json_serialisable():
    payload = analyze_tampering(b"").to_dict()

    assert json.loads(json.dumps(payload))["status"] == "error"
    assert payload["result"] is None
    assert payload["error"]["code"] == "corrupt_image"
