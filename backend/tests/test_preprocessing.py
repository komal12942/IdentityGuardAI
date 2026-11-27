"""
test_preprocessing.py
=====================
Tests for app/ai_modules/preprocessing.py using SYNTHETIC images only
(generated in memory with Pillow/NumPy; no real identity documents).

Run from the backend/ directory:

    cd C:\\Projects\\FakeIdentityScreening\\backend
    python -m pytest tests/test_preprocessing.py -v

Dependencies: pytest, Pillow, NumPy, OpenCV (plus whatever preprocessing.py needs).
"""

import io
import json
import struct

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont, ImageOps

from app.ai_modules.preprocessing import (
    CorruptImageError,
    FileSizeError,
    ImageDimensionError,
    ImagePreprocessor,
    ImageValidationError,
    PreprocessingConfig,
    PreprocessingError,
    PreprocessingResult,
    UnsupportedFormatError,
    preprocess_image,
)


# --------------------------------------------------------------------------
# Synthetic image helpers
# --------------------------------------------------------------------------
def _font(size: int):
    """Pillow >= 10.1 supports sized default fonts; older versions do not."""
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def make_document_image(
    width: int = 800, height: int = 500, noise_std: float = 0.0, seed: int = 42
) -> Image.Image:
    """A fake ID-card-like image: light-grey card, border, dark text lines."""
    img = Image.new("RGB", (width, height), (210, 210, 210))
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, width - 10, height - 10], outline=(40, 40, 40), width=3)
    font = _font(max(12, height // 14))
    lines = [
        "SYNTHETIC IDENTITY CARD",
        "NAME: TEST USER",
        "DOB: 01/01/2000",
        "ID NO: 0000 1111 2222",
    ]
    y = height // 6
    for line in lines:
        draw.text((width // 8, y), line, fill=(30, 30, 30), font=font)
        y += height // 5

    if noise_std > 0:
        rng = np.random.default_rng(seed)
        arr = np.asarray(img).astype(np.float32)
        arr += rng.normal(0, noise_std, arr.shape)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return img


def make_marker_image(width: int = 800, height: int = 500) -> Image.Image:
    """White image with a 100x100 red square in the top-left corner."""
    img = Image.new("RGB", (width, height), (255, 255, 255))
    ImageDraw.Draw(img).rectangle([0, 0, 99, 99], fill=(255, 0, 0))
    return img


def to_bytes(img: Image.Image, fmt: str = "PNG", **save_kwargs) -> bytes:
    buf = io.BytesIO()
    img.save(buf, fmt, **save_kwargs)
    return buf.getvalue()


def jpeg_with_orientation(img: Image.Image, orientation) -> bytes:
    exif = Image.Exif()
    exif[0x0112] = orientation
    return to_bytes(img, "JPEG", exif=exif)


def inject_exif_segment(jpeg: bytes, payload: bytes) -> bytes:
    """Insert a (deliberately malformed) EXIF APP1 segment right after SOI."""
    body = b"Exif\x00\x00" + payload
    segment = b"\xff\xe1" + (len(body) + 2).to_bytes(2, "big") + body
    return jpeg[:2] + segment + jpeg[2:]


def noise_jpeg(width: int = 800, height: int = 600) -> bytes:
    rng = np.random.default_rng(7)
    noise = Image.fromarray(rng.integers(0, 256, (height, width, 3), dtype=np.uint8))
    return to_bytes(noise, "JPEG", quality=90)


# --------------------------------------------------------------------------
# Happy path
# --------------------------------------------------------------------------
@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "BMP", "WEBP"])
def test_accepts_allowed_formats(fmt):
    data = to_bytes(make_document_image(), fmt)
    result = preprocess_image(data)
    assert isinstance(result, PreprocessingResult)
    assert result.source_format == fmt


def test_output_arrays_have_expected_shapes_and_types():
    r = preprocess_image(to_bytes(make_document_image(800, 500)))

    assert r.color_bgr.dtype == np.uint8
    assert r.color_bgr.shape == (500, 800, 3)
    for arr in (r.grayscale, r.denoised, r.thresholded):
        assert arr.dtype == np.uint8
        assert arr.shape == (500, 800)
    assert r.original_size == r.oriented_size == r.processed_size == (800, 500)
    assert r.scale_factor == 1.0


def test_bytearray_and_memoryview_inputs_are_accepted():
    data = to_bytes(make_document_image())
    assert preprocess_image(bytearray(data)).processed_size == (800, 500)
    assert preprocess_image(memoryview(data)).processed_size == (800, 500)


def test_thresholded_image_is_binary_with_text_present():
    r = preprocess_image(to_bytes(make_document_image(noise_std=10.0)))

    assert set(np.unique(r.thresholded)).issubset({0, 255})
    black_fraction = float(np.mean(r.thresholded == 0))
    # Text exists (some black pixels) but the page is mostly white background.
    assert 0.002 < black_fraction < 0.35


def test_otsu_threshold_method_is_binary():
    cfg = PreprocessingConfig(threshold_method="otsu")
    r = preprocess_image(to_bytes(make_document_image()), cfg)
    assert set(np.unique(r.thresholded)).issubset({0, 255})
    assert r.threshold_method == "otsu"


def test_denoising_reduces_noise_in_flat_region():
    r = preprocess_image(to_bytes(make_document_image(noise_std=12.0)))

    # Bottom-right patch: inside the card, away from the border and the text.
    patch = (slice(430, 480), slice(730, 780))
    assert float(r.denoised[patch].std()) < float(r.grayscale[patch].std())


@pytest.mark.parametrize("mode", ["L", "P"])
def test_grayscale_and_palette_input_modes_accepted(mode):
    data = to_bytes(make_document_image().convert(mode), "PNG")
    r = preprocess_image(data)
    assert r.color_bgr.shape == (500, 800, 3)


# --------------------------------------------------------------------------
# Transparency handling
# --------------------------------------------------------------------------
def test_rgba_transparent_png_is_flattened_to_white():
    rgba = Image.new("RGBA", (600, 400), (0, 0, 0, 0))  # fully transparent
    r = preprocess_image(to_bytes(rgba, "PNG"))
    assert int(r.color_bgr.min()) >= 250
    assert any("Transparency" in w for w in r.warnings)


def test_la_transparent_png_is_flattened_to_white():
    la = Image.new("LA", (600, 400), (0, 0))  # black, fully transparent
    r = preprocess_image(to_bytes(la, "PNG"))
    assert int(r.color_bgr.min()) >= 250


def test_palette_transparency_is_flattened_to_white():
    # Palette index 0 = black (marked transparent), index 1 = red (opaque).
    pal = Image.new("P", (600, 400), 0)
    pal.putpalette([0, 0, 0, 255, 0, 0] + [0, 0, 0] * 254)
    ImageDraw.Draw(pal).rectangle([200, 100, 399, 299], fill=1)
    data = to_bytes(pal, "PNG", transparency=0)

    # Sanity: the file really is a palette image with transparency info.
    opened = Image.open(io.BytesIO(data))
    assert opened.mode == "P" and "transparency" in opened.info

    r = preprocess_image(data)
    assert int(r.color_bgr[10, 10].min()) >= 250          # was black, now white
    b, g, red = (int(v) for v in r.color_bgr[200, 300])   # opaque red kept
    assert red > 245 and b < 10 and g < 10
    assert any("Transparency" in w for w in r.warnings)


def test_rgb_colour_key_transparency_is_flattened_to_white():
    rgb = Image.new("RGB", (600, 400), (255, 0, 0))       # red = transparent key
    ImageDraw.Draw(rgb).rectangle([200, 100, 399, 299], fill=(0, 0, 255))
    data = to_bytes(rgb, "PNG", transparency=(255, 0, 0))

    opened = Image.open(io.BytesIO(data))
    assert opened.mode == "RGB" and "transparency" in opened.info

    r = preprocess_image(data)
    assert int(r.color_bgr[10, 10].min()) >= 250          # keyed colour -> white
    b, g, red = (int(v) for v in r.color_bgr[200, 300])   # blue rectangle kept
    assert b > 245 and g < 10 and red < 10


def test_opaque_image_has_no_transparency_warning():
    r = preprocess_image(to_bytes(make_document_image()))
    assert not any("Transparency" in w for w in r.warnings)


def test_multi_frame_image_uses_first_frame_and_warns():
    frames = [make_document_image(), make_marker_image()]  # different frames
    data = to_bytes(frames[0], "PNG", save_all=True, append_images=frames[1:])
    r = preprocess_image(data)
    assert any("frames" in w for w in r.warnings)
    assert r.processed_size == (800, 500)


# --------------------------------------------------------------------------
# Resizing and upscaling
# --------------------------------------------------------------------------
def test_large_image_is_downscaled_preserving_aspect_ratio():
    cfg = PreprocessingConfig(max_long_side=1600)
    r = preprocess_image(to_bytes(make_document_image(3000, 2000)), cfg)

    assert r.processed_size[0] == 1600
    assert abs(r.processed_size[1] - 1067) <= 1
    assert r.scale_factor == pytest.approx(1600 / 3000, rel=1e-3)
    assert r.original_size == r.oriented_size == (3000, 2000)
    assert any("downscaled" in w for w in r.warnings)


def test_small_image_is_not_upscaled_by_default():
    r = preprocess_image(to_bytes(make_document_image(600, 400)))
    assert r.processed_size == (600, 400)
    assert r.scale_factor == 1.0
    assert not any("upscaled" in w for w in r.warnings)


def test_small_image_is_upscaled_only_when_enabled():
    cfg = PreprocessingConfig(upscale_small_images=True, upscale_min_long_side=1000)
    r = preprocess_image(to_bytes(make_document_image(600, 400)), cfg)

    assert r.processed_size[0] == 1000
    assert abs(r.processed_size[1] - 667) <= 1
    assert r.scale_factor == pytest.approx(1000 / 600, rel=1e-3)
    assert r.oriented_size == (600, 400)
    # The warning must not suggest that detail was restored.
    note = next(w for w in r.warnings if "upscaled" in w)
    assert "no lost detail is recovered" in note


def test_upscaling_does_not_touch_images_already_large_enough():
    cfg = PreprocessingConfig(upscale_small_images=True, upscale_min_long_side=1000)
    r = preprocess_image(to_bytes(make_document_image(1200, 800)), cfg)
    assert r.processed_size == (1200, 800)
    assert r.scale_factor == 1.0


# --------------------------------------------------------------------------
# EXIF orientation and size metadata
# --------------------------------------------------------------------------
def test_exif_orientation_6_is_corrected_and_sizes_are_reported():
    data = jpeg_with_orientation(make_marker_image(800, 500), 6)
    r = preprocess_image(data)

    assert r.exif_orientation == 6
    assert r.orientation_corrected is True
    assert r.original_size == (800, 500)   # as stored in the file
    assert r.oriented_size == (500, 800)   # width/height swapped by EXIF 6
    assert r.processed_size == (500, 800)

    # Red square moves from top-left to top-right after a 90 deg CW rotation.
    b, g, red = (int(v) for v in r.color_bgr[50, 450])
    assert red > 200 and b < 80 and g < 80
    assert int(r.color_bgr[50, 50].min()) > 200  # top-left is now white


def test_sizes_distinguish_original_oriented_and_processed():
    cfg = PreprocessingConfig(max_long_side=750)
    data = jpeg_with_orientation(make_marker_image(1500, 1000), 6)
    r = preprocess_image(data, cfg)

    assert r.original_size == (1500, 1000)
    assert r.oriented_size == (1000, 1500)
    assert r.processed_size == (500, 750)
    assert r.scale_factor == pytest.approx(0.5, rel=1e-3)

    meta = r.to_metadata()
    assert meta["original_size"] == [1500, 1000]
    assert meta["oriented_size"] == [1000, 1500]
    assert meta["processed_size"] == [500, 750]


def test_exif_orientation_1_is_left_alone():
    r = preprocess_image(jpeg_with_orientation(make_marker_image(800, 500), 1))
    assert r.exif_orientation == 1
    assert r.orientation_corrected is False
    assert r.original_size == r.oriented_size == (800, 500)


def test_image_without_exif_has_no_orientation():
    r = preprocess_image(to_bytes(make_document_image()))
    assert r.exif_orientation is None
    assert r.orientation_corrected is False


def test_invalid_exif_orientation_value_is_ignored_with_warning():
    r = preprocess_image(jpeg_with_orientation(make_marker_image(800, 500), 99))
    assert r.exif_orientation is None
    assert r.orientation_corrected is False
    assert r.processed_size == (800, 500)
    assert any("invalid EXIF orientation" in w for w in r.warnings)


@pytest.mark.parametrize(
    "payload",
    [
        b"this is definitely not a TIFF header",
        b"II*\x00\x08\x00\x00\x00" + b"\xff" * 5,   # TIFF header, broken IFD
        b"MM\x00*\xff\xff\xff\xff",                 # IFD offset far out of range
    ],
)
def test_malformed_exif_segment_does_not_reject_the_image(payload):
    data = inject_exif_segment(to_bytes(make_marker_image(800, 500), "JPEG"), payload)
    r = preprocess_image(data)  # must not raise
    assert r.processed_size == (800, 500)
    assert r.orientation_corrected is False
    assert r.exif_orientation is None


def test_exif_read_failure_is_downgraded_to_warning(monkeypatch):
    data = jpeg_with_orientation(make_marker_image(800, 500), 6)

    def broken_getexif(self, *args, **kwargs):
        raise ValueError("simulated EXIF parser failure")

    monkeypatch.setattr(Image.Image, "getexif", broken_getexif)
    r = preprocess_image(data)

    assert r.orientation_corrected is False
    assert r.processed_size == (800, 500)  # left as stored
    assert any("EXIF data could not be processed" in w for w in r.warnings)


def test_exif_transpose_failure_is_downgraded_to_warning(monkeypatch):
    data = jpeg_with_orientation(make_marker_image(800, 500), 6)

    def broken_transpose(*args, **kwargs):
        raise OSError("simulated transpose failure")

    monkeypatch.setattr(ImageOps, "exif_transpose", broken_transpose)
    r = preprocess_image(data)

    assert r.orientation_corrected is False
    assert r.processed_size == (800, 500)
    assert any("EXIF data could not be processed" in w for w in r.warnings)


# --------------------------------------------------------------------------
# Rejection: corrupt / not-an-image input
# --------------------------------------------------------------------------
def test_empty_bytes_rejected():
    with pytest.raises(CorruptImageError):
        preprocess_image(b"")


def test_random_bytes_rejected():
    garbage = np.random.default_rng(1).integers(0, 256, 5000, dtype=np.uint8).tobytes()
    with pytest.raises(CorruptImageError):
        preprocess_image(garbage)


def test_text_file_pretending_to_be_image_rejected():
    with pytest.raises(CorruptImageError):
        preprocess_image(b"This is just a text file renamed to photo.jpg")


def test_truncated_jpeg_rejected():
    data = noise_jpeg()
    with pytest.raises(CorruptImageError):
        preprocess_image(data[: len(data) // 2])


def test_truncated_png_rejected():
    rng = np.random.default_rng(3)
    noisy = Image.fromarray(rng.integers(0, 256, (600, 800, 3), dtype=np.uint8))
    data = to_bytes(noisy, "PNG")
    with pytest.raises(CorruptImageError):
        preprocess_image(data[: len(data) // 2])


def test_valid_header_followed_by_garbage_rejected():
    data = noise_jpeg()
    garbage = np.random.default_rng(5).integers(0, 256, 4000, dtype=np.uint8).tobytes()
    with pytest.raises(CorruptImageError):
        preprocess_image(data[:300] + garbage)


@pytest.mark.parametrize(
    "exc",
    [
        ValueError("x"),
        IndexError("x"),
        EOFError("x"),
        OSError("x"),
        SyntaxError("x"),
        ZeroDivisionError("x"),
        struct.error("x"),
    ],
)
def test_arbitrary_decoder_exceptions_become_corrupt_image_error(monkeypatch, exc):
    data = to_bytes(make_document_image())  # build before patching

    def failing_open(*args, **kwargs):
        raise exc

    monkeypatch.setattr(Image, "open", failing_open)
    with pytest.raises(CorruptImageError):
        preprocess_image(data)


def test_arbitrary_exceptions_during_decode_become_corrupt_image_error(monkeypatch):
    data = to_bytes(make_document_image())

    def failing_load(self, *args, **kwargs):
        raise IndexError("simulated decoder failure")

    monkeypatch.setattr(Image.Image, "load", failing_load)
    with pytest.raises(CorruptImageError):
        preprocess_image(data)


def test_memory_error_is_not_translated(monkeypatch):
    data = to_bytes(make_document_image())

    def out_of_memory(*args, **kwargs):
        raise MemoryError()

    monkeypatch.setattr(Image, "open", out_of_memory)
    with pytest.raises(MemoryError):
        preprocess_image(data)


def test_all_decode_failures_are_validation_errors():
    """Every rejection of bad input is catchable as ImageValidationError."""
    bad_inputs = [
        b"",
        b"not an image",
        noise_jpeg()[:1000],
        to_bytes(make_document_image().convert("P"), "GIF"),
        to_bytes(make_document_image(200, 200)),
    ]
    for bad in bad_inputs:
        with pytest.raises(ImageValidationError):
            preprocess_image(bad)


def test_internal_opencv_failure_is_not_a_validation_error(monkeypatch):
    data = to_bytes(make_document_image())

    def broken_denoise(*args, **kwargs):
        raise cv2.error("simulated OpenCV failure")

    monkeypatch.setattr(cv2, "fastNlMeansDenoising", broken_denoise)
    with pytest.raises(PreprocessingError) as info:
        preprocess_image(data)
    assert not isinstance(info.value, ImageValidationError)


def test_unexpected_runtime_error_in_pipeline_becomes_preprocessing_error(monkeypatch):
    data = to_bytes(make_document_image())
    original = RuntimeError("simulated unexpected failure")

    def broken_denoise(*args, **kwargs):
        raise original

    monkeypatch.setattr(cv2, "fastNlMeansDenoising", broken_denoise)
    with pytest.raises(PreprocessingError) as info:
        preprocess_image(data)

    assert not isinstance(info.value, ImageValidationError)
    assert info.value.__cause__ is original  # original exception retained


def test_memory_error_in_pipeline_is_re_raised_unchanged(monkeypatch):
    data = to_bytes(make_document_image())

    def out_of_memory(*args, **kwargs):
        raise MemoryError()

    monkeypatch.setattr(cv2, "fastNlMeansDenoising", out_of_memory)
    with pytest.raises(MemoryError):
        preprocess_image(data)


def test_existing_preprocessing_error_in_pipeline_is_preserved(monkeypatch):
    data = to_bytes(make_document_image())
    original = PreprocessingError("raised inside the pipeline")

    def failing_denoise(*args, **kwargs):
        raise original

    monkeypatch.setattr(cv2, "fastNlMeansDenoising", failing_denoise)
    with pytest.raises(PreprocessingError) as info:
        preprocess_image(data)

    assert info.value is original  # same object, not wrapped


def test_non_bytes_input_raises_type_error():
    with pytest.raises(TypeError):
        preprocess_image("not bytes")  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# Rejection: format, size, dimensions
# --------------------------------------------------------------------------
def test_unsupported_format_rejected():
    gif = to_bytes(make_document_image().convert("P"), "GIF")
    with pytest.raises(UnsupportedFormatError):
        preprocess_image(gif)


def test_allowed_formats_are_case_insensitive_and_restrictive():
    cfg = PreprocessingConfig(allowed_formats={"png"})
    assert preprocess_image(to_bytes(make_document_image(), "PNG"), cfg)
    with pytest.raises(UnsupportedFormatError):
        preprocess_image(to_bytes(make_document_image(), "JPEG"), cfg)


def test_oversized_file_rejected():
    cfg = PreprocessingConfig(max_file_size_bytes=1000)
    data = to_bytes(make_document_image())
    assert len(data) > 1000
    with pytest.raises(FileSizeError):
        preprocess_image(data, cfg)


def test_image_too_small_rejected():
    with pytest.raises(ImageDimensionError):
        preprocess_image(to_bytes(make_document_image(200, 200)))


def test_minimum_dimensions_are_inclusive():
    r = preprocess_image(to_bytes(make_document_image(300, 300)))
    assert r.processed_size == (300, 300)


def test_minimum_dimension_check_uses_oriented_size():
    # Stored 600x350 passes min 500x300, but EXIF 6 makes it 350x600 (< 500 wide).
    cfg = PreprocessingConfig(min_width=500, min_height=300)
    plain = to_bytes(make_marker_image(600, 350), "JPEG")
    rotated = jpeg_with_orientation(make_marker_image(600, 350), 6)

    assert preprocess_image(plain, cfg).processed_size == (600, 350)
    with pytest.raises(ImageDimensionError):
        preprocess_image(rotated, cfg)


def test_too_many_pixels_rejected():
    cfg = PreprocessingConfig(max_pixels=100_000)  # 800x500 = 400,000
    with pytest.raises(ImageDimensionError):
        preprocess_image(to_bytes(make_document_image()), cfg)


def test_pixel_limit_is_inclusive():
    cfg = PreprocessingConfig(max_pixels=800 * 500)
    assert preprocess_image(to_bytes(make_document_image(800, 500)), cfg)


# --------------------------------------------------------------------------
# Pillow decompression-bomb protection
# --------------------------------------------------------------------------
def test_pillow_bomb_warning_range_is_rejected_and_filters_restored(monkeypatch):
    data = to_bytes(make_document_image())  # 400,000 pixels
    # 400k is above 300k (warning range) but below 2 x 300k (error range).
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 300_000)

    # Sanity: plain Pillow only WARNS here and still opens the image.
    with pytest.warns(Image.DecompressionBombWarning):
        Image.open(io.BytesIO(data))

    with pytest.raises(ImageDimensionError):
        preprocess_image(data)  # default max_pixels (50M) would allow it

    # The temporary "error" filter must not leak: Pillow warns again, not raises.
    with pytest.warns(Image.DecompressionBombWarning):
        Image.open(io.BytesIO(data))


def test_pillow_bomb_error_range_is_rejected(monkeypatch):
    data = to_bytes(make_document_image())  # 400,000 pixels
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100_000)  # 400k > 2 x 100k

    # Sanity: plain Pillow raises here.
    with pytest.raises(Image.DecompressionBombError):
        Image.open(io.BytesIO(data))

    with pytest.raises(ImageDimensionError):
        preprocess_image(data)


# --------------------------------------------------------------------------
# File API, metadata, config validation
# --------------------------------------------------------------------------
def test_process_file_reads_from_disk(tmp_path):
    path = tmp_path / "synthetic_id.png"
    path.write_bytes(to_bytes(make_document_image()))
    r = ImagePreprocessor().process_file(path)
    assert r.processed_size == (800, 500)


def test_process_file_checks_size_before_reading(tmp_path):
    path = tmp_path / "big.png"
    path.write_bytes(to_bytes(make_document_image()))
    with pytest.raises(FileSizeError):
        ImagePreprocessor(PreprocessingConfig(max_file_size_bytes=500)).process_file(path)


def test_process_file_empty_file_rejected(tmp_path):
    path = tmp_path / "empty.png"
    path.write_bytes(b"")
    with pytest.raises(CorruptImageError):
        ImagePreprocessor().process_file(path)


def test_process_file_missing_path_and_directory_raise_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        ImagePreprocessor().process_file(tmp_path / "does_not_exist.png")
    with pytest.raises(FileNotFoundError):
        ImagePreprocessor().process_file(tmp_path)  # a directory


def test_metadata_is_json_serialisable_and_has_no_pixel_data():
    r = preprocess_image(to_bytes(make_document_image()))
    meta = r.to_metadata()
    json.dumps(meta)  # must not raise
    assert meta["original_size"] == [800, 500]
    assert meta["oriented_size"] == [800, 500]
    assert meta["processed_size"] == [800, 500]
    assert meta["source_format"] == "PNG"
    assert "color_bgr" not in meta


def test_default_config_has_upscaling_disabled():
    assert PreprocessingConfig().upscale_small_images is False


def test_small_max_long_side_is_valid_when_upscaling_is_disabled():
    # upscale_min_long_side (default 1000) is irrelevant while upscaling is off.
    cfg = PreprocessingConfig(max_long_side=750)
    assert cfg.max_long_side == 750


@pytest.mark.parametrize(
    "kwargs",
    [
        {"adaptive_block_size": 30},                      # must be odd
        {"adaptive_block_size": 1},                       # must be >= 3
        {"threshold_method": "magic"},                    # unknown method
        {"max_file_size_bytes": 0},
        {"max_pixels": 0},
        {"min_width": 0},
        {"upscale_small_images": True,
         "upscale_min_long_side": 3000, "max_long_side": 2000},
        {"upscale_min_long_side": 0},
        {"denoise_strength": 0},
        {"denoise_template_window": 8},                   # must be odd
        {"denoise_search_window": 2},                     # must be >= 3
        {"allowed_formats": frozenset()},
        {"allowed_formats": "JPEG"},                      # string, not a collection
    ],
)
def test_invalid_config_raises_value_error(kwargs):
    with pytest.raises(ValueError):
        PreprocessingConfig(**kwargs)