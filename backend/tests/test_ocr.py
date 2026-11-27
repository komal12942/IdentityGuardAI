"""Tests for the OCR and identity-field extraction module.

Tests use synthetic images and mocked Tesseract responses. They do not require
real identity documents or a running Tesseract process.
"""

from datetime import date

import numpy as np
import pytest
from PIL import Image

from app.ai_modules.ocr import (
    FieldParser,
    IdentityOCRPipeline,
    OCRConfig,
    OCRInputError,
    OCRLine,
    OCRProcessingError,
    OCRResult,
    OCREngine,
    TesseractNotAvailableError,
    find_dates,
    parse_date,
    prepare_image,
)


def tesseract_data(words, confidences=None):
    """Build the subset of pytesseract.image_to_data output used by the engine."""
    confidences = confidences or ["90"] * len(words)
    count = len(words)
    return {
        "text": words,
        "conf": confidences,
        "block_num": [1] * count,
        "par_num": [1] * count,
        "line_num": [1] * count,
        "left": [10 * i for i in range(count)],
        "top": [10] * count,
        "width": [8] * count,
        "height": [10] * count,
    }


def test_prepare_image_accepts_grayscale_numpy_array():
    array = np.full((100, 120), 255, dtype=np.uint8)
    image, warnings = prepare_image(array)
    assert image.mode == "L"
    assert image.size == (120, 100)
    assert warnings == []


def test_prepare_image_accepts_opencv_bgr_array():
    bgr = np.zeros((100, 100, 3), dtype=np.uint8)
    bgr[:, :] = (0, 0, 255)
    image, _ = prepare_image(bgr)
    assert image.mode == "RGB"
    assert image.getpixel((0, 0)) == (255, 0, 0)


def test_prepare_image_accepts_pillow_image():
    source = Image.new("RGB", (100, 100), "white")
    image, _ = prepare_image(source)
    assert image.size == source.size


def test_prepare_image_accepts_image_bytes():
    source = Image.new("RGB", (100, 100), "white")
    import io
    buffer = io.BytesIO()
    source.save(buffer, format="PNG")
    image, _ = prepare_image(buffer.getvalue())
    assert image.size == (100, 100)


def test_prepare_image_accepts_preprocessing_result_with_thresholded_key():
    result = {
        "thresholded": np.full((100, 100), 255, dtype=np.uint8),
        "warnings": ["synthetic preprocessing warning"],
    }
    image, warnings = prepare_image(result)
    assert image.size == (100, 100)
    assert warnings == ["preprocessing: synthetic preprocessing warning"]


def test_prepare_image_rejects_none():
    with pytest.raises(OCRInputError):
        prepare_image(None)


def test_prepare_image_rejects_invalid_bytes():
    with pytest.raises(OCRInputError):
        prepare_image(b"not an image")


def test_prepare_image_rejects_too_small_image():
    with pytest.raises(OCRInputError):
        prepare_image(np.zeros((5, 5), dtype=np.uint8))


def test_prepare_image_rejects_unsupported_array_shape():
    with pytest.raises(OCRInputError):
        prepare_image(np.zeros((100, 100, 2), dtype=np.uint8))


def test_blank_image_skips_tesseract(monkeypatch):
    engine = OCREngine()
    monkeypatch.setattr(
        engine, "_run_tesseract",
        lambda image: pytest.fail("Tesseract should not run on a uniform image"),
    )
    result = engine.extract_text(np.full((100, 100), 255, dtype=np.uint8))
    assert result.raw_text == ""
    assert result.mean_confidence is None
    assert any("blank" in warning.lower() for warning in result.warnings)


def test_engine_builds_text_and_confidence(monkeypatch):
    engine = OCREngine()
    monkeypatch.setattr(engine, "_run_tesseract", lambda image: tesseract_data(
        ["Name:", "Asha", "Sharma"], ["95", "90", "80"]
    ))
    result = engine.extract_text(np.arange(10000, dtype=np.uint8).reshape(100, 100))
    assert result.raw_text == "Name: Asha Sharma"
    assert result.word_count == 3
    assert result.mean_confidence == pytest.approx(88.33, abs=0.01)
    assert result.lines[0].word_count == 3


def test_engine_reports_low_confidence(monkeypatch):
    engine = OCREngine(OCRConfig(low_confidence_threshold=60))
    monkeypatch.setattr(engine, "_run_tesseract", lambda image: tesseract_data(
        ["unclear"], ["25"]
    ))
    result = engine.extract_text(np.arange(10000, dtype=np.uint8).reshape(100, 100))
    assert result.mean_confidence == 25
    assert result.low_confidence_word_ratio == 1.0
    assert any("low" in warning.lower() for warning in result.warnings)


def test_engine_handles_no_words(monkeypatch):
    engine = OCREngine()
    monkeypatch.setattr(engine, "_run_tesseract", lambda image: tesseract_data(
        [""], ["-1"]
    ))
    result = engine.extract_text(np.arange(10000, dtype=np.uint8).reshape(100, 100))
    assert result.raw_text == ""
    assert result.mean_confidence is None
    assert result.word_count == 0


def test_engine_wraps_tesseract_processing_error(monkeypatch):
    engine = OCREngine()
    def fail(image):
        raise OCRProcessingError("simulated Tesseract failure")
    monkeypatch.setattr(engine, "_run_tesseract", fail)
    with pytest.raises(OCRProcessingError):
        engine.extract_text(np.arange(10000, dtype=np.uint8).reshape(100, 100))


def test_field_parser_extracts_labelled_fields():
    text = (
        "Full Name: Asha Sharma\n"
        "Date of Birth: 14/08/2002\n"
        "Gender: Female\n"
        "Document Number: ABCDE1234F"
    )
    result = FieldParser(reference_date=date(2026, 1, 1)).parse_text(text)
    assert result.value("full_name") == "Asha Sharma"
    assert result.value("date_of_birth") == "2002-08-14"
    assert result.value("gender") == "female"
    assert result.value("document_number") == "ABCDE1234F"
    assert result.missing == []


def test_parser_supports_alternate_labels():
    text = (
        "Name of Holder - Neha Verma\n"
        "Birth Date: 03 March 2001\n"
        "Sex: Male\n"
        "Passport No: A1234567"
    )
    result = FieldParser().parse_text(text)
    assert result.value("full_name") == "Neha Verma"
    assert result.value("date_of_birth") == "2001-03-03"
    assert result.value("gender") == "male"
    assert result.value("document_number") == "A1234567"


def test_parser_reads_value_on_following_line():
    result = FieldParser().parse_text("Full Name:\nAsha Sharma")
    assert result.value("full_name") == "Asha Sharma"


def test_parser_handles_missing_fields():
    result = FieldParser().parse_text("Full Name: Asha Sharma")
    assert result.value("full_name") == "Asha Sharma"
    assert "date_of_birth" in result.missing
    assert "document_number" in result.missing
    assert "gender" in result.missing


def test_parser_flags_ambiguous_date():
    result = FieldParser().parse_text("Date of Birth: 01/02/2000")
    field = result.get("date_of_birth")
    assert field is not None
    assert field.value == "2000-02-01"  # day-first default
    assert field.metadata["ambiguous_day_month"] is True
    assert field.warnings


def test_parser_keeps_unlabelled_dates_unassigned():
    result = FieldParser().parse_text("Issued in Delhi on 12/04/2020")
    assert result.value("date_of_birth") is None
    assert len(result.unassigned_dates) == 1
    assert result.unassigned_dates[0].value == "2020-04-12"


def test_parser_detects_aadhaar_like_format_without_claiming_validity():
    result = FieldParser().parse_text("Identity details\n1234 5678 9012")
    item = result.get("document_number")
    assert item is not None
    assert item.value == "123456789012"
    assert item.metadata["format_match_only"] is True


def test_parser_extracts_generic_number_from_label():
    result = FieldParser().parse_text("Document Number: ZXCV12345")
    assert result.value("document_number") == "ZXCV12345"


def test_parser_does_not_accept_impossible_date():
    assert parse_date("31/02/2000") is None


def test_date_parser_supports_month_names():
    parsed = parse_date("Born on 7 September 2001")
    assert parsed is not None
    assert parsed.iso == "2001-09-07"


def test_date_parser_can_use_month_first():
    parsed = parse_date("03/04/2000", day_first=False)
    assert parsed is not None
    assert parsed.iso == "2000-03-04"
    assert parsed.ambiguous is True


def test_find_dates_finds_multiple_dates():
    dates = find_dates("DOB 01/01/2000; issued 02/02/2020")
    assert [item.iso for item in dates] == ["2000-01-01", "2020-02-02"]


def test_parser_uses_ocr_line_confidence():
    ocr = OCRResult(
        raw_text="Gender: Female",
        lines=[OCRLine("Gender: Female", 87.5, 2)],
    )
    result = FieldParser().parse(ocr)
    assert result.value("gender") == "female"
    assert result.get("gender").confidence == 87.5


def test_pipeline_returns_no_text_for_blank_image():
    result = IdentityOCRPipeline().process(
        np.full((100, 100), 255, dtype=np.uint8)
    )
    assert result.status == "no_text"
    assert result.ocr is not None
    assert result.fields is not None


def test_pipeline_converts_expected_input_error_to_result():
    result = IdentityOCRPipeline().process(None)
    assert result.status == "error"
    assert result.error.code == "invalid_input"


def test_pipeline_converts_tesseract_unavailable_to_result(monkeypatch):
    engine = OCREngine()
    def unavailable(source):
        raise TesseractNotAvailableError("not installed")
    monkeypatch.setattr(engine, "extract_text", unavailable)
    result = IdentityOCRPipeline(engine=engine).process("unused")
    assert result.status == "error"
    assert result.error.code == "tesseract_not_available"


def test_result_objects_serialize_to_dict():
    result = FieldParser().parse_text("Gender: Female")
    assert result.to_dict()["fields"]["gender"]["value"] == "female"
