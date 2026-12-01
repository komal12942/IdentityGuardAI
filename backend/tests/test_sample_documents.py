"""Regression tests against the shipped synthetic samples.

The OCR lines used below were captured from Tesseract 5.4.1
(``--oem 3 --psm 6``) on ``sample_documents/synthetic_id_clean.jpg``. They are
kept verbatim because the failures being guarded against come from real OCR
output: the graphic word "PHOTO" on the document-number line, the label printed
without a space ("DocumentNo"), "Valid Until" without a colon, and the fixture
footer printed under the address.

Nothing here is an authenticity label. A "clean" sample means no deliberate
edit was applied to the synthetic card; it does not mean the card is genuine.
"""

import io
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.ai_modules.ocr import FieldParser, OCRLine, OCRResult, process_document
from app.ai_modules.preprocessing import preprocess_image
from app.ai_modules.tampering import (
    AnalysisStatus,
    TamperingConfig,
    TamperingConfigError,
    analyze_tampering,
)

SAMPLES = Path(__file__).resolve().parents[2] / "sample_documents"
CLEAN_SAMPLE = SAMPLES / "synthetic_id_clean.jpg"
PHONE_SAMPLE = SAMPLES / "synthetic_id_phone.jpg"
EDITED_SAMPLE = SAMPLES / "synthetic_id_edited.jpg"

CLEAN_OCR_LINES = (
    "SYNTHETIC DEMO DOCUMENY",
    "Name: SAMPLE PERSON",
    "Date of Birth: 01/01/1990",
    "PHOTO DocumentNo: DEMO-0001",
    "(no person)",
    "Valid Until 31/12/2030",
    "Address: 1 EXAMPLE STREET, DEMO CITY",
    "IdentityGuard Al test fixture. Contains no real personal data.",
    "Category: synthetic test data",
)


def tesseract_available():
    configured = os.environ.get("TESSERACT_CMD")

    if configured and os.path.isfile(configured):
        return True
    if shutil.which("tesseract"):
        return True
    return os.path.isfile(r"C:\Program Files\Tesseract-OCR\tesseract.exe")


# --------------------------------------------------------------------------
# Field mapping
# --------------------------------------------------------------------------
def test_document_number_is_read_when_a_graphic_prefixes_the_label():
    result = FieldParser().parse_text("\n".join(CLEAN_OCR_LINES))

    item = result.get("document_number")

    assert item is not None
    assert item.value == "DEMO-0001"
    assert item.method == "label"
    assert item.metadata.get("format_match_only") is True
    assert "document_number" not in result.missing


def test_date_of_birth_and_valid_until_are_separate_fields():
    result = FieldParser().parse_text("\n".join(CLEAN_OCR_LINES))

    assert result.value("date_of_birth") == "1990-01-01"
    assert result.value("expiry_date") == "2030-12-31"
    assert result.value("document_number") == "DEMO-0001"


def test_date_of_birth_is_never_reused_as_the_document_number():
    result = FieldParser().parse_text("Date of Birth: 01/01/1990")

    assert result.value("date_of_birth") == "1990-01-01"
    assert result.value("document_number") is None
    assert "document_number" in result.missing


def test_a_lone_date_is_not_a_generic_number_candidate():
    result = FieldParser().parse_text(
        "Issued in Delhi on 12/04/2020\nValid Until: 31/12/2030"
    )

    assert result.value("document_number") is None
    assert result.value("expiry_date") == "2030-12-31"


def test_fixture_footer_is_not_part_of_the_address():
    result = FieldParser().parse_text("\n".join(CLEAN_OCR_LINES))

    address = result.value("address")

    assert address == "1 EXAMPLE STREET, DEMO CITY"
    assert "fixture" not in address.lower()
    assert "test data" not in address.lower()


def test_multi_line_addresses_are_still_joined():
    result = FieldParser().parse_text(
        "Address: 12 Market Road\nFlat 4\nSpringfield, IL 62704"
    )

    assert result.value("address") == "12 Market Road, Flat 4, Springfield, IL 62704"


def test_unlabelled_alphanumeric_number_is_still_read():
    result = FieldParser().parse_text("Identity details\nDEMO-0001")

    assert result.value("document_number") == "DEMO-0001"


def test_raw_text_and_line_confidences_are_preserved():
    ocr = OCRResult(
        raw_text="\n".join(CLEAN_OCR_LINES),
        lines=[
            OCRLine("PHOTO DocumentNo: DEMO-0001", 88.0, 3),
            OCRLine("Date of Birth: 01/01/1990", 79.0, 3),
            OCRLine("Address: 1 EXAMPLE STREET, DEMO CITY", 93.33, 4),
        ],
    )

    result = FieldParser().parse(ocr)

    assert result.get("document_number").confidence == 88.0
    assert result.get("document_number").raw_value == "DEMO-0001"
    assert result.get("date_of_birth").confidence == 79.0
    assert result.get("address").confidence == 93.33


@pytest.mark.skipif(not tesseract_available(), reason="Tesseract is not installed")
@pytest.mark.parametrize(
    "sample", [CLEAN_SAMPLE, PHONE_SAMPLE], ids=["clean", "phone"]
)
def test_end_to_end_ocr_of_the_shipped_samples(sample):
    result = process_document(preprocess_image(sample.read_bytes()))

    assert result.status == "ok"
    assert result.fields is not None

    fields = result.fields

    assert fields.value("full_name") == "SAMPLE PERSON"
    assert fields.value("document_number") == "DEMO-0001"
    assert fields.value("date_of_birth") == "1990-01-01"
    assert fields.value("expiry_date") == "2030-12-31"
    assert fields.value("address") == "1 EXAMPLE STREET, DEMO CITY"

    # Raw OCR output and its confidence are kept alongside the parsed fields.
    assert result.ocr is not None
    assert result.ocr.raw_text.strip()
    assert result.ocr.mean_confidence is not None
    assert result.ocr.mean_confidence > 0


# --------------------------------------------------------------------------
# Tampering analysis on the shipped samples
# --------------------------------------------------------------------------
def _analysis(sample, config=None):
    return analyze_tampering(sample.read_bytes(), config).result


def test_clean_sample_no_longer_flags_its_printed_text_lines():
    """A clean card used to return the full 12-region cap, all on text."""
    result = _analysis(CLEAN_SAMPLE)
    local = result.local_anomalies

    assert local.analyzed is True
    assert local.strata >= 2
    assert len(local.regions) <= 2

    for region in local.regions:
        # Printed text sits at ~0.3 occupancy with ~0.1-0.2 edge density; the
        # regression is that such windows must not be reported as anomalies.
        assert not (region.occupancy >= 0.25 and region.edge_density >= 0.08)


def test_the_old_global_baseline_reproduces_the_text_false_positives():
    """Documents why the change was needed: one baseline for the whole card."""
    unstratified = _analysis(
        CLEAN_SAMPLE, TamperingConfig(anomaly_strata=1)
    ).local_anomalies
    stratified = _analysis(CLEAN_SAMPLE).local_anomalies

    assert unstratified.strata == 1
    assert len(unstratified.regions) >= 4
    assert len(stratified.regions) < len(unstratified.regions)


def test_manipulated_sample_does_not_produce_printed_text_regions():
    """The synthetic edit changes tone and compression, not fine-detail noise.

    The local occupancy statistic is therefore not expected to localise it (see
    LIMITATIONS_AND_FUTURE_SCOPE.md); what must not happen is a screen full of
    regions that are really just the card's printed text.
    """
    local = _analysis(EDITED_SAMPLE).local_anomalies

    assert local.analyzed is True
    assert len(local.regions) <= 2

    for region in local.regions:
        assert not (region.occupancy >= 0.25 and region.edge_density >= 0.08)


def test_clean_sample_keeps_its_cautious_assessment_string():
    result = _analysis(CLEAN_SAMPLE)

    assert result.assessment in {
        AnalysisStatus.NO_SIGNIFICANT_ANOMALIES,
        AnalysisStatus.POTENTIAL_ANOMALIES,
        AnalysisStatus.ANALYSIS_INCONCLUSIVE,
    }
    # No module may ever return an authenticity verdict.
    assert "genuine" not in str(result.to_dict()).lower()
    assert "forged" not in str(result.to_dict()).lower()


def test_a_real_noise_edit_on_the_manipulated_sample_is_still_detected():
    """Sensitivity check: the stratified baseline must not silence detection."""
    image = np.asarray(Image.open(EDITED_SAMPLE).convert("RGB")).copy()
    height, width = image.shape[:2]

    x0, y0, x1, y1 = width // 2, int(height * 0.78), width - 40, height - 30
    rng = np.random.default_rng(11)
    patch = rng.integers(-45, 46, size=(y1 - y0, x1 - x0, 1))
    image[y0:y1, x0:x1] = np.clip(
        image[y0:y1, x0:x1].astype(np.int16) + patch, 0, 255
    ).astype(np.uint8)

    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")

    result = analyze_tampering(buffer.getvalue()).result
    regions = result.local_anomalies.regions

    assert regions

    top = regions[0]
    overlap_width = max(0, min(x1, top.x + top.width) - max(x0, top.x))
    overlap_height = max(0, min(y1, top.y + top.height) - max(y0, top.y))
    patch_area = (x1 - x0) * (y1 - y0)

    assert overlap_width * overlap_height / patch_area >= 0.5
    assert top.direction == "higher_noise"
    assert top.score > float(result.local_anomalies.z_threshold)


def test_invalid_strata_configuration_is_rejected():
    with pytest.raises(TamperingConfigError):
        TamperingConfig(anomaly_strata=0)

    with pytest.raises(ValueError):
        TamperingConfig(anomaly_min_stratum_windows=1)
