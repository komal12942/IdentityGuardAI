
import cv2
import numpy as np

from app.ai_modules import face_verification as fv


def make_blank_image():

    image = np.zeros(
        (300, 300, 3),
        dtype=np.uint8
    )

    success, encoded = cv2.imencode(
        ".jpg",
        image
    )

    assert success

    return encoded.tobytes()


def test_detection_model_exists():

    assert fv.DETECTION_MODEL.is_file()


def test_recognition_model_exists():

    assert fv.RECOGNITION_MODEL.is_file()


def test_detection_model_loads():

    detector = cv2.FaceDetectorYN_create(
        str(fv.DETECTION_MODEL),
        "",
        (300, 300)
    )

    assert detector is not None


def test_recognition_model_loads():

    recognizer = cv2.FaceRecognizerSF_create(
        str(fv.RECOGNITION_MODEL),
        ""
    )

    assert recognizer is not None


def test_empty_image():

    result = fv.detect_face(b"")

    assert result.status == "invalid_image"


def test_corrupted_image():

    result = fv.detect_face(
        b"invalid-image-data"
    )

    assert result.status == "invalid_image"


def test_oversized_image():

    data = b"x" * (
        fv.MAX_IMAGE_BYTES + 1
    )

    result = fv.detect_face(data)

    assert result.status == "invalid_image"


def test_image_without_face():

    result = fv.detect_face(
        make_blank_image()
    )

    assert result.status == "no_face"

    assert result.face_count == 0


def test_invalid_document_and_selfie():

    result = fv.analyze_face_inputs(
        b"invalid-document",
        b"invalid-selfie"
    )

    assert result["status"] == "review_required"

    assert result["similarity_score"] is None


def test_comparison_not_fabricated():

    image = make_blank_image()

    result = fv.analyze_face_inputs(
        image,
        image
    )

    assert result["similarity_score"] is None

    assert (
        result["face_comparison_status"]
        == "not_performed"
    )


def test_liveness_not_fabricated():

    image = make_blank_image()

    result = fv.analyze_face_inputs(
        image,
        image
    )

    assert (
        result["liveness_status"]
        == "not_implemented"
    )


def test_limitations_are_present():

    result = fv.analyze_face_inputs(
        b"",
        b""
    )

    assert len(result["limitations"]) > 0

    assert all(
        isinstance(item, str) and item.strip()
        for item in result["limitations"]
    )


def test_missing_detection_model(
    monkeypatch,
    tmp_path
):

    monkeypatch.setattr(
        fv,
        "DETECTION_MODEL",
        tmp_path / "missing.onnx"
    )

    result = fv.detect_face(
        make_blank_image()
    )

    assert result.status == "unavailable"


def test_successful_comparison_logic(
    monkeypatch
):

    image = np.zeros(
        (112, 112, 3),
        dtype=np.uint8
    )

    detected = fv.FaceDetectionResult(
        status="face_detected",
        face_count=1,
        original_image=image,
        landmarks=np.zeros(
            15,
            dtype=np.float32
        )
    )

    monkeypatch.setattr(
        fv,
        "detect_face",
        lambda data: detected
    )

    class MockRecognizer:

        def alignCrop(self, image, landmarks):
            return image

        def feature(self, image):
            return np.array(
                [[1.0, 0.0]],
                dtype=np.float32
            )

        def match(self, first, second, metric):
            return 0.82

    monkeypatch.setattr(
        cv2,
        "FaceRecognizerSF_create",
        lambda *args: MockRecognizer()
    )

    result = fv.analyze_face_inputs(
        b"document",
        b"selfie"
    )

    assert result["status"] == "comparison_completed"

    assert result["similarity_score"] == 0.82

    assert result["face_comparison_status"] == "completed"

    assert result["liveness_status"] == "not_implemented"
