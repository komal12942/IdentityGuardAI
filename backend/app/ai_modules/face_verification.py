
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from io import BytesIO

import cv2
import numpy as np
from PIL import Image


MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000

MODEL_DIR = Path(__file__).resolve().parent / "face_models"

DETECTION_MODEL = MODEL_DIR / "face_detection_yunet.onnx"
RECOGNITION_MODEL = MODEL_DIR / "face_recognition_sface.onnx"

DETECTION_THRESHOLD = 0.85


@dataclass
class FaceDetectionResult:
    status: str
    face_count: int = 0
    bounding_box: Optional[tuple] = None
    face_image: Optional[np.ndarray] = None
    original_image: Optional[np.ndarray] = None
    landmarks: Optional[np.ndarray] = None
    detection_score: Optional[float] = None
    error: Optional[str] = None


def detect_face(image_bytes: bytes) -> FaceDetectionResult:

    if not image_bytes:
        return FaceDetectionResult(
            status="invalid_image",
            error="No image was provided."
        )

    if len(image_bytes) > MAX_IMAGE_BYTES:
        return FaceDetectionResult(
            status="invalid_image",
            error="Image exceeds the 10 MB size limit."
        )

    # Validate image dimensions before OpenCV decoding.
    try:
        with Image.open(BytesIO(image_bytes)) as source:
            width, height = source.size

            if width * height > MAX_IMAGE_PIXELS:
                return FaceDetectionResult(
                    status="invalid_image",
                    error="Image dimensions exceed the allowed limit."
                )

            source.verify()

    except (OSError, ValueError, Image.DecompressionBombError):
        return FaceDetectionResult(
            status="invalid_image",
            error="Invalid or corrupted image."
        )

    if not DETECTION_MODEL.is_file():
        return FaceDetectionResult(
            status="unavailable",
            error="YuNet detection model is missing."
        )

    try:
        buffer = np.frombuffer(image_bytes, dtype=np.uint8)

        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)

        if image is None:
            return FaceDetectionResult(
                status="invalid_image",
                error="Unable to decode the image."
            )

        height, width = image.shape[:2]

        detector = cv2.FaceDetectorYN_create(
            str(DETECTION_MODEL),
            "",
            (width, height),
            DETECTION_THRESHOLD,
            0.3,
            5000
        )

        _, faces = detector.detect(image)

        if faces is None or len(faces) == 0:
            return FaceDetectionResult(
                status="no_face",
                error="No face was detected."
            )

        if len(faces) > 1:
            return FaceDetectionResult(
                status="multiple_faces",
                face_count=len(faces),
                error="Please provide an image containing one face."
            )

        face = faces[0]

        x, y, w, h = map(int, face[:4])

        x1 = max(0, x)
        y1 = max(0, y)

        x2 = min(width, x + w)
        y2 = min(height, y + h)

        if x2 <= x1 or y2 <= y1:
            return FaceDetectionResult(
                status="failed",
                error="Invalid detected face region."
            )

        cropped_face = image[y1:y2, x1:x2].copy()

        return FaceDetectionResult(
            status="face_detected",
            face_count=1,
            bounding_box=(
                x1,
                y1,
                x2 - x1,
                y2 - y1
            ),
            face_image=cropped_face,
            original_image=image,
            landmarks=face.copy(),
            detection_score=round(float(face[-1]), 4)
        )

    except (cv2.error, ValueError, AttributeError):
        return FaceDetectionResult(
            status="failed",
            error="Face detection could not process the image."
        )


def face_summary(result: FaceDetectionResult) -> dict:

    return {
        "status": result.status,
        "face_count": result.face_count,
        "bounding_box": result.bounding_box,
        "detection_score": result.detection_score,
        "error": result.error
    }


def analyze_face_inputs(
    document_bytes: bytes,
    selfie_bytes: bytes
) -> dict:

    document = detect_face(document_bytes)
    selfie = detect_face(selfie_bytes)

    result = {
        "status": "review_required",

        "document_face": face_summary(document),
        "selfie_face": face_summary(selfie),

        "similarity_score": None,
        "similarity_metric": "cosine_similarity",

        "face_comparison_status": "not_performed",

        "liveness_status": "not_implemented",

        "error": None,

        "limitations": [
            "Face similarity does not establish identity.",
            "Detection may fail on small, blurred or rotated faces.",
            "Similarity is not a probability of identity.",
            "No project-specific comparison threshold has been validated.",
            "Liveness detection is not yet implemented.",
            "Issuer verification is not performed."
        ]
    }

    if (
        document.status != "face_detected"
        or selfie.status != "face_detected"
    ):
        result["error"] = (
            "A single face must be detected in both images."
        )

        return result

    if not RECOGNITION_MODEL.is_file():

        result["face_comparison_status"] = "unavailable"

        result["error"] = (
            "SFace recognition model is missing."
        )

        return result

    try:

        recognizer = cv2.FaceRecognizerSF_create(
            str(RECOGNITION_MODEL),
            ""
        )

        # Align both faces using YuNet facial landmarks.
        document_aligned = recognizer.alignCrop(
            document.original_image,
            document.landmarks
        )

        selfie_aligned = recognizer.alignCrop(
            selfie.original_image,
            selfie.landmarks
        )

        # Extract facial embeddings.
        document_embedding = recognizer.feature(
            document_aligned
        ).copy()

        selfie_embedding = recognizer.feature(
            selfie_aligned
        ).copy()

        # Compare embeddings using cosine similarity.
        similarity = float(
            recognizer.match(
                document_embedding,
                selfie_embedding,
                cv2.FaceRecognizerSF_FR_COSINE
            )
        )

        if not np.isfinite(similarity):
            raise ValueError("Invalid similarity score.")

        similarity = float(
            np.clip(similarity, -1.0, 1.0)
        )

        result["status"] = "comparison_completed"

        result["similarity_score"] = round(
            similarity,
            4
        )

        result["face_comparison_status"] = "completed"

        return result

    except (cv2.error, ValueError, AttributeError):

        result["face_comparison_status"] = "failed"

        result["error"] = (
            "Face comparison could not be completed."
        )

        return result
