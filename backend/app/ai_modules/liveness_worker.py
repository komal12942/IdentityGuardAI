import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from app.ai_modules.liveness import (
    BlinkDetector,
    eye_aspect_ratio,
    LEFT_EYE,
    RIGHT_EYE,
    MODEL_PATH,
    REQUIRED_BLINKS
)


def analyze_video(video_path, selfie_path=None):
    detector = BlinkDetector()
    frame_count = 0
    capture = cv2.VideoCapture(str(video_path))

    try:
        if not MODEL_PATH.is_file():
            raise ValueError("Face landmark model missing.")

        if not capture.isOpened():
            raise ValueError("Unable to open video.")

        fps = capture.get(cv2.CAP_PROP_FPS)

        if not 5 <= fps <= 120:
            raise ValueError("Unsupported frame rate.")

        options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=str(MODEL_PATH)
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=2
        )

        with vision.FaceLandmarker.create_from_options(
            options
        ) as landmarker:

            while frame_count < min(int(fps * 20), 1200):

                success, frame = capture.read()

                if not success:
                    break

                frame_count += 1
                height, width = frame.shape[:2]

                if width * height > 2073600:
                    raise ValueError("Video resolution too large.")

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                timestamp = int(frame_count * 1000 / fps)

                result = landmarker.detect_for_video(
                    image, timestamp
                )

                if len(result.face_landmarks) != 1:
                    detector.reset()
                    continue

                landmarks = result.face_landmarks[0]

                def points(indices):
                    return [
                        (
                            landmarks[i].x * width,
                            landmarks[i].y * height
                        )
                        for i in indices
                    ]

                try:
                    left = eye_aspect_ratio(points(LEFT_EYE))
                    right = eye_aspect_ratio(points(RIGHT_EYE))
                    detector.update((left + right) / 2)

                except ValueError:
                    detector.reset()

                if detector.challenge_completed:

                    if selfie_path is not None:
                        output = Path(selfie_path)
                        success, encoded = cv2.imencode(
                            ".jpg", frame
                        )

                        if not success:
                            raise ValueError(
                                "Selfie encoding failed."
                            )

                        output.write_bytes(encoded.tobytes())

                        if not output.is_file():
                            raise ValueError(
                                "Selfie extraction failed."
                            )

                    break

        if frame_count == 0:
            raise ValueError("No readable frames.")

        return {
            "status": (
                "blink_challenge_completed"
                if detector.challenge_completed
                else "challenge_not_completed"
            ),
            "blink_count": detector.blink_count,
            "required_blinks": REQUIRED_BLINKS,
            "challenge_completed": detector.challenge_completed,
            "frames_processed": frame_count,
            "selfie_extracted": (
                selfie_path is not None
                and Path(selfie_path).is_file()
            ),
            "method": "eye_aspect_ratio",
            "error": None,
            "limitations": [
                "Uploaded videos may be prerecorded.",
                "Replay and deepfake attacks are not reliably detected.",
                "Face continuity is not verified.",
                "Blink detection does not establish identity.",
                "Thresholds are experimental."
            ]
        }

    except Exception as exc:
        return {
            "status": "failed",
            "challenge_completed": False,
            "selfie_extracted": False,
            "error": str(exc)
        }

    finally:
        capture.release()


if __name__ == "__main__":
    video_path = Path(sys.argv[1])

    selfie_path = (
        Path(sys.argv[2])
        if len(sys.argv) > 2
        else None
    )

    print(json.dumps(
        analyze_video(video_path, selfie_path)
    ))
