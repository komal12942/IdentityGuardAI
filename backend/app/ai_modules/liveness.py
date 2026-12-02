
from pathlib import Path
from dataclasses import dataclass
import time
import math

import numpy as np


MODEL_PATH = (
    Path(__file__).resolve().parent
    / "face_models"
    / "face_landmarker.task"
)

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

CLOSED_THRESHOLD = 0.20
OPEN_THRESHOLD = 0.24
REQUIRED_BLINKS = 2
TIMEOUT_SECONDS = 20


def eye_aspect_ratio(points):

    points = np.asarray(points, dtype=float)

    if points.shape != (6, 2):
        raise ValueError("Six eye landmarks are required.")

    if not np.all(np.isfinite(points)):
        raise ValueError("Invalid eye landmarks.")

    vertical_1 = np.linalg.norm(points[1] - points[5])
    vertical_2 = np.linalg.norm(points[2] - points[4])
    horizontal = np.linalg.norm(points[0] - points[3])

    if horizontal <= 0:
        raise ValueError("Invalid eye width.")

    return float(
        (vertical_1 + vertical_2) / (2.0 * horizontal)
    )


@dataclass
class BlinkDetector:

    blink_count: int = 0
    state: str = "waiting_for_open"
    closed_frames: int = 0

    def reset(self):

        self.blink_count = 0
        self.state = "waiting_for_open"
        self.closed_frames = 0

    def update(self, ear):

        if not math.isfinite(ear) or ear < 0:
            self.reset()
            return self.blink_count

        if ear >= OPEN_THRESHOLD:

            if (
                self.state == "closed"
                and self.closed_frames >= 2
            ):
                self.blink_count += 1

            self.state = "open"
            self.closed_frames = 0

        elif ear <= CLOSED_THRESHOLD:

            if self.state in ("open", "closed"):

                self.state = "closed"
                self.closed_frames += 1

        return self.blink_count

    @property
    def challenge_completed(self):

        return self.blink_count >= REQUIRED_BLINKS


def run_liveness_check():

    import cv2
    import mediapipe as mp

    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    if not MODEL_PATH.is_file():

        return {
            "status": "unavailable",
            "error": "Face landmark model is missing."
        }

    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=2,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():

        camera.release()

        return {
            "status": "unavailable",
            "error": "Unable to access webcam."
        }

    detector = BlinkDetector()

    start_time = time.monotonic()
    last_timestamp = -1

    status = "challenge_not_completed"
    error = None

    try:

        with vision.FaceLandmarker.create_from_options(
            options
        ) as landmarker:

            while True:

                elapsed = time.monotonic() - start_time

                if elapsed >= TIMEOUT_SECONDS:
                    break

                success, frame = camera.read()

                if not success:

                    status = "failed"
                    error = "Unable to read webcam frame."
                    break

                frame = cv2.flip(frame, 1)

                height, width = frame.shape[:2]

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                timestamp = max(
                    last_timestamp + 1,
                    int(elapsed * 1000)
                )

                last_timestamp = timestamp

                result = landmarker.detect_for_video(
                    mp_image,
                    timestamp
                )

                face_count = len(result.face_landmarks)

                message = "Position one face in the camera."

                if face_count == 1:

                    landmarks = result.face_landmarks[0]

                    def get_eye_points(indices):

                        return [
                            (
                                landmarks[i].x * width,
                                landmarks[i].y * height
                            )
                            for i in indices
                        ]

                    try:

                        left_ear = eye_aspect_ratio(
                            get_eye_points(LEFT_EYE)
                        )

                        right_ear = eye_aspect_ratio(
                            get_eye_points(RIGHT_EYE)
                        )

                        ear = (left_ear + right_ear) / 2.0

                        detector.update(ear)

                        message = "Please blink twice."

                        cv2.putText(
                            frame,
                            f"EAR: {ear:.3f}",
                            (20, 100),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (255, 255, 255),
                            2
                        )

                    except ValueError:

                        detector.reset()
                        message = "Eye landmarks unavailable."

                else:

                    detector.reset()

                    if face_count > 1:
                        message = "Multiple faces detected."

                remaining = max(
                    0,
                    TIMEOUT_SECONDS - int(elapsed)
                )

                cv2.putText(
                    frame,
                    message,
                    (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Blinks: {detector.blink_count}/{REQUIRED_BLINKS}",
                    (20, 65),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Time remaining: {remaining}s",
                    (20, 135),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2
                )

                cv2.imshow(
                    "IdentityGuardAI - Liveness Challenge",
                    frame
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):

                    status = "cancelled"
                    break

                if detector.challenge_completed:

                    status = "blink_challenge_completed"
                    break

    except Exception as exc:

        status = "failed"
        error = str(exc)

    finally:

        camera.release()
        cv2.destroyAllWindows()

    return {
        "status": status,
        "blink_count": detector.blink_count,
        "required_blinks": REQUIRED_BLINKS,
        "challenge_completed": (
            status == "blink_challenge_completed"
        ),
        "method": "eye_aspect_ratio",
        "error": error,
        "limitations": [
            "Blink detection is an experimental liveness indicator.",
            "Recorded videos may bypass blink detection.",
            "Deepfake attacks are not reliably detected.",
            "Eye aspect ratio thresholds are not locally validated.",
            "Blink detection does not establish identity.",
            "The webcam subject is not yet linked to face comparison."
        ]
    }


if __name__ == "__main__":

    import json

    result = run_liveness_check()

    print(json.dumps(result, indent=4))
