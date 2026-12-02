
# Face Verification and Liveness

## Implemented Features

- YuNet face detection
- SFace facial feature extraction
- Cosine similarity comparison
- MediaPipe facial landmark detection
- Eye Aspect Ratio blink detection
- Uploaded video verification
- Direct browser webcam recording
- Authenticated verification APIs
- SQLite verification result persistence
- Integration with existing document screenings

## Windows Setup

Use Python 3.11 and create a separate liveness environment
from the project root:

    py -3.11 -m venv .venv-liveness
    .\.venv-liveness\Scripts\python.exe -m pip install -r backend\requirements-liveness.txt

The separate environment prevents OpenCV dependency conflicts.

## Usage

1. Register or log in.
2. Complete document screening.
3. Open Face Verification.
4. Select a previously screened document or upload a new one.
5. Upload a blink video or record using the webcam.
6. Blink twice during recording.
7. Click Run verification.
8. Review the results.

Existing screening mode saves verification results to SQLite.
Standalone analysis does not save results.

## API Endpoints

- POST /api/v1/face/verify
- POST /api/v1/liveness/check
- POST /api/v1/liveness/verify-identity
- POST /api/v1/liveness/screenings/{screening_id}/verify

## Limitations

- Face similarity is not a probability of identity.
- Identity acceptance thresholds are experimental.
- Blink detection does not establish genuine liveness.
- Replay and deepfake resistance is not validated.
- Browser recording depends on supported video codecs.
- Face continuity across frames is not verified.
- Manual review is required.
- This system is an academic prototype.

## Model Sources

- OpenCV Zoo: YuNet and SFace
- Google MediaPipe: Face Landmarker

Review the original model licenses before redistribution.

