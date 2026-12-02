
import pytest

from app.ai_modules.liveness import (
    BlinkDetector,
    eye_aspect_ratio
)


def test_eye_aspect_ratio():

    points = [
        (0, 0),
        (1, 1),
        (3, 1),
        (4, 0),
        (3, -1),
        (1, -1)
    ]

    assert eye_aspect_ratio(points) == pytest.approx(0.5)


def test_invalid_landmarks():

    with pytest.raises(ValueError):

        eye_aspect_ratio([(0, 0)])


def test_zero_eye_width():

    with pytest.raises(ValueError):

        eye_aspect_ratio([(0, 0)] * 6)


def test_open_eyes():

    detector = BlinkDetector()

    for _ in range(10):

        detector.update(0.30)

    assert detector.blink_count == 0


def test_single_blink():

    detector = BlinkDetector()

    for ear in [0.30, 0.15, 0.15, 0.30]:

        detector.update(ear)

    assert detector.blink_count == 1


def test_two_blinks():

    detector = BlinkDetector()

    sequence = [
        0.30, 0.15, 0.15, 0.30,
        0.30, 0.15, 0.15, 0.30
    ]

    for ear in sequence:

        detector.update(ear)

    assert detector.blink_count == 2
    assert detector.challenge_completed is True


def test_single_frame_noise():

    detector = BlinkDetector()

    for ear in [0.30, 0.15, 0.30]:

        detector.update(ear)

    assert detector.blink_count == 0


def test_closed_eyes_without_reopening():

    detector = BlinkDetector()

    for ear in [0.30, 0.15, 0.15, 0.15]:

        detector.update(ear)

    assert detector.blink_count == 0


def test_initially_closed_eyes():

    detector = BlinkDetector()

    for ear in [0.15, 0.15, 0.30]:

        detector.update(ear)

    assert detector.blink_count == 0


def test_reset():

    detector = BlinkDetector()

    for ear in [0.30, 0.15, 0.15, 0.30]:

        detector.update(ear)

    detector.reset()

    assert detector.blink_count == 0
    assert detector.challenge_completed is False


def test_invalid_ear():

    detector = BlinkDetector()

    detector.update(float("nan"))

    assert detector.blink_count == 0
    assert detector.challenge_completed is False


def test_incomplete_challenge():

    detector = BlinkDetector()

    for ear in [0.30, 0.15, 0.15, 0.30]:

        detector.update(ear)

    assert detector.challenge_completed is False
