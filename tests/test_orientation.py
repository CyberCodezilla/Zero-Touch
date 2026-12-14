"""Unit tests enforcing canonical left/right orientation across mirrored & unmirrored frames."""

from __future__ import annotations

import pytest

from handsfree.vision.orientation import normalize_face_observation


def test_physical_left_wink_consistent_with_and_without_mirror() -> None:
    # In a mirrored webcam image (cv2.flip), the user's physical LEFT eye appears on the
    # anatomical RIGHT side of the flipped subject, so MediaPipe sets eyeBlinkRight high.
    obs_mirrored = normalize_face_observation(
        timestamp=1.0,
        blendshapes={
            "eyeBlinkLeft": 0.04,
            "eyeBlinkRight": 0.88,
            "browOuterUpLeft": 0.05,
            "browOuterUpRight": 0.70,
            "mouthSmileLeft": 0.10,
            "mouthSmileRight": 0.65,
            "mouthPucker": 0.42,
        },
        raw_anchor_x=0.65,
        raw_anchor_y=0.50,
        raw_yaw=0.12,
        image_is_mirrored=True,
    )

    # In an unmirrored raw sensor frame, MediaPipe directly sets eyeBlinkLeft high.
    # Also moving physically right puts the face at raw_x = 1 - 0.65 = 0.35 and raw_yaw = -0.12.
    obs_unmirrored = normalize_face_observation(
        timestamp=1.0,
        blendshapes={
            "eyeBlinkLeft": 0.88,
            "eyeBlinkRight": 0.04,
            "browOuterUpLeft": 0.70,
            "browOuterUpRight": 0.05,
            "mouthSmileLeft": 0.65,
            "mouthSmileRight": 0.10,
            "mouthPucker": 0.42,
        },
        raw_anchor_x=0.35,
        raw_anchor_y=0.50,
        raw_yaw=-0.12,
        image_is_mirrored=False,
    )

    assert obs_mirrored.user_left_eye == pytest.approx(0.88)
    assert obs_mirrored.user_right_eye == pytest.approx(0.04)
    assert obs_mirrored.user_left_blink == pytest.approx(0.88)
    assert obs_mirrored.user_right_blink == pytest.approx(0.04)
    assert obs_unmirrored.user_left_blink == pytest.approx(0.88)
    assert obs_unmirrored.user_right_blink == pytest.approx(0.04)
    assert obs_mirrored.mouth_pucker == pytest.approx(0.42)
    assert obs_unmirrored.mouth_pucker == pytest.approx(0.42)

    assert obs_mirrored.user_left_brow_up == pytest.approx(obs_unmirrored.user_left_brow_up)
    assert obs_mirrored.user_left_smile == pytest.approx(obs_unmirrored.user_left_smile)
    assert obs_mirrored.anchor_x == pytest.approx(obs_unmirrored.anchor_x)
    assert obs_mirrored.head_yaw == pytest.approx(obs_unmirrored.head_yaw)
