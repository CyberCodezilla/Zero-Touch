"""Canonical orientation & blendshape standardization at the vision ingestion boundary.

Prevents mirrored-camera left/right mix-ups by ensuring `user_left_*` and `user_right_*`
always denote the user's physical left/right side regardless of horizontal image mirroring.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping


@dataclass(frozen=True, slots=True)
class CanonicalFaceObservation:
    """Normalized user-perspective face telemetry at a monotonic timestamp."""

    timestamp: float
    anchor_x: float  # Increases when user moves head physically right [0..1]
    anchor_y: float  # Increases when user moves head physically down [0..1]
    head_yaw: float  # Radians; positive = user turns head physically right
    head_pitch: float  # Radians; positive = user tilts head down
    head_roll: float
    user_left_blink: float
    user_right_blink: float
    user_left_brow_up: float
    user_right_brow_up: float
    brow_inner_up: float
    user_left_smile: float
    user_right_smile: float
    jaw_open: float
    mouth_pucker: float = 0.0
    face_area: float = 0.0

    @property
    def user_left_eye(self) -> float:
        return self.user_left_blink

    @property
    def user_right_eye(self) -> float:
        return self.user_right_blink

    @property
    def brow_raise_score(self) -> float:
        outer = 0.5 * (self.user_left_brow_up + self.user_right_brow_up)
        return 0.55 * self.brow_inner_up + 0.45 * outer

    @property
    def smile_score(self) -> float:
        return 0.5 * (self.user_left_smile + self.user_right_smile)

    @property
    def both_eyes_closed_score(self) -> float:
        return min(self.user_left_blink, self.user_right_blink)

    def blendshape_map(self) -> dict[str, float]:
        """Canonical and MediaPipe-compatible normalized blendshape dictionary."""
        return {
            "user_left_eye_blink": self.user_left_blink,
            "user_right_eye_blink": self.user_right_blink,
            "user_left_eye": self.user_left_blink,
            "user_right_eye": self.user_right_blink,
            "user_left_brow_up": self.user_left_brow_up,
            "user_right_brow_up": self.user_right_brow_up,
            "browOuterUpLeft": self.user_left_brow_up,
            "browOuterUpRight": self.user_right_brow_up,
            "browInnerUp": self.brow_inner_up,
            "brow_inner_up": self.brow_inner_up,
            "user_left_smile": self.user_left_smile,
            "user_right_smile": self.user_right_smile,
            "mouthSmileLeft": self.user_left_smile,
            "mouthSmileRight": self.user_right_smile,
            "jawOpen": self.jaw_open,
            "jaw_open": self.jaw_open,
            "mouthPucker": self.mouth_pucker,
            "mouth_pucker": self.mouth_pucker,
        }


def extract_euler_from_matrix(matrix_4x4: object | None) -> tuple[float, float, float]:
    """Extract (yaw, pitch, roll) in radians from MediaPipe 4x4 facial transformation matrix."""
    if matrix_4x4 is None:
        return (0.0, 0.0, 0.0)
    try:
        r00 = float(matrix_4x4[0][0])
        r10 = float(matrix_4x4[1][0])
        r20 = float(matrix_4x4[2][0])
        r21 = float(matrix_4x4[2][1])
        r22 = float(matrix_4x4[2][2])
    except Exception:
        return (0.0, 0.0, 0.0)

    sy = math.sqrt(r00 * r00 + r10 * r10)
    singular = sy < 1e-6
    if not singular:
        pitch = math.atan2(r21, r22)
        yaw = math.atan2(-r20, sy)
        roll = math.atan2(r10, r00)
    else:
        pitch = math.atan2(-float(matrix_4x4[1][2]), float(matrix_4x4[1][1]))
        yaw = math.atan2(-r20, sy)
        roll = 0.0
    return (yaw, pitch, roll)


def normalize_face_observation(
    timestamp: float,
    blendshapes: Mapping[str, float],
    raw_anchor_x: float,
    raw_anchor_y: float,
    raw_yaw: float = 0.0,
    raw_pitch: float = 0.0,
    raw_roll: float = 0.0,
    face_area: float = 0.0,
    image_is_mirrored: bool = True,
) -> CanonicalFaceObservation:
    """Convert raw MediaPipe outputs into canonical user-perspective telemetry.

    MediaPipe names blendshapes (`eyeBlinkLeft`, `eyeBlinkRight`, etc.) from the subject's
    anatomical viewpoint in an unmirrored camera frame. When the input frame was mirrored
    (`cv2.flip(frame, 1)`), anatomical left/right in the image are swapped, so we swap
    Left/Right blendshapes back once here. Likewise, horizontal anchor coordinates and yaw
    are standardized so +X / +yaw always mean moving/turning toward the user's physical right.
    """
    mp_left_blink = float(blendshapes.get("eyeBlinkLeft", 0.0))
    mp_right_blink = float(blendshapes.get("eyeBlinkRight", 0.0))
    mp_left_brow = float(blendshapes.get("browOuterUpLeft", 0.0))
    mp_right_brow = float(blendshapes.get("browOuterUpRight", 0.0))
    mp_left_smile = float(blendshapes.get("mouthSmileLeft", 0.0))
    mp_right_smile = float(blendshapes.get("mouthSmileRight", 0.0))

    if image_is_mirrored:
        user_left_blink = mp_right_blink
        user_right_blink = mp_left_blink
        user_left_brow = mp_right_brow
        user_right_brow = mp_left_brow
        user_left_smile = mp_right_smile
        user_right_smile = mp_left_smile
        anchor_x = float(raw_anchor_x)
        head_yaw = float(raw_yaw)
    else:
        user_left_blink = mp_left_blink
        user_right_blink = mp_right_blink
        user_left_brow = mp_left_brow
        user_right_brow = mp_right_brow
        user_left_smile = mp_left_smile
        user_right_smile = mp_right_smile
        anchor_x = 1.0 - float(raw_anchor_x)
        head_yaw = -float(raw_yaw)

    return CanonicalFaceObservation(
        timestamp=float(timestamp),
        anchor_x=anchor_x,
        anchor_y=float(raw_anchor_y),
        head_yaw=head_yaw,
        head_pitch=float(raw_pitch),
        head_roll=float(raw_roll),
        user_left_blink=user_left_blink,
        user_right_blink=user_right_blink,
        user_left_brow_up=user_left_brow,
        user_right_brow_up=user_right_brow,
        brow_inner_up=float(blendshapes.get("browInnerUp", 0.0)),
        user_left_smile=user_left_smile,
        user_right_smile=user_right_smile,
        jaw_open=float(blendshapes.get("jawOpen", 0.0)),
        mouth_pucker=float(blendshapes.get("mouthPucker", 0.0)),
        face_area=float(face_area),
    )
