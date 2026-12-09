"""Find the field automatically with the trained field model (docs/FIELD_CALIBRATION.md).

The model is a YOLO pose network with one class, "field", and nine keypoints: the four floor corners, the middle of
each edge and the field's centre, the 3 x 3 grid of points 0, 6 and 12 ft along each side. Keypoints hidden behind
people are still predicted (the model learnt where they must be); keypoints outside the frame are not.

``estimate_field`` turns the keypoints of one or more frames into a ``FieldEstimate``: a homography fitted to every
confident keypoint (so a corner off the edge of the frame or behind the crowd still comes out of the other points),
the four corners in the order the rest of the app uses (far left, far right, near right, near left: top-left,
top-right, bottom-right, bottom-left on screen), a confidence per corner and one overall.

The network itself is optional. ``FieldModel`` loads it lazily with ultralytics; tests and machines without the file
pass their own ``predict`` callable (frame -> ``Keypoints`` or None) instead.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import cv2
import numpy as np

from control_vision.pipeline.homography import FIELD_FEET, matrix_from_corners

# The nine keypoints in field feet (x along the far edge, y towards the camera), in the model's order.
GRID_FT = np.asarray([[0, 0], [12, 0], [12, 12], [0, 12], [6, 0], [12, 6], [6, 12], [0, 6], [6, 6]], dtype=np.float64)
POINT_NAMES = ("far left", "far right", "near right", "near left", "far middle", "right middle", "near middle",
               "left middle", "centre")
FIELD_MODEL_ENV = "CONTROL_VISION_FIELD_MODEL"
FIELD_MODEL_FILE = "field-corners.pt"

KEYPOINT_MIN_CONF = 0.5     # a keypoint below this does not take part in the fit
ACCEPT = 0.5                # overall confidence at or above this: used without asking (chosen on the validation
                            # venues, docs/FIELD_CALIBRATION.md)
RESIDUAL_FREE_FT = 0.05     # the nine keypoints never fit a plane exactly; misfit up to this costs nothing
RESIDUAL_SCALE_FT = 0.2     # beyond it, confidence falls as exp(-excess / this): misfit is the best predictor of
                            # a wrong field that was measured (correlation 0.45 with the error, validation venues)
MAX_RESIDUAL_FT = 0.75      # RMS misfit of the used keypoints above this: the points disagree, not a field


@dataclass
class Keypoints:
    """One frame's raw model output: nine (x, y) in pixels, their confidences, the field box's confidence."""
    xy: np.ndarray
    conf: np.ndarray
    box_conf: float
    size: tuple[int, int]   # frame width, height


@dataclass
class FieldEstimate:
    corners: list[list[float]]          # 4 x [x, y] video pixels: far left, far right, near right, near left
    corner_confidence: list[float]      # 0..1 each
    confidence: float                   # 0..1 overall
    homography: np.ndarray              # image pixels -> field feet (the same matrix matrix_from_corners gives)
    frames_used: int = 1
    residual_ft: float = 0.0
    notes: list[str] = field(default_factory=list)

    @property
    def accepted(self) -> bool:
        return self.confidence >= ACCEPT

    def to_json(self) -> dict:
        return {"corners": self.corners, "corner_confidence": [round(c, 3) for c in self.corner_confidence],
                "confidence": round(self.confidence, 3), "frames_used": self.frames_used,
                "residual_ft": round(self.residual_ft, 3), "source": "model"}


def _inside(xy: np.ndarray, size: tuple[int, int], margin: float = 0.0) -> np.ndarray:
    w, h = size
    return (xy[:, 0] >= -margin) & (xy[:, 0] < w + margin) & (xy[:, 1] >= -margin) & (xy[:, 1] < h + margin)


def fit_frame(kp: Keypoints, min_conf: float = KEYPOINT_MIN_CONF):
    """Homography (image -> feet) from one frame's confident keypoints, the RMS misfit in feet and the mask of
    points used; None when fewer than four usable points or they are degenerate."""
    xy = np.asarray(kp.xy, dtype=np.float64).reshape(-1, 2)
    conf = np.asarray(kp.conf, dtype=np.float64).reshape(-1)
    use = (conf >= min_conf) & _inside(xy, kp.size, margin=2.0)
    if use.sum() < 4:
        return None
    src, dst = xy[use], GRID_FT[use]
    if use.sum() == 4:
        # Four points fit exactly; they must not be three in a line.
        if abs(cv2.contourArea(dst.astype(np.float32))) < 1.0:
            return None
        matrix = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32)).astype(np.float64)
    else:
        matrix, _ = cv2.findHomography(src, dst, 0)
        if matrix is None:
            return None
    projected = cv2.perspectiveTransform(src.reshape(-1, 1, 2), matrix).reshape(-1, 2)
    residual = float(np.sqrt(np.mean(np.sum((projected - dst) ** 2, axis=1))))
    return matrix, residual, use


def corners_from_matrix(matrix: np.ndarray) -> np.ndarray:
    inverse = np.linalg.inv(matrix)
    return cv2.perspectiveTransform(GRID_FT[:4].reshape(-1, 1, 2), inverse).reshape(4, 2)


def estimate_field(keypoints: Iterable[Keypoints | None]) -> FieldEstimate | None:
    """Combine one or more frames' keypoints into the field's corners, or None when no frame shows a field."""
    fits = []
    for kp in keypoints:
        if kp is None:
            continue
        fitted = fit_frame(kp)
        if fitted is None:
            continue
        matrix, residual, use = fitted
        try:
            corners = corners_from_matrix(matrix)
        except np.linalg.LinAlgError:
            continue
        if not np.all(np.isfinite(corners)):
            continue
        fits.append((kp, matrix, residual, use, corners))
    if not fits:
        return None
    size = fits[0][0].size
    diagonal = math.hypot(*size)
    stack = np.stack([f[4] for f in fits])            # frames x 4 x 2
    corners = np.median(stack, axis=0)
    spread = np.median(np.linalg.norm(stack - corners, axis=2), axis=0) if len(fits) > 1 else np.zeros(4)
    notes = []
    # Per corner: its own keypoint's confidence when it is in the frame; a corner outside the frame (or a weak one)
    # comes from the other points through the fit, worth a little less than the points that carried it.
    per_corner = []
    for c in range(4):
        values = []
        for kp, _, _, use, _ in fits:
            own = float(kp.conf[c]) if _inside(np.asarray(kp.xy[c:c + 1], dtype=np.float64), kp.size)[0] else 0.0
            carried = 0.8 * float(np.mean(np.asarray(kp.conf)[use]))
            values.append(max(own, carried) if own >= KEYPOINT_MIN_CONF else carried)
        consistency = math.exp(-float(spread[c]) / (0.02 * diagonal))
        per_corner.append(float(np.median(values)) * consistency)
    residual = float(np.median([f[2] for f in fits]))
    box = float(np.median([f[0].box_conf for f in fits]))
    overall = min(box, float(np.mean(per_corner))) * math.exp(-max(0.0, residual - RESIDUAL_FREE_FT)
                                                                / RESIDUAL_SCALE_FT)
    if residual > MAX_RESIDUAL_FT:
        overall *= MAX_RESIDUAL_FT / residual
        notes.append("the keypoints disagree with each other")
    ordered = [[round(float(x), 1), round(float(y), 1)] for x, y in corners]
    try:
        matrix = matrix_from_corners(ordered)
    except ValueError as exc:
        notes.append(str(exc))
        return FieldEstimate(ordered, [0.0] * 4, 0.0, np.eye(3), len(fits), residual, notes)
    # A field far bigger than the frame (corners many frames away) is a fit gone wrong.
    if np.any(np.abs(corners) > 6 * diagonal):
        overall = 0.0
        notes.append("the corners land far outside the frame")
    return FieldEstimate(ordered, [round(c, 3) for c in per_corner], round(overall, 3), matrix, len(fits), residual,
                         notes)


def sample_frames(video_path: str | os.PathLike, count: int = 5, start_s: float = 0.0,
                  end_s: float | None = None) -> list[np.ndarray]:
    """``count`` frames spread over the video, or over ``start_s``..``end_s`` of it (skipping the first and last 5%
    of that stretch), BGR."""
    capture = cv2.VideoCapture(str(video_path))
    frames = []
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        first, last = 0, total
        if total > 0 and fps > 0:
            first = min(total - 1, max(0, int(start_s * fps)))
            last = total if end_s is None else min(total, max(first + 1, int(end_s * fps)))
        span = last - first
        positions = ([first + int(span * (0.05 + 0.9 * (i + 0.5) / count)) for i in range(count)] if total > 0
                     else [0])
        for position in positions:
            if total > 0:
                capture.set(cv2.CAP_PROP_POS_FRAMES, position)
            ok, frame = capture.read()
            if ok and frame is not None:
                frames.append(frame)
    finally:
        capture.release()
    return frames


class FieldModel:
    """The trained field model. ``predict`` maps a BGR frame to ``Keypoints`` (or None); by default it runs the YOLO
    pose weights at ``weights`` with ultralytics, loaded on first use."""

    def __init__(self, weights: str | os.PathLike | None = None,
                 predict: Callable[[np.ndarray], Keypoints | None] | None = None, device: str | None = None):
        self.weights = str(weights) if weights else ""
        self.device = device
        self._predict = predict
        self._model = None

    @property
    def available(self) -> bool:
        return self._predict is not None or (bool(self.weights) and Path(self.weights).is_file())

    def predict(self, frame: np.ndarray) -> Keypoints | None:
        if self._predict is not None:
            return self._predict(frame)
        if self._model is None:
            from ultralytics import YOLO
            self._model = YOLO(self.weights, task="pose")
        kwargs = {"verbose": False, "conf": 0.1, "max_det": 1}
        if self.device:
            kwargs["device"] = self.device
        result = self._model.predict(frame, **kwargs)[0]
        if result.keypoints is None or result.boxes is None or len(result.boxes) == 0:
            return None
        best = int(result.boxes.conf.argmax())
        xy = result.keypoints.xy[best].cpu().numpy().astype(np.float64)
        conf = (result.keypoints.conf[best].cpu().numpy().astype(np.float64) if result.keypoints.conf is not None
                else np.ones(len(xy)))
        return Keypoints(xy, conf, float(result.boxes.conf[best]), (frame.shape[1], frame.shape[0]))

    def estimate(self, frames: Sequence[np.ndarray] | np.ndarray) -> FieldEstimate | None:
        """The field on one frame or (more robust) a few frames of the same camera."""
        if isinstance(frames, np.ndarray) and frames.ndim == 3:
            frames = [frames]
        return estimate_field(self.predict(frame) for frame in frames if frame is not None)

    def estimate_video(self, video_path: str | os.PathLike, count: int = 5, start_s: float = 0.0,
                       end_s: float | None = None) -> FieldEstimate | None:
        """The field from ``count`` frames of the video, or of the part from ``start_s`` to ``end_s``."""
        return self.estimate(sample_frames(video_path, count, start_s, end_s))


__all__ = ["ACCEPT", "FIELD_FEET", "FIELD_MODEL_ENV", "FIELD_MODEL_FILE", "FieldEstimate", "FieldModel", "GRID_FT",
           "Keypoints", "POINT_NAMES", "corners_from_matrix", "estimate_field", "fit_frame", "sample_frames"]
