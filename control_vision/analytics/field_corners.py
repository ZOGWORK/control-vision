"""Find the field's four corners on a video frame, so the top-down field map needs no clicks when it works.

The BIOBUZZ field is a 12 x 12 ft square of grey foam tiles inside a perimeter wall. Seen from the stands it is the
largest four-sided region of even, mid-grey floor in the frame. ``detect_field_corners`` looks for exactly that: the
biggest convex quadrilateral outline that covers a good share of the frame. It returns the corners in the order the
homography wants (far left, far right, near right, near left: top-left, top-right, bottom-right, bottom-left on
screen), or None when nothing convincing is there. The page then asks the user to click the corners instead.

It is a guess, so the page always shows it for a one-click "Looks right" rather than using it silently.
"""
from __future__ import annotations

import cv2
import numpy as np

# The field covers at least this share of the frame in any usable match video, and at most nearly all of it.
MIN_AREA = 0.12
MAX_AREA = 0.97
EDGE = 4  # px: a corner this close to the frame's edge was cut off by it


def order_corners(points) -> list[list[float]]:
    """Four points as top-left, top-right, bottom-right, bottom-left (screen orientation)."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    by_y = pts[np.argsort(pts[:, 1])]
    top = by_y[:2][np.argsort(by_y[:2, 0])]
    bottom = by_y[2:][np.argsort(by_y[2:, 0])]
    ordered = [top[0], top[1], bottom[1], bottom[0]]
    return [[round(float(x), 1), round(float(y), 1)] for x, y in ordered]


def _quad_candidates(mask: np.ndarray, frame_area: float):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        area = cv2.contourArea(contour)
        if not MIN_AREA * frame_area <= area <= MAX_AREA * frame_area:
            continue
        hull = cv2.convexHull(contour)
        perimeter = cv2.arcLength(hull, True)
        for epsilon in (0.02, 0.03, 0.05, 0.08):
            quad = cv2.approxPolyDP(hull, epsilon * perimeter, True)
            if len(quad) == 4 and cv2.isContourConvex(quad):
                # A real outline fills most of its own quadrilateral.
                if area / max(1.0, cv2.contourArea(quad)) > 0.8:
                    yield quad.reshape(4, 2)
                break


def detect_field_corners(frame: np.ndarray | None) -> list[list[float]] | None:
    """The field's corners on ``frame`` (BGR), or None when the field's outline cannot be found."""
    if frame is None or frame.ndim != 3 or frame.shape[0] < 32 or frame.shape[1] < 32:
        return None
    height, width = frame.shape[:2]
    frame_area = float(width * height)
    blurred = cv2.GaussianBlur(frame, (5, 5), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    # The tiles: low saturation, neither black nor white. The modal grey near the frame's centre sets the band.
    centre = hsv[height // 4: 3 * height // 4, width // 4: 3 * width // 4]
    grey = centre[(centre[:, :, 1] < 45) & (centre[:, :, 2] > 30) & (centre[:, :, 2] < 230)]
    if grey.size == 0:
        return None
    level = float(np.median(grey[:, 2]))
    band = max(12.0, 0.3 * level)
    mask = ((hsv[:, :, 1] < 45) & (np.abs(hsv[:, :, 2].astype(np.float32) - level) < band)).astype(np.uint8) * 255
    kernel = np.ones((7, 7), np.uint8)
    # Close the gaps robots and game pieces leave in the floor, then drop specks.
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    for quad in _quad_candidates(mask, frame_area):
        corners = order_corners(quad)
        # An outline that runs along the frame's edges is the crowd and the floor around the field, not the field.
        on_edge = sum(x <= EDGE or y <= EDGE or x >= width - 1 - EDGE or y >= height - 1 - EDGE for x, y in corners)
        if on_edge >= 2:
            continue
        try:
            from control_vision.pipeline.homography import matrix_from_corners
            matrix_from_corners(corners)
        except ValueError:
            continue
        return corners
    return None
