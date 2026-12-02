"""The field model's maths: keypoints -> homography -> corners, confidence, and the multi-frame combination.

No network and no GPU: the network is replaced by a stub that returns the keypoints a known camera would give."""
from __future__ import annotations

import unittest

import cv2
import numpy as np

from control_vision.analytics.field_model import (ACCEPT, GRID_FT, FieldModel, Keypoints, estimate_field,
                                                  fit_frame)
from control_vision.pipeline.homography import matrix_from_corners, project_point

# A typical end-on view of a 1280 x 720 frame: far edge short and high, near edge long and low.
CORNERS = [[420.0, 210.0], [860.0, 212.0], [1180.0, 640.0], [100.0, 636.0]]
SIZE = (1280, 720)


def keypoints_for(corners, size=SIZE, conf=0.95, box=0.9, noise=0.0, seed=0):
    field_to_image = cv2.getPerspectiveTransform(GRID_FT[:4].astype(np.float32), np.float32(corners))
    xy = cv2.perspectiveTransform(GRID_FT.reshape(-1, 1, 2), field_to_image.astype(np.float64)).reshape(-1, 2)
    if noise:
        xy = xy + np.random.default_rng(seed).normal(0, noise, xy.shape)
    c = np.full(len(xy), conf)
    w, h = size
    outside = (xy[:, 0] < 0) | (xy[:, 0] >= w) | (xy[:, 1] < 0) | (xy[:, 1] >= h)
    c[outside] = 0.05   # the model gives no confident point outside the frame
    return Keypoints(xy, c, box, size)


class FieldModelMathTests(unittest.TestCase):
    def test_exact_keypoints_give_the_corners_and_the_app_homography(self):
        estimate = estimate_field([keypoints_for(CORNERS)])
        self.assertIsNotNone(estimate)
        np.testing.assert_allclose(estimate.corners, CORNERS, atol=0.2)
        np.testing.assert_allclose(estimate.homography, matrix_from_corners(estimate.corners), atol=1e-9)
        # The centre of the field is 6 ft, 6 ft.
        centre = cv2.perspectiveTransform(np.float64([[[6, 6]]]),
                                          np.linalg.inv(estimate.homography)).reshape(2)
        x, y = project_point(estimate.homography, *centre)
        self.assertAlmostEqual(x, 6.0, places=2)
        self.assertAlmostEqual(y, 6.0, places=2)
        self.assertGreaterEqual(estimate.confidence, ACCEPT)
        self.assertTrue(estimate.accepted)
        self.assertEqual(len(estimate.corner_confidence), 4)

    def test_corners_outside_the_frame_come_from_the_other_points(self):
        # The near edge is below the frame: both near corners are off-screen.
        corners = [[400.0, 150.0], [880.0, 150.0], [1500.0, 900.0], [-220.0, 900.0]]
        kp = keypoints_for(corners)
        self.assertLess(int((kp.conf >= 0.5).sum()), 9)
        estimate = estimate_field([kp])
        np.testing.assert_allclose(estimate.corners, corners, atol=0.5)
        # Off-screen corners are carried by the fit, a little less sure than the ones seen.
        self.assertLess(estimate.corner_confidence[2], estimate.corner_confidence[0])
        self.assertTrue(estimate.accepted)

    def test_a_few_noisy_frames_are_combined(self):
        frames = [keypoints_for(CORNERS, noise=3.0, seed=s) for s in range(5)]
        estimate = estimate_field(frames)
        self.assertEqual(estimate.frames_used, 5)
        self.assertLess(np.max(np.linalg.norm(np.float64(estimate.corners) - CORNERS, axis=1)), 8.0)

    def test_frames_that_disagree_lower_the_confidence(self):
        other = [[300.0, 260.0], [980.0, 250.0], [1260.0, 700.0], [30.0, 700.0]]
        agree = estimate_field([keypoints_for(CORNERS) for _ in range(4)])
        disagree = estimate_field([keypoints_for(CORNERS), keypoints_for(other), keypoints_for(CORNERS),
                                   keypoints_for(other)])
        self.assertLess(disagree.confidence, agree.confidence)

    def test_weak_or_missing_output_is_no_field(self):
        self.assertIsNone(estimate_field([None, None]))
        weak = keypoints_for(CORNERS, conf=0.2)
        self.assertIsNone(estimate_field([weak]))
        self.assertIsNone(fit_frame(weak))

    def test_low_box_confidence_is_not_accepted(self):
        estimate = estimate_field([keypoints_for(CORNERS, box=0.3)])
        self.assertIsNotNone(estimate)
        self.assertFalse(estimate.accepted)

    def test_scrambled_keypoints_are_not_accepted(self):
        kp = keypoints_for(CORNERS)
        kp.xy = kp.xy[[0, 2, 1, 3, 8, 5, 6, 7, 4]]
        estimate = estimate_field([kp])
        self.assertTrue(estimate is None or not estimate.accepted)

    def test_the_model_wrapper_uses_the_stub_and_takes_one_or_many_frames(self):
        calls = []

        def stub(frame):
            calls.append(frame.shape)
            return keypoints_for(CORNERS)

        model = FieldModel(predict=stub)
        self.assertTrue(model.available)
        frame = np.zeros((720, 1280, 3), np.uint8)
        self.assertIsNotNone(model.estimate(frame))
        self.assertIsNotNone(model.estimate([frame, frame, frame]))
        self.assertEqual(len(calls), 4)
        self.assertFalse(FieldModel("does-not-exist.pt").available)

    def test_json_form(self):
        data = estimate_field([keypoints_for(CORNERS)]).to_json()
        self.assertEqual(data["source"], "model")
        self.assertEqual(len(data["corners"]), 4)
        self.assertIn("confidence", data)


if __name__ == "__main__":
    unittest.main()
