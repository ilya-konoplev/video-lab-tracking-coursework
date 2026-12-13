"""Проверки ограничения области цветового детектора."""
import unittest

import cv2
import numpy as np

from src.detector_color import ColorDetector


class DetectorRoiTest(unittest.TestCase):
    def test_roi_excludes_larger_distractor_and_keeps_global_coordinates(self):
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        # Цвета в HSV попадают в диапазон детектора. Помеха заметно больше мяча.
        cv2.circle(frame, (100, 80), 12, (0, 255, 180), -1)
        cv2.circle(frame, (250, 140), 22, (0, 255, 180), -1)
        unbounded = ColorDetector().detect(frame)
        bounded = ColorDetector(roi=[0.2, 0.2, 0.6, 0.8]).detect(frame)
        self.assertIsNotNone(unbounded)
        self.assertGreater(unbounded.cx, 200)
        self.assertIsNotNone(bounded)
        self.assertAlmostEqual(bounded.cx, 100, delta=1)
        self.assertAlmostEqual(bounded.cy, 80, delta=1)

    def test_invalid_roi_is_rejected(self):
        for roi in ([0, 0, 1.1, 1], [0.8, 0, 0.2, 1], [0, 0, 1]):
            with self.subTest(roi=roi), self.assertRaises(ValueError):
                ColorDetector(roi=roi)

    def test_object_cut_by_roi_is_not_reported_as_a_ball(self):
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        cv2.circle(frame, (175, 80), 18, (0, 255, 180), -1)
        detector = ColorDetector(roi=[0.2, 0.2, 0.6, 0.8])
        self.assertIsNone(detector.detect(frame))


if __name__ == '__main__':
    unittest.main()
