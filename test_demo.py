import unittest

import cv2 as cv
import numpy as np

from demo import example, process
from measure import measure


class CrackTests(unittest.TestCase):
    def test_gap_with_evidence(self):
        image, mask, truth = example()
        trimmed, result, links = process(image, mask)
        self.assertEqual(links, 1)
        self.assertEqual(len(measure(trimmed)[1]), 2)
        self.assertEqual(len(measure(result)[1]), 1)
        self.assertGreater(
            np.sum(result & truth) / np.sum(result | truth),
            np.sum(mask & truth) / np.sum(mask | truth),
        )

    def test_blank_gap_is_not_bridged(self):
        image, mask, _ = example()
        image[:, 156:177] = 214
        self.assertEqual(process(image, mask)[2], 0)

    def test_empty_mask(self):
        zero = np.zeros((48, 48), np.uint8)
        _, result, links = process(zero, zero)
        self.assertEqual(links, 0)
        self.assertEqual(measure(result)[1], [])

    def test_rectangle_width_and_rotation(self):
        mask = np.zeros((100, 100), np.uint8)
        mask[40:45, 10:90] = 1
        for view in (mask, cv.rotate(mask, cv.ROTATE_90_CLOCKWISE)):
            row = measure(view)[1][0]
            self.assertAlmostEqual(row["mean_px"], 5.0, places=3)
            self.assertAlmostEqual(row["arc_px"], 80, delta=2)

    def test_isolated_pixel(self):
        row = measure(np.ones((1, 1), np.uint8))[1][0]
        self.assertEqual(row["arc_px"], 0)
        self.assertEqual(row["mean_px"], 1)
