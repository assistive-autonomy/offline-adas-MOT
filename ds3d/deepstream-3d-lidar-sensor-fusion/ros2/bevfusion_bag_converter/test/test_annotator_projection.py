import math
import unittest

import numpy as np

from bevfusion_bag_converter.annotator_node import BevFusionBagAnnotator


class TestAnnotatorProjection(unittest.TestCase):
    def test_box_projection_uses_clockwise_model_yaw(self):
        box = np.asarray(
            (10.0, 20.0, 30.0, 2.0, 4.0, 6.0, math.pi / 2.0, 0, 0, 0, 0.9)
        )
        corners, depth = BevFusionBagAnnotator._box_projection(box, np.eye(4))
        np.testing.assert_allclose(corners[0], (8.0, 21.0, 27.0), atol=1e-12)
        self.assertEqual(depth, 30.0)

    def test_homogeneous_frustum_clipping(self):
        clip = BevFusionBagAnnotator._clip_projected_edge
        self.assertEqual(
            clip(np.asarray((10.0, 20.0, 1.0)), np.asarray((30.0, 40.0, 1.0)), 100, 100),
            ((10, 20), (30, 40)),
        )
        self.assertEqual(
            clip(np.asarray((-10.0, 20.0, 1.0)), np.asarray((10.0, 20.0, 1.0)), 100, 100),
            ((0, 20), (10, 20)),
        )
        self.assertIsNone(
            clip(np.asarray((-20.0, 20.0, 1.0)), np.asarray((-10.0, 20.0, 1.0)), 100, 100)
        )

    def test_draws_visible_box_and_rejects_box_behind_camera(self):
        annotator = object.__new__(BevFusionBagAnnotator)
        projection = np.asarray(
            (
                (100.0, 0.0, 50.0, 0.0),
                (0.0, 100.0, 50.0, 0.0),
                (0.0, 0.0, 1.0, 0.0),
                (0.0, 0.0, 0.0, 1.0),
            )
        )
        visible = np.asarray(((0, 0, 10, 2, 2, 2, 0, 0, 0, 0, 0.9),), dtype=np.float32)
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        self.assertEqual(annotator._draw_camera_detections(image, visible, projection), 1)
        self.assertGreater(int(image.sum()), 0)

        behind = visible.copy()
        behind[0, 2] = -10.0
        image.fill(0)
        self.assertEqual(annotator._draw_camera_detections(image, behind, projection), 0)
        self.assertEqual(int(image.sum()), 0)


if __name__ == "__main__":
    unittest.main()
