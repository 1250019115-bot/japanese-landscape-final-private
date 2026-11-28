import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from landscape_layer_gate import assess_projection, projection_footprint


class LayerGateTests(unittest.TestCase):
    def test_nonzero_alpha_at_canvas_edge_is_counted(self):
        alpha = np.array([[1, 255]], dtype=np.uint8)
        footprint, off_canvas = projection_footprint(alpha, (-1, 0), (2, 2))
        self.assertEqual(off_canvas, 1)
        self.assertTrue(footprint[0, 0])
        self.assertEqual(footprint.sum(), 1)

    def test_crown_permission_does_not_extend_to_trunk(self):
        alpha = np.ones((1, 1), dtype=bool)
        permitted = np.array([[True]])
        forbidden = np.array([[False]])
        checks = assess_projection(
            {"crown": (alpha, (0, 0)), "trunk": (alpha, (0, 0))},
            {"crown": permitted, "trunk": forbidden},
        )
        self.assertEqual(checks["crown"]["outside_permission_px"], 0)
        self.assertEqual(checks["trunk"]["outside_permission_px"], 1)

    def test_shadow_failure_is_visible_even_when_crown_passes(self):
        alpha = np.array([[5, 0, 128]], dtype=np.uint8)
        permitted = np.array([[True, True, True]])
        shadow_permitted = np.array([[True, True, False]])
        checks = assess_projection(
            {"crown": (alpha, (0, 0)), "shadow": (alpha, (0, 0))},
            {"crown": permitted, "shadow": shadow_permitted},
        )
        self.assertEqual(checks["crown"]["outside_permission_px"], 0)
        self.assertEqual(checks["shadow"]["outside_permission_px"], 1)

    def test_rejects_missing_or_empty_parts(self):
        with self.assertRaises(ValueError):
            assess_projection({}, {"anchor": np.ones((2, 2), dtype=bool)})
        with self.assertRaises(ValueError):
            assess_projection(
                {"anchor": (np.zeros((1, 1), dtype=bool), (0, 0))},
                {"anchor": np.ones((2, 2), dtype=bool)},
            )
