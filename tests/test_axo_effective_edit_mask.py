"""Regression checks for the approved real AXO geometry and derived edit mask."""

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from canvas_transform import load_record, read_json, source_digest
from make_effective_edit_mask import output_paths, resolve
from make_protection_mask import make_canvas_mask
from protection_io import open_png


class AxoEffectiveEditMaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = ROOT / "inputs/axo_original_rhino.png"
        cls.config_path = ROOT / "config/axo_regions.json"
        cls.config = read_json(cls.config_path)
        cls.transform = load_record(ROOT / "config/axo_transform.json")
        cls.base = open_png(cls.source)
        cls.hard_path = ROOT / "outputs/protected/axo_v23_work_mask.png"
        cls.hard = open_png(cls.hard_path, mask=True)
        cls.frames = resolve(cls.base, cls.config, cls.transform, cls.hard)
        cls.work = cls.frames["work"]
        cls.output = open_png(ROOT / "outputs/protected/axo_v23_effective_edit_mask.png",
                              mask=True)

    def test_b21_and_existing_hard_protection_unchanged(self):
        self.assertEqual(int(self.work["b21"].sum()), 58139)
        self.assertEqual(
            hashlib.sha256((self.work["b21"].astype("uint8") * 255).tobytes()).hexdigest(),
            "9d5c625b5f0ebaecf8d9714fdbfdf4f4cd462e49a3eee56612bfae3b621cdb7e",
        )
        self.assertEqual(source_digest(self.hard_path),
                         "0b89d147c7571b07d0cf482c46c64ec1ab340ea914ea3724d8ae24cf6c8742cd")

    def test_approved_edit_polygons_unchanged(self):
        self.assertEqual(source_digest(self.config_path),
                         "d9ef79dc53e9303700945aa396fe951af153cf97e32ffaaa22f51bc6cda0cdd9")

    def test_actual_mask_matches_union_minus_all_protection(self):
        candidate_config = {**self.config, "regions": self.config["editable_regions"]}
        original = np.asarray(make_canvas_mask(self.base, candidate_config, self.transform, "work")) == 255
        hard = np.asarray(self.hard) == 255
        actual = np.asarray(self.output) == 255
        np.testing.assert_array_equal(actual, original & ~hard)
        np.testing.assert_array_equal(self.work["removed"], original & hard)
        self.assertFalse(np.any(actual & hard))

    def test_area_and_overlap_per_edit_polygon(self):
        for stage, expected in {
            "source": {"E01": (16918, 319, 16599), "E02": (2602, 205, 2397)},
            "work": {"E01": (11746, 224, 11522), "E02": (1808, 141, 1667)},
        }.items():
            for name, values in expected.items():
                with self.subTest(stage=stage, region=name):
                    area = self.frames[stage]["areas"][name]
                    self.assertEqual((area["original"], area["removed"], area["effective"]), values)
                    self.assertGreater(area["effective"], 0)
                    self.assertEqual(area["B21"], area["removed"])
                    self.assertEqual((area["other_buildings"], area["roads"], area["site_boundary"]),
                                     (0, 0, 0))

    def test_output_is_binary_full_work_canvas(self):
        self.assertEqual(self.output.size, (1920, 1080))
        self.assertEqual(set(np.unique(np.asarray(self.output))), {0, 255})

    def test_original_rhino_sha256(self):
        self.assertEqual(source_digest(self.source),
                         "c3608a7d5a9d5e4fa3136b207b224b672b511646bb0cb9efd28ab6e969031cae")

    def test_existing_filename_advances_all_artifact_versions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mask, _, _ = output_paths(root)
            mask.parent.mkdir(parents=True)
            mask.write_bytes(b"existing")
            self.assertTrue(all("_r2" in path.stem for path in output_paths(root)))
            self.assertEqual(mask.read_bytes(), b"existing")
