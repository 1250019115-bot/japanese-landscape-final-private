import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


class CanvasAlignmentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)

    def cli(self, script, *arguments, code=0, message=None):
        run = subprocess.run(
            [sys.executable, "-B", str(ROOT / "scripts" / f"{script}.py"), *arguments],
            cwd=self.folder, capture_output=True, text=True, check=False,
        )
        self.assertEqual(run.returncode, code, run.stdout + run.stderr)
        if message:
            self.assertIn(message, run.stdout + run.stderr)
        return run.stdout

    def image(self, filename, size, color, mode="RGBA"):
        Image.new(mode, size, color).save(self.folder / filename)

    def record(self, size):
        self.image("base.png", size, (0, 0, 0, 255))
        result = self.cli("standardize_canvas", "base.png", "--view", "axo",
                          "--preview", "-o", "unused.png", "--record", "unused.json")
        self.assertFalse((self.folder / "unused.png").exists())
        self.assertFalse((self.folder / "unused.json").exists())
        (self.folder / "transform.json").write_text(result, encoding="utf-8")
        return json.loads(result)

    def setup_work(self):
        self.image("base.png", (12, 9), (20, 40, 60, 53))
        self.image("generated.png", (12, 9), (90, 50, 20, 233))
        self.cli("standardize_canvas", "base.png", "--view", "axo",
                 "-o", "work_base.png", "--record", "work_transform.json")
        self.cli("standardize_canvas", "generated.png", "--transform", "work_transform.json",
                 "--layer", "generated", "-o", "work_generated.png")
        config = {"view": "axo", "regions": [{"points": [[0, 0], [0.5, 0], [0.5, 0.5], [0, 0.5]]}]}
        (self.folder / "regions.json").write_text(json.dumps(config), encoding="utf-8")
        self.cli("make_protection_mask", "base.png", "regions.json",
                 "--transform", "work_transform.json", "-o", "work_mask.png")
        self.cli("composite_protected", "work_base.png", "work_generated.png",
                 "work_mask.png", "-o", "work.png")

    def export(self, **expectations):
        self.cli("export_final", "base.png", "work.png", "--transform", "work_transform.json",
                 "--regions", "regions.json", "-o", "final.png", "--record", "final.json",
                 **expectations)

    def test_landscape_uniform_scaling(self):
        record = self.record((2000, 1000))
        self.assertEqual(record["canvases"]["work"], {
            "size": [1920, 1080], "scale": 0.96, "offset": [0, 60],
        })

    def test_portrait_uniform_scaling(self):
        record = self.record((1000, 2000))
        self.assertEqual(record["canvases"]["work"], {
            "size": [1920, 1080], "scale": 0.54, "offset": [690, 0],
        })

    def test_odd_pixel_padding(self):
        record = self.record((1919, 1080))
        self.assertEqual(record["canvases"]["work"]["offset"], [0.5, 0])
        self.assertEqual(record["canvases"]["final"]["offset"], [1, 0])
        self.cli("standardize_canvas", "base.png", "--transform", "transform.json", "-o", "odd.png")
        with Image.open(self.folder / "odd.png") as image:
            row = np.asarray(image)[540, :, 0]
            self.assertEqual(np.count_nonzero(row == 255), 1)
            self.assertEqual(np.count_nonzero(row == 0), 1919)

    def test_three_layers_share_mapping(self):
        self.record((16, 12))
        self.image("generated.png", (16, 12), (20, 30, 40, 255))
        self.image("mask.png", (16, 12), 255, "L")
        for layer, source in [("base", "base.png"), ("generated", "generated.png"), ("mask", "mask.png")]:
            self.cli("standardize_canvas", source, "--transform", "transform.json",
                     "--layer", layer, "-o", f"{layer}_canvas.png")
        with (
            Image.open(self.folder / "base_canvas.png") as base,
            Image.open(self.folder / "generated_canvas.png") as generated,
            Image.open(self.folder / "mask_canvas.png") as mask,
        ):
            protected = np.asarray(mask) == 255
            np.testing.assert_array_equal(np.asarray(base)[:, :, 0] != 255, protected)
            np.testing.assert_array_equal(np.asarray(generated)[:, :, 0] != 255, protected)

    def test_mask_polygon_position(self):
        self.setup_work()
        with Image.open(self.folder / "work_mask.png") as mask:
            self.assertEqual(mask.getbbox(), (240, 0, 1080, 600))
        self.cli("make_protection_mask", "base.png", "regions.json",
                 "--transform", "work_transform.json", "--canvas", "final", "-o", "mask_4k.png")
        with Image.open(self.folder / "mask_4k.png") as mask:
            self.assertEqual(mask.getbbox(), (480, 0, 2160, 1200))

    def test_wrong_layer_size_and_source_rejected(self):
        self.record((16, 12))
        self.image("wrong.png", (15, 12), (0, 0, 0, 255))
        self.cli("standardize_canvas", "wrong.png", "--transform", "transform.json",
                 "--layer", "generated", "-o", "should_not_exist.png", code=1,
                 message="Layer dimensions differ")
        self.assertFalse((self.folder / "should_not_exist.png").exists())
        self.image("other.png", (16, 12), (20, 30, 40, 255))
        self.cli("standardize_canvas", "other.png", "--transform", "transform.json",
                 "--preview", code=1, message="fingerprint")

    def test_nonuniform_or_cropped_transform_rejected(self):
        record = self.record((16, 12))
        for mutation in ({"scale_y": 2}, {"offset": [-100, 0]}):
            with self.subTest(mutation=mutation):
                parameters = record["canvases"]["work"].copy()
                record["canvases"]["work"].update(mutation)
                (self.folder / "transform.json").write_text(json.dumps(record), encoding="utf-8")
                self.cli("standardize_canvas", "base.png", "--transform", "transform.json",
                         "--preview", code=1, message="canonical centered uniform scale")
                record["canvases"]["work"] = parameters

    def test_original_and_existing_exports_are_not_overwritten(self):
        self.record((16, 12))
        original = (self.folder / "base.png").read_bytes()
        self.cli("standardize_canvas", "base.png", "--view", "axo", "-o", "base.png",
                 "--record", "failed.json", code=1, message="File exists")
        self.assertEqual((self.folder / "base.png").read_bytes(), original)
        self.assertFalse((self.folder / "failed.json").exists())
        self.setup_work()
        png = self.folder / "final.png"
        png.write_bytes(b"existing deliverable")
        self.export(code=1, message="File exists")
        self.assertEqual(png.read_bytes(), b"existing deliverable")
        self.assertFalse((self.folder / "final.json").exists())

    def test_4k_export_and_final_hard_rgba(self):
        self.setup_work()
        self.export(message="hard protection PASS")
        report = json.loads((self.folder / "final.json").read_text(encoding="utf-8"))
        self.assertEqual(report["output_size"], [3840, 2160])
        self.assertTrue(report["work_upscaled"])
        self.assertFalse(report["native_4k_generated"])
        self.assertGreater(report["hard_protection"]["protected_pixels"], 0)
        with Image.open(self.folder / "final.png") as final:
            self.assertEqual(final.size, (3840, 2160))
            self.assertEqual(final.format, "PNG")
            self.assertEqual(final.getpixel((1000, 500))[3], 53)
        self.cli("standardize_canvas", "base.png", "--transform", "work_transform.json",
                 "--canvas", "final", "-o", "final_base.png")
        self.cli("make_protection_mask", "base.png", "regions.json",
                 "--transform", "work_transform.json", "--canvas", "final", "-o", "final_mask.png")
        self.cli("validate_output", "final_base.png", "final.png", "--mask", "final_mask.png",
                 message="protected_pixel_check=PASS")

    def test_export_rejects_unverified_work(self):
        self.setup_work()
        self.image("work.png", (1920, 1080), (20, 40, 60, 52))
        self.export(code=1, message="RGBA pixels changed")
        self.assertFalse((self.folder / "final.png").exists())
        self.image("work.png", (12, 9), (20, 40, 60, 53))
        self.export(code=1, message="Work dimensions must be")
        self.assertFalse((self.folder / "final.json").exists())
