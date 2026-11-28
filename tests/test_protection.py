import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]


class ProtectionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.base = (20, 40, 60, 50)
        self.generated = (120, 140, 160, 150)
        Image.new("RGBA", (3, 2), self.base).save(self.directory / "base.png")
        Image.new("RGBA", (3, 2), self.generated).save(self.directory / "generated.png")
        mask = Image.new("L", (3, 2))
        mask.putdata([255, 128, 0] * 2)
        mask.save(self.directory / "mask.png")

    def run_cli(self, script, code, expected, *arguments):
        result = subprocess.run(
            [sys.executable, "-B", str(ROOT / "scripts" / script), *map(str, arguments)],
            cwd=self.directory,
            capture_output=True,
            text=True,
        )
        diagnostic = result.stdout + result.stderr
        self.assertEqual(result.returncode, code, diagnostic)
        self.assertIn(expected, diagnostic)

    def validate(self, code, expected, result="result.png", mask="mask.png"):
        self.run_cli("validate_output.py", code, expected, "base.png", result, "--mask", mask)

    def test_composite_white_gray_black(self):
        self.run_cli("composite_protected.py", 0, "Saved", "base.png", "generated.png",
                     "mask.png", "-o", "result.png")
        with Image.open(self.directory / "result.png") as result:
            self.assertEqual(result.getpixel((0, 0)), self.base)
            self.assertEqual(result.getpixel((1, 0)), (70, 90, 110, 100))
            self.assertEqual(result.getpixel((2, 0)), self.generated)
        self.validate(0, "protected_pixel_check=PASS")

    def test_empty_and_gray_only_mask(self):
        for level in (0, 128):
            with self.subTest(level=level):
                Image.new("L", (3, 2), level).save(self.directory / "empty.png")
                self.validate(1, "no hard-protected pixels", "base.png", "empty.png")
                self.run_cli("composite_protected.py", 1, "no hard-protected pixels",
                             "base.png", "generated.png", "empty.png", "-o", "result.png")
                self.assertFalse((self.directory / "result.png").exists())

    def test_rgb_change(self):
        self.check_changed_pixel((21, 40, 60, 50))

    def test_alpha_change(self):
        self.check_changed_pixel((20, 40, 60, 51))

    def check_changed_pixel(self, pixel):
        result = Image.new("RGBA", (3, 2), self.base)
        result.putpixel((0, 0), pixel)
        result.save(self.directory / "result.png")
        self.validate(1, "changed_protected_pixels=1")

    def test_dimension_mismatch(self):
        Image.new("RGBA", (2, 2)).save(self.directory / "small.png")
        self.validate(1, "dimensions differ", "small.png")
        Image.new("L", (2, 2), 255).save(self.directory / "small_mask.png")
        self.validate(1, "dimensions differ", "base.png", "small_mask.png")
        self.run_cli("composite_protected.py", 1, "dimensions differ",
                     "base.png", "small.png", "mask.png")

    def test_wrong_image_format(self):
        Image.new("RGB", (3, 2)).save(self.directory / "disguised.png", format="JPEG")
        self.validate(1, "found JPEG", "disguised.png")
        self.run_cli("validate_output.py", 1, "found JPEG", "disguised.png",
                     "base.png", "--mask", "mask.png")
        self.validate(1, "found JPEG", "base.png", "disguised.png")
        self.validate(1, "grayscale PNG", "base.png", "generated.png")

    def test_mask_required(self):
        self.run_cli("validate_output.py", 2, "--mask", "base.png", "base.png")

    def test_make_mask_from_marked_coordinates(self):
        config = {"regions": [{"points": [[0, 0], [0.5, 0], [0, 1]]}]}
        (self.directory / "marked.json").write_text(json.dumps(config), encoding="utf-8")
        self.run_cli("make_protection_mask.py", 0, "Saved", "base.png", "marked.json",
                     "-o", "marked.png")
        with Image.open(self.directory / "marked.png") as mask:
            self.assertEqual(mask.mode, "L")
            self.assertEqual(mask.getpixel((0, 0)), 255)
            self.assertEqual(mask.getpixel((2, 0)), 0)

    def test_reject_empty_and_example_configs(self):
        (self.directory / "empty.json").write_text('{"regions": []}', encoding="utf-8")
        example = ROOT / "config" / "protection_regions.example.json"
        (self.directory / "renamed.json").write_bytes(example.read_bytes())
        for config, expected in [
            ("empty.json", "Mark at least one"),
            (example, "project-specific config"),
            ("renamed.json", "Example coordinates"),
        ]:
            with self.subTest(config=config):
                self.run_cli("make_protection_mask.py", 1, expected, "base.png", config,
                             "-o", "invalid.png")
                self.assertFalse((self.directory / "invalid.png").exists())

    def test_composite_does_not_overwrite_existing_file(self):
        original = self.directory / "base.png"
        original_bytes = original.read_bytes()
        self.run_cli("composite_protected.py", 1, "File exists", "base.png",
                     "generated.png", "mask.png", "-o", "base.png")
        self.assertEqual(original.read_bytes(), original_bytes)
