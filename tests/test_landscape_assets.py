import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from compose_landscape_assets import compose, load_work_masks
from canvas_transform import load_record
from protection_io import open_png


class LandscapeAssetTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.assets = Path(temporary.name)
        for region in ("e01", "e02"):
            (self.assets / region).mkdir()

    def asset(self, region, name, color):
        image = Image.new("RGBA", (3, 2), (0, 0, 0, 0))
        image.putpixel((1, 0), color)
        image.save(self.assets / region.lower() / name)

    def test_order_opacity_and_regional_clip(self):
        base = Image.new("RGBA", (5, 5), "white")
        first = Image.new("L", base.size)
        first.putpixel((2, 1), 255)
        second = Image.new("L", base.size)
        second.putpixel((3, 1), 255)
        self.asset("E01", "shadow.png", (0, 0, 0, 255))
        self.asset("E01", "plant.png", (255, 0, 0, 255))
        entries = [
            {"file": "plant.png", "region": "E01", "position_px": [1, 1], "opacity": 0.5, "z": 1},
            {"file": "shadow.png", "region": "E01", "position_px": [1, 1], "kind": "shadow", "z": 0},
        ]
        output = compose(base, {"E01": first, "E02": second}, entries, self.assets)
        self.assertEqual(output.getpixel((2, 1)), (128, 0, 0, 255))
        self.assertEqual(output.getpixel((3, 1)), base.getpixel((3, 1)))

    def test_transform_asset_only(self):
        base = Image.new("RGBA", (12, 12), "white")
        self.asset("E02", "stone.png", (1, 2, 3, 255))
        entries = [{"file": "stone.png", "region": "E02", "position_px": [4, 5],
                    "scale": 2, "rotation_deg": 90}]
        out = compose(base, {"E02": Image.new("L", base.size, 255)}, entries, self.assets)
        delta = np.any(np.asarray(out) != np.asarray(base), axis=2)
        rows, cols = np.where(delta)
        self.assertTrue(rows.size)
        self.assertTrue(5 <= rows.min() <= rows.max() < 11)
        self.assertTrue(4 <= cols.min() <= cols.max() < 8)

    def test_reject_opaque_and_wrong_region_position(self):
        base = Image.new("RGBA", (5, 5), "white")
        areas = {"E01": Image.new("L", base.size)}
        entry = {"file": "asset.png", "region": "E01", "position_px": [0, 0]}
        Image.new("RGB", (3, 2), "green").save(self.assets / "e01/asset.png")
        with self.assertRaisesRegex(ValueError, "transparent"):
            compose(base, areas, [entry], self.assets)
        self.asset("E01", "asset.png", (10, 50, 20, 255))
        with self.assertRaisesRegex(ValueError, "No visible pixels"):
            compose(base, areas, [entry], self.assets)

    def test_cli_work_canvas_pixel_preservation_and_no_overwrite(self):
        base = open_png(ROOT / "outputs/prepared/axo_v24_work_base.png")
        original = open_png(ROOT / "inputs/axo_original_rhino.png")
        transform = load_record(ROOT / "config/axo_transform.json")
        hard, effective, areas = load_work_masks(ROOT, base, original, transform)
        entries = []
        for region, mask in areas.items():
            pixels = np.argwhere(np.asarray(mask) == 255)
            y, x = pixels[len(pixels) // 2]
            self.asset(region, "temporary.png", (20, 100, 45, 255))
            entries.append({"file": "temporary.png", "region": region,
                            "position_px": [int(x) - 1, int(y)]})
        config = self.assets / "test.json"
        config.write_text(json.dumps({"view": "axo", "canvas_size": [1920, 1080], "assets": entries}))
        output = self.assets / "composed.png"
        cmd = [sys.executable, "-B", str(ROOT / "scripts/compose_landscape_assets.py"),
               "--config", str(config), "--asset-root", str(self.assets), "-o", str(output)]
        run = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        with Image.open(output) as merged:
            self.assertEqual(merged.size, (1920, 1080))
            changed = np.any(np.asarray(merged) != np.asarray(base), axis=2)
        self.assertFalse(np.any(changed & (np.asarray(effective) == 0)))
        self.assertFalse(np.any(changed & (np.asarray(hard) == 255)))
        for region in areas.values():
            self.assertTrue(np.any(changed & (np.asarray(region) == 255)))
        saved = output.read_bytes()
        run = subprocess.run(cmd, capture_output=True, text=True)
        self.assertNotEqual(run.returncode, 0)
        self.assertEqual(output.read_bytes(), saved)
