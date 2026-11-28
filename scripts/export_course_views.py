#!/usr/bin/env python3
"""Reconstruct and verify the accepted Plan and Section 4K PNGs."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from export_accepted_4k import FINAL, WORK, enlarge, pinned, scale_mask
from verify_landscape_batch import fingerprint, load_mask, read_verified_png, rgba_audit

RELEASE = Path("config/course_release_01/acceptance.json")
OUT = Path("outputs/final/course_release_01")
REPORT = Path("records/course_release_01_pixels.json")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def raster(record, size=WORK):
    return read_verified_png(pinned(record), record["sha256"], "RGBA", size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    verify = parser.parse_args().verify_only
    release = read_json(RELEASE)
    if release["status"] != "visually_accepted":
        raise ValueError("Final visual acceptance is missing")
    accepted = read_json(pinned(release["ps03"]))
    original_manifest = read_json(pinned(release["protection_manifest"]))
    axo = pinned(accepted["g05_final"])
    raster(accepted["g05_final"], FINAL)
    with Image.open(axo) as image:
        image.verify()
    report = {"acceptance_sha256": fingerprint(RELEASE), "size": list(FINAL),
              "format": "PNG", "mode": "RGBA", "factor": 2, "native_4k": False,
              "method": "Bicubic 2x with exact doubled work-delta support; other pixels use the enlarged clean reference.",
              "axo": {**accepted["g05_final"], "bytes": axo.stat().st_size}, "views": {}}
    for name, reference in release["references"].items():
        base = raster(reference)
        masks = {k: load_mask(v, WORK) for k, v in original_manifest["reports"][name]["masks"].items()
                 if not k.startswith("candidate_")}
        strict = accepted["strict"][name]
        art = accepted["art"][name]
        art_scope = load_mask(art["concept_scope"], WORK)
        overlay = Image.fromarray(base)
        alpha_union = np.zeros(art_scope.shape, dtype=bool)
        if name == "plan":
            layers = [art["concept_visible_layer"]]
            art_locks = masks
        else:
            depth = accepted["art_section_depth"][name]
            layers = [depth[k]["visible"] for k in ("background", "midground", "foreground")]
            for row in depth.values():
                full = raster(row["full"])
                visible = raster(row["visible"])
                keep = visible[:, :, 3] > 0
                if np.any(full[keep] != visible[keep]):
                    raise ValueError(f"Modified source projection for {name}")
            art_locks = {k: masks[k] for k in ("roads", "boundary", "reference_lines", "ground_datum")}
            art_locks["nonbuilding_circulation"] = masks["circulation_hold"] & ~masks["building"]
        for record in layers:
            layer = raster(record)
            alpha_union |= layer[:, :, 3] > 0
            overlay.alpha_composite(Image.fromarray(layer))
        art_pixels = raster(art["image"])
        if not np.array_equal(alpha_union, art_scope) or not np.array_equal(np.asarray(overlay), art_pixels):
            raise ValueError(f"Art layer cannot be reconstructed for {name}")
        delta = np.any(art_pixels != base, axis=2)
        if name != "plan":
            occlusion = load_mask(art["art_building_occlusion"], WORK)
            if not np.array_equal(occlusion, delta & masks["building"]):
                raise ValueError(f"Art occlusion disagrees with acceptance for {name}")
            art_locks["building_outside_concept_occlusion"] = masks["building"] & ~occlusion
        for kind, pixels, scope, locks in (
            ("strict", raster(strict["file"]), load_mask(strict["authorized_scope"], WORK), masks),
            ("art", art_pixels, art_scope, art_locks),
        ):
            work_changes, work_checks = rgba_audit(base, pixels, scope, locks)
            active = scale_mask(np.any(pixels != base, axis=2))
            clean_4k = enlarge(base)
            reconstructed = clean_4k.copy()
            reconstructed[active] = enlarge(pixels)[active]
            path = OUT / f"{name}_{kind}_3840x2160.png"
            if not verify:
                with path.open("xb") as stream:
                    Image.fromarray(reconstructed).save(stream, format="PNG")
            digest = fingerprint(path)
            with Image.open(path) as image:
                image.verify()
            saved = read_verified_png(path, digest, "RGBA", FINAL)
            if not np.array_equal(saved, reconstructed):
                raise ValueError(f"4K reconstruction mismatch: {path}")
            changes, checks = rgba_audit(clean_4k, saved, scale_mask(scope),
                                         {k: scale_mask(v) for k, v in locks.items()})
            report["views"][f"{name}_{kind}"] = {
                "path": str(path), "sha256": digest, "bytes": path.stat().st_size,
                "work_changes": work_changes, "work_protection": work_checks,
                "final_changes": changes, "final_protection": checks,
                "building_visual_changes": int((np.any(saved != clean_4k, axis=2) & scale_mask(masks["building"])).sum()),
                "evidence": "geometry RGBA" if kind == "strict" else "concept layer replay and scope",
            }
    if verify:
        if report != read_json(REPORT):
            raise ValueError("Archived delivery report differs from reconstructed results")
    else:
        with REPORT.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
    print("Verified 7 RGBA PNGs at 3840x2160")


if __name__ == "__main__":
    main()
