#!/usr/bin/env python3
"""Export an accepted 1920x1080 scene with exact, independently checked 4K protection."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from canvas_transform import CANVASES, apply_canvas, load_record, read_json, require_source
from make_protection_mask import make_canvas_mask
from protection_io import open_png, save_png
from verify_landscape_batch import fingerprint, load_mask, read_verified_png, rgba_audit

WORK, FINAL = CANVASES["work"], CANVASES["final"]


def pinned(record):
    path = Path(record["path"])
    if fingerprint(path) != record["sha256"]:
        raise ValueError(f"Fingerprint mismatch: {path}")
    return path


def scale_mask(mask):
    """Map one work pixel to its exact 2 by 2 block on the final canvas."""
    return np.repeat(np.repeat(mask, 2, axis=0), 2, axis=1)


def enlarge(image):
    return np.asarray(Image.fromarray(image).resize(FINAL, Image.Resampling.BICUBIC))


def rendering(manifest):
    """Derive the exact output plus two independent pixel reference rasters."""
    if manifest["status"] != "visually_accepted":
        raise ValueError("A registered visual acceptance is required before formal export")
    for evidence in manifest.get("evidence", []):
        pinned(evidence)
    original_path = pinned(manifest["source"])
    original = open_png(original_path)
    transform = load_record(pinned(manifest["transform"]))
    require_source(transform, original_path, original)
    if manifest["view"] != transform["view"]:
        raise ValueError("Release view and transform differ")
    regions = read_json(pinned(manifest["regions"]))
    used = manifest["accepted"]
    unchanged = manifest["work_reference"]
    work = read_verified_png(used["path"], used["sha256"], "RGBA", WORK)
    reference = read_verified_png(unchanged["path"], unchanged["sha256"], "RGBA", WORK)
    allowed = load_mask(manifest["work_scope"], WORK)
    changed = load_mask(manifest["work_delta"], WORK)
    geometry_work = np.asarray(make_canvas_mask(original, regions, transform, "work")) == 255
    geometry_reference = np.asarray(apply_canvas(original, transform, "work"))
    for name, raster in (("accepted", work), ("reference", reference)):
        if np.any((raster != geometry_reference)[geometry_work]):
            raise ValueError(f"Work {name} differs from the Rhino geometry reference")
    locks = {k: load_mask(record, WORK) for k, record in manifest["locks"].items()}
    tier = manifest.get("tier2")
    if tier:
        tier2 = load_mask(tier["conditional"], WORK)
        used_tier2 = load_mask(tier["used"], WORK)
        if not np.array_equal(used_tier2, tier2 & changed):
            raise ValueError("Actual changed pixels in tier 2 differ from the approved export ledger")
        locks["tier2_unused"] = tier2 & ~used_tier2
    rgba_audit(reference, work, allowed, {"geometry": geometry_work, **locks})
    if not np.array_equal(np.any(work != reference, axis=2), changed):
        raise ValueError("Accepted work RGBA delta differs from registered mask")

    original_4k = np.asarray(apply_canvas(original, transform, "final"))
    direct_geometry = np.asarray(make_canvas_mask(original, regions, transform, "final")) == 255
    # Keep the original geometry at its canonical final scale, including
    # edge pixels rasterized differently on the two grids.
    geometry = direct_geometry | scale_mask(geometry_work)
    locked_reference = enlarge(reference).copy()
    locked_reference[geometry] = original_4k[geometry]
    active = scale_mask(changed) & ~geometry
    candidate_4k = enlarge(work)
    result = locked_reference.copy()
    result[active] = candidate_4k[active]
    geometry_parts = {}
    for category in sorted({record["category"] for record in regions["regions"]}):
        filtered = {**regions, "regions": [record for record in regions["regions"] if record["category"] == category]}
        native = np.asarray(make_canvas_mask(original, filtered, transform, "final")) == 255
        work_grid = np.asarray(make_canvas_mask(original, filtered, transform, "work")) == 255
        geometry_parts[category] = native | scale_mask(work_grid)
    return result, active, locked_reference, original_4k, geometry, locks, geometry_parts, changed, candidate_4k


def verify(saved, values):
    expected, active, reference, original, geometry, locks, geometry_parts, changed, enlarged = values
    if not np.array_equal(saved, expected):
        raise ValueError("Decoded 4K PNG differs from the deterministic full-frame export")
    changed_4k, checks = rgba_audit(reference, saved, active, {k: scale_mask(v) for k, v in locks.items()})
    geometry_diff = np.any(saved != original, axis=2)
    if np.any(geometry_diff & geometry):
        raise ValueError("Final hard protection differs from the canonical 4K Rhino reference")
    exact_active = int(np.count_nonzero(np.any(saved != enlarged, axis=2) & active))
    if exact_active:
        raise ValueError("Active 4K scene diverges from the accepted upscale")
    return {
        "entire_frame_rgba_matches_reconstruction": True,
        "total_pixels_examined": saved.shape[0] * saved.shape[1],
        "work_changed_px": int(changed.sum()),
        "final_active_mask_px": int(active.sum()),
        "final_changed_vs_locked_reference_px": changed_4k,
        "direct_geometry_priority_edge_px": int(np.count_nonzero(scale_mask(changed) & geometry)),
        "hard_geometry": {"checked_px": int(geometry.sum()), "rgba_changes": 0},
        "geometry_categories": {
            k: {"checked_px": int(m.sum()), "rgba_changes": int(np.count_nonzero(geometry_diff & m))}
            for k, m in geometry_parts.items()
        },
        "protected_rgba_changes": checks,
        "active_vs_accepted_upscale_rgba_changes": exact_active,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--record", required=True, type=Path)
    parser.add_argument("--proof-dir", type=Path, help="Optional NEW directory for final reference masks")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.output.resolve() == args.record.resolve() or args.output.suffix.lower() != ".png":
        parser.error("Use distinct .png and report paths")
    manifest = read_json(args.manifest)
    values = rendering(manifest)
    if args.verify_only:
        recorded = read_json(args.record)
        if recorded["acceptance_manifest_sha256"] != fingerprint(args.manifest):
            raise ValueError("Acceptance manifest differs")
        saved = read_verified_png(args.output, recorded["output_sha256"], "RGBA", FINAL)
        stats = verify(saved, values)
        if recorded["pixel_audit"] != stats:
            raise ValueError("Final audit does not reproduce the archived report")
    else:
        if args.output.exists() or args.record.exists() or (args.proof_dir and args.proof_dir.exists()):
            raise FileExistsError("New output, record and proof paths are required")
        save_png(Image.fromarray(values[0]), args.output)
        digest = fingerprint(args.output)
        saved = read_verified_png(args.output, digest, "RGBA", FINAL)
        stats = verify(saved, values)
        proof = {}
        if args.proof_dir:
            args.proof_dir.mkdir(exist_ok=False)
            for name, pixels in (("hard_geometry", values[4]), ("active_final", values[1])):
                path = args.proof_dir / f"{name}.png"
                save_png(Image.fromarray(pixels.astype(np.uint8) * 255), path)
                proof[name] = {"path": str(path), "sha256": fingerprint(path), "area_px": int(pixels.sum())}
        record = {
            "view": manifest["view"], "status": "released",
            "accepted_source_sha256": manifest["accepted"]["sha256"],
            "acceptance_manifest": str(args.manifest),
            "acceptance_manifest_sha256": fingerprint(args.manifest),
            "work_size": list(WORK), "output_size": list(FINAL), "format": "PNG", "mode": "RGBA",
            "factor": 2, "aspect_ratio": "16:9", "native_4k": False,
            "method": "2x bicubic on the accepted work image; restrict edits to its exact 2x delta; render protected geometry from the original source transform",
            "output_sha256": digest, "bytes": args.output.stat().st_size,
            "pixel_audit": stats, "proof": proof,
        }
        with args.record.open("x", encoding="utf8") as stream:
            json.dump(record, stream, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
