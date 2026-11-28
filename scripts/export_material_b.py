"""Export the accepted B material direction on fixed, protected course views."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter

from export_accepted_4k import FINAL, WORK, enlarge, pinned, scale_mask
from export_course_views import RELEASE, read_json, raster
from verify_landscape_batch import fingerprint, load_mask, rgba_audit

OUT = Path("outputs/final/material_b_01")
REPORT = Path("records/material_b_01_audit.json")
TRIAL = Path("outputs/previews/axo_v25/material_b_trial_01")
PALETTE = np.array([[249, 245, 236], [245, 237, 224], [237, 232, 224]], dtype=np.float32)


def surface_tint(image, building, hold):
    """Change surface RGB only, with a protected contour and no spatial warp."""
    distance = distance_transform_edt(building)
    rgb = image[:, :, :3].astype(np.float32)
    luma = rgb.mean(axis=2)
    eligible = (distance >= 2) & ~hold & (np.ptp(rgb, axis=2) < 13) & (luma > 80) & (image[:, :, 3] == 255)
    noise = np.random.default_rng(20261128).standard_normal(building.shape).astype(np.float32)
    texture = .8 * noise + 6 * gaussian_filter(noise, 2.4) + 17 * gaussian_filter(noise, 9)
    # Use the original light values to distribute warm whites and warm greys.
    index = np.digitize(luma[eligible], [182, 235])
    strength = np.clip((distance[eligible] - 1) / 3, 0, 1)[:, None]
    colors = rgb[eligible]
    tinted = colors * (PALETTE[2-index] / 255) + texture[eligible, None]
    result = image.copy()
    result[eligible, :3] = np.rint(np.clip(colors + strength * (tinted-colors), 0, 255)).astype(np.uint8)
    return result, eligible


def export_pixels(prior_4k, work, updated, scope, locks):
    if np.any(work[:, :, 3] != updated[:, :, 3]):
        raise ValueError("Work Alpha changed")
    changed, work_checks = rgba_audit(work, updated, scope, locks)
    support = scale_mask(np.any(work != updated, axis=2))
    result = prior_4k.copy()
    result[support, :3] = enlarge(updated)[support, :3]
    final_changed, checks = rgba_audit(prior_4k, result, support,
                                     {name: scale_mask(mask) for name, mask in locks.items()})
    return result, dict(work_changed=changed, work_checks=work_checks, final_changed=final_changed,
                        final_checks=checks, final_alpha_changes=0)


def run(verify):
    release = read_json(RELEASE)
    ps = read_json(pinned(release["ps03"]))
    original = read_json(pinned(release["protection_manifest"]))
    old_report = read_json(Path("records/course_release_01_pixels.json"))
    trial = read_json(TRIAL / "pixel_review.json")
    if trial["alpha_changes"] or any(trial["guard_differences"].values()):
        raise ValueError("AXO trial protection did not pass")
    axo = raster(trial["source"])
    axo_b = raster({"path": TRIAL / "axo_b_warm_light_material_preview.png", "sha256": trial["output_sha256"]})
    delta = np.any(axo != axo_b, axis=2)
    if int(delta.sum()) != trial["pixels_changed"]:
        raise ValueError("AXO trial delta differs from accepted record")
    from export_accepted_4k import rendering
    axo_release = read_json(Path("config/axo_release_01/accepted_scene.json"))
    axo_ref, _, _, _, geometry, _, categories, _, _ = rendering(axo_release)
    axo_4k = raster(ps["g05_final"], FINAL)
    if not np.array_equal(axo_ref, axo_4k):
        raise ValueError("Original G-05 4K verification failed")
    axo_locks = {k:load_mask(axo_release["locks"][k], WORK)
                 for k in ("circulation","additional_circulation","reference_lines","west_and_primary_hold")}
    rows = [("axo", axo_4k, axo, axo_b, delta, axo_locks)]
    for name in release["references"]:
        record = ps["art"][name]
        work = raster(record["image"])
        masks = {k:load_mask(v, WORK) for k,v in original["reports"][name]["masks"].items()
                 if not k.startswith("candidate_")}
        plant = load_mask(record["concept_scope"], WORK)
        locks = {k:masks[k] for k in ("roads","boundary","reference_lines","ground_datum")}
        locks["circulation"] = masks["circulation_hold"] & ~masks["building"]
        locks["existing_art_layers"] = plant
        locks["building_contour"] = masks["building"] & (distance_transform_edt(masks["building"]) < 2)
        hold = np.logical_or.reduce(list(locks.values()))
        updated, scope = surface_tint(work, masks["building"], hold)
        rows.append((name, raster(old_report["views"][name+"_art"], FINAL), work, updated, scope, locks))

    report = {"method":"2x bicubic scoped to changed work pixels over the existing 4K art; no generative edit",
              "native_4k":False, "format":"RGBA PNG", "size":list(FINAL), "views":{}}
    ready = {}
    for name, before, work, updated, scope, locks in rows:
        image, stats = export_pixels(before, work, updated, scope, locks)
        if not stats["final_changed"]:
            raise ValueError(f"No B material output for {name}")
        if name == "axo":
            changed = np.any(image != before,axis=2)
            from scipy.ndimage import binary_erosion
            hard = (geometry & ~categories["buildings"]) | (categories["buildings"] & ~binary_erosion(categories["buildings"]))
            stats["final_direct_geometry_guard_changes"] = int((hard & changed).sum())
            if stats["final_direct_geometry_guard_changes"]:
                raise ValueError("AXO edits reached a direct 4K geometry boundary")
        ready[name] = (image, stats)
    if not verify:
        OUT.mkdir()
    for name, (image,stats) in ready.items():
        path = OUT/f"{name}_material_b_3840x2160.png"
        if not verify:
            with path.open("xb") as f:
                Image.fromarray(image).save(f,format="PNG")
        with Image.open(path) as decoded:
            decoded.verify()
        file_record = {"path":str(path),"sha256":fingerprint(path),"bytes":path.stat().st_size}
        if not np.array_equal(raster(file_record, FINAL), image):
            raise ValueError(f"PNG replay failed for {name}")
        report["views"][name] = {**file_record,**stats}
    if verify:
        if report != read_json(REPORT):
            raise ValueError("B audit changed")
    else:
        with REPORT.open("x") as f:
            json.dump(report,f,indent=2)
    print("Verified 4 material B images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only",action="store_true")
    run(parser.parse_args().verify_only)
