"""Produce the G-05 course AXO candidate from independently approved layer masks."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.ndimage import distance_transform_edt, gaussian_filter

from landscape_finish_layers import alpha_part, approved_union, composite_checked, projection_passes
from verify_landscape_batch import fingerprint, load_mask, read_verified_png, rgba_audit

SIZE = 1920, 1080
SHAPE = SIZE[::-1]
SCENE = Path("outputs/previews/axo_v25")
ASSETS = Path("outputs/assets/axo")
CONFIGS = Path("config")


def get_config(path):
    return json.loads(path.read_text(encoding="utf8"))


def save_png(path, image):
    with path.open("xb") as stream:
        image.save(stream, format="PNG")


def write_json(path, value):
    with path.open("x", encoding="utf8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)


def mask(record):
    return load_mask(record, SIZE)


def masks(records):
    return {name: mask(record) for name, record in records.items()}


def count(items):
    return int(np.count_nonzero(items))


def empty_mask():
    return np.zeros(SHAPE, dtype=bool)


def source_rgba(path, expected, cache):
    if path not in cache:
        if fingerprint(path) != expected:
            raise ValueError(f"Asset fingerprint mismatch: {path}")
        with Image.open(path) as opened:
            if opened.mode != "RGBA" or opened.format != "PNG":
                raise ValueError(f"Missing verified RGBA asset: {path}")
            alpha = opened.getchannel("A")
            box = alpha.getbbox()
            if box is None or alpha.getextrema()[0] != 0:
                raise ValueError(f"Missing full isolated Alpha: {path}")
            cache[path] = opened.crop(box)
    return cache[path]


def match_tile(image, w, h, mirror=False):
    fitted = image.resize((w, h), Image.Resampling.LANCZOS)
    return ImageOps.mirror(fitted) if mirror else fitted


def plant_tone(image, green_bias, contrast, strengths=(.98, 1.02, .97)):
    """Adjust only botanical RGB. Every nonzero Alpha sample is preserved."""
    arr = np.array(image)
    rgb = arr[:, :, :3].astype(np.float32)
    gray = rgb @ np.array([.29, .56, .15], dtype=np.float32)
    new_rgb = gray[:, :, None] + (rgb - gray[:, :, None]) * green_bias
    new_rgb = (new_rgb - 112) * contrast + 112
    new_rgb *= np.array(strengths, dtype=np.float32)
    arr[:, :, :3] = np.clip(np.rint(new_rgb), 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def contact_shadow(params):
    sx, sy = params["sigma_xy"]
    dx, dy = params["center_offset"]
    radius = int(np.ceil(max(sx, sy) * 3.2 + 2))
    yy, xx = np.indices((2 * radius + 1,) * 2)
    xx, yy = xx - radius, yy - radius
    angle = np.deg2rad(params["angle_deg"])
    along = xx * np.cos(angle) + yy * np.sin(angle)
    across = -xx * np.sin(angle) + yy * np.cos(angle)
    opacity = np.rint(39 * np.exp(-.5 * ((along / sx) ** 2 + (across / sy) ** 2))).astype(np.uint8)
    shade = Image.new("RGBA", opacity.shape[::-1], (54, 59, 41, 0))
    shade.putalpha(Image.fromarray(opacity))
    return shade, (dx - radius, dy - radius)


def test_tree(image, xy, anchor, ratio, shadow, shadow_xy, permissions):
    body = np.asarray(image.getchannel("A")) > 0
    crown = body.copy()
    crown[round(image.height * ratio):] = False
    trunk = body & ~crown
    if not crown.any() or not trunk.any():
        return False
    parts = dict(body=(body, xy), crown=(crown, xy), trunk=(trunk, xy),
                 anchor=(np.ones((1, 1), dtype=bool), anchor), shadow=alpha_part(shadow, shadow_xy))
    return projection_passes(parts, permissions)


def arrange_trees(rows, permissions, alternate_sources, pinned, cache):
    """Try intact crown, trunk and shadow combinations; retain a verified source."""
    accepted, decisions = [], []
    full_crowns = empty_mask()
    alternatives = [(1., False), (.94, False), (1.03, False), (1., True), (1.03, True)]
    # The individually verified E-corridor tree remains optional if a
    # concept crown already occupies the same visual foreground.
    for row in rows:
        root = tuple(row["anchor"])
        ax, ay = root
        src = Path(row["source"])
        if pinned[src] != row["source_sha256"]:
            raise ValueError(f"Registered tree was changed: {src}")
        width, height = row["size_px"]
        relative_x, relative_y = row["tree_offset"]
        shadow, (ox, oy) = contact_shadow(row["shadow"])
        shadow_xy = ax + ox, ay + oy
        selected = []
        tried = 0
        scene_order = [src] + [p for p in alternate_sources if p != src]
        for proposed in scene_order:
            normalized = source_rgba(proposed, pinned[proposed], cache)
            ratio = .67 if "upright_japanese_maple" in proposed.name else .77
            picked = False
            for scale, reflect in alternatives:
                original = proposed == src and scale == 1. and not reflect
                variant_height = round(height * scale)
                variant_width = width if original else round(normalized.width * variant_height / normalized.height)
                mirror = row["mirror"] ^ reflect
                image = match_tile(normalized, variant_width, variant_height, mirror)
                if original:
                    xy = ax + relative_x, ay + relative_y
                else:
                    visible = np.asarray(image.getchannel("A")) > 0
                    base_row = int(np.flatnonzero(visible.any(axis=1))[-1])
                    base_column = round(np.flatnonzero(visible[base_row]).mean())
                    xy = ax - base_column, ay - base_row
                tried += 1
                if not test_tree(image, xy, root, ratio, shadow, shadow_xy, permissions):
                    continue
                local_alpha = np.asarray(image.getchannel("A")) > 0
                x, y = xy
                footprint_seen = full_crowns[y:y + image.height, x:x + image.width]
                if np.any(footprint_seen & local_alpha):
                    continue
                # The approved form carries preference at an existing
                # anchor. A replacement is considered if that form fails.
                selected = [proposed, image, xy, mirror]
                picked = True
                break
            if picked:
                break
        if not selected:
            decisions.append(dict(zone=row["zone"], anchor=root, alternatives_tried=tried,
                                  status="skipped_full_alpha_or_overlap"))
            continue
        source, image, xy, mirror = selected
        x, y = xy
        full_crowns[y:y + image.height, x:x + image.width] |= np.asarray(image.getchannel("A")) > 0
        palette = {"A": (1.00, 1.01, .97), "C": (.94, 1.01, .94), "E": (.97, 1.02, .95)}
        tone = plant_tone(image, .84, 1.10, palette.get(row["zone"], (.98, 1., .97)))
        decisions.append(dict(zone=row["zone"], anchor=root, alternatives_tried=tried, status="accepted",
                              source=str(source), source_sha256=pinned[source], xy=xy, size_px=tone.size,
                              mirror=mirror, shadow_xy=shadow_xy, shadow_parameters=row["shadow"]))
        accepted.append((root, tone, xy, shadow, shadow_xy))
    return accepted, decisions


def material(layer, region, palette, base, random, stone=False):
    """Grade only a granted surface using continuous material variation."""
    if not region.any():
        return
    grain = random.standard_normal(SHAPE).astype(np.float32)
    mids = gaussian_filter(grain, 1.2)
    mottles = gaussian_filter(grain, 3.9)
    grad = np.clip(.50 + mids * .45 + mottles * 4.5, .06, .98)
    base_luma = base[:, :, :3].mean(axis=2)
    relight = (base_luma - 154) * (.39 if stone else .26)
    fine = grain * (5.3 if stone else 3.0) + mids * (5.0 if stone else 8.8)
    d = distance_transform_edt(region)
    falloff = np.clip((d - .15) / (1.9 if stone else 2.4), 0, 1)
    maximum = .83 if stone else .9
    alpha = np.where(region, np.rint(maximum * falloff * 255), 0).astype(np.uint8)
    rgb = [np.clip(v + (w - v) * grad + relight + fine, 0, 255).astype(np.uint8)
           for v, w in zip(*palette)]
    layer.alpha_composite(Image.fromarray(np.dstack([*rgb, alpha])))


def plant_groups(zone_beds, layer, assets, cache, pins, trees):
    species = [
        (assets / "f04_01/imagegen_woodland_drift.png", (50, 40, 32, 25)),
        (assets / "e03/P05_groundcover_02.png", (36, 30, 24, 18)),
        (assets / "e03/P05_groundcover_01_edge_cleanup.png", (35, 28, 21, 16)),
        (assets / "e01/S01_01.png", (26, 22, 17, 14)),
        (assets / "e01/S01_02.png", (26, 21, 16, 14)),
    ]
    library = []
    for path, sizes in species:
        rgba = source_rgba(path, pins[path], cache)
        for width in sizes:
            height = round(width * rgba.height / rgba.width)
            for mirror in (False, True):
                fitted = match_tile(rgba, width, height, mirror)
                dy, dx = np.nonzero(np.asarray(fitted.getchannel("A")))
                library.append((path, fitted, dx - width // 2, dy - height // 2, mirror))
    placement_records, placements = [], []
    for zone, bed in zone_beds.items():
        local = np.random.default_rng(1527 + ord(zone))
        y, x = np.nonzero(bed)
        thickness = distance_transform_edt(bed)
        glow = np.zeros(len(y))
        for ax, ay in trees.get(zone, []):
            glow += np.exp(-((x - ax) ** 2 + (y - ay) ** 2) / 206.)
        # Emphasize the grove understory, varying density along the strips.
        scores = thickness[y, x] + 2.7 * glow + local.uniform(0, 2.4, len(y))
        count_limit = min(24, max(2, round(count(bed) / 210)))
        accepted = []
        made = Counter()
        for entry in np.argsort(scores)[::-1]:
            if len(accepted) >= count_limit:
                break
            px, py = int(x[entry]), int(y[entry])
            if any((px - a) ** 2 + (py - b) ** 2 < 9 ** 2 for a, b in accepted):
                continue
            jitter = local.uniform(0, 7, len(library))
            order = sorted(range(len(library)), key=lambda i: made[library[i][0]] * 5 - library[i][1].width * .32 + jitter[i])
            for idx in order:
                path, tile, dx, dy, mirror = library[idx]
                xs, ys = px + dx, py + dy
                if (xs.min() < 0 or ys.min() < 0 or xs.max() >= SIZE[0] or ys.max() >= SIZE[1] or not bed[ys, xs].all()):
                    continue
                xy = px - tile.width // 2, py - tile.height // 2
                factors = (float(local.uniform(.96, 1.01)), float(local.uniform(.99, 1.04)), float(local.uniform(.92, .99)))
                artwork = plant_tone(tile, .80, 1.12, factors)
                placements.append((artwork, xy, bed))
                placement_records.append(dict(zone=zone, file=str(path), sha256=pins[path], xy=xy,
                                              size_px=tile.size, mirror=mirror, color_factors=factors))
                made[path] += 1
                accepted.append((px, py))
                break
    for artwork, xy, bed in sorted(placements, key=lambda item: item[1][1] + item[0].height):
        composite_checked(layer, "low_plant", artwork, xy, bed)
    return placement_records


def comparison(path, old, new):
    bg = Image.new("RGBA", SIZE, "#f5f7f1")
    draw = ImageDraw.Draw(bg)
    system = Path("/usr/share/fonts/opentype/noto")

    def caption(xy, value, size, bold=False, fill="#273a31"):
        name = "NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc"
        draw.text(xy, value, font=ImageFont.truetype(str(system / name), size, index=2), fill=fill)

    caption((42, 26), "G-05  AXO 全场景观 · 前后对比", 42, True)
    caption((44, 89), "同一底图与轴测机位  /  左为 G-04 阶段候选，右为 G-05 课程效果图", 22, fill="#526559")
    crop = (397, 108, 1540, 1009)
    for x, img, name in ((42, old, "G-04  阶段候选"), (970, new, "G-05  集中授权后效果")):
        draw.rounded_rectangle((x - 1, 149, x + 901, 942), radius=12, fill="white", outline="#d5ded3")
        caption((x + 17, 162), name, 27, True)
        view = img.crop(crop)
        view.thumbnail((900, 710), Image.Resampling.LANCZOS)
        bg.alpha_composite(view, (x, 208))
    caption((44, 979), "儿童庭院与雨水花园形成乔木重心，连续灌草衔接东廊；西侧权属待核和主通行区保留。", 23, fill="#526559")
    save_png(path, bg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="01", help="Unused two-digit output version")
    parser.add_argument("--audit-only", action="store_true", help="Rebuild and compare against the saved version")
    args = parser.parse_args()
    if len(args.version) != 2 or not args.version.isdecimal():
        parser.error("version must have exactly two digits")
    history = {p: fingerprint(p) for root in ("inputs", "outputs", "config", "records", "scripts", ".agents", "tests")
               for p in Path(root).rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    cfg1 = CONFIGS / "axo_v25_g01_01/g01_consolidated_authorization.json"
    cfg2 = CONFIGS / "axo_v25_g02_01/g02_consolidated_authorization.json"
    cfg3 = CONFIGS / "axo_v25_g03_01/g03_execution_and_audit.json"
    cfg4 = CONFIGS / "axo_v25_g04_01/g04_concept_and_execution_audit.json"
    g1, g2, g3, g4 = [get_config(p) for p in (cfg1, cfg2, cfg3, cfg4)]
    if history[cfg1] != g2["g01_manifest_sha256"] or history[cfg2] != g3["g02_approval"]["sha256"]:
        raise ValueError("Earlier authorization references differ")
    for name, digest in g4["previews"].items():
        if history[SCENE / "deepening_g04_01" / name] != digest:
            raise ValueError(f"G-04 preview differs: {name}")
    a, b, c, d = [masks(g[key]) for g, key in ((g1, "layers"), (g2, "layers"), (g3, "masks"), (g4, "masks"))]
    base = read_verified_png(g3["source"], g3["source_sha256"], "RGBA", SIZE)
    if g3["source"] != g4["original_f06"]:
        raise ValueError("G-04 and G-05 need the same F-06 reference")
    hard = a["absolute_protection"]
    tier2 = a["level2_conditional"]
    if not np.array_equal(hard, mask(g2["inherited_absolute"])) or not np.array_equal(tier2, mask(g2["inherited_level2"])):
        raise ValueError("Inherited protection differs")
    fixed = dict(absolute=hard, circulation=a["circulation_protection"] | b["additional_circulation_reserve"],
                 reference_lines=a["protected_reference_lines"], pending_west_main=d["unchanged_west_and_main_corridor"],
                 pending_site_use=c["explicit_pending"], f07_locked=a["prior_f07_candidate_reference"])
    blocked = np.logical_or.reduce(list(fixed.values()))
    newly_approved = dict(plant=d["review_ground_use"], projection=d["review_added_projection"],
                          tier2_projection=d["review_added_tier2"], paving=d["review_paving_use"])
    expected = {"plant": 9344, "projection": 2858, "tier2_projection": 290, "paving": 362}
    if {key: count(m) for key, m in newly_approved.items()} != expected:
        raise ValueError("G-04 collective approval counts differ")
    explicit_projection = d["review_add_crown"] | d["review_add_trunk_body"] | d["review_add_trunk_anchors"] | d["review_add_shadow"]
    if not np.array_equal(explicit_projection, newly_approved["projection"]):
        raise ValueError("Projection union differs from the individual approved masks")
    # Tier 2 protects ground. Its only visible exceptions are the two
    # originally documented layers and the new, role-specific mask slices.
    crown_2 = (b["tier2_crown_request"] | (newly_approved["tier2_projection"] & d["concept_tree_crown"])) & tier2
    shadow_2 = (b["tier2_shadow_request"] | (newly_approved["tier2_projection"] & d["concept_tree_shadow"])) & tier2
    surfaces = (d["executable_ground"] | newly_approved["plant"]) & ~tier2 & ~blocked
    paving = newly_approved["paving"] & ~tier2 & ~blocked
    apply_crown = (b["full_crown_projection_candidate"] | d["review_add_crown"]) & (~tier2 | crown_2) & ~blocked
    apply_trunk = (b["trunk_projection_candidate"] | d["review_add_trunk_body"]) & ~tier2 & ~blocked
    tree_permits = dict(
        crown=apply_crown, trunk=apply_trunk, body=apply_crown | apply_trunk,
        anchor=(b["trunk_anchors_candidate"] | d["review_add_trunk_anchors"]) & ~tier2 & ~blocked,
        shadow=(b["contact_shadow_candidate"] | d["review_add_shadow"]) & (~tier2 | shadow_2) & ~blocked,
    )
    permissions = approved_union({"plant": surfaces, "paving": paving, "tree": tree_permits["body"],
                                  "shadow": tree_permits["shadow"]}, blocked)
    reserves = dict(**fixed, tier2_not_granted=tier2 & ~(crown_2 | shadow_2))
    if (surfaces & paving).any():
        raise ValueError("Paving and planting overlap")
    zone_beds = {z: mask(row["masks"]["ground_candidate"]) & surfaces for z, row in g2["zones"].items()}
    if not np.array_equal(np.logical_or.reduce(list(zone_beds.values())), surfaces):
        raise ValueError("One or more planting pixels lack a registered zone")

    cache = {}
    registered_alternates = [Path(row["path"]) for row in g4["render_asset_plate"]["derived_pngs"]]
    for meta in g4["render_asset_plate"]["derived_pngs"]:
        if history[Path(meta["path"])] != meta["sha256"]:
            raise ValueError("ImageGen source was changed")
    # Try original concept grove in sequence, then the prior E-corridor
    # approval as an independent full projection rather than duplicating it.
    rows = g4["concept"]["trees"] + g4["actual"]["trees"]
    trees, tree_log = arrange_trees(rows, tree_permits, registered_alternates, history, cache)
    priorities = {}
    for decision in tree_log:
        if decision["status"] == "accepted":
            priorities.setdefault(decision["zone"], []).append(decision["anchor"])
    layer = Image.new("RGBA", SIZE)
    palettes = {
        "A": ((98, 119, 70), (145, 155, 102)),
        "B": ((115, 129, 76), (152, 153, 110)),
        "C": ((88, 110, 64), (145, 158, 103)),
        "D": ((109, 126, 76), (149, 154, 111)),
        "E": ((100, 116, 66), (138, 152, 96)),
    }
    random = np.random.default_rng(2026112705)
    for zone, colors in palettes.items():
        material(layer, zone_beds[zone], colors, base, random)
    material(layer, paving, ((143, 132, 114), (191, 176, 154)), base, random, stone=True)
    plants = plant_groups({z: bed for z, bed in zone_beds.items() if bed.any()}, layer, ASSETS, cache, history, priorities)
    occupied_shadows = empty_mask()
    occupied_trees = empty_mask()
    for root, tree, xy, shadow, shadow_xy in sorted(trees, key=lambda entry: entry[0][1]):
        occupied_shadows |= composite_checked(layer, "shadow", shadow, shadow_xy, tree_permits["shadow"])
    for root, tree, xy, shadow, shadow_xy in sorted(trees, key=lambda entry: entry[0][1]):
        occupied_trees |= composite_checked(layer, "tree", tree, xy, tree_permits["body"])
    rendered = Image.alpha_composite(Image.fromarray(base), layer)
    result = np.array(rendered)
    pixel_count, proof = rgba_audit(base, result, permissions, reserves)
    if not pixel_count or not trees:
        raise ValueError("Expected a course rendering with real landscape changes")
    previous_file = SCENE / "deepening_g04_01/g04_axo_executable_candidate.png"
    before = read_verified_png(previous_file, g4["previews"][previous_file.name], "RGBA", SIZE)
    concept_file = SCENE / "deepening_g04_01/g04_axo_concept.png"
    previous_concept = read_verified_png(concept_file, g4["previews"][concept_file.name], "RGBA", SIZE)
    actual_delta = np.any(base != result, axis=2)
    tier2_visible = count(actual_delta & tier2)
    zone_data = {z: dict(function=g2["zones"][z]["name"], bed_scope_px=count(bed),
                         changed_bed_px=count(actual_delta & bed),
                         trees=sum(1 for row in tree_log if row["zone"] == z and row["status"] == "accepted"),
                         full_alpha_understory=sum(1 for row in plants if row["zone"] == z))
                 for z, bed in zone_beds.items()}
    version = args.version
    output = SCENE / f"deepening_g05_{version}"
    cfg = CONFIGS / f"axo_v25_g05_{version}"
    protect = Path("outputs/protected/axo_v25") / f"deepening_g05_{version}"
    final = output / "g05_axo_course_candidate.png"
    if args.audit_only:
        audit = get_config(cfg / "g05_assembly_and_visual_review.json")
        restored = read_verified_png(final, audit["visuals"][final.name], "RGBA", SIZE)
        if not np.array_equal(restored, result):
            raise ValueError("Saved candidate differs from deterministic reconstruction")
        if rgba_audit(base, restored, permissions, reserves) != (pixel_count, proof):
            raise ValueError("Rebuilt candidate failed protection audit")
        print(f"PASS: {SIZE[0]}x{SIZE[1]} RGBA, {pixel_count} changed pixels, {len(trees)} trees")
        return
    for folder in (output, cfg, protect):
        if folder.exists():
            raise FileExistsError(folder)
    for folder in (output, cfg, protect):
        folder.mkdir(exist_ok=False)

    save_png(final, rendered)
    save_png(output / "g05_landscape_layer.png", layer)
    comparison(output / "g05_full_comparison.png", Image.fromarray(before), rendered)
    records = {}
    for name, layer_mask in dict(authorized_total=permissions, changed_rgba=actual_delta,
                                 plant_beds=surfaces, paving=paving, trees=occupied_trees,
                                 shadows=occupied_shadows, tier2_used=actual_delta & tier2,
                                 retained=blocked).items():
        path = protect / f"{name}.png"
        save_png(path, Image.fromarray(layer_mask.astype(np.uint8) * 255))
        record = dict(path=str(path), sha256=fingerprint(path), area_px=count(layer_mask))
        if not np.array_equal(mask(record), layer_mask):
            raise ValueError(f"Saved mask differs: {path}")
        records[name] = record

    restored = read_verified_png(final, fingerprint(final), "RGBA", SIZE)
    if rgba_audit(base, restored, permissions, reserves) != (pixel_count, proof):
        raise ValueError("Saved final candidate failed RGBA audit")
    if any(fingerprint(p) != h for p, h in history.items()):
        raise ValueError("A historical file changed")
    manifest = dict(status="awaiting_overall_visual_acceptance", course_visualization_only=True,
                    drawing="AXO", canvas=SIZE, source=g3["source"], source_sha256=g3["source_sha256"],
                    reference_g04_sha256=history[cfg4], collective_approval=expected,
                    masks=records, counts=dict(changed_vs_f06_px=pixel_count,
                    changed_vs_g04_executable_px=count(np.any(before != result, axis=2)),
                    changed_vs_g04_concept_px=count(np.any(previous_concept != result, axis=2)),
                    used_tier2_px=tier2_visible, history_files=len(history), history_changed=0),
                    protection_checks=proof, zones=zone_data, tree_placements=tree_log, plant_groups=plants,
                    visuals={p.name:fingerprint(p) for p in sorted(output.glob("*.png"))})
    write_json(cfg / "g05_assembly_and_visual_review.json", manifest)
    print(json.dumps({"counts":manifest["counts"],"protection":proof,"zones":zone_data,
                      "trees":tree_log,"plant_groups":len(plants),"output":str(final)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
