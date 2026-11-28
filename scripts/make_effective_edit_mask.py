#!/usr/bin/env python3
"""Subtract all AXO hard protection from the approved landscape polygons."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from canvas_transform import apply_canvas, load_record, read_json, require_source, source_digest
from make_protection_mask import make_mask
from protection_io import open_png, save_png


def resolve(base, config, transform, existing_mask):
    if config["view"] != "axo" or transform["view"] != "axo":
        raise ValueError("Expected AXO region and transform records")
    if config["source_sha256"] != transform["source_sha256"]:
        raise ValueError("Region and transform source fingerprints differ")
    regions = config["regions"]
    candidates = config["editable_regions"]
    if {region["name"] for region in candidates} != {"E01", "E02"}:
        raise ValueError("Expected the two approved edit polygons E01 and E02")

    def raster(items):
        return make_mask(base.size, {**config, "regions": items})

    hard_source = raster(regions)
    hard_work = apply_canvas(hard_source, transform, "work", mask=True)
    if existing_mask.size != hard_work.size or existing_mask.tobytes() != hard_work.tobytes():
        raise ValueError("Rebuilt hard-protection mask differs from the existing work mask")

    groups = {}
    for category in ("buildings", "roads", "site_boundary"):
        groups[category] = raster([region for region in regions if region["category"] == category])
    b21 = raster([region for region in regions if region["name"] == "B21"])

    frames = {}
    for stage in ("source", "work"):
        def pixels(mask):
            if stage == "work":
                mask = apply_canvas(mask, transform, "work", mask=True)
            return np.asarray(mask) == 255

        hard = pixels(hard_source)
        classes = {name: pixels(mask) for name, mask in groups.items()}
        building21 = pixels(b21)
        effective = np.zeros_like(hard)
        removed = np.zeros_like(hard)
        areas = {}
        for candidate in candidates:
            original = pixels(raster([candidate]))
            overlap = original & hard
            allowed = original & ~hard
            if not allowed.any():
                raise ValueError(f"{candidate['name']} has no editable pixels after subtraction")
            effective |= allowed
            removed |= overlap
            areas[candidate["name"]] = {
                "original": int(original.sum()),
                "removed": int(overlap.sum()),
                "effective": int(allowed.sum()),
                "B21": int((original & building21).sum()),
                "other_buildings": int((original & classes["buildings"] & ~building21).sum()),
                "roads": int((original & classes["roads"]).sum()),
                "site_boundary": int((original & classes["site_boundary"]).sum()),
            }
        frames[stage] = {
            "areas": areas,
            "effective": effective,
            "removed": removed,
            "classes": classes,
            "b21": building21,
        }
    return frames


def mask_image(bits):
    return Image.fromarray(bits.astype("uint8") * 255)


def preview(base, transform, work):
    image = apply_canvas(base, transform, "work").convert("RGB")
    canvas = Image.new("RGB", (image.width, image.height + 110), "#f3f6fa")
    canvas.paste(image, (0, 110))
    colors = {
        "buildings": "#d32339", "roads": "#e58122", "site_boundary": "#2462cf",
        "effective": "#078a50", "removed": "#8423ad",
    }
    layers = {**work["classes"], "effective": work["effective"], "removed": work["removed"]}
    for name, bits in layers.items():
        overlay = mask_image(bits)
        if name == "buildings":
            overlay = overlay.point(lambda value: value * 115 // 255)
        canvas.paste(colors[name], (0, 110, image.width, canvas.height), overlay)
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.load_default(size=30)
    label = ImageFont.load_default(size=20)
    draw.text((30, 15), "AXO v2.3 | Effective landscape edit mask", font=title, fill="#17243a")
    for x, (key, caption) in zip((30, 340, 625, 950, 1240), (
        ("buildings", "Building hard protection"), ("roads", "Road protection"),
        ("site_boundary", "Outer boundary protection"), ("effective", "Editable pixels"),
        ("removed", "Excluded overlap"),
    )):
        draw.rounded_rectangle((x, 65, x + 20, 85), radius=4, fill=colors[key])
        draw.text((x + 28, 62), caption, font=label, fill="#17243a")
    return canvas


def output_paths(root):
    version = 1
    while True:
        suffix = "" if version == 1 else f"_r{version}"
        paths = (
            root / f"outputs/protected/axo_v23_effective_edit_mask{suffix}.png",
            root / f"outputs/previews/axo_v23_conflict_resolved{suffix}.png",
            root / f"records/AXO_冲突修复记录_v2.3{suffix}.md",
        )
        if not any(path.exists() or path.is_symlink() for path in paths):
            return paths
        version += 1


def report(frames, source_hash, config_hash, mask_path, preview_path):
    lines = [
        "# AXO v2.3 建筑优先冲突修复", "",
        "有效编辑区为原始 E01、E02 扣除全部硬保护像素后的并集。"
        "原始配置与建筑保护蒙版保留。蒙版白色允许编辑，黑色锁定。", "",
        f"- 原图 SHA-256 `{source_hash}`",
        f"- 区域配置 SHA-256 `{config_hash}`",
        f"- 有效编辑蒙版 `{mask_path}`",
        f"- 冲突修复预览 `{preview_path}`", "",
        "| 坐标系 | 区域 | 原始像素 | 扣除像素 | 有效像素 | B21 | 其他建筑 | 道路 | 外围边界 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for stage, label in (("source", "原图"), ("work", "工作画布")):
        for name, area in frames[stage]["areas"].items():
            lines.append(f"| {label} | {name} | " + " | ".join(map(str, area.values())) + " |")
    lines += ["", f"工作画布 B21 硬保护像素为 {int(frames['work']['b21'].sum()):,}。"
              "重建的完整硬保护蒙版与既有蒙版逐像素一致。", "",
              "几何验收将在真实局部编辑以后执行，包括硬保护 RGBA 和人工几何锚点复核。"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    source = root / "inputs/axo_original_rhino.png"
    config_path = root / "config/axo_regions.json"
    transform = load_record(root / "config/axo_transform.json")
    base = open_png(source)
    require_source(transform, source, base)
    config = read_json(config_path)
    existing = open_png(root / "outputs/protected/axo_v23_work_mask.png", mask=True)
    frames = resolve(base, config, transform, existing)
    mask_path, preview_path, record_path = output_paths(root)
    save_png(mask_image(frames["work"]["effective"]), mask_path)
    save_png(preview(base, transform, frames["work"]), preview_path)
    details = report(frames, source_digest(source), source_digest(config_path),
                     mask_path.relative_to(root), preview_path.relative_to(root))
    with record_path.open("x", encoding="utf-8") as file:
        file.write(details)
    print(details)
    print(record_path.relative_to(root))


if __name__ == "__main__":
    main()
