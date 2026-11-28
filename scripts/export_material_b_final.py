"""Render approved B materials within directly rasterized 4K masks."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter

from canvas_transform import apply_canvas, load_record, require_source
from export_accepted_4k import FINAL, WORK, pinned, scale_mask
from export_course_views import RELEASE, raster, read_json
from export_material_b import PALETTE, TRIAL
from make_protection_mask import make_canvas_mask
from protection_io import open_png
from verify_landscape_batch import fingerprint, load_mask, rgba_audit

OUT = Path("outputs/final/material_b_final")
CONFIG = Path("config/material_b_final/source_geometry.json")


def draw_mask(size, polygons=(), lines=(), width=1):
    layer = Image.new("L", size)
    pen = ImageDraw.Draw(layer)
    for polygon in polygons:
        pen.polygon([tuple(p) for p in polygon], fill=255)
    for line in lines:
        pen.line([tuple(p) for p in line], fill=255, width=width, joint="curve")
    return layer


def ps_geometry(name, row, coordinates, concept):
    source_path = pinned(row["source"])
    source = open_png(source_path)
    transform = load_record(pinned(row["transform"]))
    require_source(transform, source_path, source)
    def direct(mask):
        return np.asarray(apply_canvas(mask, transform, "final", mask=True)) == 255
    def draw(polys=(), lines=(), width=1):
        return draw_mask(source.size, polys, lines, width)
    ref = np.array(source.convert("RGBA"))
    x0,y0,x1,y1 = row["screenshot_ui_xyxy_exclusive"]
    ref[y0:y1,x0:x1] = row["background_fill_rgba"]
    clean = np.asarray(apply_canvas(Image.fromarray(ref), transform,"final"))
    if name=="plan":
        parts = [direct(draw([p])) for p in coordinates["plan_buildings"]]
        roads_src = draw(coordinates["roads"])
        roads = direct(roads_src)
        boundary = direct(draw(lines=coordinates["perimeter"],width=8))
        circulation = direct(Image.fromarray(binary_dilation(np.asarray(roads_src)>0,iterations=6).astype("uint8")*255))
        circulation |= direct(draw(lines=coordinates["reference_corridor"],width=12))
        ground = np.zeros_like(roads)
    else:
        section = coordinates["sections"][name]
        parts = [direct(draw([section["bounds"]]))]
        ground = direct(draw(lines=[section["line"]],width=9))
        roads = np.zeros_like(ground)
        boundary = circulation = ground
    inherited = {k:scale_mask(load_mask(v,WORK)) for k,v in row["masks"].items()
                 if k in ("roads","boundary","ground_datum","circulation_hold","building","reference_lines")}
    building = np.logical_or.reduce(parts)
    route = roads | boundary | circulation | ground | inherited["roads"] | inherited["boundary"] | inherited["ground_datum"]
    route |= inherited["circulation_hold"] & ~inherited["building"]
    line_reference = inherited["reference_lines"]
    plants = scale_mask(load_mask(concept["concept_scope"],WORK))
    return clean, parts, route, line_reference, plants, ground, building, inherited["building"]


def auxiliary_chroma(image):
    """Recognize only red, purple and cyan, including soft RGB fringes."""
    r,g,b = image[:,:,:3].astype(np.int16).transpose((2,0,1))
    red = (r-g>=8)&(r-b>=8)&(abs(g-b)<=np.maximum(8,(r-g)//3))
    purple = (b-g>=8)&(r-g>=5)&(b>=r-12)
    cyan = (g-r>=8)&(b-r>=8)&(abs(g-b)<=np.maximum(8,(g-r)//3))
    return red|purple|cyan


def render(base, clean, parts, routes, references, plants, ground, building, old_building, axo=False):
    contour = (building|old_building) & ~(distance_transform_edt(building)>=4)
    # Independently authorized chroma edits must originate in the raw line
    # evidence and match the final pixel hue. Protected line geometry stays put.
    evidence = auxiliary_chroma(clean)
    line = binary_dilation(evidence,iterations=2) & auxiliary_chroma(base) & ~plants & (references | evidence)
    hard = routes | references | plants | contour | binary_dilation(line,iterations=1)
    rng = np.random.default_rng(20261128)
    noise = rng.standard_normal(building.shape).astype(np.float32)
    texture = .8*noise + 12*gaussian_filter(noise,4.8) + 34*gaussian_filter(noise,18)
    result = base.copy()
    surface = np.zeros(building.shape,bool)
    rgb = base[:,:,:3]
    neutral = (np.ptp(clean[:,:,:3],axis=2)<13) & (np.ptp(rgb,axis=2)<13)
    neutral &= (rgb.mean(axis=2)>80) & (base[:,:,3]==255)
    groups = [parts[0]] if len(parts)==1 else [np.logical_or.reduce(parts[i::3]) for i in range(3)]
    for i, part in enumerate(groups):
        distance = distance_transform_edt(part)
        use = (distance>=4)&~hard&neutral
        colors = rgb[use].astype(np.float32)
        palette = PALETTE[i] if axo or len(groups)>1 else PALETTE[2-np.digitize(colors.mean(axis=1),[182,235])]
        strength = np.clip((distance[use]-2)/6,0,1)[:,None]
        shade = colors*(palette/255)+texture[use,None]
        result[use,:3] = np.rint(np.clip(colors+(shade-colors)*strength,0,255)).astype(np.uint8)
        surface |= use
    material_only = result.copy()
    result[hard] = base[hard]
    # Preserve line positions and local tonal edges. On plain ground only,
    # take the local neutral background brightness to erase the overlay.
    channels = base[line,:3].astype(np.float32)
    luminance = np.rint(channels @ np.array([.2126,.7152,.0722])).astype(np.uint8)
    preserve_edge = (contour|ground|building)[line]
    outside = line & ~(contour|ground|building)
    if outside.any():
        available = ~binary_dilation(line,iterations=1) & ~building & ~plants & (np.ptp(rgb,axis=2)<8)
        distance, nearest = distance_transform_edt(~available,return_indices=True)
        iy,ix = nearest[:,outside]
        position = np.flatnonzero(~preserve_edge)
        close = distance[outside] <= 9
        luminance[position[close]] = np.rint(rgb[iy[close],ix[close]].mean(axis=1)).astype(np.uint8)
    result[line,:3] = luminance[:,None]
    material_changed, material_checks = rgba_audit(base,material_only,surface,{"complete_geometry_guard":hard})
    line_changed, line_checks = rgba_audit(material_only,result,line,{"outside_line_permission":~line})
    _, final_checks = rgba_audit(base,result,surface|line,{
        "geometry_outside_auxiliary_permission":(routes|references|contour)&~line,
        "existing_landscape_layers":plants,"ground_outside_auxiliary_permission":ground&~line})
    if np.any(result[:,:,3]!=base[:,:,3]) or not material_changed or (surface & line).any():
        raise ValueError("Invalid material permissions, empty material or Alpha changed")
    return result, {"geometry_guard":hard,"material_authorized":surface,"auxiliary_line_authorized":line,
                    "ground_datum":ground},dict(material_changed=material_changed,line_changed=line_changed,
                    line_pixels_kept_as_neutral_edge=int(preserve_edge.sum()),alpha_changes=0,
                    material_checks=material_checks,line_checks=line_checks,final_checks=final_checks)


def run(verify):
    release = read_json(RELEASE)
    ps = read_json(pinned(release["ps03"]))
    original = read_json(pinned(release["protection_manifest"]))
    old = read_json(Path("records/course_release_01_pixels.json"))
    coords = read_json(CONFIG)
    axo = read_json(Path("config/axo_release_01/accepted_scene.json"))
    trial = read_json(TRIAL/"pixel_review.json")
    pinned({"path":TRIAL/"axo_b_warm_light_material_preview.png","sha256":trial["output_sha256"]})
    if any(trial["guard_differences"].values()):
        raise ValueError("B trial did not pass")
    pending = {}
    for name in ("axo",*release["references"]):
        if name=="axo":
            from export_accepted_4k import rendering
            canonical, _, _, clean, geometry, _, categories, _, _ = rendering(axo)
            base = raster(ps["g05_final"],FINAL)
            if not np.array_equal(base,canonical):
                raise ValueError("AXO base failed original geometry replay")
            source = open_png(pinned(axo["source"]))
            transform = load_record(pinned(axo["transform"]))
            regions = read_json(pinned(axo["regions"]))
            parts = [np.asarray(make_canvas_mask(source,{**regions,"regions":[r]},transform,"final"))==255
                     for r in regions["regions"] if r["category"]=="buildings"]
            building = categories["buildings"]
            routes = np.logical_or.reduce([mask for k,mask in categories.items() if k!="buildings"])
            for key in ("circulation","additional_circulation","west_and_primary_hold"):
                routes |= scale_mask(load_mask(axo["locks"][key],WORK))
            refs = scale_mask(load_mask(axo["locks"]["reference_lines"],WORK))
            plants = scale_mask(load_mask(axo["work_delta"],WORK))
            ground = np.zeros_like(building)
            data = (clean,parts,routes,refs,plants,ground,building,building)
        else:
            base = raster(old["views"][name+"_art"],FINAL)
            data = ps_geometry(name,original["reports"][name],coords,ps["art"][name])
        pending[name] = render(base,*data,axo=name=="axo")
    if not verify:
        OUT.mkdir()
    report = {"size":list(FINAL),"mode":"RGBA","format":"PNG","native_4k_render":False,
              "method":"Direct 4K material and chroma masks over prior accepted 2x art; no full-frame resampling of material edits.",
              "geometry_config_sha256":fingerprint(CONFIG),"views":{}}
    for name,(image,masks,stats) in pending.items():
        pairs = {f"{name}_b_3840x2160.png":image}
        pairs.update({f"{name}_{key}.png":mask.astype("uint8")*255 for key,mask in masks.items()})
        stats["files"] = {}
        for name_png, pixels in pairs.items():
            path = OUT/name_png
            if not verify:
                with path.open("xb") as f:
                    Image.fromarray(pixels).save(f,format="PNG")
            with Image.open(path) as png:
                png.verify()
            with Image.open(path) as png:
                if png.format!="PNG" or png.size!=FINAL or not np.array_equal(np.asarray(png),pixels):
                    raise ValueError(path)
            stats["files"][name_png] = {"sha256":fingerprint(path),"bytes":path.stat().st_size}
        report["views"][name] = stats
    report_path = OUT/"audit.json"
    if verify:
        if read_json(report_path)!=report:
            raise ValueError("Replay audit mismatch")
    else:
        with report_path.open("x") as f:
            json.dump(report,f,indent=2)
    print({k:(v["material_changed"],v["line_changed"]) for k,v in report["views"].items()})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only",action="store_true")
    run(parser.parse_args().verify_only)
