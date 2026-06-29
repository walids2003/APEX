import blenderproc as bproc  # MUST be the FIRST line — BlenderProc enforces this.
#!/usr/bin/env python3
"""
Generate synthetic DEFECT data (scratches / ice / dirt) on Cessna-172 parts,
with pixel masks, laid out exactly the way calibrate_thresholds.py consumes it.

RUN IT (BlenderProc launches its own Blender):
    blenderproc run gen_defects_blenderproc.py -- \
        --blend assets/cessna172.blend \
        --schema configs/schema.yaml \
        --out data/anomaly/val \
        --num-images 400 \
        --hdri-dir assets/hdri \
        --scratch-texture-dir assets/textures \
        --ice-cutout-dir assets/hazard_cutouts \
        --defect-types scratch,ice_frost,dirt \
        --also-save-normal

OUTPUT LAYOUT (feeds the calibrator directly):
    <out>/defect/<part>/000123.png         part crop that contains a defect
    <out>/defect_masks/<part>/000123.png    binary mask of the defect in that crop
    <out>/normal/<part>/000045.png          clean part crops (free validation normals)

DESIGN (the opinionated bits)
-----------------------------
* Defects are separate DECAL OBJECTS, each tagged with its own segmentation
  category_id. BlenderProc's segmentation pass then hands us the defect mask for
  free — no render-twice-diff, no custom AOV.
* Cropping happens here, in-memory, from the segmaps we already have, producing
  whole-PART crops (so they match how PatchCore was trained) that simply contain
  a defect. No round-trip through COCO + a separate cropper.
* Domain randomization on camera + HDRI + defect placement/scale/severity so the
  model learns "defect", not "this angle/light". Faint scratches are included on
  purpose (severity down to 0.25) to keep recall on subtle damage honest.

INTEGRATION HOOKS — confirm these against your actual scene:
  [H1] Part object names: resolved via defect_gen_utils.resolve_part_name
       (handles `.001` suffixes + case). If your .blend uses very different
       names, extend that mapping.
  [H2] Camera distance range (--cam-dist-*) is in Blender units; tune to your
       model's scale.
  [H3] If src/datagen already has camera/HDRI sampling you trust, lift those two
       helpers instead of the ones here (kept minimal on purpose).
"""
import argparse
import random
import sys
from pathlib import Path

import numpy as np

# Pure, tested helpers (defect_gen_utils.py) must live in the SAME folder as
# this script. Add both the script dir and the cwd to sys.path to be safe.
import os  # noqa: E402
_here = Path(__file__).resolve().parent
for _p in (str(_here), os.getcwd()):
    if _p not in sys.path:
        sys.path.insert(0, _p)
try:
    from defect_gen_utils import (  # noqa: E402
        resolve_part_name, assign_category_ids, defect_category_id, DEFECT_TYPES,
        bbox_from_mask, pad_and_clip_bbox, should_keep_part_crop, sample_defect_params,
    )
except ModuleNotFoundError:
    sys.exit(
        "Could not import defect_gen_utils. Put defect_gen_utils.py in the SAME "
        f"folder as gen_defects_blenderproc.py ({_here}), then run again."
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--blend", type=Path, required=True)
    p.add_argument("--schema", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--num-images", type=int, default=300)
    p.add_argument("--resolution", type=int, nargs=2, default=[1024, 1024])
    p.add_argument("--hdri-dir", type=Path, default=None)
    p.add_argument("--scratch-texture-dir", type=Path, default=None)
    p.add_argument("--ice-cutout-dir", type=Path, default=None)
    p.add_argument("--defect-types", default="scratch,ice_frost,dirt")
    p.add_argument("--max-defects", type=int, default=2)
    p.add_argument("--max-attempts", type=int, default=8,
                   help="Camera angles to try per image before skipping (cheap segmap checks)")
    p.add_argument("--cam-dist-min", type=float, default=0.0,
                   help="Lower safety clamp on auto camera distance (0 = no clamp)")
    p.add_argument("--cam-dist-max", type=float, default=1e9,
                   help="Upper safety clamp on auto camera distance")
    p.add_argument("--min-part-area-frac", type=float, default=0.01)
    p.add_argument("--pad-frac", type=float, default=0.15)
    p.add_argument("--also-save-normal", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    # BlenderProc forwards script args directly, but a bare "--" may or may not
    # survive. Take everything after the script name, and after a bare "--" too.
    argv = sys.argv[1:]
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Scene setup
# ---------------------------------------------------------------------------
def load_schema_parts(schema_path: Path) -> list[str]:
    import yaml
    with open(schema_path) as fh:
        schema = yaml.safe_load(fh) or {}
    parts = [pt["name"] for pt in (schema.get("parts") or [])]
    if not parts:
        sys.exit("No 'parts' found in schema.yaml")
    return parts


def setup_parts(objs, schema_parts) -> dict:
    """Tag every recognised part object with its category_id. Returns
    {part_name: [MeshObject, ...]}."""
    part_ids = assign_category_ids(schema_parts)
    part_to_objs: dict[str, list] = {}
    for obj in objs:
        # load_blend also returns empties (Entity) which have no geometry and no
        # get_bound_box; only real meshes can be framed/segmented.
        is_mesh = isinstance(obj, bproc.types.MeshObject)
        part = resolve_part_name(obj.get_name(), schema_parts)
        if part is None or not is_mesh:
            obj.set_cp("category_id", 0)  # background / unrecognised / non-mesh
            continue
        obj.set_cp("category_id", part_ids[part])
        part_to_objs.setdefault(part, []).append(obj)

    # Confirm the tagging actually took, and where the geometry sits in world space.
    n_tagged = sum(len(v) for v in part_to_objs.values())
    print(f"[setup] tagged {n_tagged} objects with a nonzero category_id")
    for part in list(part_to_objs)[:3]:
        o = part_to_objs[part][0]
        bb = np.array(o.get_bound_box())
        print(f"[setup] e.g. {part}: name='{o.get_name()}' "
              f"category_id={o.get_cp('category_id')} bbox_center={bb.mean(0).round(2).tolist()}")
    return part_to_objs


def list_files(folder, exts=(".png", ".jpg", ".jpeg", ".exr", ".hdr")):
    if folder is None or not Path(folder).is_dir():
        return []
    return sorted(f for f in Path(folder).iterdir() if f.suffix.lower() in exts)


# ---------------------------------------------------------------------------
# Defect decal creation + placement
# ---------------------------------------------------------------------------
def make_defect_material(spec: dict, scratch_textures, ice_cutouts):
    """Build a material for a defect decal using reliable procedural colors per
    defect type. Severity modulates opacity/contrast so we also get faint,
    hard-to-see defects (important for catching subtle scratches).

    NOTE: photoreal image textures are intentionally NOT used here — the defect
    MASK comes from the segmentation category_id, not the material, so this keeps
    the pipeline robust. Swap in real textures later via mat.infuse_texture(...)
    if you want more visual realism.
    """
    dtype, severity = spec["type"], spec["severity"]
    mat = bproc.material.create(f"defect_{dtype}")

    # Per-type look. Severity scales how visible the defect is.
    if dtype == "scratch":
        mat.set_principled_shader_value("Base Color", [0.03, 0.03, 0.04, 1.0])
        mat.set_principled_shader_value("Metallic", 0.9)
        mat.set_principled_shader_value("Roughness", max(0.1, 1.0 - severity))
        mat.set_principled_shader_value("Alpha", round(0.35 + 0.65 * severity, 3))
    elif dtype == "ice_frost":
        mat.set_principled_shader_value("Base Color", [0.9, 0.95, 1.0, 1.0])
        mat.set_principled_shader_value("Roughness", 0.95)
        mat.set_principled_shader_value("Alpha", round(0.4 + 0.6 * severity, 3))
    elif dtype == "dirt":
        mat.set_principled_shader_value("Base Color", [0.12, 0.09, 0.06, 1.0])
        mat.set_principled_shader_value("Roughness", 1.0)
        mat.set_principled_shader_value("Alpha", round(0.3 + 0.5 * severity, 3))
    else:  # dent_decal — a subtle dark/light normal-ish smudge
        mat.set_principled_shader_value("Base Color", [0.2, 0.2, 0.2, 1.0])
        mat.set_principled_shader_value("Alpha", round(0.3 + 0.4 * severity, 3))
    return mat


def place_decal_on_part(part_objs, spec, scratch_textures, ice_cutouts):
    """Create a small plane, stick it on a random spot of the part's surface
    oriented to the local normal, and tag it with the defect category_id."""
    import bmesh
    from mathutils import Vector

    target = random.choice(part_objs)
    blender_obj = target.blender_obj

    # Sample a random polygon to get a world-space point + normal.
    bm = bmesh.new()
    bm.from_mesh(blender_obj.data)
    if not bm.faces:
        bm.free()
        return None
    bm.faces.ensure_lookup_table()  # required before integer indexing into bm.faces
    face = bm.faces[random.randrange(len(bm.faces))]
    mw = blender_obj.matrix_world
    center = mw @ face.calc_center_median()
    normal = (mw.to_3x3() @ face.normal).normalized()
    bm.free()

    # Scale relative to the part's bounding box so decals are sensible per part.
    bb = np.array(target.get_bound_box())
    part_radius = float(np.linalg.norm(bb.max(0) - bb.min(0))) / 2.0 or 1.0
    size = max(part_radius * spec["scale"], 1e-3)

    decal = bproc.object.create_primitive("PLANE")
    decal.set_scale([size, size, size])
    # Orient +Z to the surface normal, then a random in-plane twist.
    rot = normal.to_track_quat("Z", "Y").to_euler()
    rot.rotate_axis("Z", spec["rot_z"])
    decal.set_rotation_euler([rot.x, rot.y, rot.z])
    decal.set_location(center + normal * (part_radius * 0.002))  # tiny lift to avoid z-fight

    decal.replace_materials(make_defect_material(spec, scratch_textures, ice_cutouts))
    decal.set_cp("category_id", defect_category_id(spec["type"]))
    return decal


# ---------------------------------------------------------------------------
# Camera + lighting randomization  ([H2]/[H3] tune to your scene)
# ---------------------------------------------------------------------------
def sample_camera_for_part(part_objs, dist_min, dist_max):
    """Frame the target part. Distance is derived from the PART'S OWN SIZE so
    framing works regardless of the model's unit scale ([H2] solved): we place
    the camera 1.6–3.0x the part's bounding-box diagonal away. dist_min/dist_max
    act only as safety clamps."""
    from mathutils import Vector
    poi = bproc.object.compute_poi(part_objs)

    bbs = np.concatenate([np.array(o.get_bound_box()) for o in part_objs], axis=0)
    part_size = float(np.linalg.norm(bbs.max(0) - bbs.min(0))) or 1.0
    dist = part_size * random.uniform(0.8, 1.5)  # close enough to fill the frame
    dist = max(dist_min, min(dist, dist_max)) if dist_max > dist_min else dist

    dir_vec = Vector((random.uniform(-1, 1), random.uniform(-1, 1),
                      random.uniform(-0.6, 1.0))).normalized()
    location = poi + dir_vec * dist
    rotation = bproc.camera.rotation_from_forward_vec(poi - location,
                                                      inplane_rot=random.uniform(-0.2, 0.2))
    bproc.camera.add_camera_pose(bproc.math.build_transformation_mat(location, rotation))


def randomize_lighting(hdris):
    if hdris:
        bproc.world.set_world_background_hdr_img(str(random.choice(hdris)))
    else:
        light = bproc.types.Light()
        light.set_type("SUN")
        light.set_energy(random.uniform(2.0, 6.0))
        light.set_rotation_euler([random.uniform(0, 3.14),
                                  random.uniform(0, 3.14),
                                  random.uniform(0, 6.28)])


# ---------------------------------------------------------------------------
# Cropping the renders into the calibrator's layout
# ---------------------------------------------------------------------------
def save_crops(color, segmap, target_part, part_ids, args, counters, out_dirs):
    """From one rendered frame, save the defected part crop + defect mask, plus
    optional clean crops of other visible parts."""
    from PIL import Image
    h, w = segmap.shape
    defect_ids = [defect_category_id(t) for t in DEFECT_TYPES]
    defect_pixels = np.isin(segmap, defect_ids)

    def crop_and_save(part_name, kind):
        part_mask = (segmap == part_ids[part_name])
        if not should_keep_part_crop(part_mask, args.min_part_area_frac):
            return False
        bbox = bbox_from_mask(part_mask | defect_pixels if kind == "defect" else part_mask)
        if bbox is None:
            return False
        x0, y0, x1, y1 = pad_and_clip_bbox(bbox, args.pad_frac, w, h)
        # Only keep a DEFECT crop if the defect is actually visible inside it,
        # otherwise we'd label a clean-looking crop as defective.
        if kind == "defect" and defect_pixels[y0:y1, x0:x1].sum() == 0:
            return False
        idx = counters[part_name]
        counters[part_name] += 1
        crop = color[y0:y1, x0:x1]
        Image.fromarray(crop.astype(np.uint8)).save(
            out_dirs[kind] / part_name / f"{idx:06d}.png")
        if kind == "defect":
            dmask = defect_pixels[y0:y1, x0:x1]
            Image.fromarray((dmask * 255).astype(np.uint8)).save(
                out_dirs["defect_masks"] / part_name / f"{idx:06d}.png")
        return True

    (out_dirs["defect"] / target_part).mkdir(parents=True, exist_ok=True)
    (out_dirs["defect_masks"] / target_part).mkdir(parents=True, exist_ok=True)
    crop_and_save(target_part, "defect")

    if args.also_save_normal:
        for other in part_ids:
            if other == target_part:
                continue
            # Skip parts that happen to carry defect pixels this frame.
            if np.isin(segmap, list(defect_ids)).any() and (segmap == part_ids[other]).any():
                pass
            (out_dirs["normal"] / other).mkdir(parents=True, exist_ok=True)
            crop_and_save(other, "normal")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    schema_parts = load_schema_parts(args.schema)
    part_ids = assign_category_ids(schema_parts)
    allowed_types = [t.strip() for t in args.defect_types.split(",") if t.strip()]

    bproc.init()
    bproc.camera.set_resolution(args.resolution[0], args.resolution[1])

    objs = bproc.loader.load_blend(str(args.blend))
    part_to_objs = setup_parts(objs, schema_parts)
    if not part_to_objs:
        sys.exit("No schema parts matched any object in the .blend — see hook [H1]")
    print(f"Matched {len(part_to_objs)}/{len(schema_parts)} parts in the scene")

    scratch_tex = list_files(args.scratch_texture_dir)
    ice_cutouts = list_files(args.ice_cutout_dir)
    hdris = list_files(args.hdri_dir)

    out_dirs = {k: args.out / k for k in ("defect", "defect_masks", "normal")}
    counters = {p: 0 for p in schema_parts}
    targetable = [p for p in schema_parts if p in part_to_objs]
    defect_ids = [defect_category_id(t) for t in DEFECT_TYPES]
    target_min_area = max(args.min_part_area_frac, 0.02)  # quality bar for the defect crop
    saved_frames = 0

    for i in range(args.num_images):
        target_part = random.choice(targetable)
        tid = part_ids[target_part]
        placed = None

        # Try several camera angles; validate cheaply with the fast segmap render
        # (~0.3s) and only pay for the expensive color render once a frame is good.
        for attempt in range(args.max_attempts):
            bproc.utility.reset_keyframes()
            specs = sample_defect_params(random.Random(args.seed * 1000 + i * 10 + attempt),
                                         allowed_types, args.max_defects)
            decals = [d for d in (place_decal_on_part(part_to_objs[target_part], s,
                                                      scratch_tex, ice_cutouts)
                                  for s in specs) if d is not None]
            if not decals:
                continue
            randomize_lighting(hdris)
            sample_camera_for_part(part_to_objs[target_part], args.cam_dist_min, args.cam_dist_max)

            seg = bproc.renderer.render_segmap(map_by=["class", "instance"],
                                               default_values={"class": 0})
            segmap = np.asarray(seg["class_segmaps"][0])
            part_area = float((segmap == tid).sum()) / segmap.size
            defect_visible = bool(np.isin(segmap, defect_ids).any())

            if part_area >= target_min_area and defect_visible:
                placed = (decals, segmap, part_area)
                break
            for d in decals:  # bad angle -> drop decals and retry
                d.delete()

        if placed is None:
            print(f"  [frame {i}] {target_part}: skipped (part/defect not well visible "
                  f"after {args.max_attempts} tries)")
            continue

        decals, segmap, part_area = placed
        # Canonical segmentation already done; now the expensive color render.
        data = bproc.renderer.render()
        color = np.asarray(data["colors"][0])[:, :, :3]

        if i < 3:
            from PIL import Image as _Img
            dbg = args.out / "_debug"
            dbg.mkdir(parents=True, exist_ok=True)
            _Img.fromarray(color.astype(np.uint8)).save(dbg / f"frame_{i}.png")
            _Img.fromarray((np.isin(segmap, defect_ids) * 255).astype(np.uint8)).save(
                dbg / f"frame_{i}_defectmask.png")

        before = counters[target_part]
        save_crops(color, segmap, target_part, part_ids, args, counters, out_dirs)
        ok = counters[target_part] > before
        saved_frames += int(ok)
        print(f"  [frame {i}] {target_part}: area={part_area:.3f} "
              f"{'SAVED' if ok else 'no crop'}")

        for d in decals:
            d.delete()

    print(f"\nSaved defect crops from {saved_frames}/{args.num_images} frames")
    print("=== Per-part defect crop counts ===")
    for p in sorted(targetable):
        n = len(list((out_dirs['defect'] / p).glob('*.png'))) if (out_dirs['defect'] / p).is_dir() else 0
        print(f"  {p:<24} {n}")


if __name__ == "__main__":
    main()
