import blenderproc as bproc
import bpy  # MUST be after blenderproc — bootstraps Blender's Python env.

# TRACK 1 — Synthetic walkaround data generator (BlenderProc).
#
# Run with:
#   blenderproc run src/datagen/generate_synthetic.py \
#     -- --n_images 200 --out data/synthetic/run01
#
# Class consolidation (schema has 20 part classes, 0 item classes):
#
#   NOT SPAWNED, NO CLASS  : chocks, tiedown_rope
#
#   SPAWNED, NO OWN CLASS  : pixels relabelled to nearest structural parent
#     pitot_cover  → wing_left
#     rbf_streamer → wing_left
#     tow_bar      → nose_gear
#     cowl_plug    → cowling
#
#   BLEND MESH, NO OWN CLASS (handled in setup_aircraft):
#     pitot_tube   → wing_left


import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from utils.common import load_schema  # noqa: E402


# ------------------------------------------------------------------ merge maps

# Props spawned for visual realism — no own segmentation class.
# Their category_id is set to the parent listed here.
MERGE_INTO: dict[str, str] = {
    "pitot_cover":  "wing_left",
    "rbf_streamer": "wing_left",
    "tow_bar":      "nose_gear",
    "cowl_plug":    "cowling",
}

# Named meshes in the .blend that are remapped to a parent at load time.
PART_MERGE: dict[str, str] = {
    "pitot_tube": "wing_left",
}


# ------------------------------------------------------------------ attachment points

# Aircraft-local positions for each spawned visual prop.
ATTACH: dict[str, dict] = {
    "pitot_cover":  {"loc": (3.40, -0.45, 1.75), "rot": (0, 0, 0)},
    "rbf_streamer": {"loc": (3.40, -0.30, 1.70), "rot": (0, 0, 0)},
    "tow_bar":      {"loc": (0.00, -1.80, 0.10), "rot": (0, 0, 0)},
    "cowl_plug":    {"loc": (0.00, -1.95, 1.30), "rot": (0, 0, 0)},
    # chocks and tiedown_rope deliberately absent
}

RED    = (0.85, 0.05, 0.05, 1.0)


def _colored(obj, rgba):
    mat = bproc.material.create("m_" + obj.get_name())
    mat.set_principled_shader_value("Base Color", rgba)
    obj.replace_materials(mat)
    return obj


def build_pitot_cover():
    o = bproc.object.create_primitive("CYLINDER", radius=0.035, depth=0.22)
    return _colored(o, RED)


def build_tow_bar():
    o = bproc.object.create_primitive("CYLINDER", radius=0.02, depth=1.4)
    o.set_rotation_euler([0, 1.2, 0])
    return _colored(o, (0.6, 0.6, 0.65, 1.0))


def build_streamer():
    o = bproc.object.create_primitive("PLANE", scale=[0.04, 0.15, 1])
    return _colored(o, RED)


def build_cowl_plug():
    o = bproc.object.create_primitive("CONE", radius1=0.16, radius2=0.0, depth=0.12)
    return _colored(o, RED)


ITEM_BUILDERS = {
    "pitot_cover":  build_pitot_cover,
    "rbf_streamer": build_streamer,
    "tow_bar":      build_tow_bar,
    "cowl_plug":    build_cowl_plug,
}

ITEM_SPAWN_PROB = {
    "rbf_streamer": 0.85,
    "cowl_plug":    0.85,
    "tow_bar":      0.75,
    "pitot_cover":  0.65,
}


# ------------------------------------------------------------------ livery

LIVERY_COLORS = [
    (0.85, 0.85, 0.85, 1.0),   # white (most common — listed twice to weight)
    (0.85, 0.85, 0.85, 1.0),
    (0.75, 0.12, 0.12, 1.0),   # red
    (0.12, 0.20, 0.55, 1.0),   # blue
    (0.10, 0.35, 0.20, 1.0),   # dark green
    (0.70, 0.70, 0.72, 1.0),   # silver/gray
    (0.90, 0.82, 0.60, 1.0),   # cream/beige
    (0.15, 0.15, 0.18, 1.0),   # charcoal
]

BODY_PARTS = {
    "fuselage", "wing_left", "wing_right", "aileron_left", "aileron_right",
    "flap_left", "flap_right", "horizontal_stabilizer", "elevator",
    "vertical_stabilizer", "rudder", "wing_strut_left", "wing_strut_right",
    "main_gear_left", "main_gear_right", "nose_gear", "cowling",
}


def randomize_livery(objs, rng: random.Random):
    """Random body colour each scene; wings can be a contrasting accent."""
    body   = rng.choice(LIVERY_COLORS)
    accent = rng.choice(LIVERY_COLORS) if rng.random() < 0.3 else body
    for o in objs:
        nm = o.get_name().split(".")[0].lower()
        if nm not in BODY_PARTS:
            continue
        col = accent if nm.startswith("wing") else body
        be  = o.blender_obj
        if be.type != "MESH":
            continue
        mat = bproc.material.create("livery_" + o.get_name())
        mat.set_principled_shader_value("Base Color",  col)
        mat.set_principled_shader_value("Roughness",   rng.uniform(0.25, 0.6))
        mat.set_principled_shader_value("Metallic",    rng.uniform(0.0,  0.3))
        be.data.materials.clear()
        be.data.materials.append(mat.blender_obj)
    print("[livery] body=", [round(c, 2) for c in body[:3]])


# ------------------------------------------------------------------ scene

def setup_aircraft(schema, blend_path: Path):
    """
    Load the .blend, assign category_id to every mesh.

    Meshes in PART_MERGE (e.g. pitot_tube) receive the parent class ID
    so their pixels appear as the parent in the segmentation map.
    All other unrecognised meshes get category_id = 0 (background).
    """
    objs = bproc.loader.load_blend(str(blend_path))
    found: set[str] = set()

    for o in objs:
        raw      = o.get_name().split(".")[0].lower()
        effective = PART_MERGE.get(raw, raw)          # remap merged meshes
        if effective in schema.part_names:
            o.set_cp("category_id", schema.class_id(effective))
            found.add(raw)
        else:
            o.set_cp("category_id", 0)                # background

    # Report — helps catch Blender rename mistakes immediately
    for n in sorted(found):
        eff = PART_MERGE.get(n, n)
        suffix = f" → {eff}" if n != eff else ""
        print(f"  [id={schema.class_id(eff):2d}] {n}{suffix}")

    # Warn about parts expected by schema but absent from .blend
    found_effective = {PART_MERGE.get(n, n) for n in found}
    missing = set(schema.part_names) - found_effective
    if missing:
        print(f"[WARN] meshes not found for parts (rename in Blender!): {missing}")
        # Print every unrecognised mesh name to help locate the right mesh
        unrecognised = sorted(
            o.get_name() for o in objs
            if o.get_name().split(".")[0].lower() not in schema.part_names
            and o.get_name().split(".")[0].lower() not in PART_MERGE
        )
        print(f"[HINT] unrecognised mesh names in .blend: {unrecognised}")

    return objs


def spawn_items(schema, rng: random.Random) -> dict[str, bool]:
    """
    Spawn visual props with per-item probability.
    Each prop is assigned the category_id of its parent class (MERGE_INTO),
    so its pixels are labelled as part of that parent in the segmentation map.
    chocks and tiedown_rope are NOT spawned at all.
    """
    state: dict[str, bool] = {}
    for item, builder in ITEM_BUILDERS.items():
        p       = ITEM_SPAWN_PROB.get(item, 0.5)
        present = rng.random() < p
        state[item] = present
        if not present:
            continue
        obj = builder()
        a   = ATTACH[item]
        jitter = np.array([rng.uniform(-0.03, 0.03) for _ in range(3)])
        obj.set_location(np.array(a["loc"]) + jitter)
        obj.set_rotation_euler(a["rot"])
        parent = MERGE_INTO[item]
        obj.set_cp("category_id", schema.class_id(parent))
        obj.set_name(item)
        print(f"  [spawn] {item} → annotated as {parent} (id={schema.class_id(parent)})")
    return state


# ------------------------------------------------------------------ world

def randomize_world(rng: random.Random):
    import glob, os
    ground   = bproc.object.create_primitive("PLANE", scale=[60, 60, 1])
    tex_dir  = os.path.join(os.path.dirname(__file__), "..", "..", "assets", "textures", "ground")
    textures = sorted(glob.glob(os.path.join(tex_dir, "*.jpg")) +
                      glob.glob(os.path.join(tex_dir, "*.png")))
    if textures:
        chosen_t = rng.choice(textures)
        mat      = bproc.material.create("ground_asphalt")
        img      = bpy.data.images.load(chosen_t)
        bsdf     = mat.nodes.get("Principled BSDF")
        tex_node = mat.nodes.new("ShaderNodeTexImage"); tex_node.image = img
        mapping  = mat.nodes.new("ShaderNodeMapping")
        coord    = mat.nodes.new("ShaderNodeTexCoord")
        mapping.inputs["Scale"].default_value = (3, 3, 3)
        mat.links.new(coord.outputs["UV"],       mapping.inputs["Vector"])
        mat.links.new(mapping.outputs["Vector"], tex_node.inputs["Vector"])
        mat.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.95
        ground.replace_materials(mat)
        print("[ground] texture:", os.path.basename(chosen_t))
    else:
        g = rng.uniform(0.15, 0.6)
        _colored(ground, (g, g, g * rng.uniform(0.9, 1.1), 1.0))

    hdri_dir = os.path.join(os.path.dirname(__file__), "..", "..", "assets", "hdri")
    hdris    = sorted(glob.glob(os.path.join(hdri_dir, "*.hdr")) +
                      glob.glob(os.path.join(hdri_dir, "*.exr")))
    if hdris:
        chosen = rng.choice(hdris)
        w = bpy.context.scene.world
        if w is None:
            w = bpy.data.worlds.new("World"); bpy.context.scene.world = w
        w.use_nodes = True
        bproc.world.set_world_background_hdr_img(chosen)
        print("[world] HDRI:", os.path.basename(chosen))
    else:
        light = bproc.types.Light()
        light.set_type("SUN")
        light.set_rotation_euler([rng.uniform(0.2, 1.4), 0, rng.uniform(0, 6.28)])
        light.set_energy(rng.uniform(1.0, 8.0))
        print("[world] no HDRI, using sun")


# ------------------------------------------------------------------ camera

# 3D world positions for every camera aim target.
# Keys starting with "_" are auxiliary aim points — they have no annotation
# class of their own; the camera still targets them for close-up coverage,
# and pixels are labelled as whichever parent class occupies that location.
PART_LOCS: dict[str, tuple] = {
    # ── annotated parts (20 classes) ──────────────────────────────────
    "fuselage":              ( 0.0,   0.0,  1.2),
    "cowling":               ( 0.0,  -2.1,  1.3),
    "spinner":               ( 0.0,  -2.4,  1.3),
    "propeller":             ( 0.0,  -2.4,  1.3),
    "windshield":            ( 0.0,  -0.6,  1.7),
    "wing_left":             (-4.5,   0.5,  1.2),
    "wing_right":            ( 4.5,   0.5,  1.2),
    "aileron_left":          (-6.5,   0.5,  1.2),
    "aileron_right":         ( 6.5,   0.5,  1.2),
    "flap_left":             (-3.5,   0.5,  1.1),
    "flap_right":            ( 3.5,   0.5,  1.1),
    "wing_strut_left":       (-2.5,   0.0,  0.6),
    "wing_strut_right":      ( 2.5,   0.0,  0.6),
    "nose_gear":             ( 0.0,  -1.5,  0.3),
    "main_gear_left":        (-1.1,   0.8,  0.3),
    "main_gear_right":       ( 1.1,   0.8,  0.3),
    "horizontal_stabilizer": ( 0.0,   4.5,  1.4),
    "elevator":              ( 0.0,   5.2,  1.4),
    "vertical_stabilizer":   ( 0.0,   4.0,  2.5),
    "rudder":                ( 0.0,   4.8,  2.3),
    # ── auxiliary aim points (camera targeting only) ───────────────────
    # Pixels at these locations are labelled as the parent class.
    "_pitot_area":           ( 3.40, -0.45, 1.75),  # pitot_cover / rbf_streamer / pitot_tube → wing_left
    "_nose_gear_front":      ( 0.00, -1.80, 0.10),  # tow_bar → nose_gear
    "_cowling_intake":       ( 0.00, -1.95, 1.30),  # cowl_plug → cowling
}

# Orbit radius range (min_m, max_m) for close-up shots of each point.
PART_RADIUS: dict[str, tuple] = {
    "propeller":             (1.0, 2.5),
    "spinner":               (0.6, 1.4),
    "cowling":               (1.0, 2.5),
    "windshield":            (1.0, 2.5),
    "nose_gear":             (0.8, 1.8),
    "main_gear_left":        (0.8, 1.8),
    "main_gear_right":       (0.8, 1.8),
    "wing_left":             (2.0, 5.0),
    "wing_right":            (2.0, 5.0),
    "aileron_left":          (1.0, 2.5),
    "aileron_right":         (1.0, 2.5),
    "flap_left":             (1.0, 2.5),
    "flap_right":            (1.0, 2.5),
    "wing_strut_left":       (0.8, 2.0),
    "wing_strut_right":      (0.8, 2.0),
    "vertical_stabilizer":   (1.5, 3.5),
    "rudder":                (1.5, 3.5),
    "horizontal_stabilizer": (1.5, 4.0),
    "elevator":              (1.5, 4.0),
    "fuselage":              (3.5, 7.0),   # wide body — must be outside skin
    # auxiliary points — tight orbits to fill frame with the prop/cover
    "_pitot_area":           (0.7, 1.2),
    "_nose_gear_front":      (0.9, 1.8),
    "_cowling_intake":       (0.8, 1.5),
}
_DEFAULT_RADIUS = (2.0, 5.0)

# Which spawned props activate each auxiliary aim point.
# When an associated prop is present, the aux point gets a weight boost.
AUX_PROP_LINK: dict[str, list[str]] = {
    "_pitot_area":      ["pitot_cover", "rbf_streamer"],
    "_nose_gear_front": ["tow_bar"],
    "_cowling_intake":  ["cowl_plug"],
}


def sample_camera(rng: random.Random, active_items: dict[str, bool] | None = None):
    """
    3-tier sampling:
      15%  wide walkaround  — full aircraft in frame (context shots)
      25%  section medium   — one structural zone (nose / tail / wing)
      60%  part close-up    — tight orbit around one specific aim point

    active_items: state dict from spawn_items(); boosts aux-point weight
    when its associated visual prop is actually present this scene.
    """
    roll = rng.random()

    if roll < 0.15:
        # ── Tier 1: wide ──────────────────────────────────────────────
        radius = rng.uniform(14.0, 22.0)
        angle  = rng.uniform(0, 2 * np.pi)
        height = rng.uniform(1.0, 2.2)
        loc    = np.array([radius * np.cos(angle), radius * np.sin(angle), height])
        target = np.array([rng.uniform(-1.0, 1.0), rng.uniform(-2.0, 2.0), 1.2])

    elif roll < 0.40:
        # ── Tier 2: section medium ────────────────────────────────────
        zones = {
            "nose":   (np.array([ 0.0, -2.5, 1.3]), 4.0, 7.0),
            "tail":   (np.array([ 0.0,  4.8, 1.8]), 4.0, 7.0),
            "wing_L": (np.array([-4.5,  0.5, 1.2]), 3.5, 6.0),
            "wing_R": (np.array([ 4.5,  0.5, 1.2]), 3.5, 6.0),
            "gear":   (np.array([ 0.0,  0.5, 0.4]), 2.5, 5.0),
        }
        zone_center, rmin, rmax = rng.choice(list(zones.values()))
        radius = rng.uniform(rmin, rmax)
        angle  = rng.uniform(0, 2 * np.pi)
        height = rng.uniform(0.5, 2.0)
        loc    = zone_center.copy()
        loc[0] += radius * np.cos(angle)
        loc[1] += radius * np.sin(angle)
        loc[2] += height
        target = zone_center + np.array([rng.uniform(-0.2, 0.2),
                                          rng.uniform(-0.2, 0.2),
                                          rng.uniform(-0.2, 0.2)])

    else:
        # ── Tier 3: part / aux-point close-up ────────────────────────
        pool    = list(PART_LOCS.keys())
        weights = []
        for p in pool:
            if p.startswith("_"):
                # Aux point: boost when its visual prop(s) are present
                linked   = AUX_PROP_LINK.get(p, [])
                any_here = any((active_items or {}).get(lp, False) for lp in linked)
                weights.append(2.5 if any_here else 0.5)
            else:
                weights.append(1.0)   # plain part — uniform weight

        total  = sum(weights) or 1.0
        chosen = rng.choices(pool, weights=[w / total for w in weights])[0]

        part_center = np.array(PART_LOCS[chosen])
        rmin, rmax  = PART_RADIUS.get(chosen, _DEFAULT_RADIUS)
        radius      = rng.uniform(rmin, rmax)
        angle       = rng.uniform(0, 2 * np.pi)
        # Gear parts: allow a slightly low angle to see tire/strut.
        # Everything else: camera must stay above the aim point so it
        # never clips through a surface from underneath.
        _gear    = {"nose_gear", "main_gear_left", "main_gear_right", "_nose_gear_front"}
        elev_min = -0.10 if chosen in _gear else 0.20
        elev     = rng.uniform(elev_min, 0.90)
        loc      = part_center + np.array([
            radius * np.cos(angle),
            radius * np.sin(angle),
            elev,
        ])
        loc[2] = max(0.25, loc[2])   # hard floor — never underground
        target = part_center + np.array([rng.uniform(-0.05, 0.05),
                                          rng.uniform(-0.05, 0.05),
                                          rng.uniform(-0.05, 0.05)])
        print(f"  [cam] close-up: {chosen}  r={radius:.2f}m")

    rot = bproc.camera.rotation_from_forward_vec(target - loc)
    bproc.camera.add_camera_pose(bproc.math.build_transformation_mat(loc, rot))


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_images",         type=int,  default=100)
    ap.add_argument("--out",              type=Path, default=REPO / "data/synthetic/run01")
    ap.add_argument("--blend",            type=Path, default=REPO / "assets/cessna172.blend")
    ap.add_argument("--seed",             type=int,  default=0)
    ap.add_argument("--frames_per_scene", type=int,  default=10)
    args = ap.parse_args()

    schema = load_schema()
    rng    = random.Random(args.seed)
    bproc.init()
    bproc.camera.set_resolution(1280, 960)

    scene_states = []
    n_scenes     = max(1, args.n_images // args.frames_per_scene)

    for s in range(n_scenes):
        bproc.clean_up()
        objs  = setup_aircraft(schema, args.blend)
        randomize_livery(objs, rng)
        state = spawn_items(schema, rng)
        randomize_world(rng)

        for _ in range(args.frames_per_scene):
            sample_camera(rng, active_items=state)

        bproc.renderer.enable_segmentation_output(
            map_by=["category_id", "instance", "name"],
            default_values={"category_id": 0},   # untagged objects → background
        )
        data = bproc.renderer.render()
        bproc.writer.write_coco_annotations(
            str(args.out),
            instance_segmaps=data["instance_segmaps"],
            instance_attribute_maps=data["instance_attribute_maps"],
            colors=data["colors"],
            append_to_existing_output=True,
        )
        scene_states.append(state)
        print(f"[scene {s + 1}/{n_scenes}] props={state}")

    (args.out / "scene_states.json").write_text(json.dumps(scene_states, indent=2))
    print(f"Done -> {args.out}")


if __name__ == "__main__":
    main()
