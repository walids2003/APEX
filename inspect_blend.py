"""
Inspect a .blend's mesh structure WITHOUT rendering, so we can see which meshes
are real per-part meshes and which are leftover imported geometry (the "stuff
inside the plane") that should be removed or hidden from render.

Run:
  blender --background "assets/cessna172.blend" --python inspect_blend.py

(Adjust the .blend path to the one generate_synthetic.py loads via --blend.)
It only PRINTS — it changes nothing.
"""
import bpy

# The 20 schema part classes (names we expect as meshes), normalized.
KNOWN_PARTS = {
    "fuselage", "cowling", "spinner", "propeller", "windshield",
    "wing_left", "wing_right", "aileron_left", "aileron_right",
    "flap_left", "flap_right", "wing_strut_left", "wing_strut_right",
    "nose_gear", "main_gear_left", "main_gear_right",
    "horizontal_stabilizer", "elevator", "vertical_stabilizer", "rudder",
}
# Meshes merged into a parent at load time (still legitimate).
PART_MERGE = {"pitot_tube"}


def norm(name: str) -> str:
    return name.split(".")[0].strip().lower()


def main():
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    print(f"\n=== MESH INVENTORY ({len(meshes)} meshes) ===")
    print(f"{'category':<10} {'name (repr shows spaces)':<48} {'verts':>8}  dims (x,y,z)")
    print("-" * 100)

    known, merged, leftover = [], [], []
    for o in sorted(meshes, key=lambda m: m.name.lower()):
        n = norm(o.name)
        verts = len(o.data.vertices)
        dims = tuple(round(d, 2) for d in o.dimensions)
        if n in KNOWN_PARTS:
            cat = "PART"; known.append(o)
        elif n in PART_MERGE:
            cat = "MERGE"; merged.append(o)
        else:
            cat = "LEFTOVER"; leftover.append(o)
        print(f"{cat:<10} {repr(o.name):<48} {verts:>8}  {dims}")

    print("\n=== SUMMARY ===")
    print(f"  recognised PART meshes : {len(known)} / 20 classes")
    found_parts = {norm(o.name) for o in known}
    missing = sorted(KNOWN_PARTS - found_parts)
    if missing:
        print(f"  MISSING part meshes    : {missing}")
    print(f"  MERGE meshes           : {len(merged)}")
    print(f"  LEFTOVER meshes        : {len(leftover)}  <-- candidates to delete/hide")

    if leftover:
        # The biggest leftovers (by vertex count) are most likely the original
        # imported body/interior that is still rendering.
        big = sorted(leftover, key=lambda m: len(m.data.vertices), reverse=True)[:10]
        print("\n  Largest LEFTOVER meshes (likely the original import body/interior):")
        for o in big:
            print(f"    {repr(o.name):<48} verts={len(o.data.vertices)} "
                  f"render_hidden={o.hide_render}")

    # Empties / hierarchy roots (often the import scaffolding).
    empties = [o for o in bpy.data.objects if o.type == "EMPTY"]
    if empties:
        print(f"\n  EMPTY/scaffold objects: {[o.name for o in empties]}")


if __name__ == "__main__":
    main()
