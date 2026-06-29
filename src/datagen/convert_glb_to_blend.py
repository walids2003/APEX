import blenderproc as bproc  # MUST stay first
# Converts the named GLB (exported from any Blender version) into a .blend
# written BY BlenderProc's own Blender 4.2 -> guaranteed compatible.
# Run:  blenderproc run src/datagen/convert_glb_to_blend.py
from pathlib import Path

import bpy

REPO = Path(__file__).resolve().parents[2]
GLB = REPO / "assets/cessna172_named.glb"
OUT = REPO / "assets/cessna172.blend"

bproc.init()
bproc.clean_up()
if not GLB.exists():
    raise SystemExit(f"[STOP] Export the model first to: {GLB}")
bpy.ops.import_scene.gltf(filepath=str(GLB))
for o in list(bpy.data.objects):
    if o.type not in ("MESH", "EMPTY"):
        bpy.data.objects.remove(o, do_unlink=True)
names = sorted(o.name for o in bpy.data.objects if o.type == "MESH")
print(f"MESHES ({len(names)}):", names)
bpy.ops.wm.save_as_mainfile(filepath=str(OUT), compress=False)
print("SAVED ->", OUT)
