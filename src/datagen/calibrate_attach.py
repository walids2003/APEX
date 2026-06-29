import blenderproc as bproc  # first line
import sys
from pathlib import Path
import bpy

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

bproc.init()
bpy.ops.wm.open_mainfile(filepath=str(REPO / "assets/cessna172.blend"))

# نفس نقط الـ ATTACH من generate_synthetic.py — عدّلها هنا للمعايرة
ATTACH = {
    "pitot_cover":  (2.80, -0.45, 1.93),
    "rbf_streamer": (2.80, -0.30, 1.85),
    "chocks":       (1.10, 0.30, 0.05),
    "tow_bar":      (0.00, -1.80, 0.10),
    "tiedown_rope": (5.80, 0.30, 1.95),
    "cowl_plug":    (0.00, -1.95, 1.30),
}

# كرة حمرا واضحة في كل نقطة
for name, loc in ATTACH.items():
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.18, location=loc)
    s = bpy.context.active_object
    s.name = "MARK_" + name
    mat = bpy.data.materials.new("m_" + name)
    mat.diffuse_color = (1, 0, 0, 1)
    s.data.materials.append(mat)

# 4 لقطات: شمال، يمين، قدام، ورا — render سريع بالـ viewport مش Cycles
bpy.context.scene.render.engine = 'BLENDER_EEVEE_NEXT'
bpy.context.scene.render.resolution_x = 1280
bpy.context.scene.render.resolution_y = 960

cam_data = bpy.data.cameras.new("cam"); cam = bpy.data.objects.new("cam", cam_data)
bpy.context.scene.collection.objects.link(cam); bpy.context.scene.camera = cam

import mathutils, math
views = {
    "left":  (0, -14, 2.5),
    "right": (0, 14, 2.5),
    "front": (14, 0, 2.5),
    "rear":  (-14, 0, 2.5),
}
out = REPO / "data/calib"; out.mkdir(parents=True, exist_ok=True)
for vname, vloc in views.items():
    cam.location = vloc
    d = mathutils.Vector((0, 0, 1.2)) - mathutils.Vector(vloc)
    cam.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    bpy.context.scene.render.filepath = str(out / f"calib_{vname}.png")
    bpy.ops.render.render(write_still=True)
    print("rendered", vname)

print("DONE -> data/calib/  (4 views with red markers)")
