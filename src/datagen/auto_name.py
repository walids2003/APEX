import bpy
import bmesh

S = "Cessna_Exterior_Body_MAT_"

if bpy.context.object and bpy.context.object.mode != 'OBJECT':
    bpy.ops.object.mode_set(mode='OBJECT')

def get(prefix):
    for o in bpy.data.objects:
        if o.type == 'MESH' and o.name.startswith(prefix):
            return o
    return None

def sel(objs, active=None):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = active or objs[0]

def join_as(objs, name):
    objs = [o for o in objs if o]
    if not objs:
        print("  !! SKIP:", name)
        return None
    sel(objs)
    if len(objs) > 1:
        bpy.ops.object.join()
    o = bpy.context.view_layer.objects.active
    o.name = name
    print("  ok:", name)
    return o

def loose(o):
    sel([o])
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.separate(type='LOOSE')
    bpy.ops.object.mode_set(mode='OBJECT')
    return list(bpy.context.selected_objects)

def center(o):
    n = len(o.data.vertices)
    xs = [o.matrix_world @ v.co for v in o.data.vertices]
    return (sum(v.x for v in xs)/n, sum(v.y for v in xs)/n, sum(v.z for v in xs)/n)

def split_by_x(o, mid):
    sel([o])
    bpy.ops.object.duplicate()
    dup = bpy.context.view_layer.objects.active
    def trim(obj, keep_left):
        bm = bmesh.new(); bm.from_mesh(obj.data)
        mw = obj.matrix_world
        doomed = [v for v in bm.verts if ((mw @ v.co).x >= mid) != keep_left]
        bmesh.ops.delete(bm, geom=doomed, context='VERTS')
        bm.to_mesh(obj.data); bm.free()
    trim(o, True)
    trim(dup, False)
    return o, dup

print("=" * 50)
R = {k: get(S + k) for k in
     ["0.001","0.002","0.003","0.005","0.006","0.007","0.008","0.009",
      "0.010","0.011","0.012","0.013","0.015","0.019","0.020","0.021",
      "0.023","0.024","0.025","0.026","0_Body"]}
glass = get("Cessna_Exterior_Glass")
static = get("Static_Display")

# --- direct renames ---------------------------------------
join_as([R["0.001"]], "propeller")
join_as([R["0.024"]], "spinner")
join_as([R["0.003"]], "wing_strut_left")
join_as([R["0.005"]], "wing_strut_right")
join_as([R["0.008"]], "rudder")
join_as([glass], "windshield")

# --- fuselage = main body + roof section ------------------
fus = join_as([R["0_Body"], R["0.006"]], "fuselage")

# --- tail: split fin from tail cone if possible -----------
vert_stab = None
if R["0.007"]:
    pieces = loose(R["0.007"])
    fin = [p for p in pieces if center(p)[2] > 2.3 and p.dimensions.x < 0.5]
    cone = [p for p in pieces if p not in fin]
    if fin:
        vert_stab = join_as(fin, "vertical_stabilizer")
        if cone and fus:
            fus = join_as([fus] + cone, "fuselage")
    else:
        vert_stab = join_as(pieces, "vertical_stabilizer")
if R["0.009"]:
    tgt = vert_stab or get("rudder")
    join_as([tgt, R["0.009"]], tgt.name)

join_as([R["0.010"], R["0.011"]], "horizontal_stabilizer")
join_as([R["0.012"], R["0.013"]], "elevator")

# --- landing gear ------------------------------------------
join_as([R["0.019"], R["0.021"]], "nose_gear")
gl, gr = get("main_gear_left"), get("main_gear_right")
if R["0.020"]:
    xs = [(R["0.020"].matrix_world @ v.co).x for v in R["0.020"].data.vertices]
    lpart, rpart = split_by_x(R["0.020"], (min(xs) + max(xs)) / 2)
    join_as([gl, lpart], "main_gear_left")
    join_as([gr, rpart], "main_gear_right")
    gl, gr = get("main_gear_left"), get("main_gear_right")
if R["0.023"]:
    join_as([gr, R["0.023"]], "main_gear_right")

# --- wings: extract flap/aileron, absorb tip lights --------
for key, side, tip in [("0.002", "left", "0.025"), ("0.015", "right", "0.026")]:
    w = R[key]
    if not w:
        continue
    pieces = loose(w)
    if len(pieces) == 1:
        join_as(pieces, "wing_" + side)
        print("  (no separable flap/aileron:", side, ")")
    else:
        pieces.sort(key=lambda p: len(p.data.vertices), reverse=True)
        wing_parts, ctrl = [pieces[0]], []
        for p in pieces[1:]:
            d = p.dimensions
            if d.y < 1.1 and d.z < 0.45 and len(p.data.vertices) < 350:
                ctrl.append(p)
            else:
                wing_parts.append(p)
        flaps = [p for p in ctrl if abs(center(p)[0]) < 4.2]
        ails = [p for p in ctrl if abs(center(p)[0]) >= 4.2]
        if flaps: join_as(flaps, "flap_" + side)
        if ails: join_as(ails, "aileron_" + side)
        join_as(wing_parts, "wing_" + side)
    join_as([get("wing_" + side), R[tip]], "wing_" + side)

# --- junk + pitot ------------------------------------------
if static:
    bpy.data.objects.remove(static, do_unlink=True)
    print("  deleted: Static_Display")
bpy.ops.mesh.primitive_cylinder_add(radius=0.015, depth=0.35,
    location=(2.8, -0.45, 1.95), rotation=(1.5708, 0, 0))
bpy.context.active_object.name = "pitot_tube"
print("  ok: pitot_tube (created)")

# --- report -------------------------------------------------
NAMED = ["fuselage","cowling","spinner","propeller","windshield",
         "wing_left","wing_right","aileron_left","aileron_right",
         "flap_left","flap_right","wing_strut_left","wing_strut_right",
         "pitot_tube","nose_gear","main_gear_left","main_gear_right",
         "horizontal_stabilizer","elevator","vertical_stabilizer","rudder"]
have = {o.name.split(".")[0] for o in bpy.data.objects if o.type == 'MESH'}
print("-" * 50)
print("FOUND  :", sorted(n for n in NAMED if n in have))
print("MISSING:", sorted(n for n in NAMED if n not in have))
print("EXTRA  :", sorted(o.name for o in bpy.data.objects
                         if o.type == 'MESH' and o.name.split(".")[0] not in NAMED))
print("=" * 50)




# --- auto export & save (no manual steps!) ---
import sys
if "--export" in sys.argv:
    out = sys.argv[sys.argv.index("--export") + 1]
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.export_scene.gltf(filepath=out, export_format='GLB', use_selection=False)
    print("EXPORTED ->", out)