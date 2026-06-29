#!/bin/bash
# Full model prep chain: raw work file -> auto-name -> export GLB -> convert -> verify
set -e
PROJ=~/Desktop/projects/walkaround-ai
RAW="$PROJ/Airplane_model/cessna_kog/Untitled.blend"

blender --background "$RAW" --python "$PROJ/src/datagen/auto_name.py" -- --export "$PROJ/assets/cessna172_named.glb"
cd "$PROJ"
blenderproc run src/datagen/convert_glb_to_blend.py
echo "==== CHAIN DONE - check MESHES line above ===="
