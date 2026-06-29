"""
APEX — Pre-Flight EXamination (Streamlit demo)

Upload aircraft photo(s) and get the full pipeline, visualized end to end:
  1. Validate the image really shows a Cessna (segmentation must find parts).
  2. Segmentation overlay (which part is where).
  3. Per-part anomaly detection (PatchCore or Dinomaly) with WHERE the defect is
     shown as a heatmap composited back onto the photo.
  4. A summary verdict per part using the calibrated per-part thresholds.

Run:
    streamlit run app.py

Needs: ultralytics (seg), anomalib (anomaly), a seg .pt, per-part anomaly models,
and configs/anomaly_thresholds*.yaml. Heavy libs are imported lazily so the app
starts even if something is missing, and degrades gracefully.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import streamlit as st
import yaml
from PIL import Image

from inspect_core import (
    resolve_model_dir, is_aircraft_image, threshold_for, verdict,
    normalize_map, colorize, overlay_heatmap, summarize,
)

REPO = Path(__file__).resolve().parent

import os

# ---------- Deployment with ngrok ----------
def start_ngrok() -> str:
    """Start an ngrok tunnel to the Streamlit port and return the public URL."""
    from pyngrok import ngrok
    # Set the auth token if provided
    token = os.environ.get("NGROK_AUTHTOKEN")
    if token:
        ngrok.set_auth_token(token)
    # By default Streamlit runs on port 8501; you can change it if needed
    port = 8501
    # Kill any existing tunnels to avoid conflicts
    ngrok.kill()
    tunnel = ngrok.connect(port, "http")
    return tunnel.public_url

@st.cache_resource(show_spinner=False)
def get_ngrok_url() -> str:
    """Return the public URL (cached so we only start ngrok once)."""
    return start_ngrok()

# If the DEPLOY environment variable is set, start ngrok and display the URL
if os.environ.get("DEPLOY", "").lower() in ("1", "true", "yes"):
    try:
        public_url = get_ngrok_url()
        # Display the URL in the sidebar (or anywhere you like)
        with st.sidebar:
            st.markdown("## 🌐 Public URL")
            st.markdown(f"Your app is available at:\n\n**{public_url}**")
            st.caption("Share this link with anyone (tunnel stays active until you stop the app).")
    except Exception as e:
        st.sidebar.error(f"Ngrok failed to start: {e}")

# ---------------------------------------------------------------------------
# Page + styling
# ---------------------------------------------------------------------------
st.set_page_config(page_title="APEX", page_icon="🛩️", layout="wide")

st.markdown("""
<style>
  .main > div { padding-top: 1.2rem; }
  .wa-hero { background: linear-gradient(135deg,#0b2545 0%,#13315c 60%,#1b4965 100%);
             color:#fff; padding:22px 26px; border-radius:16px; margin-bottom:18px; }
  .wa-hero h1 { margin:0; font-size:1.7rem; letter-spacing:.2px; }
  .wa-hero p  { margin:.35rem 0 0; opacity:.85; font-size:.95rem; }
  .wa-card { background:#fff; border:1px solid #e6e9ef; border-radius:14px;
             padding:14px 16px; box-shadow:0 1px 3px rgba(16,24,40,.06); }
  .wa-badge { display:inline-block; padding:3px 12px; border-radius:999px;
              font-weight:700; font-size:.8rem; }
  .wa-ok    { background:#e7f7ed; color:#127a3e; }
  .wa-bad   { background:#fdeaea; color:#c0341d; }
  .wa-muted { color:#667085; font-size:.85rem; }
  .stMetric { background:#f8fafc; border-radius:12px; padding:10px 14px; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="wa-hero">
  <h1>🛩️ APEX — Automated Pre-Flight EXamination</h1>
  <p>Cessna 172 · synthetic-trained segmentation · per-part anomaly detection ·
     calibrated thresholds. Academic prototype — not a substitute for the pilot's
     own walkaround.</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar — config
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Configuration")
    seg_weights = st.text_input(
        "Segmentation weights (.pt)",
        value=str(REPO / "models/seg_batch02-5/weights/best.pt"))

    backbone = st.radio("Anomaly backbone", ["Dinomaly (DINOv2)", "PatchCore (WideResNet)"],
                        help="Switch to compare the two backbones live.")
    if backbone.startswith("Dinomaly"):
        models_root = st.text_input("Anomaly models root", str(REPO / "models/dinomaly"))
        thr_path = st.text_input("Thresholds YAML",
                                 str(REPO / "configs/anomaly_thresholds_dinomaly.yaml"))
    else:
        models_root = st.text_input("Anomaly models root", str(REPO / "models/patchcore"))
        thr_path = st.text_input("Thresholds YAML",
                                 str(REPO / "configs/anomaly_thresholds.yaml"))

    st.divider()
    seg_conf = st.slider("Segmentation confidence", 0.05, 0.9, 0.25, 0.05)
    heat_opacity = st.slider("Heatmap opacity", 0.1, 0.9, 0.5, 0.05)
    min_parts = st.slider("Min parts to accept as aircraft", 1, 6, 2)
    st.caption("Tip: switch the backbone to show the PatchCore-vs-Dinomaly "
               "comparison during the defense.")


# ---------------------------------------------------------------------------
# Cached loaders (heavy libs imported here, lazily)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_yolo(weights_path: str):
    from ultralytics import YOLO
    return YOLO(weights_path)


@st.cache_data(show_spinner=False)
def load_thresholds(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    with open(p) as fh:
        return yaml.safe_load(fh) or {}


@st.cache_resource(show_spinner=False)
def _inferencer_cache():
    """Single-slot holder so we keep at most ONE model on the GPU at a time.
    Caching every part's model (25 DINOv2 ViTs) would exhaust a 6 GB GPU."""
    return {"path": None, "inf": None}


def get_inferencer(model_path: str):
    import gc
    import os
    import torch
    slot = _inferencer_cache()
    if slot["path"] == model_path and slot["inf"] is not None:
        return slot["inf"]
    # Free the previously held model before loading the next one.
    if slot["inf"] is not None:
        slot["inf"] = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    os.environ.setdefault("TRUST_REMOTE_CODE", "1")
    from anomalib.deploy import TorchInferencer
    slot["inf"] = TorchInferencer(path=model_path, device="auto")
    slot["path"] = model_path
    return slot["inf"]


def free_gpu():
    import gc
    import torch
    slot = _inferencer_cache()
    slot["inf"] = None
    slot["path"] = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def find_model_path(models_root: Path, model_dir: str):
    cdir = models_root / model_dir
    hits = list(cdir.glob("**/weights/torch/model.pt")) or list(cdir.glob("**/model.pt"))
    return sorted(hits)[0] if hits else None


def _to_float(x) -> float:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return float(np.asarray(x, float).reshape(-1)[0])


def _to_map(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    a = np.asarray(x, float)
    return a.squeeze()


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------
def run_segmentation(model, image_rgb, conf):
    """Return list of {name, mask(HxW bool), bbox(x0,y0,x1,y1)} for the image."""
    res = model.predict(image_rgb, conf=conf, verbose=False)[0]
    names = res.names
    out = []
    H, W = image_rgb.shape[:2]
    if res.masks is None:
        return out
    import cv2
    for i, m in enumerate(res.masks.data.cpu().numpy()):
        cls = int(res.boxes.cls[i].item())
        mask = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        ys, xs = np.nonzero(mask)
        if xs.size == 0:
            continue
        out.append({"name": names[cls], "mask": mask,
                    "bbox": (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1),
                    "conf": float(res.boxes.conf[i].item())})
    return out


def seg_overlay(image_rgb, dets):
    """Colored masks + nothing fancy — just tinting each part."""
    rng = np.random.default_rng(7)
    out = image_rgb.astype(float)
    for d in dets:
        color = rng.integers(60, 255, 3).astype(float)
        m = d["mask"][..., None]
        out = np.where(m, out * 0.55 + color * 0.45, out)
    return np.clip(out, 0, 255).astype(np.uint8)


def anomaly_on_part(image_rgb, det, models_root, available_dirs, thresholds):
    """Crop the part (on black bg, like training), score it, return a result dict
    with score/threshold/verdict and a full-frame heatmap contribution."""
    model_dir = resolve_model_dir(det["name"], available_dirs)
    if model_dir is None:
        return None
    mp = find_model_path(models_root, model_dir)
    if mp is None:
        return None

    H, W = image_rgb.shape[:2]
    x0, y0, x1, y1 = det["bbox"]
    masked = image_rgb.copy()
    masked[~det["mask"]] = 0
    crop = masked[y0:y1, x0:x1]
    if crop.size == 0:
        return None

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        Image.fromarray(crop).save(f.name)
        tmp = f.name
    inf = get_inferencer(str(mp))
    pred = inf.predict(image=tmp)
    score = _to_float(getattr(pred, "pred_score", 0.0))
    amap = _to_map(getattr(pred, "anomaly_map", np.zeros(crop.shape[:2])))

    thr = threshold_for(det["name"], thresholds)
    v = verdict(score, thr)
    # Display gain: clean parts (score well below threshold) stay cool; only
    # parts at/above their threshold light up. Avoids the "clean plane looks all
    # red" artifact caused by per-part min-max normalization.
    gain = float(np.clip(score / max(thr, 1e-6), 0.0, 1.0))

    # Place the part's heatmap back onto a full-frame canvas (within its mask).
    import cv2
    amap_rs = cv2.resize(amap.astype(np.float32), (x1 - x0, y1 - y0))
    full = np.zeros((H, W), np.float32)
    full[y0:y1, x0:x1] = amap_rs
    full[~det["mask"]] = full.min()
    return {"part": det["name"], "score": score, "threshold": thr, "verdict": v,
            "gain": gain, "heat01": normalize_map(full), "mask": det["mask"],
            "crop": crop, "bbox": det["bbox"]}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
uploads = st.file_uploader("Upload aircraft photo(s)", type=["jpg", "jpeg", "png"],
                           accept_multiple_files=True) or []

if uploads and st.button("🔍 Run inspection", type="primary"):
    if not Path(seg_weights).exists():
        st.error(f"Segmentation weights not found:\n{seg_weights}")
        st.stop()
    model = load_yolo(seg_weights)
    thresholds = load_thresholds(thr_path)
    models_root = Path(models_root)
    available_dirs = [d.name for d in models_root.iterdir() if d.is_dir()] if models_root.exists() else []
    if not thresholds:
        st.warning(f"No thresholds file at {thr_path} — using default 0.5 per part.")
    if not available_dirs:
        st.warning(f"No anomaly models under {models_root} — showing segmentation only.")

    for up in uploads:
        st.markdown(f"### 📷 {up.name}")
        image = np.asarray(Image.open(up).convert("RGB"))

        with st.spinner("Segmenting…"):
            dets = run_segmentation(model, image, seg_conf)

        covered = float(np.any([d["mask"] for d in dets], axis=0).mean()) if dets else 0.0
        if not is_aircraft_image(len(dets), covered, min_parts=min_parts):
            st.error(f"🚫 This doesn't look like a Cessna walkaround image "
                     f"(found {len(dets)} part(s), {covered*100:.1f}% of frame). "
                     f"Upload a clearer aircraft photo.")
            st.image(image, caption="Input", use_container_width=True)
            st.divider()
            continue

        # 1) Segmentation
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**1 · Segmentation**")
            st.image(seg_overlay(image, dets), use_container_width=True)
            st.markdown(f"<span class='wa-muted'>{len(dets)} parts · "
                        f"{covered*100:.0f}% of frame</span>", unsafe_allow_html=True)

        # 2) Anomaly per part
        results, heat_layers = [], []
        with st.spinner("Running anomaly detection on each part…"):
            for d in dets:
                r = anomaly_on_part(image, d, models_root, available_dirs, thresholds)
                if r:
                    results.append(r)
                    heat_layers.append(r)
        free_gpu()  # release the last part's model before the next image / rerun

        # 2b) Composite heatmap (defect parts emphasized)
        with col2:
            st.markdown("**2 · Anomaly heatmap (where the defects are)**")
            composite = image.copy()
            for r in heat_layers:
                emph = heat_opacity if r["verdict"] == "DEFECT" else heat_opacity * 0.5
                composite = overlay_heatmap(composite, colorize(r["heat01"] * r["gain"]),
                                            weight=emph, mask=r["mask"])
            st.image(composite, use_container_width=True)
            st.markdown("<span class='wa-muted'>Red = high anomaly. Defect parts "
                        "highlighted strongest.</span>", unsafe_allow_html=True)

        # 3) Summary
        s = summarize(results)
        m1, m2, m3 = st.columns(3)
        m1.metric("Parts inspected", s["parts_inspected"])
        m2.metric("Defects found", s["defects"])
        m3.metric("Clean", s["clean"])
        if s["defects"]:
            st.markdown("<span class='wa-badge wa-bad'>⚠ Defects: "
                        + ", ".join(s["defect_parts"]) + "</span>", unsafe_allow_html=True)
        elif results:
            st.markdown("<span class='wa-badge wa-ok'>✓ All inspected parts clean</span>",
                        unsafe_allow_html=True)

        # 3b) Per-part detail cards
        if results:
            st.markdown("**3 · Per-part detail**")
            ncol = 4
            rows = [results[i:i + ncol] for i in range(0, len(results), ncol)]
            for row in rows:
                cols = st.columns(ncol)
                for c, r in zip(cols, row):
                    with c:
                        x0, y0, x1, y1 = r["bbox"]
                        thumb = overlay_heatmap(r["crop"],
                                                colorize(r["heat01"][y0:y1, x0:x1] * r["gain"]),
                                                weight=0.5)
                        st.image(thumb, use_container_width=True)
                        badge = "wa-bad" if r["verdict"] == "DEFECT" else "wa-ok"
                        st.markdown(
                            f"<div class='wa-card'><b>{r['part']}</b><br>"
                            f"<span class='wa-badge {badge}'>{r['verdict']}</span><br>"
                            f"<span class='wa-muted'>score {r['score']:.3f} · thr {r['threshold']:.3f}</span>"
                            f"</div>", unsafe_allow_html=True)
        else:
            st.info("No parts had a matching anomaly model — check the models root / backbone.")
        st.divider()
else:
    st.info("Upload one or more aircraft photos and click **Run inspection**.")
