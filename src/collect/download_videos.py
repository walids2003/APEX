"""
TRACK 2a — Real data collection from YouTube walkaround videos.

1) Fill data/real/videos/urls.txt — one YouTube URL per line (see README §3
   for how to find good walkaround videos + the legal note).
2) python src/collect/download_videos.py            # downloads 720p mp4
3) python src/collect/download_videos.py --extract  # extracts deduped frames

Frames land in data/real/frames/<video_id>/*.jpg ready for autolabel.py.
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
VIDEO_DIR = REPO / "data/real/videos"
FRAME_DIR = REPO / "data/real/frames"

BLUR_THRESHOLD = 60.0   # variance of Laplacian; below = too blurry, skip
DIFF_THRESHOLD = 12.0   # mean abs diff vs last kept frame; below = duplicate
SAMPLE_EVERY_S = 1.0    # candidate frame every second


def download_all(urls_file: Path) -> None:
    urls = [u.strip() for u in urls_file.read_text().splitlines()
            if u.strip() and not u.startswith("#")]
    if not urls:
        raise SystemExit(f"No URLs in {urls_file} — fill it first (README §3).")
    for url in urls:
        # 720p is plenty; saves disk + download time for a big team sharing data
        cmd = [
            "yt-dlp", "-f", "bv*[height<=720]+ba/b[height<=720]",
            "--merge-output-format", "mp4",
            "-o", str(VIDEO_DIR / "%(id)s.%(ext)s"), url,
        ]
        print("$", " ".join(cmd))
        subprocess.run(cmd, check=True)


def is_sharp(gray: np.ndarray) -> bool:
    return cv2.Laplacian(gray, cv2.CV_64F).var() >= BLUR_THRESHOLD


def extract_frames(video_path: Path) -> int:
    out_dir = FRAME_DIR / video_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(fps * SAMPLE_EVERY_S))

    kept, idx, last_kept_gray = 0, 0, None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            sharp = is_sharp(gray)
            novel = (last_kept_gray is None
                     or np.mean(cv2.absdiff(gray, last_kept_gray)) >= DIFF_THRESHOLD)
            if sharp and novel:
                cv2.imwrite(str(out_dir / f"{video_path.stem}_{idx:07d}.jpg"),
                            frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                last_kept_gray, kept = gray, kept + 1
        idx += 1
    cap.release()
    print(f"{video_path.name}: kept {kept} frames -> {out_dir}")
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true",
                    help="extract frames from already-downloaded videos")
    args = ap.parse_args()

    if args.extract:
        videos = sorted(VIDEO_DIR.glob("*.mp4"))
        if not videos:
            raise SystemExit("No videos downloaded yet — run without --extract first.")
        total = sum(extract_frames(v) for v in videos)
        print(f"TOTAL frames kept: {total}")
    else:
        download_all(VIDEO_DIR / "urls.txt")


if __name__ == "__main__":
    main()
