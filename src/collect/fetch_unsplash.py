#!/usr/bin/env python3
"""Fetch real Cessna images from Unsplash API. Reads key from UNSPLASH_KEY env var."""
import os, sys, time, hashlib, json
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.parse import urlencode

KEY = os.environ.get("UNSPLASH_KEY")
if not KEY:
    sys.exit("[STOP] export UNSPLASH_KEY='...' first")

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "data/real/cessna"
OUT.mkdir(parents=True, exist_ok=True)

QUERIES = ["Cessna 172", "Cessna 172 exterior", "Cessna aircraft",
           "Cessna airplane", "single engine airplane ramp", "small propeller airplane parked"]
PER_PAGE, MAX_PAGES = 30, 5
API = "https://api.unsplash.com/search/photos"
seen_h, seen_id, n = set(), set(), 0

def api_get(url):
    req = Request(url, headers={"Authorization": f"Client-ID {KEY}", "Accept-Version": "v1"})
    with urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode()), r.headers

def fetch(url):
    req = Request(url, headers={"User-Agent": "walkaround-research/1.0"})
    with urlopen(req, timeout=60) as r:
        return r.read()

for q in QUERIES:
    print(f"\n=== {q!r} ===")
    for page in range(1, MAX_PAGES + 1):
        params = urlencode({"query": q, "per_page": PER_PAGE, "page": page, "orientation": "landscape"})
        try:
            data, headers = api_get(f"{API}?{params}")
        except Exception as e:
            print(f"  page {page}: API error {e}"); break
        results = data.get("results", [])
        if not results: break
        print(f"  page {page}: {len(results)} results (rate left: {headers.get('X-Ratelimit-Remaining','?')})")
        for ph in results:
            pid = ph["id"]
            if pid in seen_id: continue
            seen_id.add(pid)
            raw = ph["urls"]["raw"] + "&w=2000&q=85&fm=jpg"
            try:
                blob = fetch(raw)
            except Exception as e:
                print(f"    skip {pid}: {e}"); continue
            if len(blob) < 30000: continue
            h = hashlib.md5(blob).hexdigest()
            if h in seen_h: continue
            seen_h.add(h)
            (OUT / f"{pid}.jpg").write_bytes(blob)
            n += 1
            time.sleep(0.3)
        if page >= data.get("total_pages", 1): break
        time.sleep(0.5)

print(f"\nDONE -> {OUT}\ndownloaded {n} unique images")
