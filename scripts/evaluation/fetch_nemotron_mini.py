"""
Direct resumable fetch of nvidia/Nemotron-Mini-4B-Instruct into a plain local
directory, bypassing huggingface_hub's cache/Xet layer (its resume stalls
silently on this connection).

Appends to the target file using HTTP Range, reconnecting on every drop and
resuming from the exact byte already on disk. Safe to re-run.

Target: C:/hfcache/nemotron-mini-4b/
"""
from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path

import requests

REPO = "nvidia/Nemotron-Mini-4B-Instruct"
DEST = Path("C:/hfcache/nemotron-mini-4b")
TOKEN = os.environ.get("HF_TOKEN", "")
BASE = f"https://huggingface.co/{REPO}/resolve/main"

SMALL = ["config.json", "generation_config.json", "tokenizer.json",
         "tokenizer_config.json", "special_tokens_map.json", "tokenizer.model"]
BIG = "pytorch_model.bin"

DEST.mkdir(parents=True, exist_ok=True)
HDRS = {"Authorization": f"Bearer {TOKEN}"} if TOKEN else {}

# seed the big file from the partial blob huggingface_hub already fetched
target = DEST / BIG
blob = Path("C:/hfcache/models--nvidia--Nemotron-Mini-4B-Instruct/blobs")
if not target.exists():
    cands = sorted(blob.glob("*.incomplete"), key=lambda p: p.stat().st_size, reverse=True) \
        if blob.exists() else []
    if cands and cands[0].stat().st_size > 1 << 20:
        # move, not copy: same volume, instant, and avoids holding two copies
        print(f"seeding from partial blob: {cands[0].stat().st_size/1e6:.0f} MB", flush=True)
        shutil.move(str(cands[0]), str(target))


def fetch(name: str, path: Path) -> None:
    url = f"{BASE}/{name}"
    total = int(requests.head(url, headers=HDRS, allow_redirects=True,
                              timeout=30).headers.get("content-length", 0))
    for attempt in range(1, 500):
        have = path.stat().st_size if path.exists() else 0
        if total and have >= total:
            print(f"OK {name}: {have} bytes complete", flush=True)
            return
        h = dict(HDRS)
        if have:
            h["Range"] = f"bytes={have}-"
        try:
            r = requests.get(url, headers=h, stream=True, timeout=(30, 60))
            if r.status_code not in (200, 206):
                print(f"  {name} HTTP {r.status_code}, retry", flush=True)
                time.sleep(5)
                continue
            mode = "ab" if have and r.status_code == 206 else "wb"
            t0, n0 = time.time(), have
            with open(path, mode) as f:
                for chunk in r.iter_content(1 << 20):
                    if not chunk:
                        continue
                    f.write(chunk)
                    have += len(chunk)
                    dt = time.time() - t0
                    if dt > 30:
                        rate = (have - n0) / 1048576 / dt
                        eta = (total - have) / 1048576 / rate / 60 if rate > 0.01 else -1
                        print(f"  {name} {have/1e9:.2f}/{total/1e9:.2f} GB "
                              f"({have*100/total:.1f}%) {rate:.2f} MB/s "
                              f"ETA {eta:.0f} min", flush=True)
                        t0, n0 = time.time(), have
        except Exception as e:
            print(f"  {name} attempt {attempt} dropped at {have/1e9:.2f} GB "
                  f"({type(e).__name__}), resuming", flush=True)
            time.sleep(5)
    print(f"GAVE UP on {name}", flush=True)


for s in SMALL:
    p = DEST / s
    if p.exists() and p.stat().st_size > 0:
        continue
    try:
        r = requests.get(f"{BASE}/{s}", headers=HDRS, timeout=30)
        if r.status_code == 200:
            p.write_bytes(r.content)
            print(f"OK {s}: {len(r.content)} bytes", flush=True)
    except Exception as e:
        print(f"skip {s}: {type(e).__name__}", flush=True)

fetch(BIG, target)
print("ALL DONE ->", DEST, flush=True)
