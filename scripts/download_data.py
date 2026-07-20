"""Download the bundled real hyperspectral datasets into ./data.

    python scripts/download_data.py

Sources (public mirrors on HuggingFace):
  * Indian Pines (AVIRIS, agriculture)  — danaroth/indian_pines
  * Cuprite      (AVIRIS, minerals)     — danaroth/cuprite

No API key required.
"""
from __future__ import annotations
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")

FILES = [
    ("https://huggingface.co/datasets/danaroth/indian_pines/resolve/main/Indian_pines_corrected.mat?download=true",
     "Indian_pines_corrected.mat"),
    ("https://huggingface.co/datasets/danaroth/indian_pines/resolve/main/Indian_pines_gt.mat?download=true",
     "Indian_pines_gt.mat"),
    ("https://huggingface.co/datasets/danaroth/cuprite/resolve/main/Cuprite_S1_R188.hdr?download=true",
     "Cuprite_S1_R188.hdr"),
    ("https://huggingface.co/datasets/danaroth/cuprite/resolve/main/Cuprite_S1_R188.img?download=true",
     "Cuprite_S1_R188.img"),
]


def _hook(name):
    def cb(blocks, bs, total):
        if total > 0:
            pct = min(100, blocks * bs * 100 // total)
            sys.stdout.write(f"\r  {name}: {pct}%")
            sys.stdout.flush()
    return cb


def main():
    os.makedirs(DATA, exist_ok=True)
    for url, name in FILES:
        dest = os.path.join(DATA, name)
        if os.path.exists(dest) and os.path.getsize(dest) > 4096:
            print(f"  {name}: already present, skipping")
            continue
        print(f"Downloading {name} …")
        req = urllib.request.Request(url, headers={"User-Agent": "hsi-forge/1.0"})
        with urllib.request.urlopen(req, timeout=180) as r, open(dest, "wb") as f:
            total = int(r.headers.get("Content-Length", 0))
            done = 0
            while True:
                chunk = r.read(1 << 16)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total:
                    sys.stdout.write(f"\r  {done * 100 // total}%")
                    sys.stdout.flush()
        print(f"\r  {name}: done ({os.path.getsize(dest):,} bytes)")
    print("\nAll datasets ready in ./data")


if __name__ == "__main__":
    main()
