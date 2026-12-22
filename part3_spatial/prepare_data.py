#!/usr/bin/env python
"""Build the test-image folders that Part III expects (``data_paper/<dataset>/00000.png ...``).

Every image is converted to RGB, resized so the shorter side is 256 px (bicubic), centre
cropped to 256 x 256 and saved as PNG named 00000.png, 00001.png, ... in selection order.
A ``manifest.csv`` records where each file came from, so the selection can be reproduced.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def to_256(img: Image.Image, size: int = 256) -> Image.Image:
    """RGB, shorter side -> size (bicubic), centre crop to size x size."""
    img = img.convert("RGB")
    w, h = img.size
    s = size / min(w, h)
    if (w, h) != (size, size):
        img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return img.crop((left, top, left + size, top + size))


def pick(n_total: int, n: int, seed: int) -> list[int]:
    """Draw n distinct indices out of n_total with a fixed seed."""
    if n > n_total:
        raise SystemExit(f"asked for {n} images but the source has only {n_total}")
    return np.random.default_rng(seed).choice(n_total, size=n, replace=False).tolist()


def write(out_dir: Path, items, size: int) -> None:
    """items: iterable of (source_id, PIL image). Writes PNGs and manifest.csv."""
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = list(out_dir.glob("*.png"))
    if existing:
        raise SystemExit(f"{out_dir} already has {len(existing)} PNGs; remove them or choose another --out")
    with open(out_dir / "manifest.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["file", "source"])
        for k, (src, img) in enumerate(items):
            name = f"{k:05d}.png"
            to_256(img, size).save(out_dir / name)
            wr.writerow([name, src])
    print(f"wrote {k + 1} images to {out_dir}")


def cmd_folder(a) -> None:
    src = Path(a.src)
    files = sorted(p for p in src.rglob("*") if p.suffix.lower() in EXTS)
    idx = pick(len(files), a.n, a.seed)
    write(Path(a.out) / a.name, ((str(files[i].relative_to(src)), Image.open(files[i])) for i in idx), a.size)


def cmd_hf(a) -> None:
    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit("pip install datasets   (needed for the Hugging Face option)")
    ds = load_dataset(a.hf_dataset, a.hf_config, split=a.split, cache_dir=a.cache_dir)
    if a.image_column not in ds.column_names:
        raise SystemExit(f"no column '{a.image_column}'; columns are {ds.column_names}. Use --image-column.")
    idx = pick(len(ds), a.n, a.seed)
    write(Path(a.out) / a.name,
          ((f"{a.hf_dataset}:{a.split}:{i}", ds[int(i)][a.image_column]) for i in idx), a.size)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("folder", "hf"):
        p = sub.add_parser(name)
        p.add_argument("--name", required=True, help="dataset folder name, e.g. celeba or bedroom")
        p.add_argument("--out", default="data_paper", help="parent folder (config paths.data_root)")
        p.add_argument("--n", type=int, default=100, help="images to draw (Part I used 100; Part III uses the first 50)")
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--size", type=int, default=256)
    sub.choices["folder"].add_argument("--src", required=True, help="folder with source images (searched recursively)")
    h = sub.choices["hf"]
    h.add_argument("--hf-dataset", required=True)
    h.add_argument("--hf-config", default=None)
    h.add_argument("--split", default="train")
    h.add_argument("--image-column", default="image")
    h.add_argument("--cache-dir", default=None)
    a = ap.parse_args(argv)
    {"folder": cmd_folder, "hf": cmd_hf}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
