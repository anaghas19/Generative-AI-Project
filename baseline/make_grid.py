"""Image grid for the writeup: rows = subjects, columns = aesthetics.

Usage:
  python make_grid.py --images outputs/baseline --out results/baseline/grid.png
  python make_grid.py --images outputs/baseline --subjects "a coffee shop" "a bedroom" "a summer outfit" "a library"
"""
import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from config import AESTHETICS


def font(size):
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", default="outputs/baseline")
    p.add_argument("--out", default="results/baseline/grid.png")
    p.add_argument("--subjects", nargs="+", default=None, help="default: first 4 subjects")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cell", type=int, default=256)
    args = p.parse_args()

    root = Path(args.images)
    meta = pd.read_csv(root / "metadata.csv")
    subjects = args.subjects or list(dict.fromkeys(meta["subject"]))[:4]

    cell, top, left = args.cell, 40, 190
    canvas = Image.new("RGB", (left + cell * len(AESTHETICS), top + cell * len(subjects)), "white")
    draw = ImageDraw.Draw(canvas)
    f = font(20)

    for c, a in enumerate(AESTHETICS):
        draw.text((left + c * cell + 8, 10), a, fill="black", font=f)
    for r, s in enumerate(subjects):
        draw.text((8, top + r * cell + cell // 2 - 10), s, fill="black", font=f)
        for c, a in enumerate(AESTHETICS):
            hit = meta[(meta["subject"] == s) & (meta["aesthetic"] == a) & (meta["seed"] == args.seed)]
            if hit.empty:
                continue
            img = Image.open(root / hit.iloc[0]["file"]).convert("RGB").resize((cell, cell))
            canvas.paste(img, (left + c * cell, top + r * cell))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
