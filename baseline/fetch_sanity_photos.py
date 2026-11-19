"""Download a small set of REAL Unsplash photos per aesthetic for the CLIP sanity check.

Run from the repo root:
  python baseline/fetch_sanity_photos.py --dry_run            # just show how many photos match each aesthetic
  python baseline/fetch_sanity_photos.py                      # download 20 per aesthetic

How photos are picked (report this in the writeup):
  - only the 'test' split, so these photos never overlap reward-model training data
  - a photo matches an aesthetic if >= MIN_MATCHES of its KEYWORDS (config.py) appear in tags/caption
  - each photo goes to the aesthetic it matches most; photos tied between aesthetics are dropped
  - among matches, the strongest matches are taken first; ties broken randomly (fixed seed)

Writes: baseline/data/unsplash_check/<aesthetic>/<photo_id>.jpg and manifest.csv
"""
import argparse
import os
import re
from io import BytesIO

import numpy as np
import pandas as pd

from config import AESTHETICS, KEYWORDS, MIN_MATCHES

HERE = os.path.dirname(os.path.abspath(__file__))


def match_scores(df):
    """Return a (n_photos x n_aesthetics) array of keyword-match counts and the matched words."""
    tags = df["tags"].apply(lambda t: {str(x).lower() for x in (t if t is not None else [])})
    caps = df["caption"].fillna("").str.lower()
    scores = np.zeros((len(df), len(AESTHETICS)), dtype=int)
    hits = [[[] for _ in AESTHETICS] for _ in range(len(df))]
    for j, a in enumerate(AESTHETICS):
        pats = {k: re.compile(r"\b" + re.escape(k) + r"\b") for k in KEYWORDS[a]}
        for i, (tg, cp) in enumerate(zip(tags, caps)):
            for k, pat in pats.items():
                if k in tg or pat.search(cp):
                    scores[i, j] += 1
                    hits[i][j].append(k)
    return scores, hits


def fetch(url, path, size=512):
    import requests
    from PIL import Image
    raw = requests.get(f"{url}?w={size}&h={size}&fit=crop&fm=jpg&q=85", timeout=20).content
    Image.open(BytesIO(raw)).verify()
    with open(path, "wb") as f:
        f.write(raw)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--parquet", default="clean/unsplash_clean.parquet")
    p.add_argument("--out", default=os.path.join(HERE, "data", "unsplash_check"))
    p.add_argument("--per_aesthetic", type=int, default=20)
    p.add_argument("--split", default="test", help="use 'all' to ignore the split column")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()

    df = pd.read_parquet(args.parquet)
    if args.split != "all" and "split" in df.columns:
        df = df[df["split"] == args.split]
    df = df.reset_index(drop=True)

    scores, hits = match_scores(df)
    best = scores.max(1)
    n_best = (scores == best[:, None]).sum(1)
    owner = np.where((best >= MIN_MATCHES) & (n_best == 1), scores.argmax(1), -1)

    print(f"{len(df)} photos in split '{args.split}'. Matches per aesthetic (>= {MIN_MATCHES} keywords, unambiguous):")
    for j, a in enumerate(AESTHETICS):
        flag = "" if (owner == j).sum() >= args.per_aesthetic else "   <-- too few!"
        print(f"  {a:18s} {(owner == j).sum():6d}{flag}")
    if args.dry_run:
        return

    rng = np.random.default_rng(args.seed)
    rows = []
    for j, a in enumerate(AESTHETICS):
        idx = np.where(owner == j)[0]
        idx = idx[np.lexsort((rng.random(len(idx)), -scores[idx, j]))]  # strongest match first, random ties
        d = os.path.join(args.out, a.replace(" ", "_"))
        os.makedirs(d, exist_ok=True)
        got = 0
        for i in idx:
            if got >= args.per_aesthetic:
                break
            pid = df.at[i, "photo_id"]
            path = os.path.join(d, f"{pid}.jpg")
            try:
                if not os.path.exists(path):
                    fetch(df.at[i, "photo_image_url"], path)
            except Exception as e:
                print("  skip", pid, e)
                continue
            got += 1
            rows.append(dict(aesthetic=a, photo_id=pid, matched=";".join(hits[i][j]),
                             caption=df.at[i, "caption"], file=os.path.relpath(path, args.out)))
        print(f"  {a}: downloaded {got}")

    pd.DataFrame(rows).to_csv(os.path.join(args.out, "manifest.csv"), index=False)
    print(f"Saved to {args.out}/ (see manifest.csv for which keywords each photo matched)")


if __name__ == "__main__":
    main()
