"""
clean unsplash lite for aesthetic classification + generation.
usage:
  python clean_unsplash.py --data unsplash-lite/ --out clean/ [--download]
expects the lite tsvs: photos.tsv*, keywords.tsv*, colors.tsv*
"""
import argparse, glob, os, hashlib
import pandas as pd

def load(data, name):
    files = sorted(f for f in glob.glob(os.path.join(data, f"{name}.tsv*")) if not f.endswith(".zip"))
    if not files: raise ValueError(f"no {name}.tsv* in {data}")
    return pd.concat([pd.read_csv(f, sep="\t", header=0, low_memory=False) for f in files], ignore_index=True)

def clean_meta(data, min_side=512, max_ar=2.5, kw_conf=40):
    photos = load(data, "photos")
    n0 = len(photos)

    # 1. drop rows with no usable image url / dupes on id
    photos = photos.dropna(subset=["photo_id", "photo_image_url"]).drop_duplicates("photo_id")

    # 2. resolution + aspect ratio (panoramas/strips are bad for 512x512 training)
    photos = photos[(photos.photo_width >= min_side) & (photos.photo_height >= min_side)]
    ar = photos.photo_width / photos.photo_height
    photos = photos[(ar <= max_ar) & (ar >= 1 / max_ar)]

    # 3. build one text field: user description > ai description
    for c in ["photo_description", "ai_description"]:
        photos[c] = photos[c].fillna("").astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    photos["caption"] = photos.photo_description.where(photos.photo_description.str.len() > 10, photos.ai_description)
    photos = photos[photos.caption.str.len() > 0]

    # 4. keywords: keep only confident or user-suggested tags, collapse to a list
    kw = load(data, "keywords")
    kw["keyword"] = kw.keyword.astype(str).str.lower().str.strip()
    conf = kw[["ai_service_1_confidence", "ai_service_2_confidence"]].max(axis=1)
    kw = kw[(conf >= kw_conf) | (kw.suggested_by_user.astype(str).str.lower() == "t")]
    tags = kw.groupby("photo_id").keyword.apply(lambda s: sorted(set(s))).rename("tags")
    photos = photos.merge(tags, on="photo_id", how="left")
    photos["tags"] = photos.tags.apply(lambda t: t if isinstance(t, list) else [])

    # 5. dominant colors (useful aesthetic signal, e.g. "pastel", "moody")
    try:
        col = load(data, "colors")
        print("colors columns:", list(col.columns))
        score = next((c for c in ["ai_score", "ai_coverage", "coverage", "score"] if c in col.columns), None)
        if score: col = col.sort_values(score, ascending=False)
        top = col.groupby("photo_id").hex.apply(lambda s: list(s[:5])).rename("palette")
        photos = photos.merge(top, on="photo_id", how="left")
    except (ValueError, KeyError) as e:
        print("skipping colors:", e)

    keep = ["photo_id", "photo_image_url", "photographer_username", "photo_width", "photo_height",
            "caption", "tags", "palette", "stats_downloads", "stats_views"]
    photos = photos[[c for c in keep if c in photos.columns]]
    print(f"metadata: {n0} -> {len(photos)} rows")
    return photos

def fetch(pid, url, imgdir, size):
    import requests
    from PIL import Image
    from io import BytesIO
    path = os.path.join(imgdir, f"{pid}.jpg")
    if os.path.exists(path):
        return pid, path                                    # already downloaded -> resume
    try:
        # imgix params resize server-side so you don't pull 6000px originals
        raw = requests.get(f"{url}?w={size}&h={size}&fit=crop&fm=jpg&q=85", timeout=20).content
        Image.open(BytesIO(raw)).verify()                   # corrupt check
        open(path, "wb").write(raw)
        return pid, path
    except Exception as e:
        print("skip", pid, e)
        return pid, None

def download(df, out, size=512, workers=16):
    import numpy as np
    import imagehash
    from PIL import Image
    from tqdm import tqdm
    from concurrent.futures import ThreadPoolExecutor

    imgdir = os.path.join(out, "images"); os.makedirs(imgdir, exist_ok=True)

    # phase 1: parallel download
    with ThreadPoolExecutor(workers) as ex:
        res = list(tqdm(ex.map(lambda r: fetch(r[0], r[1], imgdir, size),
                               zip(df.photo_id, df.photo_image_url)), total=len(df), desc="download"))

    # phase 2: validate + dedupe (phash stored as uint64, hamming distance vectorized)
    ok, md5s = [], set()
    hs = np.zeros(len(res), dtype=np.uint64); n = 0
    for pid, path in tqdm(res, desc="dedupe"):
        if path is None: continue
        try:
            img = Image.open(path).convert("RGB")
            if max(hi - lo for lo, hi in img.getextrema()) < 10:
                continue                                    # blank / flat image
            m = hashlib.md5(open(path, "rb").read()).hexdigest()
            h = np.uint64(int(str(imagehash.phash(img)), 16))
            if m in md5s or (n and (np.bitwise_count(hs[:n] ^ h) <= 4).any()):
                continue                                    # exact or near duplicate
            md5s.add(m); hs[n] = h; n += 1
            ok.append(pid)
        except Exception as e:
            print("skip", pid, e)
    print(f"images: {len(df)} -> {len(ok)} valid + unique")
    return df[df.photo_id.isin(ok)]

def split(df, seed=0):
    # split by photographer so the same person's style doesn't leak across train/test
    users = df.photographer_username.drop_duplicates().sample(frac=1, random_state=seed).tolist()
    n = len(users)
    tr, va = set(users[: int(.8 * n)]), set(users[int(.8 * n): int(.9 * n)])
    df["split"] = df.photographer_username.map(lambda u: "train" if u in tr else "val" if u in va else "test")
    return df

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="clean")
    ap.add_argument("--download", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df = clean_meta(a.data)
    if a.download:
        df = download(df, a.out)
    df = split(df)
    df.to_parquet(os.path.join(a.out, "unsplash_clean.parquet"), index=False)
    print(df.split.value_counts())