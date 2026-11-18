"""
sanity-check the output of clean_unsplash.py
usage: python verify_clean.py --out clean/
"""
import argparse, os, random
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="clean")
a = ap.parse_args()

df = pd.read_parquet(os.path.join(a.out, "unsplash_clean.parquet"))
imgdir = os.path.join(a.out, "images")
fails = []

def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond: fails.append(name)

# 1. schema + basic integrity
print(f"rows: {len(df)}")
check("no duplicate photo_ids", df.photo_id.is_unique)
check("no empty captions", (df.caption.str.len() > 0).all())
check("all images >= 512px", ((df.photo_width >= 512) & (df.photo_height >= 512)).all())
ar = df.photo_width / df.photo_height
check("aspect ratio within 2.5:1", ar.between(1 / 2.5, 2.5).all())

# 2. tags + captions look reasonable
ntags = df.tags.apply(len)
print(f"tags/photo: mean {ntags.mean():.1f}, zero-tag photos {(ntags == 0).mean():.1%}")
check("most photos have tags (<20% empty)", (ntags == 0).mean() < 0.2)
print(f"caption length: median {df.caption.str.len().median():.0f} chars")
print("top tags:", pd.Series([t for ts in df.tags for t in ts]).value_counts().head(15).to_dict())

# 3. no photographer leakage across splits
per_user = df.groupby("photographer_username").split.nunique()
check("each photographer in exactly one split", (per_user == 1).all())
print("split sizes:", df.split.value_counts(normalize=True).round(3).to_dict())

# 4. images on disk match the table (only if --download was used)
if os.path.isdir(imgdir):
    from PIL import Image
    files = {f[:-4] for f in os.listdir(imgdir) if f.endswith(".jpg")}
    missing = set(df.photo_id) - files
    check("every row has an image file", not missing)
    bad = 0
    for pid in random.sample(list(df.photo_id), min(200, len(df))):
        try: Image.open(os.path.join(imgdir, f"{pid}.jpg")).verify()
        except Exception: bad += 1
    check("200 random images open cleanly", bad == 0)

    # 5. contact sheet for eyeballing
    sample = df.sample(min(25, len(df)), random_state=0)
    sheet = Image.new("RGB", (5 * 200, 5 * 200), "white")
    for i, pid in enumerate(sample.photo_id):
        im = Image.open(os.path.join(imgdir, f"{pid}.jpg")).convert("RGB").resize((200, 200))
        sheet.paste(im, ((i % 5) * 200, (i // 5) * 200))
    sheet.save(os.path.join(a.out, "contact_sheet.jpg"))
    sample[["photo_id", "caption", "tags"]].to_csv(os.path.join(a.out, "contact_sheet_captions.csv"), index=False)
    print("saved contact_sheet.jpg + captions csv -> look at them")

print(f"\n{'ALL CHECKS PASSED' if not fails else f'{len(fails)} FAILED: {fails}'}")