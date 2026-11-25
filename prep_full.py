"""
prep_full.py: turn the unsplash FULL dataset into everything the team needs.

usage:
  python prep_full.py --data unsplash-full/ --out prep/            # tables only (fast, no images)
  python prep_full.py --data unsplash-full/ --out prep/ --download # + 512px images, dedupe

outputs in --out:
  photos.parquet       photo_id, url, aesthetic, caption, views, downloads, liked, photographer, split, is_reference
  pairs.parquet        winner, loser, aesthetic, query, split, winner_liked, loser_liked      -> kesia (reward heads)
  subjects.csv         subject, count (train split)
  train_prompts.csv    prompt, subject, aesthetic                                             -> anagha (sdxl candidates / dpo)
  heldout_prompts.csv  prompt, subject, aesthetic  (different subjects)                       -> evaluation
  stats.md             counts after every step
  images/              only with --download (never commit)

needs: pandas pyarrow tqdm  (+ requests pillow imagehash numpy for --download)
"""
import zipfile
import io
import argparse, glob, os, re, hashlib, random
from collections import defaultdict
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor

# ------------------------------------------------------------------ settings
seed = 0
min_side, max_ar, min_views = 512, 2.5, 1000
ai_conf = 50            # ai tags count only at >= this confidence; photographer tags always count
cap_per_aesthetic = 5000
margin, max_pairs_query, max_pairs_photo = 1.2, 50, 20
n_reference, n_subjects, n_heldout_subjects = 100, 100, 20
chunk = 250_000

# a photo needs >= 1 style group and >= 2 groups total. synonyms in one inner list count once.
aesthetics = {
    "dreamcore": {
        "style":   [["dreamy", "dreamlike", "dreamcore"], ["ethereal"], ["pastel"], ["surreal"],
                    ["whimsical"], ["fantasy"], ["iridescent", "holographic"]],
        "content": [["haze", "hazy"], ["pink sky", "pink clouds"], ["cotton candy"], ["lavender"],
                    ["rainbow"], ["glow", "glowing"], ["clouds"], ["sparkle", "glitter"], ["soft light"]],
    },
    "clean girl": {
        "style":   [["minimal", "minimalist", "minimalism", "minimalistic"], ["neutral", "neutral tones"],
                    ["beige"], ["skincare"]],
        "content": [["white background"], ["flat lay"], ["vase"], ["linen"], ["ceramic"], ["marble"],
                    ["matcha"], ["gold jewelry"], ["natural light"], ["cream"], ["interior"]],
    },
    "dark cottagecore": {
        "style":   [["moody"], ["dark", "darkness"], ["gloomy"], ["fog", "foggy", "mist", "misty"],
                    ["witch", "witchy"], ["dark academia", "dark cottagecore"]],
        "content": [["forest", "woods"], ["moss", "mossy"], ["mushroom", "fungi"], ["cottage", "cabin"],
                    ["candle", "candlelight"], ["dried flowers"], ["herbs"], ["antique"], ["rustic"],
                    ["raven", "crow"]],
    },
    "sunkissed": {
        "style":   [["golden hour"], ["sunset"], ["sunrise"], ["sunlight", "sunbeam", "sun rays"],
                    ["backlit", "backlight"], ["sun flare", "lens flare"]],
        "content": [["warm", "warmth"], ["golden"], ["summer"], ["beach"], ["meadow", "field"],
                    ["wheat"], ["silhouette"]],
    },
    "cyberpunk": {
        "style":   [["neon", "neon lights", "neon sign"], ["cyberpunk"], ["futuristic"], ["synthwave"]],
        "content": [["night", "nighttime"], ["city", "cityscape", "downtown"], ["street", "alley"],
                    ["urban"], ["rain", "wet street", "reflection"], ["skyline"], ["tokyo", "hong kong"]],
    },
}
exclude = ["neon tetra", "soft serve", "dark chocolate", "gothic arch", "sunset wallpaper",
           "clean energy", "cleaning", "candle holder"]
# tags that are never prompt subjects
not_subjects = {"grey", "gray", "white", "black", "blue", "green", "red", "brown", "yellow", "orange", "pink",
                "purple", "nature", "outdoors", "land", "scenery", "light", "photo", "photography", "human",
                "person", "plant", "aesthetic", "background", "wallpaper", "abstract", "color"}

# ------------------------------------------------------------------ helpers
def files(data, name):
    with zipfile.ZipFile(data, "r") as z:
        f = sorted(
            x for x in z.namelist()
            if os.path.basename(x).startswith(f"{name}.tsv")
        )

    if not f:
        raise SystemExit(f"No {name}.tsv* in {data}")

    return f


def read_chunks(data, name, cols):
    with zipfile.ZipFile(data, "r") as z:
        for f in files(data, name):
            print(f"Reading {f}", flush=True)

            with z.open(f) as stream:
                yield from pd.read_csv(
                    stream,
                    sep="\t",
                    usecols=lambda c: c in cols,
                    chunksize=chunk,
                    low_memory=False,
                    dtype=str,
                    keep_default_na=False,
                    na_values=[""]
                )

def rx(words):
    return re.compile(r"\b(?:" + "|".join(re.escape(w) for w in words) + r")\b")

groups = []   # (aesthetic, role, regex)
for a, spec in aesthetics.items():
    for role in ("style", "content"):
        for g in spec[role]:
            groups.append((a, role, rx(g)))
excl_rx = rx(exclude)
all_style_words = {w for spec in aesthetics.values() for r in spec.values() for g in r for w in g}

def tag_groups(tag, cache={}):
    # which keyword groups a single tag hits (cached per unique tag)
    if tag not in cache:
        cache[tag] = [] if excl_rx.search(tag) else [i for i, (_, _, r) in enumerate(groups) if r.search(tag)]
    return cache[tag]

log = []
def note(msg):
    print(msg); log.append(f"- {msg}")

# ------------------------------------------------------------------ steps
def step1_photos(data):
    cols = ["photo_id", "photo_image_url", "photo_width", "photo_height", "photo_description",
            "ai_description", "photographer_username", "stats_views", "stats_downloads"]
    keep, total = [], 0
    for c in tqdm(read_chunks(data, "photos", cols), desc="1 photos"):
        total += len(c)
        for k in ["photo_width", "photo_height", "stats_views", "stats_downloads"]:
            c[k] = pd.to_numeric(c[k], errors="coerce")
        w, h = c.photo_width, c.photo_height
        c = c[(w >= min_side) & (h >= min_side) & (w.combine(h, max) / w.combine(h, min) <= max_ar)
              & (c.stats_views >= min_views) & c.photo_image_url.notna()]
        desc = c.photo_description.fillna("").str.strip()
        c = c.assign(caption=desc.where(desc.str.len() > 10, c.get("ai_description", pd.Series("", index=c.index)).fillna("").str.strip()))
        keep.append(c[c.caption.str.len() > 0])
    p = pd.concat(keep, ignore_index=True).drop_duplicates("photo_id")
    note(f"step 1 filter photos: {total:,} -> {len(p):,}")
    return p

def step2_aesthetics(data, p):
    ids = pd.Index(p.photo_id.unique())
    hits = defaultdict(set)   # photo_id -> set of group indices
    for c in tqdm(read_chunks(data, "keywords", ["photo_id", "keyword", "ai_service_1_confidence",
                                                 "ai_service_2_confidence", "suggested_by_user"]), desc="2 keywords"):
        c = c[ids.get_indexer(c.photo_id) >= 0]
        conf1 = pd.to_numeric(
            c["ai_service_1_confidence"], errors="coerce"
        )

        conf2 = pd.to_numeric(
            c["ai_service_2_confidence"], errors="coerce"
        ) * 100

        conf = pd.concat([conf1, conf2], axis=1).max(axis=1)
        user = c.get("suggested_by_user", pd.Series("f", index=c.index)).str.lower().eq("t")
        c = c[user | (conf >= ai_conf)].dropna(subset=["keyword"])
        for pid, tag in zip(c.photo_id, c.keyword.str.lower().str.strip()):
            for gi in tag_groups(tag):
                hits[pid].add(gi)
    cap = p.caption.str.lower()
    for gi, (_, _, r) in enumerate(tqdm(groups, desc="2 captions")):
        for pid in p.photo_id[cap.str.contains(r, na=False)]:
            hits[pid].add(gi)

    best = {}
    for pid, gs in hits.items():
        score = defaultdict(lambda: [0, 0])          # aesthetic -> [style groups, total groups]
        for gi in gs:
            a, role, _ = groups[gi]
            score[a][1] += 1
            score[a][0] += role == "style"
        ok = {a: s[1] for a, s in score.items() if s[0] >= 1 and s[1] >= 2}
        if not ok: continue
        top = max(ok.values())
        winners = [a for a, s in ok.items() if s == top]
        if len(winners) == 1: best[pid] = winners[0]
    p = p[p.photo_id.isin(best)].copy()
    p["aesthetic"] = p.photo_id.map(best)
    note(f"step 2 aesthetics: {len(p):,} photos | " + ", ".join(f"{a} {n:,}" for a, n in p.aesthetic.value_counts().items()))
    return p

def step3_conversions(data, p):
    ids = pd.Index(p.photo_id.unique())
    rows = []
    for c in tqdm(read_chunks(data, "conversions", ["photo_id", "keyword", "conversion_type"]), desc="3 conversions"):
        c = c[(ids.get_indexer(c.photo_id) >= 0) & c.keyword.notna()]
        if "conversion_type" in c: c = c[c.conversion_type.fillna("download").str.lower().eq("download")]
        rows.append(pd.DataFrame({"query": c.keyword.str.lower().str.strip(), "photo_id": c.photo_id}))
    conv = pd.concat(rows, ignore_index=True).drop_duplicates()
    conv = conv.merge(p[["photo_id", "aesthetic"]], on="photo_id")
    n = conv.groupby(["aesthetic", "query"]).photo_id.transform("nunique")
    conv = conv[n >= 2]
    p = p[p.photo_id.isin(conv.photo_id)]
    note(f"step 3 pairable: {len(p):,} photos")
    return p, conv

def step4_cap(p):
    p = p.sample(frac=1, random_state=seed).groupby("aesthetic").head(cap_per_aesthetic)
    note(f"step 4 cap {cap_per_aesthetic}/aesthetic: {len(p):,} | " + ", ".join(f"{a} {n:,}" for a, n in p.aesthetic.value_counts().items()))
    return p.reset_index(drop=True)

def step5_download(p, out, size=512, workers=16):
    import numpy as np, requests, imagehash
    from PIL import Image
    from io import BytesIO
    from concurrent.futures import ThreadPoolExecutor
    imgdir = os.path.join(out, "images"); os.makedirs(imgdir, exist_ok=True)

    def fetch(pid_url):
        pid, url = pid_url
        path = os.path.join(imgdir, f"{pid}.jpg")
        if os.path.exists(path): return pid, path
        try:
            raw = requests.get(f"{url}?w={size}&h={size}&fit=crop&fm=jpg&q=85", timeout=20).content
            Image.open(BytesIO(raw)).verify()
            open(path, "wb").write(raw); return pid, path
        except Exception:
            return pid, None

    with ThreadPoolExecutor(workers) as ex:
        res = list(tqdm(ex.map(fetch, zip(p.photo_id, p.photo_image_url)), total=len(p), desc="5 download"))
    ok, md5s, hs, n = [], set(), np.zeros(len(res), dtype=np.uint64), 0
    for pid, path in tqdm(res, desc="5 dedupe"):
        if path is None: continue
        try:
            img = Image.open(path).convert("RGB")
            if max(hi - lo for lo, hi in img.getextrema()) < 10: continue
            m = hashlib.md5(open(path, "rb").read()).hexdigest()
            h = np.uint64(int(str(imagehash.phash(img)), 16))
            if m in md5s or (n and (np.bitwise_count(hs[:n] ^ h) <= 4).any()): continue
            md5s.add(m); hs[n] = h; n += 1; ok.append(pid)
        except Exception:
            continue
    p = p[p.photo_id.isin(ok)]
    note(f"step 5 download + dedupe: {len(p):,} photos")
    return p

def step6_split(p):
    users = sorted(p.photographer_username.fillna("unknown").unique())
    random.Random(seed).shuffle(users)
    a, b = int(.8 * len(users)), int(.9 * len(users))
    split = {u: "train" for u in users[:a]} | {u: "val" for u in users[a:b]} | {u: "test" for u in users[b:]}
    p = p.assign(split=p.photographer_username.fillna("unknown").map(split))
    note("step 6 split by photographer: " + ", ".join(f"{s} {n:,}" for s, n in p.split.value_counts().items()))
    return p

def step7_pairs(p, conv):
    rnd = random.Random(seed)
    p = p.assign(liked=p.stats_downloads / p.stats_views)
    g = conv.merge(p[["photo_id", "liked", "split"]], on="photo_id")
    rows, uses = [], defaultdict(int)
    for (aes, q, split), grp in tqdm(g.groupby(["aesthetic", "query", "split"]), desc="7 pairs"):
        items = list(zip(grp.photo_id, grp.liked))
        if len(items) < 2: continue
        n = len(items)
        total_combos = n * (n - 1) // 2

        if total_combos <= 10_000:
            combos = [
                (items[i], items[j])
                for i in range(n)
                for j in range(i + 1, n)
            ]
            rnd.shuffle(combos)
        else:
            combos = (
                rnd.sample(items, 2)
                for _ in range(10_000)
            )
        k = 0
        for x, y in combos:
            hi, lo = (x, y) if x[1] >= y[1] else (y, x)
            if pd.isna(hi[1]) or pd.isna(lo[1]): continue
            if hi[1] <= lo[1] or hi[1] < margin * lo[1]: continue
            if uses[hi[0]] >= max_pairs_photo or uses[lo[0]] >= max_pairs_photo: continue
            rows.append((hi[0], lo[0], aes, q, split, hi[1], lo[1]))
            uses[hi[0]] += 1; uses[lo[0]] += 1; k += 1
            if k >= max_pairs_query: break
    pairs = pd.DataFrame(rows, columns=["winner", "loser", "aesthetic", "query", "split", "winner_liked", "loser_liked"])
    pairs = pairs.drop_duplicates(["winner", "loser"])
    t = pairs.groupby(["aesthetic", "split"]).size().unstack(fill_value=0)
    note("step 7 pairs per aesthetic x split:\n\n" + t.to_markdown() + "\n") if hasattr(t, "to_markdown") else note(f"step 7 pairs:\n{t}")
    return p, pairs

def step8_subjects_prompts(data, p):
    train_ids = set(p.photo_id[p.split == "train"])
    counts = defaultdict(int)
    for c in tqdm(read_chunks(data, "keywords", ["photo_id", "keyword"]), desc="8 subjects"):
        c = c[c.photo_id.isin(train_ids)]
        for t in c.keyword.dropna().str.lower().str.strip():
            counts[t] += 1
    subj = pd.Series(counts).sort_values(ascending=False)
    subj = subj[[s not in not_subjects and not any(w in s for w in all_style_words) and len(s) > 2 for s in subj.index]]
    subj = subj.head(n_subjects).rename_axis("subject").rename("count").reset_index()
    held = set(subj.subject.sample(min(n_heldout_subjects, len(subj) // 2), random_state=seed))

    def prompts(sub):
        return pd.DataFrame([dict(prompt=f"{s}, {a} style", subject=s, aesthetic=a) for s in sub for a in aesthetics])
    note(f"step 8 subjects: {len(subj)} ({len(subj) - len(held)} train / {len(held)} held-out)")
    return subj, prompts([s for s in subj.subject if s not in held]), prompts(sorted(held))

def step9_reference(p):
    ref = p[p.split == "test"].sample(frac=1, random_state=seed).groupby("aesthetic").head(n_reference)
    p = p.assign(is_reference=p.photo_id.isin(ref.photo_id))
    note("step 9 reference photos: " + ", ".join(f"{a} {n}" for a, n in p[p.is_reference].aesthetic.value_counts().items()))
    return p

# ------------------------------------------------------------------ main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="prep")
    ap.add_argument("--download", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    checkpoint = os.path.join(a.out, "step1_checkpoint.parquet")
    if os.path.exists(checkpoint):
        p = pd.read_parquet(checkpoint)
        note(f"Step 1 checkpoint loaded: {len(p):,} photos")
    else:
        p = step1_photos(a.data)
        p.to_parquet(checkpoint)

    p = step2_aesthetics(a.data, p)
    p.to_parquet(os.path.join(a.out, "step2_checkpoint.parquet"))

    p, conv = step3_conversions(a.data, p)
    p.to_parquet(os.path.join(a.out, "step3_photos.parquet"))
    conv.to_parquet(os.path.join(a.out, "step3_conversions.parquet"))

    p = step4_cap(p)
    if a.download: p = step5_download(p, a.out)
    else: note("step 5 skipped (no --download): no dedupe yet")
    p = step6_split(p)
    p, pairs = step7_pairs(p, conv)
    subj, train_prompts, held_prompts = step8_subjects_prompts(a.data, p)
    p = step9_reference(p)

    p = p.rename(columns={"photo_image_url": "url", "stats_views": "views", "stats_downloads": "downloads",
                          "photographer_username": "photographer"})
    p[["photo_id", "url", "aesthetic", "caption", "views", "downloads", "liked", "photographer", "split",
       "is_reference"]].to_parquet(os.path.join(a.out, "photos.parquet"), index=False)
    pairs.to_parquet(os.path.join(a.out, "pairs.parquet"), index=False)
    subj.to_csv(os.path.join(a.out, "subjects.csv"), index=False)
    train_prompts.to_csv(os.path.join(a.out, "train_prompts.csv"), index=False)
    held_prompts.to_csv(os.path.join(a.out, "heldout_prompts.csv"), index=False)
    open(os.path.join(a.out, "stats.md"), "w").write("# prep_full stats\n\n" + "\n".join(log) + "\n")
    print(f"\ndone -> {a.out}/")
