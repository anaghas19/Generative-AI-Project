"""
dump every keyword / search term / collection title with counts, to pick aesthetics.
usage:
  python keyword_explorer.py --data unsplash-research-dataset-lite-latest/ --out explore/
outputs (open in excel / vscode, sort + ctrl-f):
  keywords_all.csv       every tag: how many photos, how many with a confident tag
  searches_all.csv       every search term that led to a download (needs conversions.tsv000)
  collections_all.csv    every collection title (needs collections.tsv000)
  style_candidates.csv   rows from all three that look like style/aesthetic words
"""
import argparse, glob, os, re
import pandas as pd

# words that hint at a look/vibe rather than a subject. extend as you browse.
style_vocab = ["minimal", "moody", "dark", "pastel", "vintage", "retro", "film", "analog", "aesthetic",
               "golden hour", "sunset", "black and white", "monochrome", "cozy", "hygge", "boho", "cottage",
               "neon", "cyberpunk", "vaporwave", "academia", "grunge", "dreamy", "ethereal", "warm", "cold",
               "bright", "soft", "muted", "vibrant", "colorful", "earthy", "rustic", "industrial", "modern",
               "abstract", "surreal", "cinematic", "dramatic", "calm", "serene", "elegant", "luxury", "y2k",
               "romantic", "whimsical", "gothic", "tropical", "scandinavian", "japandi", "bokeh", "matte"]

def load(data, name):
    files = sorted(f for f in glob.glob(os.path.join(data, f"{name}.tsv*")) if not f.endswith(".zip"))
    if not files:
        print(f"!! no {name}.tsv000, skipping"); return None
    return pd.concat([pd.read_csv(f, sep="\t", low_memory=False) for f in files], ignore_index=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="explore")
    ap.add_argument("--conf", type=float, default=40)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pat = r"\b(?:" + "|".join(map(re.escape, style_vocab)) + r")"
    cands = []

    # 1. keywords
    kw = load(a.data, "keywords")
    kw["keyword"] = kw.keyword.astype(str).str.lower().str.strip()
    conf = kw[["ai_service_1_confidence", "ai_service_2_confidence"]].max(axis=1)
    kw["confident"] = (conf >= a.conf) | (kw.get("confirmed_by_ai_service_3", "").astype(str).str.lower() == "t")
    kw["by_user"] = kw.suggested_by_user.astype(str).str.lower() == "t"
    k = (kw.groupby("keyword")
           .agg(photos=("photo_id", "nunique"), confident=("confident", "sum"), by_user=("by_user", "sum"))
           .sort_values("photos", ascending=False).reset_index())
    k.to_csv(os.path.join(a.out, "keywords_all.csv"), index=False)
    print(f"keywords: {len(k)} unique. top 40:\n", k.head(40).to_string(index=False))
    cands.append(k[k.keyword.str.contains(pat)].rename(columns={"keyword": "term", "photos": "count"})
                 .assign(source="keyword")[["source", "term", "count"]])

    # 2. search terms (what people typed before downloading)
    conv = load(a.data, "conversions")
    if conv is not None:
        conv["keyword"] = conv.keyword.astype(str).str.lower().str.strip()
        s = (conv.groupby("keyword").agg(downloads=("photo_id", "size"), photos=("photo_id", "nunique"))
                 .sort_values("downloads", ascending=False).reset_index())
        s.to_csv(os.path.join(a.out, "searches_all.csv"), index=False)
        print(f"\nsearch terms: {len(s)} unique. top 40:\n", s.head(40).to_string(index=False))
        cands.append(s[s.keyword.str.contains(pat)].rename(columns={"keyword": "term", "downloads": "count"})
                     .assign(source="search")[["source", "term", "count"]])

    # 3. collection titles (how people group photos)
    coll = load(a.data, "collections")
    if coll is not None:
        title = next(c for c in coll.columns if "title" in c)
        coll[title] = coll[title].astype(str).str.lower().str.strip()
        c = coll.groupby(title).photo_id.nunique().sort_values(ascending=False).rename("photos").reset_index()
        c.to_csv(os.path.join(a.out, "collections_all.csv"), index=False)
        print(f"\ncollections: {len(c)} unique titles. top 40:\n", c.head(40).to_string(index=False))
        cands.append(c[c[title].str.contains(pat)].rename(columns={title: "term", "photos": "count"})
                     .assign(source="collection")[["source", "term", "count"]])

    st = pd.concat(cands).sort_values("count", ascending=False)
    st.to_csv(os.path.join(a.out, "style_candidates.csv"), index=False)
    print(f"\nstyle-looking terms: {len(st)}. top 60:\n", st.head(60).to_string(index=False))