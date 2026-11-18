"""
html gallery: sample photos for each keyword, side by side. no download needed (loads from unsplash urls).
usage:
  python gallery.py --data unsplash-research-dataset-lite-latest/ --kw "moody,minimal,neon,bokeh,black and white"
  open gallery.html
"""
import argparse, glob, os, html
import pandas as pd

def load(data, name):
    files = sorted(f for f in glob.glob(os.path.join(data, f"{name}.tsv*")) if not f.endswith(".zip"))
    return pd.concat([pd.read_csv(f, sep="\t", low_memory=False) for f in files], ignore_index=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--kw", required=True, help="comma-separated keywords (exact tag match)")
    ap.add_argument("--n", type=int, default=30, help="photos per keyword")
    ap.add_argument("--out", default="gallery.html")
    a = ap.parse_args()

    kws = [k.strip().lower() for k in a.kw.split(",") if k.strip()]
    kw = load(a.data, "keywords")
    kw["keyword"] = kw.keyword.astype(str).str.lower().str.strip()
    photos = load(a.data, "photos")[["photo_id", "photo_image_url", "photo_url"]]

    parts = ["<html><head><meta charset='utf-8'><title>keyword gallery</title><style>"
             "body{font-family:sans-serif;background:#111;color:#eee;margin:20px}"
             "h2{margin:28px 0 8px}.g{display:grid;grid-template-columns:repeat(auto-fill,180px);gap:6px}"
             "img{width:180px;height:180px;object-fit:cover;border-radius:4px}"
             "nav a{color:#9cf;margin-right:12px}</style></head><body>"]
    parts.append("<nav>" + "".join(f"<a href='#{i}'>{html.escape(k)}</a>" for i, k in enumerate(kws)) + "</nav>")
    for i, k in enumerate(kws):
        ids = kw.photo_id[kw.keyword == k].drop_duplicates()
        sample = photos[photos.photo_id.isin(ids)].sample(min(a.n, len(ids)), random_state=0) if len(ids) else photos.head(0)
        parts.append(f"<h2 id='{i}'>{html.escape(k)} <small>({len(ids)} photos, showing {len(sample)})</small></h2><div class='g'>")
        for r in sample.itertuples():
            parts.append(f"<a href='{r.photo_url}' target='_blank'>"
                         f"<img loading='lazy' src='{r.photo_image_url}?w=360&h=360&fit=crop&q=70'></a>")
        parts.append("</div>")
    parts.append("</body></html>")
    open(a.out, "w").write("".join(parts))
    print(f"wrote {a.out} -> open it in your browser")