"""Did DPO raise the reward it was trained on?

Scores eval images with the CLIP reward heads (heads.pt from train_reward.py)
and compares each adapter run to the baseline on the SAME prompt + seed.

Example (Colab, Drive mounted):
  python reward_eval.py --heads /path/heads.pt \
      --run baseline=/content/drive/MyDrive/baseline/outputs/baseline_heldout \
      --run universal_400=$EV/universal --run universal_1200=$EV/universal_1200 \
      --run clean_girl=$EV/clean_girl --run sunkissed=$EV/sunkissed ... \
      --out reward_eval

The first --run is the reference (baseline). Images are matched by their path
inside the run folder, e.g. clean_girl/bicycle_seed0.png.

Writes: per_image.csv, summary.csv (printed too).
  universal_head : score from the universal head (what the universal adapter was trained on)
  own_head       : score from the image's own aesthetic head (what each specific adapter was trained on)
  diff           : adapter score minus baseline score on the same prompt+seed (paired)
  win_rate       : % of images where the adapter scores higher than the baseline (chance = 50)
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image


def norm(s):
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")


def head(d, hidden):
    return nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden, 1))


def load_heads(path):
    ck = torch.load(path, map_location="cpu")
    meta = ck["meta"]
    heads = {}
    for k, sd in ck.items():
        if k == "meta":
            continue
        m = head(meta["dim"], meta["hidden"])
        m.load_state_dict(sd)
        heads[norm(k)] = m.eval()
    return heads, meta["clip"]


def embed(paths, model_name, device, bs=32):
    # Same pipeline as train_reward.py: pooled vision output -> projection -> L2 normalize.
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(model_name).to(device).eval()
    proc = CLIPProcessor.from_pretrained(model_name)
    out = []
    with torch.no_grad():
        for k in range(0, len(paths), bs):
            ims = [Image.open(p).convert("RGB") for p in paths[k:k + bs]]
            x = proc(images=ims, return_tensors="pt").to(device)
            f = model.visual_projection(model.vision_model(**x).pooler_output)
            out.append(nn.functional.normalize(f, dim=-1).float().cpu())
            print(f"  embedded {min(k + bs, len(paths))}/{len(paths)}", end="\r")
    print()
    return torch.cat(out)


def collect(name, folder):
    folder = Path(folder)
    rows = [dict(run=name, key=str(p.relative_to(folder)), path=str(p), aesthetic=p.parent.name)
            for p in sorted(folder.rglob("*.png"))]
    print(f"{name}: {len(rows)} images in {folder}")
    return rows


def paired(g):
    d = g["diff"].to_numpy()
    n = len(d)
    return dict(n=n, mean_diff=d.mean(), se=d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan,
                win_rate=100 * (d > 0).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--heads", required=True)
    p.add_argument("--run", action="append", required=True, help="name=folder; first one is the baseline")
    p.add_argument("--out", default="reward_eval")
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    heads, clip_name = load_heads(a.heads)
    print("heads:", sorted(heads), "| clip:", clip_name, "| device:", device)

    runs = [r.split("=", 1) for r in a.run]
    base_name = runs[0][0]
    df = pd.DataFrame([row for name, folder in runs for row in collect(name, folder)])
    if df.empty:
        raise SystemExit("no images found")

    emb = embed(df["path"].tolist(), clip_name, device)
    with torch.no_grad():
        df["universal_head"] = heads["universal"](emb).squeeze(-1).numpy()
        own = np.full(len(df), np.nan)
        for aes, idx in df.groupby("aesthetic").groups.items():
            pos = np.asarray(df.index.get_indexer(idx))
            if norm(aes) in heads:
                own[pos] = heads[norm(aes)](emb[torch.as_tensor(pos)]).squeeze(-1).numpy()
            else:
                print(f"warning: no head for aesthetic folder '{aes}'")
        df["own_head"] = own

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.drop(columns="path").to_csv(out / "per_image.csv", index=False)

    base = df[df.run == base_name].set_index("key")
    rows = []
    for name, _ in runs[1:]:
        r = df[df.run == name].set_index("key")
        common = r.index.intersection(base.index)
        if len(common) < len(r):
            print(f"warning: {name}: {len(r) - len(common)} images have no baseline match")
        for score in ("universal_head", "own_head"):
            m = pd.DataFrame(dict(aesthetic=r.loc[common, "aesthetic"],
                                  diff=r.loc[common, score] - base.loc[common, score]))
            for aes, g in list(m.groupby("aesthetic")) + [("ALL", m)]:
                rows.append(dict(run=name, score=score, aesthetic=aes, **paired(g)))

    summ = pd.DataFrame(rows)
    summ.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nAdapter minus baseline, same prompt + seed (positive = adapter scores higher; win_rate chance = 50):")
    print(summ[summ.aesthetic == "ALL"].drop(columns="aesthetic").round(3).to_string(index=False))
    print("\nPer aesthetic:")
    print(summ[summ.aesthetic != "ALL"].round(3).to_string(index=False))
    print(f"\nsaved -> {out}/per_image.csv, {out}/summary.csv")


if __name__ == "__main__":
    main()
