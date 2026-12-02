"""Score images with CLIP.

1) Sanity check on REAL Unsplash photos (do this first; it proves the metric works):
     python score.py --real_dir data/unsplash_check --out results/sanity
   Folder layout: data/unsplash_check/minimalist/*.jpg, .../boho/, .../pink/,
                  .../cottagecore/, .../dark_academia/   (~20 photos each)

2) Score the generated baseline images:
     python score.py --images outputs/baseline --out results/baseline

Metrics
  - aesthetic accuracy: CLIP picks which of the 5 aesthetics the image looks like (chance = 20%)
  - CLIP score (generated images only): 100 * max(cos(image, prompt), 0)

Writes: per_image.csv, summary.csv, summary.md, confusion.png, summary.json
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from config import AESTHETICS

CLIP_ID = "openai/clip-vit-large-patch14"
# Several phrasings per aesthetic, averaged ("prompt ensembling") -> more stable classifier.
TEMPLATES = [
    "a photo with a {} aesthetic.",
    "an image in {} style.",
    "{} aesthetic.",
    "a {} style picture.",
]
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}


# We call the CLIP sub-modules directly (encoder -> pooled output -> projection) instead of
# get_text_features / get_image_features, whose return type changed in newer transformers versions.
@torch.no_grad()
def embed_texts(model, proc, texts, device, bs=64):
    out = []
    for i in range(0, len(texts), bs):
        inp = proc(text=texts[i:i + bs], return_tensors="pt", padding=True, truncation=True).to(device)
        pooled = model.text_model(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"]).pooler_output
        out.append(F.normalize(model.text_projection(pooled), dim=-1).cpu())
    return torch.cat(out)


@torch.no_grad()
def embed_images(model, proc, paths, device, bs=32):
    out = []
    for i in range(0, len(paths), bs):
        imgs = [Image.open(p).convert("RGB") for p in paths[i:i + bs]]
        inp = proc(images=imgs, return_tensors="pt").to(device)
        pooled = model.vision_model(pixel_values=inp["pixel_values"]).pooler_output
        out.append(F.normalize(model.visual_projection(pooled), dim=-1).cpu())
    return torch.cat(out)


def aesthetic_embeddings(model, proc, device):
    rows = []
    for a in AESTHETICS:
        e = embed_texts(model, proc, [t.format(a) for t in TEMPLATES], device).mean(0)
        rows.append(F.normalize(e, dim=-1))
    return torch.stack(rows)


def load_generated(images_dir):
    d = Path(images_dir)
    meta = pd.read_csv(d / "metadata.csv")
    return [str(d / f) for f in meta["file"]], meta["aesthetic"].tolist(), meta["prompt"].tolist()


def load_real(real_dir):
    paths, labels = [], []
    for sub in sorted(Path(real_dir).iterdir()):
        if not sub.is_dir():
            continue
        a = sub.name.replace("_", " ").lower()
        if a not in AESTHETICS:
            raise SystemExit(f"Folder '{sub.name}' is not one of {AESTHETICS} (use dark_academia for dark academia)")
        for f in sorted(sub.iterdir()):
            if f.suffix.lower() in IMG_EXT:
                paths.append(str(f))
                labels.append(a)
    if not paths:
        raise SystemExit(f"No images found under {real_dir}")
    return paths, labels, None


def reference_centroids(emb, labels):
    """Average CLIP image embedding of the real photos of each aesthetic (one 'prototype' per aesthetic)."""
    labels = np.array(labels)
    return F.normalize(torch.stack([emb[torch.from_numpy(labels == a)].mean(0) for a in AESTHETICS]), dim=-1)


def leave_one_out_predict(emb, labels):
    """Nearest-centroid prediction for real photos, leaving each photo out of its own centroid."""
    labels = np.array(labels)
    sums = torch.stack([emb[torch.from_numpy(labels == a)].sum(0) for a in AESTHETICS])
    counts = torch.tensor([(labels == a).sum() for a in AESTHETICS], dtype=emb.dtype)
    preds = []
    for x, a in zip(emb, labels):
        k = AESTHETICS.index(a)
        s, c = sums.clone(), counts.clone()
        s[k] -= x
        c[k] -= 1
        cent = F.normalize(s / c.clamp(min=1)[:, None], dim=-1)
        preds.append(int((cent @ x).argmax()))
    return preds


def plot_confusion(df, path, title, pred_col="predicted", xlabel="CLIP's guess"):
    cm = pd.crosstab(df["aesthetic"], df[pred_col]).reindex(index=AESTHETICS, columns=AESTHETICS, fill_value=0)
    norm = cm.div(cm.sum(1).replace(0, 1), axis=0)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(norm.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(AESTHETICS)), AESTHETICS, rotation=30, ha="right")
    ax.set_yticks(range(len(AESTHETICS)), AESTHETICS)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Target aesthetic")
    ax.set_title(title)
    for i in range(len(AESTHETICS)):
        for j in range(len(AESTHETICS)):
            v = norm.values[i, j]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", color="white" if v > 0.5 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--images", help="folder written by generate.py")
    src.add_argument("--real_dir", help="folder of real photos, one subfolder per aesthetic")
    p.add_argument("--reference_dir", default=None,
                   help="real photos per aesthetic; adds a metric grounded in what the community's photos look like")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(CLIP_ID).to(device).eval()
    proc = CLIPProcessor.from_pretrained(CLIP_ID)

    paths, labels, prompts = load_generated(args.images) if args.images else load_real(args.real_dir)
    img = embed_images(model, proc, paths, device)
    cls = aesthetic_embeddings(model, proc, device)
    pred = (img @ cls.T).argmax(1).tolist()

    df = pd.DataFrame(dict(file=paths, aesthetic=labels, predicted=[AESTHETICS[k] for k in pred]))
    df["correct"] = df["aesthetic"] == df["predicted"]
    if prompts is not None:
        txt = embed_texts(model, proc, prompts, device)
        df["clip_score"] = (100 * (img * txt).sum(-1).clamp(min=0)).numpy()

    # Reference metric: is the image closest to the REAL photos of its target aesthetic?
    if args.real_dir:
        ref_pred = leave_one_out_predict(img, labels)
    elif args.reference_dir:
        rpaths, rlabels, _ = load_real(args.reference_dir)
        cent = reference_centroids(embed_images(model, proc, rpaths, device), rlabels)
        sims = img @ cent.T
        ref_pred = sims.argmax(1).tolist()
        df["ref_sim_own"] = sims[torch.arange(len(df)), torch.tensor([AESTHETICS.index(a) for a in labels])].numpy()
    else:
        ref_pred = None
    if ref_pred is not None:
        df["ref_predicted"] = [AESTHETICS[k] for k in ref_pred]
        df["ref_correct"] = df["aesthetic"] == df["ref_predicted"]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_image.csv", index=False)

    rows = []
    for a in AESTHETICS + ["ALL"]:
        g = df if a == "ALL" else df[df["aesthetic"] == a]
        n, acc = len(g), g["correct"].mean() if len(g) else float("nan")
        row = dict(aesthetic=a, n=n, accuracy=acc, accuracy_se=math.sqrt(acc * (1 - acc) / n) if n else float("nan"))
        if "clip_score" in g:
            row.update(clip_score_mean=g["clip_score"].mean(), clip_score_std=g["clip_score"].std())
        if "ref_correct" in g:
            r = g["ref_correct"].mean() if n else float("nan")
            row.update(ref_accuracy=r, ref_accuracy_se=math.sqrt(r * (1 - r) / n) if n else float("nan"))
        if "ref_sim_own" in g:
            row.update(ref_sim_own_mean=g["ref_sim_own"].mean())
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)

    cols = list(summary.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in summary.iterrows():
        lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")

    title = "Real Unsplash photos" if args.real_dir else "Baseline: SDXL + prompt"
    plot_confusion(df, out / "confusion.png", title)
    if "ref_predicted" in df:
        plot_confusion(df, out / "confusion_reference.png", title + " (vs. real photos)",
                       pred_col="ref_predicted", xlabel="Closest real-photo aesthetic")
    (out / "summary.json").write_text(json.dumps(dict(clip_model=CLIP_ID, templates=TEMPLATES,
                                                      results=summary.to_dict("records")), indent=2, default=float))
    print("\n".join(lines))
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()
