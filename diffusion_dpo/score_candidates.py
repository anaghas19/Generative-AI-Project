
"""Score generated SDXL candidates using trained reward heads."""

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train_reward import head, pick_device


def load_models(checkpoint_path, device):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    meta = checkpoint["meta"]
    model_name = meta["clip"]
    dim = meta["dim"]

    print("CLIP model:", model_name)
    print("Embedding dimension:", dim)

    model = CLIPModel.from_pretrained(model_name)
    model = model.to(device).eval()

    processor = CLIPProcessor.from_pretrained(model_name)

    heads = {}

    for name, state in checkpoint.items():
        if name == "meta":
            continue

        reward_head = head(dim)
        reward_head.load_state_dict(state)
        heads[name] = reward_head.to(device).eval()

    print("Loaded heads:", list(heads.keys()))

    return model, processor, heads


def load_candidates(root):
    root = Path(root).resolve()
    metadata_files = sorted(root.rglob("metadata.csv"))

    if not metadata_files:
        raise FileNotFoundError(f"No metadata found in {root}")

    frames = []

    for metadata in metadata_files:
        df = pd.read_csv(metadata)

        df["image_path"] = df["file"].apply(
            lambda f: str(metadata.parent / f)
        )

        frames.append(df)

    candidates = pd.concat(frames, ignore_index=True)

    if candidates.empty:
        raise ValueError("No candidate images found")

    if candidates.duplicated(
        subset=["prompt", "aesthetic", "seed"]
    ).any():
        raise ValueError("Duplicate candidates found")

    return candidates


@torch.inference_mode()
def score_candidates(args):
    device = pick_device()
    print("Device:", device)

    candidates = load_candidates(args.candidates)
    print("Total candidates:", len(candidates))

    model, processor, heads = load_models(args.heads, device)

    missing = set(candidates["aesthetic"]) - set(heads)

    if missing:
        raise ValueError(f"Missing reward heads: {missing}")

    results = []

    for start in tqdm(
        range(0, len(candidates), args.batch_size),
        desc="Scoring"
    ):
        batch = candidates.iloc[start:start + args.batch_size]

        images = []

        for path in batch["image_path"]:
            with Image.open(path) as img:
                image = img.convert("RGB").resize(
                    (256, 256),
                    Image.Resampling.BICUBIC
                )
                images.append(image)

        # Same CLIP embedding logic as train_reward.py
        x = processor(
            images=images,
            return_tensors="pt"
        ).to(device)

        features = F.normalize(
            model.visual_projection(
                model.vision_model(**x).pooler_output
            ),
            dim=-1
        ).float()

        # Score all images with the universal head
        universal_scores = (
            heads["universal"](features)
            .flatten().cpu().tolist()
        )

        # Score each image with its aesthetic-specific head
        specific_scores = [None] * len(batch)

        for aesthetic in batch["aesthetic"].unique():
            indices = [
                i for i, a in enumerate(batch["aesthetic"])
                if a == aesthetic
            ]

            scores = (
                heads[aesthetic](features[indices])
                .flatten().cpu().tolist()
            )

            for i, score in zip(indices, scores):
                specific_scores[i] = score

        batch = batch.copy()
        batch["reward_specific"] = specific_scores
        batch["reward_universal"] = universal_scores

        results.append(batch)

    scores = pd.concat(results, ignore_index=True)

    reward_cols = ["reward_specific", "reward_universal"]

    if not torch.isfinite(
        torch.tensor(scores[reward_cols].to_numpy())
    ).all():
        raise ValueError("Non-finite reward scores found")

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)

    scores.to_csv(output, index=False)

    print("\nReward summary:")
    print(
        scores.groupby("aesthetic")[reward_cols]
        .describe().round(3)
    )

    print(f"\nSaved {len(scores)} scored images to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--candidates", required=True)
    parser.add_argument("--heads", default="reward_full/heads.pt")
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch_size", type=int, default=32)

    score_candidates(parser.parse_args())
