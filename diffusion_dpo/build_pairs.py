
"""Construct Diffusion-DPO preference pairs from scored candidates."""

import argparse
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm


def select_pairs(group, reward_col, strategy):
    # Sort candidates from highest to lowest reward
    ranked = group.sort_values(
        [reward_col, "seed"],
        ascending=[False, True]
    ).reset_index(drop=True)

    n = len(ranked)
    k = n // 2

    if strategy == "best_worst":
        indices = [(0, n - 1)]

    elif strategy == "rank_matched":
        indices = [
            (i, n - 1 - i)
            for i in range(k)
        ]

    elif strategy == "top_bottom":
        indices = product(
            range(k),
            range(n - k, n)
        )

    elif strategy == "all":
        indices = combinations(range(n), 2)

    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    return [
        (ranked.iloc[i], ranked.iloc[j])
        for i, j in indices
    ]


def build_pairs(scores, reward_col, args):
    pairs = []
    skipped_groups = 0
    skipped_pairs = 0

    groups = scores.groupby(["aesthetic", "prompt"])

    for (aesthetic, prompt), group in tqdm(
        groups,
        desc=f"Building {reward_col} pairs",
        total=groups.ngroups
    ):
        # Require the expected number of candidates
        if len(group) != args.expected_candidates:
            skipped_groups += 1
            continue

        candidates = select_pairs(
            group,
            reward_col,
            args.strategy
        )

        for chosen, rejected in candidates:

            chosen_reward = float(chosen[reward_col])
            rejected_reward = float(rejected[reward_col])

            gap = chosen_reward - rejected_reward

            # Remove ties and low-confidence preferences
            if gap <= 0 or gap < args.min_gap:
                skipped_pairs += 1
                continue

            pairs.append({
                "prompt": prompt,
                "subject": chosen["subject"],
                "aesthetic": aesthetic,

                "chosen": chosen["image_path"],
                "rejected": rejected["image_path"],

                "chosen_seed": int(chosen["seed"]),
                "rejected_seed": int(rejected["seed"]),

                "chosen_reward": chosen_reward,
                "rejected_reward": rejected_reward,
                "reward_gap": gap,

                "reward_type": reward_col
            })

    print(f"\nIncomplete prompt groups skipped: {skipped_groups}")
    print(f"Low-gap or tied pairs skipped: {skipped_pairs}")

    if not pairs:
        raise ValueError(f"No valid pairs for {reward_col}")

    return pd.DataFrame(pairs)


def save_pairs(pairs, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pairs.to_csv(output_path, index=False)

    print(f"\nSaved {len(pairs)} pairs to {output_path}")

    summary = pairs.groupby("aesthetic").agg(
        pairs=("prompt", "size"),
        prompts=("prompt", "nunique"),
        mean_gap=("reward_gap", "mean"),
        median_gap=("reward_gap", "median"),
        min_gap=("reward_gap", "min"),
        max_gap=("reward_gap", "max")
    )

    print(summary.round(4).to_string())


def main(args):
    scores = pd.read_csv(args.scores)

    required = {
        "prompt",
        "subject",
        "aesthetic",
        "seed",
        "image_path",
        "reward_specific",
        "reward_universal"
    }

    missing = required - set(scores.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if scores.empty:
        raise ValueError("No scored candidates found")

    if scores[list(required)].isna().any().any():
        raise ValueError("Missing candidate values found")

    if not np.isfinite(
        scores[
            ["reward_specific", "reward_universal"]
        ].to_numpy()
    ).all():
        raise ValueError("Non-finite reward scores found")

    if scores.duplicated(
        ["prompt", "aesthetic", "seed"]
    ).any():
        raise ValueError("Duplicate candidates found")

    if args.expected_candidates < 2:
        raise ValueError("At least two candidates required")

    if args.min_gap < 0:
        raise ValueError("min_gap must be non-negative")

    print("Scored images:", len(scores))
    print("Unique prompts:", scores["prompt"].nunique())
    print("Pairing strategy:", args.strategy)
    print("Minimum reward gap:", args.min_gap)

    output = Path(args.out)

    # Construct aesthetic-specific preference pairs
    specific = build_pairs(
        scores,
        "reward_specific",
        args
    )

    save_pairs(
        specific,
        output / "pairs_specific.csv"
    )

    # Save independent datasets for each aesthetic
    for aesthetic, group in specific.groupby("aesthetic"):
        slug = aesthetic.replace(" ", "_")

        save_pairs(
            group,
            output / "specific" / f"{slug}.csv"
        )

    # Construct universal preference pairs
    universal = build_pairs(
        scores,
        "reward_universal",
        args
    )

    save_pairs(
        universal,
        output / "pairs_universal.csv"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--scores", required=True)
    parser.add_argument("--out", required=True)

    parser.add_argument(
        "--strategy",
        choices=[
            "best_worst",
            "rank_matched",
            "top_bottom",
            "all"
        ],
        default="top_bottom"
    )

    parser.add_argument(
        "--min_gap",
        type=float,
        default=0.0
    )

    parser.add_argument(
        "--expected_candidates",
        type=int,
        default=6
    )

    main(parser.parse_args())
