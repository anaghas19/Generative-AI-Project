import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def compute_gaps(df, reward_col):
    gaps = []
    skipped = 0

    for (aesthetic, prompt), group in df.groupby(
        ["aesthetic", "prompt"]
    ):
        if len(group) != 6 or group["seed"].nunique() != 6:
            skipped += 1
            continue

        scores = group[reward_col].to_numpy()

        for i, j in combinations(range(len(scores)), 2):
            gaps.append({
                "aesthetic": aesthetic,
                "prompt": prompt,
                "gap": abs(scores[i] - scores[j])
            })

    print(f"Skipped incomplete prompts: {skipped}")

    return pd.DataFrame(gaps)


def summarize_scores(df, reward_col):
    print(f"\nReward score distribution: {reward_col}")

    stats = df.groupby("aesthetic")[reward_col].agg(
        ["count", "mean", "std", "min", "median", "max"]
    )

    print(stats.round(4).to_string())


def summarize_gaps(gaps):
    print("\nReward gap distribution:")

    stats = gaps.groupby("aesthetic")["gap"].describe(
        percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]
    )

    print(stats.round(4).to_string())


def analyze_thresholds(gaps):
    thresholds = [
        0.0, 0.05, 0.1, 0.2, 0.3,
        0.5, 0.75, 1.0, 1.5, 2.0
    ]

    rows = []

    for aesthetic, group in gaps.groupby("aesthetic"):
        for threshold in thresholds:

            retained = (
                (group["gap"] > 0)
                & (group["gap"] >= threshold)
            )

            count = retained.sum()

            rows.append({
                "aesthetic": aesthetic,
                "threshold": threshold,
                "pairs_retained": count,
                "percent_retained": 100 * count / len(group),
                "prompts_retained": group.loc[
                    retained, "prompt"
                ].nunique()
            })

    results = pd.DataFrame(rows)

    print("\nPercentage of pairs retained:")

    table = results.pivot(
        index="threshold",
        columns="aesthetic",
        values="percent_retained"
    )

    print(table.round(1).to_string())

    print("\nNumber of pairs retained:")

    table = results.pivot(
        index="threshold",
        columns="aesthetic",
        values="pairs_retained"
    )

    print(table.to_string())

    return results


def plot_distributions(df, gaps, reward_col, out):
    aesthetics = sorted(df["aesthetic"].unique())

    # Raw reward distributions
    fig, axes = plt.subplots(
        1, len(aesthetics),
        figsize=(18, 4)
    )

    for ax, aesthetic in zip(axes, aesthetics):
        scores = df.loc[
            df["aesthetic"] == aesthetic,
            reward_col
        ]

        ax.hist(scores, bins=30, alpha=0.8)
        ax.set_title(aesthetic)
        ax.set_xlabel("Reward score")
        ax.set_ylabel("Frequency")

    fig.suptitle(f"Reward scores: {reward_col}")
    fig.tight_layout()
    fig.savefig(out / f"{reward_col}_scores.png", dpi=150)
    plt.close(fig)

    # Reward gap distributions
    fig, axes = plt.subplots(
        1, len(aesthetics),
        figsize=(18, 4)
    )

    for ax, aesthetic in zip(axes, aesthetics):
        values = gaps.loc[
            gaps["aesthetic"] == aesthetic,
            "gap"
        ]

        ax.hist(values, bins=40, alpha=0.8)

        ax.axvline(
            values.median(),
            linestyle="--",
            color="black",
            label=f"Median: {values.median():.3f}"
        )

        ax.set_title(aesthetic)
        ax.set_xlabel("Absolute reward gap")
        ax.set_ylabel("Frequency")
        ax.legend()

    fig.suptitle(f"Preference gaps: {reward_col}")
    fig.tight_layout()
    fig.savefig(out / f"{reward_col}_gaps.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--scores", required=True)
    parser.add_argument("--out", required=True)

    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.scores)

    assert not df.duplicated(
        subset=["aesthetic", "prompt", "seed"]
    ).any(), "Duplicate candidates found"

    assert np.isfinite(
        df[["reward_specific", "reward_universal"]]
        .to_numpy()
    ).all(), "Invalid reward scores"

    print("Total images:", len(df))
    print("Total prompts:",
          df.groupby(["aesthetic", "prompt"]).ngroups)

    for reward_col in [
        "reward_specific",
        "reward_universal"
    ]:
        print("\n" + "=" * 70)
        print(reward_col.upper())
        print("=" * 70)

        summarize_scores(df, reward_col)

        gaps = compute_gaps(df, reward_col)

        if gaps.empty:
            raise ValueError("No complete prompt groups found")

        print("Possible pairs:", len(gaps))

        summarize_gaps(gaps)

        retention = analyze_thresholds(gaps)

        retention.to_csv(
            out / f"{reward_col}_thresholds.csv",
            index=False
        )

        plot_distributions(
            df, gaps, reward_col, out
        )

    print("\nAnalysis saved to:", out)


if __name__ == "__main__":
    main()