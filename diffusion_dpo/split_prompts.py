import pandas as pd
from pathlib import Path

root = Path("data/full/shards")
keys = ["aesthetic", "prompt"]

prompts = pd.read_csv("data/full/train_prompts.csv")
prompts = prompts.drop_duplicates(subset=keys)

mine = pd.read_csv(root / "anagha.csv")

assert len(mine) == 350
assert not mine.duplicated(subset=keys).any()
assert mine.groupby("aesthetic").size().eq(70).all()

# Verify my prompts exist in the original dataset
assert len(mine.merge(prompts, on=keys)) == len(mine)

# Exclude my exact prompts
remaining = prompts.merge(
    mine[keys],
    on=keys,
    how="left",
    indicator=True
)

remaining = remaining[
    remaining["_merge"] == "left_only"
].drop(columns="_merge")

assert len(remaining) == 1650

# Randomize the remaining prompts
remaining = remaining.sample(
    frac=1, random_state=42
).reset_index(drop=True)

sandy = remaining.groupby("aesthetic").head(165)
kesia = remaining.drop(sandy.index)

for name, df in [("sandy", sandy), ("kesia", kesia)]:

    df.to_csv(root / f"{name}.csv", index=False)

    leftover = df.copy()

    for run, n in enumerate([60, 60, 45], start=1):
        shard = leftover.groupby("aesthetic").head(n)
        leftover = leftover.drop(shard.index)

        shard.to_csv(
            root / f"{name}_run{run}.csv",
            index=False
        )

    assert leftover.empty

# Final overlap verification
combined = pd.concat([mine, sandy, kesia])

assert len(combined) == 2000
assert not combined.duplicated(subset=keys).any()

print("My prompts:", len(mine))
print("Sandy's prompts:", len(sandy))
print("Kesia's prompts:", len(kesia))
print("Total:", len(combined))
print("ZERO OVERLAP VERIFIED")