
"""Generate SDXL candidates for Diffusion-DPO preference learning."""

import argparse
import csv
import hashlib
import json
import re
import time
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from diffusers import AutoPipelineForText2Image


MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"

FIELDS = [
    "file", "subject", "aesthetic", "prompt",
    "seed", "seconds"
]


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def load_pipe():
    pipe = AutoPipelineForText2Image.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
    )

    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def image_path(prompt, subject, aesthetic, seed):
    # Hash prevents filename collisions between similar prompts.
    prompt_id = hashlib.sha256(
        prompt.encode("utf-8")
    ).hexdigest()[:16]

    return (
        f"{slug(aesthetic)}/"
        f"{slug(subject)[:50]}_{prompt_id}_seed{seed}.png"
    )


def valid_image(path):
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--prompts",
        default="data/full/train_prompts.csv"
    )
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", type=int, nargs="+",
               default=[0, 1, 2, 3, 4, 5])
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance", type=float, default=7.0)
    p.add_argument("--resolution", type=int, default=1024)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--max_prompts", type=int, default=None)
    p.add_argument("--aesthetic", default=None)

    args = p.parse_args()

    if args.batch_size < 1 or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Invalid batch size or duplicate seeds")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # Read dataset-informed prompts.
    prompts = pd.read_csv(args.prompts)

    required = ["prompt", "subject", "aesthetic"]

    if not set(required).issubset(prompts.columns):
        raise ValueError("Missing required prompt columns")

    prompts = prompts.dropna(subset=required)

    if args.aesthetic:
        prompts = prompts[
            prompts.aesthetic == args.aesthetic
        ]

    prompts = prompts.drop_duplicates(subset=required)

    if args.max_prompts is not None:
        prompts = prompts.head(args.max_prompts)

    jobs = []

    for row in prompts.itertuples(index=False):
        for seed in args.seeds:
            jobs.append({
                "file": image_path(
                    row.prompt, row.subject,
                    row.aesthetic, seed
                ),
                "subject": row.subject,
                "aesthetic": row.aesthetic,
                "prompt": row.prompt,
                "seed": seed,
            })

    print(f"Prompts: {len(prompts)}")
    print(f"Candidates: {len(jobs)}")

    if not jobs:
        raise ValueError("No generation jobs found")

    # Save generation settings and prevent incompatible resumes.
    config = {
        "model": MODEL_ID,
        "resolution": args.resolution,
        "steps": args.steps,
        "guidance_scale": args.guidance,
        "precision": "float16",
        "batch_size": args.batch_size,
    }

    config_path = out / "config.json"

    if config_path.exists():
        previous = json.loads(config_path.read_text())

        if previous != config:
            raise ValueError(
                "Generation settings changed. "
                "Use a different output directory."
            )
    else:
        config_path.write_text(
            json.dumps(config, indent=2)
        )

    # Resume using existing valid images.
    meta_path = out / "metadata.csv"
    existing = {}

    if meta_path.exists():
        with open(meta_path) as f:
            for row in csv.DictReader(f):
                if valid_image(out / row["file"]):
                    existing[row["file"]] = row

    pending = [
        job for job in jobs
        if job["file"] not in existing
    ]

    print(f"Already generated: {len(jobs) - len(pending)}")
    print(f"Remaining: {len(pending)}")

    # Rewrite metadata to remove invalid or duplicate records.
    with open(meta_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(existing.values())

    if not pending:
        print("Generation already complete.")
        return

    # Load SDXL only if generation is required.
    pipe = load_pipe()

    print("GPU:", torch.cuda.get_device_name(0))
    print("Scheduler:", type(pipe.scheduler).__name__)

    # Warm up CUDA.
    pipe(
        prompt="warm up",
        num_inference_steps=2,
        height=args.resolution,
        width=args.resolution,
    )

    start = time.perf_counter()

    with open(meta_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)

        for i in range(0, len(pending), args.batch_size):

            batch = pending[i:i + args.batch_size]

            generators = [
                torch.Generator("cpu").manual_seed(j["seed"])
                for j in batch
            ]

            torch.cuda.synchronize()
            t0 = time.perf_counter()

            with torch.inference_mode():
                images = pipe(
                    prompt=[j["prompt"] for j in batch],
                    generator=generators,
                    num_inference_steps=args.steps,
                    guidance_scale=args.guidance,
                    height=args.resolution,
                    width=args.resolution,
                ).images

            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0

            for job, img in zip(batch, images):
                path = out / job["file"]
                path.parent.mkdir(parents=True, exist_ok=True)

                temp_path = path.with_suffix(".tmp")
                img.save(temp_path, format="PNG")
                temp_path.replace(path)

                writer.writerow({
                    **job,
                    "seconds": round(elapsed / len(batch), 3)
                })

                f.flush()

            completed = i + len(batch)

            print(
                f"[{completed}/{len(pending)}] "
                f"{elapsed / len(batch):.2f}s/image"
            )

    info = {
        **config,
        "prompt_file": args.prompts,
        "seeds": args.seeds,
        "n_prompts": len(prompts),
        "n_candidates": len(jobs),
        "new_images": len(pending),
        "gpu": torch.cuda.get_device_name(0),
        "scheduler": type(pipe.scheduler).__name__,
        "elapsed_minutes": round(
            (time.perf_counter() - start) / 60, 2
        ),
        "peak_gpu_memory_gb": round(
            torch.cuda.max_memory_allocated() / 1024**3, 2
        ),
    }

    (out / "run_info.json").write_text(
        json.dumps(info, indent=2)
    )

    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
