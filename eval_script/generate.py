"""Baseline: pretrained SDXL with the aesthetic added to the prompt. No training.

Usage:
  python generate.py                          # SDXL, 20 subjects x 5 aesthetics x 2 seeds = 200 images
  python generate.py --n_subjects 4           # quick test run (40 images)
  python generate.py --prompts ../data/full/heldout_prompts.csv --out outputs/baseline_heldout
                                              # use a prompts CSV (columns: prompt, subject, aesthetic)
  python generate.py --offload                # GPUs with ~16GB (e.g. T4): slower but fits
  python generate.py --model sd15 --out outputs/baseline_sd15   # fallback if SDXL won't fit

Safe to re-run: images that already exist are skipped (handy if Colab disconnects).
Writes: <out>/<aesthetic>/<subject>_seed<k>.png, <out>/metadata.csv, <out>/run_info.json
"""
import argparse
import csv
import json
import re
import time
from pathlib import Path

import torch
from diffusers import AutoPipelineForText2Image

from config import AESTHETICS, PROMPT_TEMPLATE, SUBJECTS

MODELS = {
    "sdxl": ("stabilityai/stable-diffusion-xl-base-1.0", 1024),
    "sd15": ("stable-diffusion-v1-5/stable-diffusion-v1-5", 512),
}
FIELDS = ["file", "subject", "aesthetic", "prompt", "seed", "seconds"]


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def load_pipe(model_key, offload):
    model_id, _ = MODELS[model_key]
    kwargs = dict(torch_dtype=torch.float16, use_safetensors=True)
    if model_key == "sd15":
        # SD1.5's NSFW filter sometimes blacks out harmless images (e.g. outfits),
        # which would corrupt the metrics.
        kwargs["safety_checker"] = None
    try:
        pipe = AutoPipelineForText2Image.from_pretrained(model_id, variant="fp16", **kwargs)
    except Exception:
        pipe = AutoPipelineForText2Image.from_pretrained(model_id, **kwargs)
    if offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="outputs/baseline")
    p.add_argument("--model", choices=list(MODELS), default="sdxl")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance", type=float, default=7.0)
    p.add_argument("--n_subjects", type=int, default=len(SUBJECTS))
    p.add_argument("--prompts", default=None, help="CSV with prompt, subject, aesthetic columns")
    p.add_argument("--lora", default=None, help="path to a trained LoRA adapter (folder or .safetensors)")
    p.add_argument("--only_aesthetic", default=None, help="only generate prompts for this aesthetic")
    p.add_argument("--offload", action="store_true", help="CPU offload for ~16GB GPUs")
    args = p.parse_args()

    model_id, res = MODELS[args.model]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pipe = load_pipe(args.model, args.offload)
    if args.lora:
        pipe.load_lora_weights(args.lora)
        print("loaded LoRA:", args.lora)

    meta_path = out / "metadata.csv"
    done = set()
    if meta_path.exists():
        with open(meta_path) as f:
            done = {r["file"] for r in csv.DictReader(f)}
    write_header = not meta_path.exists()

    if args.prompts:
        import pandas as pd
        rows = pd.read_csv(args.prompts)
        jobs = [(r.subject, r.aesthetic, seed, r.prompt) for r in rows.itertuples() for seed in args.seeds]
        if args.only_aesthetic:
            jobs = [j for j in jobs if j[1] == args.only_aesthetic]
    else:
        jobs = [(s, a, seed, PROMPT_TEMPLATE.format(subject=s, aesthetic=a))
                for s in SUBJECTS[: args.n_subjects] for a in AESTHETICS for seed in args.seeds]

    # Warm-up call: the first generation is slow (CUDA setup), so it is not timed.
    pipe(prompt="warm up", num_inference_steps=2, height=res, width=res)

    with open(meta_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if write_header:
            w.writeheader()
        for i, (subject, aesthetic, seed, prompt) in enumerate(jobs, 1):
            rel = f"{slug(aesthetic)}/{slug(subject)}_seed{seed}.png"
            if rel in done:
                continue
            (out / slug(aesthetic)).mkdir(exist_ok=True)
            gen = torch.Generator("cpu").manual_seed(seed)  # CPU generator = same image on any GPU

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            img = pipe(prompt=prompt, num_inference_steps=args.steps, guidance_scale=args.guidance,
                       height=res, width=res, generator=gen).images[0]
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0

            img.save(out / rel)
            w.writerow(dict(file=rel, subject=subject, aesthetic=aesthetic, prompt=prompt,
                            seed=seed, seconds=round(dt, 2)))
            f.flush()
            print(f"[{i}/{len(jobs)}] {dt:5.1f}s  {prompt}  (seed {seed})")

    with open(meta_path) as f:
        secs = [float(r["seconds"]) for r in csv.DictReader(f)]
    info = dict(
        model=model_id, resolution=res, steps=args.steps, guidance_scale=args.guidance,
        seeds=args.seeds, prompt_template=args.prompts or PROMPT_TEMPLATE, n_images=len(secs),
        gpu=torch.cuda.get_device_name(0), cpu_offload=args.offload, lora=args.lora,
        sec_per_image_mean=round(sum(secs) / len(secs), 2),
        total_generation_minutes=round(sum(secs) / 60, 1),
    )
    (out / "run_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
