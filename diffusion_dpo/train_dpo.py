
"""Train SDXL LoRA adapters using Diffusion-DPO preference pairs."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from diffusers import StableDiffusionXLPipeline, DDPMScheduler
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from tqdm import tqdm


MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"

AESTHETICS = [
    "dreamcore",
    "clean_girl",
    "dark_cottagecore",
    "sunkissed",
    "cyberpunk",
    "universal"
]


# --------------------------------------------------
# 1. Dataset
# --------------------------------------------------

class PreferenceDataset(Dataset):

    def __init__(self, pairs_path, resolution):
        self.df = pd.read_csv(pairs_path)
        self.resolution = resolution

        required = {"prompt", "chosen", "rejected"}

        missing = required - set(self.df.columns)

        if missing:
            raise ValueError(f"Missing columns: {missing}")

        if self.df.empty:
            raise ValueError("Preference dataset is empty")

        if self.df[list(required)].isna().any().any():
            raise ValueError("Missing preference data")

        if (self.df["chosen"] == self.df["rejected"]).any():
            raise ValueError("Chosen and rejected images are identical")

    def __len__(self):
        return len(self.df)

    def load_image(self, path):
        with Image.open(path) as img:
            img = img.convert("RGB")

            original_size = (img.height, img.width)

            img = img.resize(
                (self.resolution, self.resolution),
                Image.Resampling.BICUBIC
            )

            image = np.asarray(img, dtype=np.float32).copy()

        # Convert HWC -> CHW
        image = torch.from_numpy(image).permute(2, 0, 1)

        # Normalize pixels to [-1, 1] for SDXL's VAE
        image = image / 127.5 - 1.0

        return image, original_size

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        chosen, chosen_size = self.load_image(row["chosen"])
        rejected, rejected_size = self.load_image(row["rejected"])

        return {
            "prompt": row["prompt"],
            "pixel_values": torch.stack([chosen, rejected]),
            "original_sizes": torch.tensor(
                [chosen_size, rejected_size]
            )
        }


def get_pairs_path(args):
    root = Path(args.preferences)

    if args.aesthetic == "universal":
        path = root / "pairs_universal.csv"
    else:
        path = root / "specific" / f"{args.aesthetic}.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    return path


# --------------------------------------------------
# 2. Model initialization
# --------------------------------------------------

def load_models(args):
    dtype = torch.bfloat16

    pipe = StableDiffusionXLPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        variant="fp16",
        use_safetensors=True
    )

    pipe.to("cuda")

    # Freeze all pretrained parameters
    pipe.vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    pipe.text_encoder_2.requires_grad_(False)
    pipe.unet.requires_grad_(False)

    pipe.vae.eval()
    pipe.text_encoder.eval()
    pipe.text_encoder_2.eval()

    # Use float32 for numerically stable VAE encoding
    pipe.vae.to(dtype=torch.float32)

    # Reduce peak memory during image encoding
    pipe.vae.enable_slicing()

    # Forward diffusion scheduler for training
    scheduler = DDPMScheduler.from_pretrained(
        MODEL_ID,
        subfolder="scheduler"
    )

    # Add trainable LoRA weights to U-Net attention layers
    config = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank,
        init_lora_weights="gaussian",
        target_modules=[
            "to_q",
            "to_k",
            "to_v",
            "to_out.0"
        ]
    )

    pipe.unet.add_adapter(config)

    # Keep trainable adapter parameters in float32
    for param in pipe.unet.parameters():
        if param.requires_grad:
            param.data = param.data.float()

    pipe.unet.enable_gradient_checkpointing()
    pipe.unet.train()

    trainable = [
        p for p in pipe.unet.parameters()
        if p.requires_grad
    ]

    if not trainable:
        raise RuntimeError("No trainable LoRA parameters found")

    total_params = sum(
        p.numel() for p in pipe.unet.parameters()
    )

    trainable_params = sum(p.numel() for p in trainable)

    print("Total U-Net parameters:", total_params)
    print("Trainable parameters:", trainable_params)
    print(
        "Trainable percentage:",
        100 * trainable_params / total_params
    )

    return pipe, scheduler, trainable


# --------------------------------------------------
# 3. Encode image pairs and prompts
# --------------------------------------------------

@torch.no_grad()
def encode_batch(pipe, batch, resolution):
    prompts = list(batch["prompt"])

    # Shape: [B, 2, 3, H, W]
    pixels = batch["pixel_values"]

    batch_size = pixels.shape[0]

    # Arrange all chosen images first, then rejected images
    pixels = torch.cat(
        [pixels[:, 0], pixels[:, 1]],
        dim=0
    ).to("cuda", dtype=torch.float32)

    # Convert images into VAE latents
    latents = pipe.vae.encode(pixels).latent_dist.sample()

    latents = (
        latents * pipe.vae.config.scaling_factor
    ).to(torch.bfloat16)

    # SDXL uses two frozen text encoders
    (
        prompt_embeds,
        _,
        pooled_embeds,
        _
    ) = pipe.encode_prompt(
        prompt=prompts,
        device="cuda",
        num_images_per_prompt=1,
        do_classifier_free_guidance=False
    )

    # Both images in a pair receive identical text conditioning
    prompt_embeds = torch.cat(
        [prompt_embeds, prompt_embeds],
        dim=0
    ).to(torch.bfloat16)

    pooled_embeds = torch.cat(
        [pooled_embeds, pooled_embeds],
        dim=0
    ).to(torch.bfloat16)

    # SDXL also conditions on image size and crop coordinates
    sizes = batch["original_sizes"]

    sizes = torch.cat(
        [sizes[:, 0], sizes[:, 1]],
        dim=0
    ).to("cuda")

    crop = torch.zeros_like(sizes)
    target = torch.full_like(sizes, resolution)

    time_ids = torch.cat(
        [sizes, crop, target],
        dim=1
    ).to(torch.bfloat16)

    added_conditions = {
        "text_embeds": pooled_embeds,
        "time_ids": time_ids
    }

    return (
        latents,
        prompt_embeds,
        added_conditions,
        batch_size
    )


# --------------------------------------------------
# 4. Diffusion-DPO loss
# --------------------------------------------------

def compute_dpo_loss(pipe, scheduler, batch, args):

    (
        latents,
        prompt_embeds,
        added_conditions,
        batch_size
    ) = encode_batch(pipe, batch, args.resolution)

    # Share the same random noise within each image pair
    noise = torch.randn_like(latents[:batch_size])

    noise = torch.cat([noise, noise], dim=0)

    # Share the same timestep within each image pair
    timesteps = torch.randint(
        0,
        scheduler.config.num_train_timesteps,
        (batch_size,),
        device=latents.device
    ).long()

    timesteps = torch.cat(
        [timesteps, timesteps],
        dim=0
    )

    noisy_latents = scheduler.add_noise(
        latents,
        noise,
        timesteps
    ).to(torch.bfloat16)

    prediction_type = scheduler.config.prediction_type

    if prediction_type == "epsilon":
        target = noise

    elif prediction_type == "v_prediction":
        target = scheduler.get_velocity(
            latents, noise, timesteps
        )

    else:
        raise ValueError(
            f"Unsupported prediction type: {prediction_type}"
        )

    # Reference prediction: temporarily disable LoRA
    pipe.unet.disable_adapters()

    try:
        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ref_pred = pipe.unet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=prompt_embeds,
                    added_cond_kwargs=added_conditions
                ).sample
    finally:
        pipe.unet.enable_adapters()

    # Trainable policy prediction: LoRA enabled
    with torch.autocast("cuda", dtype=torch.bfloat16):
        model_pred = pipe.unet(
            noisy_latents,
            timesteps,
            encoder_hidden_states=prompt_embeds,
            added_cond_kwargs=added_conditions
        ).sample

    # Per-image mean squared denoising error
    model_error = (
        model_pred.float() - target.float()
    ).square().flatten(1).mean(1)

    ref_error = (
        ref_pred.float() - target.float()
    ).square().flatten(1).mean(1)

    # Split chosen and rejected errors
    model_chosen, model_rejected = model_error.chunk(2)
    ref_chosen, ref_rejected = ref_error.chunk(2)

    model_diff = model_chosen - model_rejected
    ref_diff = ref_chosen - ref_rejected

    # Diffusion-DPO objective
    logits = -0.5 * args.beta * (
        model_diff - ref_diff
    )

    loss = -F.logsigmoid(logits).mean()

    # Relative preference improvement over reference
    accuracy = (
        (logits > 0).float()
        + 0.5 * (logits == 0).float()
    ).mean()

    metrics = {
        "loss": loss.detach().item(),
        "implicit_accuracy": accuracy.detach().item(),
        "model_chosen_error": model_chosen.detach().mean().item(),
        "model_rejected_error": model_rejected.detach().mean().item(),
        "ref_chosen_error": ref_chosen.mean().item(),
        "ref_rejected_error": ref_rejected.mean().item(),
        "mean_logit": logits.detach().mean().item()
    }

    return loss, metrics


# --------------------------------------------------
# 5. Save LoRA adapter
# --------------------------------------------------

def save_adapter(pipe, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    state = get_peft_model_state_dict(pipe.unet)

    state = convert_state_dict_to_diffusers(state)

    state = {
        key: value.detach().cpu()
        for key, value in state.items()
    }

    StableDiffusionXLPipeline.save_lora_weights(
        save_directory=str(output),
        unet_lora_layers=state,
        safe_serialization=True
    )

    print(f"Saved adapter to {output}")


# --------------------------------------------------
# 6. Training loop
# --------------------------------------------------

def train(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for training")

    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU must support BF16")

    if min(
        args.max_steps,
        args.grad_accum,
        args.batch_size,
        args.save_every,
        args.rank
    ) < 1:
        raise ValueError("Training counts must be positive")

    if args.beta <= 0 or args.lr <= 0:
        raise ValueError("Beta and learning rate must be positive")

    if args.resolution < 8 or args.resolution % 8 != 0:
        raise ValueError("Resolution must be divisible by 8")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    pairs_path = get_pairs_path(args)

    dataset = PreferenceDataset(
        pairs_path,
        args.resolution
    )

    # Each run must use an independent output directory
    output = Path(args.out) / args.aesthetic
    output.mkdir(parents=True, exist_ok=False)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )

    if len(loader) == 0:
        raise ValueError("Dataset is smaller than batch size")

    print("GPU:", torch.cuda.get_device_name(0))
    print("Aesthetic:", args.aesthetic)
    print("Dataset:", pairs_path)
    print("Preference pairs:", len(dataset))

    config = {
        **vars(args),
        "model": MODEL_ID,
        "pairs_path": str(pairs_path),
        "num_pairs": len(dataset)
    }

    with open(output / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    pipe, scheduler, trainable = load_models(args)

    optimizer = torch.optim.AdamW(
        trainable,
        lr=args.lr,
        weight_decay=1e-2
    )

    optimizer.zero_grad(set_to_none=True)

    global_step = 0
    micro_step = 0

    accumulated_metrics = {}
    history = []

    torch.cuda.reset_peak_memory_stats()

    start_time = time.time()

    progress = tqdm(
        total=args.max_steps,
        desc="DPO optimizer steps"
    )

    while global_step < args.max_steps:

        for batch in loader:

            loss, metrics = compute_dpo_loss(
                pipe,
                scheduler,
                batch,
                args
            )

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")

            (loss / args.grad_accum).backward()

            micro_step += 1

            for key, value in metrics.items():
                accumulated_metrics[key] = (
                    accumulated_metrics.get(key, 0.0)
                    + value
                )

            if micro_step % args.grad_accum != 0:
                continue

            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable,
                max_norm=1.0,
                error_if_nonfinite=True
            )

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            global_step += 1

            averaged = {
                key: value / args.grad_accum
                for key, value in accumulated_metrics.items()
            }

            averaged["step"] = global_step
            averaged["grad_norm"] = float(grad_norm)
            averaged["elapsed_minutes"] = (
                time.time() - start_time
            ) / 60

            averaged["peak_gpu_memory_gb"] = (
                torch.cuda.max_memory_allocated() / 1e9
            )

            history.append(averaged)

            accumulated_metrics = {}

            # Save metrics after every optimizer step
            pd.DataFrame(history).to_csv(
                output / "training_log.csv",
                index=False
            )

            progress.update(1)

            progress.set_postfix(
                loss=f"{averaged['loss']:.4f}",
                acc=f"{averaged['implicit_accuracy']:.3f}",
                vram=f"{averaged['peak_gpu_memory_gb']:.1f} GB"
            )

            if global_step % args.save_every == 0:
                save_adapter(
                    pipe,
                    output / f"checkpoint-{global_step}"
                )

            if global_step >= args.max_steps:
                break

    progress.close()

    save_adapter(pipe, output / "final")

    print("\nTraining complete")
    print("Optimizer steps:", global_step)
    print(
        "Elapsed minutes:",
        round((time.time() - start_time) / 60, 2)
    )
    print(
        "Peak GPU memory:",
        round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "GB"
    )


# --------------------------------------------------
# 7. Command-line arguments
# --------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--aesthetic",
        choices=AESTHETICS,
        required=True
    )

    parser.add_argument("--preferences", required=True)
    parser.add_argument("--out", required=True)

    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=5000)

    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--max_steps", type=int, default=200)

    parser.add_argument("--save_every", type=int, default=50)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)

    train(parser.parse_args())
