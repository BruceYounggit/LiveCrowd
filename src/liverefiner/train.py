import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

WORK = Path("/mnt/d/yunfei/LiveCrowd")
sys.path.insert(0, str(WORK / "src"))
from liverefiner.contracts import LOWPASS_PASSES
from liverefiner.data import LatentPairDataset
from liverefiner.model import LiveRefinerWan
from liverefiner.modules import summarize_trainable, trainable_parameters

TENSOR_KEYS = (
    "z_gt", "z_coarse", "z_depth", "z_normal", "z_inst", "z_ref_i0",
    "y_inpaint", "fg_mask_latent", "prompt_embeds", "prompt_lengths",
    "negative_prompt_embeds",
)


def collate_pair(batch):
    if len(batch) != 1:
        raise ValueError("LiveRefiner Phase 2 uses batch size 1")
    item = batch[0]
    result = {key: item[key] if key == "prompt_lengths" else item[key].unsqueeze(0)
              for key in TENSOR_KEYS if key in item}
    result["pair"] = item["pair"]
    result["cache_path"] = item["cache_path"]
    return result


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--total-steps", type=int, default=2250)
    parser.add_argument("--stop-at", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--cfg-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--y-rgb-mode", default="coarse_anchored",
                        choices=("coarse_anchored", "asymmetric", "v3_lowpass"))
    parser.add_argument("--zero-conv-inputs", default="normal_inst",
                        choices=("normal_inst", "coarse_normal_inst"))
    parser.add_argument("--balance-views", action="store_true",
                        help="weighted 50/50 view sampler instead of uniform shuffle")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if not 1 <= args.stop_at <= args.total_steps:
        raise ValueError("stop-at must be within total-steps")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.output_dir / "config.json"
    if not config_path.exists():
        config_path.write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")
    dataset = LatentPairDataset(args.train_manifest, y_rgb_mode=args.y_rgb_mode)
    view_types = [record["view_type"] for record in dataset.records]
    view_counts = {name: view_types.count(name) for name in ("same_view", "cross_view")}
    if args.balance_views:
        weights = [0.5 / view_counts[t] if t in view_counts and view_counts[t] else 0.0
                   for t in view_types]
        sampler = WeightedRandomSampler(weights, num_samples=len(dataset), replacement=True)
        loader = DataLoader(dataset, batch_size=1, sampler=sampler, num_workers=0,
                            collate_fn=collate_pair)
    else:
        loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=0,
                            collate_fn=collate_pair)
    model = LiveRefinerWan(device=args.device, y_rgb_mode=args.y_rgb_mode,
                           zero_conv_inputs=args.zero_conv_inputs)
    parameters = trainable_parameters(model)
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)

    def lr_factor(step):
        if step < args.warmup:
            return (step + 1) / max(args.warmup, 1)
        progress = (step - args.warmup) / max(args.total_steps - args.warmup, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    start_step = 0
    resume_payload = None
    if args.resume:
        resume_payload = model.load_checkpoint(args.resume, optimizer=optimizer, scheduler=scheduler)
        start_step = int(resume_payload["step"])
        print(f"resumed at step {start_step}", flush=True)
    if start_step >= args.stop_at:
        print(f"nothing to do: start={start_step}, stop={args.stop_at}", flush=True)
        return
    log_path = args.output_dir / "train_log.jsonl"
    if resume_payload is not None:
        metadata = resume_payload.get("metadata", {})
        if "torch_rng_state" in metadata:
            torch.set_rng_state(metadata["torch_rng_state"].cpu())
        if metadata.get("cuda_rng_state"):
            torch.cuda.set_rng_state_all([state.cpu() for state in metadata["cuda_rng_state"]])
    iterator = iter(loader)
    started = time.time()
    for step in range(start_step + 1, args.stop_at + 1):
        model.train()
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        batch = {key: value.to(args.device) if torch.is_tensor(value) else value
                 for key, value in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        generator = torch.Generator(device=args.device).manual_seed(args.seed + step)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            result = model.training_loss(
                batch["pair"], batch["z_gt"], batch["z_coarse"], batch["z_depth"],
                batch["z_normal"], batch["z_inst"], batch["z_ref_i0"],
                batch["y_inpaint"], batch["fg_mask_latent"], batch["prompt_embeds"],
                negative_prompt_embeds=batch.get("negative_prompt_embeds"),
                prompt_lengths=batch.get("prompt_lengths"),
                cfg_dropout=args.cfg_dropout, generator=generator)
        loss = result["loss"]
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        scheduler.step()
        record = {
            "step": step, "loss": float(loss.detach()),
            "sigma": float(result["sigma"].mean()),
            "grad_norm": float(grad_norm), "lr": scheduler.get_last_lr()[0],
            "pair": batch["pair"]["view_type"], "cache_path": batch["cache_path"],
            "elapsed_sec": time.time() - started,
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
    checkpoint = args.output_dir / f"checkpoint_step{args.stop_at}.pt"
    model.save_checkpoint(
        checkpoint, args.stop_at, optimizer=optimizer, scheduler=scheduler,
        metadata={
            "args": {key: str(value) if isinstance(value, Path) else value
                     for key, value in vars(args).items()}, "train_manifest": str(args.train_manifest),
            "train_manifest_sha256": sha256(args.train_manifest),
            "train_pairs": len(dataset), "trainable": summarize_trainable(model),
            "y_contract": (f"{args.y_rgb_mode}_v3" if args.y_rgb_mode == "v3_lowpass"
                           else f"{args.y_rgb_mode}_v2"),
            "y_rgb_mode": args.y_rgb_mode,
            "lowpass_passes": LOWPASS_PASSES if args.y_rgb_mode == "v3_lowpass" else 0,
            "view_counts": view_counts,
            "view_sampler": "weighted_50_50" if args.balance_views else "uniform_shuffle",
            "zero_conv_inputs": args.zero_conv_inputs,
            "zero_conv": ("Conv3d(144->48) on [z_coarse,z_normal,z_inst]"
                          if args.zero_conv_inputs == "coarse_normal_inst"
                          else "Conv3d(96->48) on [z_normal,z_inst]"),
            "coarse_degrade_prob": 0.10,
            "visual_selection": "not_by_loss_alone",
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if args.device.startswith("cuda") else [],
        })
    print(f"saved {checkpoint}", flush=True)


if __name__ == "__main__":
    main()
