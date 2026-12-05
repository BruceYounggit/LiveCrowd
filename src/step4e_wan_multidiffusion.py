#!/usr/bin/env python3
"""Wan2.2-Fun-5B-Control coarse-latent SDEdit with MultiDiffusion fusion.

Raw refined frames are preserved; final frames use coarse alpha for background
compositing and, on Cam B, coarse silhouettes outside a 15 px interior mask.
"""
import argparse
import json
import math
import os
import subprocess
import sys
from datetime import datetime, timezone

os.environ["IMAGEIO_FFMPEG_EXE"] = "/root/miniconda3/envs/lhmpp/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"

import cv2
import numpy as np
import torch
import yaml
from diffusers import FlowMatchEulerDiscreteScheduler
from omegaconf import OmegaConf

WORK = "/mnt/d/yunfei/LiveCrowd"
OUT = os.path.join(WORK, "outputs/01_hugging_clip0")
EXAMPLE = os.path.join(WORK, "third_party/videox_fun/examples/wan2.2_fun/predict_v2v_control_5b.py")
for root in (os.path.dirname(EXAMPLE), os.path.dirname(os.path.dirname(EXAMPLE)),
             os.path.dirname(os.path.dirname(os.path.dirname(EXAMPLE)))):
    if root not in sys.path:
        sys.path.insert(0, root)

from videox_fun.dist import set_multi_gpus_devices
from videox_fun.models import (AutoencoderKLWan, AutoencoderKLWan3_8,
                               Wan2_2Transformer3DModel, WanT5EncoderModel)
from videox_fun.pipeline import Wan2_2FunControlPipeline
from videox_fun.utils import (apply_gpu_memory_mode, filter_kwargs,
                              get_video_to_video_latent)

MODEL_NAME = "/mnt/d/yunfei/models/Wan2.2-Fun-5B-Control/"
CONFIG_PATH = os.path.join(WORK, "configs/wan22_fun5b_control.yaml")
WEIGHT_DTYPE = torch.bfloat16
GPU_MEMORY_MODE = "model_cpu_offload"


def load_pipeline(device):
    config = OmegaConf.load(CONFIG_PATH)
    transformer = Wan2_2Transformer3DModel.from_pretrained(
        os.path.join(MODEL_NAME, config["transformer_additional_kwargs"].get(
            "transformer_low_noise_model_subpath", "transformer")),
        transformer_additional_kwargs=OmegaConf.to_container(config["transformer_additional_kwargs"]),
        low_cpu_mem_usage=True, torch_dtype=WEIGHT_DTYPE)
    vae_cls = {"AutoencoderKLWan": AutoencoderKLWan,
               "AutoencoderKLWan3_8": AutoencoderKLWan3_8}[config["vae_kwargs"].get("vae_type", "AutoencoderKLWan")]
    vae = vae_cls.from_pretrained(
        os.path.join(MODEL_NAME, config["vae_kwargs"].get("vae_subpath", "vae")),
        additional_kwargs=OmegaConf.to_container(config["vae_kwargs"])).to(WEIGHT_DTYPE)
    tokenizer = __import__("videox_fun.models", fromlist=["AutoTokenizer"]).AutoTokenizer.from_pretrained(
        os.path.join(MODEL_NAME, config["text_encoder_kwargs"].get("tokenizer_subpath", "tokenizer")))
    text_encoder = WanT5EncoderModel.from_pretrained(
        os.path.join(MODEL_NAME, config["text_encoder_kwargs"].get("text_encoder_subpath", "text_encoder")),
        additional_kwargs=OmegaConf.to_container(config["text_encoder_kwargs"]),
        low_cpu_mem_usage=True, torch_dtype=WEIGHT_DTYPE).eval()
    scheduler = FlowMatchEulerDiscreteScheduler(
        **filter_kwargs(FlowMatchEulerDiscreteScheduler,
                        OmegaConf.to_container(config["scheduler_kwargs"])))
    pipeline = Wan2_2FunControlPipeline(
        transformer=transformer, transformer_2=None, vae=vae, tokenizer=tokenizer,
        text_encoder=text_encoder, scheduler=scheduler)
    apply_gpu_memory_mode(pipeline, GPU_MEMORY_MODE, device, WEIGHT_DTYPE)
    return pipeline, config


@torch.no_grad()
def encode_video(pipeline, video, height, width, device):
    video = video.to(dtype=torch.float32) * 2.0 - 1.0
    return pipeline.prepare_control_latents(
        None, video, 1, height, width, WEIGHT_DTYPE, device, None, True)[1]


def make_windows(total_frames, window, stride):
    starts = list(range(0, total_frames - window + 1, stride))
    if not starts:
        starts = [0]
    if starts[-1] != total_frames - window:
        starts.append(total_frames - window)
    return starts


def fusion_weights(length, device):
    weights = torch.ones(length, device=device, dtype=torch.float32)
    if length > 1:
        weights = 0.25 + 0.75 * torch.hann_window(length, periodic=False, device=device)
    return weights


@torch.no_grad()
def run_strength(pipeline, config, coarse_latent, control_latent, coarse_video,
                 strength, starts, window_latent_frames, steps, seed, device):
    scheduler = pipeline.scheduler
    scheduler.set_timesteps(steps, device=device)
    start_index = int(round((1.0 - strength) * steps))
    start_index = min(max(start_index, 0), steps - 1)
    sigmas = scheduler.sigmas
    sigma = sigmas[start_index]
    generator = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(coarse_latent.shape, generator=generator, device=device, dtype=coarse_latent.dtype)
    global_latent = (1.0 - sigma) * coarse_latent + sigma * noise

    latent_starts = [start // 4 for start in starts]
    windows = []
    for rgb_start, latent_start in zip(starts, latent_starts):
        local = global_latent[:, :, latent_start:latent_start + window_latent_frames].clone()
        windows.append({"rgb_start": rgb_start, "latent_start": latent_start,
                        "latent": local,
                        "control": control_latent[:, :, latent_start:latent_start + window_latent_frames]})

    prompt = "Two people hugging naturally in a bright indoor office room, natural fabric folds, consistent lighting, photorealistic, stable camera, sharp details"
    negative_prompt = "blurry, distorted hands, identity swap, clothing color bleeding, plastic texture, flickering, morphing limbs, extra arms, low quality"
    prompt_embeds, negative_prompt_embeds = pipeline.encode_prompt(
        prompt=prompt, negative_prompt=negative_prompt, do_classifier_free_guidance=True,
        num_videos_per_prompt=1, max_sequence_length=512, device=device)
    in_prompt_embeds = negative_prompt_embeds + prompt_embeds

    ref_latent = pipeline.prepare_control_latents(
        None, coarse_video[:, :, 0:1] * 2.0 - 1.0,
        1, coarse_video.shape[-2], coarse_video.shape[-1],
        WEIGHT_DTYPE, device, None, True)[1][:, :, 0]
    if not pipeline.transformer.config.get("add_ref_conv", False):
        ref_latent = None

    height, width = coarse_video.shape[-2:]
    local_frames = windows[0]["latent"].shape[2]
    target_shape = (coarse_latent.shape[1], local_frames, width // 16, height // 16)
    patch = pipeline.transformer.config.patch_size
    seq_len = math.ceil((target_shape[2] * target_shape[3]) / (patch[1] * patch[2]) * target_shape[1])

    for step_offset in range(steps - start_index):
        schedule_index = start_index + step_offset
        sigma = sigmas[schedule_index]
        sigma_next = sigmas[schedule_index + 1]
        timestep = scheduler.timesteps[schedule_index]
        updated = []
        for window in windows:
            latents = window["latent"]
            local_frames = latents.shape[2]
            local_seq_len = math.ceil((latents.shape[-2] * latents.shape[-1]) / (patch[1] * patch[2]) * local_frames)
            mask_condition = torch.zeros_like(latents[:, :1]).repeat(1, 4, 1, 1, 1)
            masked_video = torch.zeros_like(latents)
            control = torch.cat([window["control"], mask_condition, masked_video], dim=1)
            latent_model_input = torch.cat([latents] * 2)
            control = torch.cat([control] * 2).to(device, WEIGHT_DTYPE)
            full_ref = None if ref_latent is None else torch.cat([ref_latent] * 2).to(device, WEIGHT_DTYPE)
            with torch.cuda.amp.autocast(dtype=WEIGHT_DTYPE), torch.cuda.device(device=device):
                noise_pred = pipeline.transformer(
                    x=latent_model_input, context=in_prompt_embeds,
                    t=timestep.expand(latent_model_input.shape[0]), seq_len=local_seq_len,
                    y=control, y_camera=None, full_ref=full_ref)
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + 5.0 * (noise_pred_text - noise_pred_uncond)
            updated.append(latents + (sigma_next - sigma) * noise_pred)

        accumulator = torch.zeros_like(global_latent)
        denominator = torch.zeros_like(global_latent[:, :1])
        for window, local in zip(windows, updated):
            start = window["latent_start"]
            length = local.shape[2]
            weights = fusion_weights(length, device).view(1, 1, length, 1, 1)
            accumulator[:, :, start:start + length] += local * weights
            denominator[:, :, start:start + length] += weights
        global_latent = (accumulator / denominator).to(coarse_latent.dtype)
        for window in windows:
            start = window["latent_start"]
            length = window["latent"].shape[2]
            window["latent"] = global_latent[:, :, start:start + length].clone()
        print(f"strength={strength:.2f} step={step_offset + 1}/{steps - start_index} "
              f"sigma={float(sigma):.4f}", flush=True)
    return global_latent, {
        "strength": strength, "start_index": start_index, "denoise_steps": steps - start_index,
        "rgb_window": 21, "rgb_stride": 16, "rgb_starts": starts,
        "latent_window": window_latent_frames, "latent_starts": latent_starts,
        "fusion": "per-denoise-step weighted average",
    }


def composite_frames(raw_dir, output_dir, alpha_dir, background,
                     coarse_dir=None, instance_dir=None, interior_erode=0):
    os.makedirs(output_dir, exist_ok=True)
    names = sorted(name for name in os.listdir(raw_dir) if name.endswith(".png"))
    for name in names:
        frame = cv2.imread(os.path.join(raw_dir, name)).astype(np.float32)
        if interior_erode > 0:
            if coarse_dir is None or instance_dir is None:
                raise ValueError("interior refinement requires coarse_dir and instance_dir")
            coarse = cv2.imread(os.path.join(coarse_dir, name)).astype(np.float32)
            inst = cv2.imread(os.path.join(instance_dir, name))
            if coarse is None or inst is None:
                raise FileNotFoundError(name)
            person = (inst.sum(2) > 0).astype(np.uint8)
            kernel = np.ones((interior_erode * 2 + 1, interior_erode * 2 + 1), np.uint8)
            interior = cv2.erode(person, kernel).astype(np.float32)
            interior = cv2.GaussianBlur(interior, (0, 0), 1.0)[..., None]
            frame = coarse * (1.0 - interior) + frame * interior
        alpha = cv2.imread(os.path.join(alpha_dir, f"alpha_{name}"), cv2.IMREAD_GRAYSCALE)
        if alpha is None:
            raise FileNotFoundError(os.path.join(alpha_dir, f"alpha_{name}"))
        if alpha.shape[:2] != frame.shape[:2]:
            alpha = cv2.resize(alpha, (frame.shape[1], frame.shape[0]))
        alpha = cv2.GaussianBlur(alpha.astype(np.float32) / 255.0, (0, 0), 0.8)[..., None]
        composed = frame * alpha + background.astype(np.float32) * (1.0 - alpha)
        cv2.imwrite(os.path.join(output_dir, name), np.clip(composed, 0, 255).astype(np.uint8))
    return len(names)


@torch.no_grad()
def save_output(pipeline, latents, save_dir, fps, metadata, alpha_dir, background,
                coarse_dir=None, instance_dir=None, interior_erode=0):
    raw_dir = os.path.join(save_dir, "frames_raw")
    final_dir = os.path.join(save_dir, "frames")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(final_dir, exist_ok=True)
    video = pipeline.decode_latents(latents)
    video = torch.from_numpy(video)
    frames = video[0].permute(1, 2, 3, 0).numpy()
    for index, frame in enumerate(frames):
        cv2.imwrite(os.path.join(raw_dir, f"{index:05d}.png"),
                    cv2.cvtColor((frame * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR))
    output_frames = composite_frames(
        raw_dir, final_dir, alpha_dir, background, coarse_dir, instance_dir, interior_erode)
    mp4_path = os.path.join(save_dir, "refined.mp4")
    ffmpeg = "/root/miniconda3/envs/lhmpp/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(fps),
                    "-i", os.path.join(final_dir, "%05d.png"),
                    "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", mp4_path], check=True)
    metadata["output_frames"] = output_frames
    metadata["foreground_composite"] = True
    metadata["alpha_source"] = alpha_dir
    metadata["interior_erode_px"] = interior_erode
    metadata["coarse_dir"] = coarse_dir
    metadata["instance_dir"] = instance_dir
    metadata["video"] = mp4_path
    json.dump(metadata, open(os.path.join(save_dir, "metadata.json"), "w"), indent=1)
    print("saved", save_dir, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--view", choices=("camA", "camB"), required=True)
    parser.add_argument("--coarse-video", required=True)
    parser.add_argument("--control-video", required=True)
    parser.add_argument("--strengths", type=float, nargs="+", default=[0.55])
    parser.add_argument("--window", type=int, default=21)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--alpha-dir", default=None)
    parser.add_argument("--coarse-dir", default=None)
    parser.add_argument("--instance-dir", default=None)
    parser.add_argument("--interior-erode", type=int, default=None)
    parser.add_argument("--background-image", default=None)
    parser.add_argument("--save-root", required=True)
    args = parser.parse_args()
    if args.window != 21 or args.stride != 16:
        raise ValueError("This protocol requires --window 21 --stride 16")
    if any(not 0.0 < strength < 1.0 for strength in args.strengths):
        raise ValueError("strengths must be in (0, 1)")

    alpha_dir = args.alpha_dir or os.path.join(OUT, "coarse_renders_strict", args.view, "coarse")
    coarse_dir = args.coarse_dir or alpha_dir
    instance_dir = args.instance_dir or os.path.join(OUT, "coarse_renders_strict", args.view, "instance")
    interior_erode = args.interior_erode
    if interior_erode is None:
        interior_erode = 15 if args.view == "camB" else 0
    if args.background_image:
        background = cv2.imread(args.background_image)
        if background is None:
            raise FileNotFoundError(args.background_image)
        background_source = args.background_image
    elif args.view == "camA":
        cfg = yaml.safe_load(open(os.path.join(WORK, "configs/harmony4d_01_hugging.yaml")))
        background_path = cfg["background"]["camA_path"]
        if not os.path.isabs(background_path):
            background_path = os.path.join(WORK, background_path)
        background = cv2.imread(background_path)
        if background is None:
            raise FileNotFoundError(background_path)
        background_source = background_path
    else:
        cfg = yaml.safe_load(open(os.path.join(WORK, "configs/harmony4d_01_hugging.yaml")))
        color = cfg.get("background", {}).get("camB_color", [128, 128, 128])
        background = np.full((480, 832, 3), color, np.uint8)
        background_source = f"neutral_rgb_{color}"

    device = set_multi_gpus_devices(1, 1)
    pipeline, config = load_pipeline(device)
    sample_size = [480, 832]
    coarse_video, _, _, _ = get_video_to_video_latent(
        args.coarse_video, None, sample_size, fps=args.fps, ref_image=None)
    control_video, _, _, _ = get_video_to_video_latent(
        args.control_video, None, sample_size, fps=args.fps, ref_image=None)
    if coarse_video.shape[2] != control_video.shape[2]:
        raise ValueError("coarse and control videos have different frame counts")
    total_frames = coarse_video.shape[2]
    coarse_latent = encode_video(pipeline, coarse_video, *sample_size, device)
    control_latent = encode_video(pipeline, control_video, *sample_size, device)
    starts = make_windows(total_frames, args.window, args.stride)
    window_latent_frames = (args.window - 1) // 4 + 1
    print(f"frames={total_frames} latent_frames={coarse_latent.shape[2]} starts={starts}", flush=True)

    for strength_index, strength in enumerate(args.strengths):
        save_dir = os.path.join(args.save_root, f"{args.view}_s{strength:.2f}")
        latents, run_meta = run_strength(
            pipeline, config, coarse_latent, control_latent, coarse_video, strength,
            starts, window_latent_frames, args.steps, args.seed + strength_index, device)
        metadata = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "view": args.view, "coarse_video": args.coarse_video,
            "control_video": args.control_video, "gt_frames_used": False,
            "start_image_source": None,
            "ref_image_source": "coarse_video_frame_0", "fps": args.fps,
            "background_source": background_source,
            **run_meta,
        }
        save_output(pipeline, latents, save_dir, args.fps, metadata, alpha_dir, background,
                    coarse_dir, instance_dir, interior_erode)


if __name__ == "__main__":
    main()
