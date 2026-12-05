import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

WORK = Path("/mnt/d/yunfei/LiveCrowd")
sys.path.insert(0, str(WORK / "src"))
from liverefiner.model import load_transformer_class

CHECKPOINT = Path("/mnt/d/yunfei/models/Wan2.2-Fun-5B-Control")
CONFIG = WORK / "configs/wan22_fun5b_control.yaml"


def load_frames(directory, width, height, mode="RGB"):
    paths = sorted(path for path in Path(directory).glob("*.png") if path.stem.isdigit())
    if not paths:
        raise FileNotFoundError(directory)
    frames = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise FileNotFoundError(path)
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if image.shape[:2] != (height, width):
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        if mode == "L":
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        frames.append(image)
    array = np.stack(frames).astype(np.float32) / 255.0
    if array.ndim == 3:
        array = array[:, None]
        return torch.from_numpy(array).permute(1, 0, 2, 3).contiguous()
    return torch.from_numpy(array).permute(3, 0, 1, 2).contiguous()


def load_rgb(directory, width, height):
    return load_frames(directory, width, height, "RGB")


def load_depth(directory, width, height):
    depth = load_frames(directory, width, height, "L")
    return depth.repeat(3, 1, 1, 1)


def load_instance(directory, width, height):
    return load_frames(directory, width, height, "RGB")


def load_union_masks(directory, width, height, expected_frames):
    paths = sorted(Path(directory).glob("*_union.png"))
    if len(paths) != expected_frames:
        raise ValueError(
            f"{directory} has {len(paths)} union masks, expected {expected_frames}")
    masks = []
    for path in paths:
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(path)
        if mask.shape[:2] != (height, width):
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        masks.append(mask > 127)
    return torch.from_numpy(np.stack(masks)).to(torch.float32)[None, None]


@torch.no_grad()
def encode(vae, video):
    latent_dist = vae.encode(video.unsqueeze(0) * 2.0 - 1.0)[0]
    return latent_dist.mode()


@torch.no_grad()
def encode_prompt(text_encoder, tokenizer, prompt, negative_prompt):
    def one(text):
        tokens = tokenizer(
            [text], padding="max_length", max_length=512, truncation=True,
            add_special_tokens=True, return_tensors="pt")
        length = int(tokens.attention_mask.sum())
        device = next(text_encoder.parameters()).device
        embedding = text_encoder(
            tokens.input_ids.to(device),
            attention_mask=tokens.attention_mask.to(device))[0]
        padded = torch.zeros((1, 512, embedding.shape[-1]), dtype=embedding.dtype,
                             device=embedding.device)
        padded[:, :length] = embedding[:, :length]
        return padded.cpu(), torch.tensor([length], dtype=torch.int64)
    positive, positive_length = one(prompt)
    negative, negative_length = one(negative_prompt)
    return positive, positive_length, negative, negative_length


def mask_latents(mask_values, latent_shape):
    # mask_values is 1 where the model should generate, 0 where it must keep the
    # masked video. This matches the official pipeline, which stores 1 - keep_mask.
    mask = mask_values.view(1, 1, -1, 1, 1)
    mask = torch.cat((mask[:, :, :1].repeat(1, 1, 4, 1, 1), mask[:, :, 1:]), dim=2)
    mask = mask.view(1, 1, mask.shape[2] // 4, 4).transpose(2, 3)
    mask = mask.squeeze(1).unsqueeze(-1).unsqueeze(-1)
    mask = F.interpolate(mask, size=latent_shape[2:], mode="trilinear", align_corners=True)
    if mask[:, :, 0].max() > 1e-6:
        raise AssertionError("first latent frame must be kept (mask=0)")
    if mask.shape[2] > 1 and mask[:, :, 1:].min() < 1.0 - 1e-6:
        raise AssertionError("later latent frames must be generated (mask=1)")
    return mask


def build_inpaint(vae, ref_rgb, view_type, latent_shape):
    if view_type == "cross_view":
        return (torch.zeros((1, 4, *latent_shape[2:]), device=ref_rgb.device, dtype=ref_rgb.dtype),
                torch.zeros((1, 48, *latent_shape[2:]), device=ref_rgb.device, dtype=ref_rgb.dtype))
    if view_type != "same_view":
        raise ValueError(view_type)
    frames = latent_shape[2] * 4 - 3
    video = ref_rgb.repeat(1, 1, frames, 1, 1)
    mask_values = torch.ones(frames, device=ref_rgb.device, dtype=ref_rgb.dtype)
    mask_values[0] = 0
    masked_video = video * (1.0 - mask_values[None, :, None, None])
    z_masked = encode(vae, masked_video[0])
    z_mask = mask_latents(mask_values, latent_shape).to(z_masked.dtype)
    return z_mask, z_masked


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--prompt", default="a sharp realistic video of a person, detailed clothing texture, natural lighting")
    parser.add_argument("--negative-prompt", default="blurry, low quality, distorted anatomy, text, watermark")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    records = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    if not records:
        raise ValueError("empty pair manifest")
    load_transformer_class()
    from videox_fun.models.wan_vae3_8 import AutoencoderKLWan3_8
    from videox_fun.models.wan_text_encoder import WanT5EncoderModel
    import yaml

    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    device = torch.device("cuda")
    vae = AutoencoderKLWan3_8.from_pretrained(
        str(CHECKPOINT / config["vae_kwargs"]["vae_subpath"]),
        additional_kwargs=config["vae_kwargs"]).to(device=device, dtype=torch.float32).eval()
    vae.requires_grad_(False)
    text_encoder = WanT5EncoderModel.from_pretrained(
        str(CHECKPOINT / config["text_encoder_kwargs"]["text_encoder_subpath"]),
        additional_kwargs=config["text_encoder_kwargs"], low_cpu_mem_usage=True,
        torch_dtype=torch.bfloat16).to(device).eval()
    text_encoder.requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(
        str(CHECKPOINT / config["text_encoder_kwargs"]["tokenizer_subpath"]),
        local_files_only=True)
    prompt_embeds, prompt_lengths, negative_embeds, negative_lengths = encode_prompt(
        text_encoder, tokenizer, args.prompt, args.negative_prompt)
    del text_encoder
    torch.cuda.empty_cache()
    started = time.time()
    output_records = []
    for index, record in enumerate(records):
        cache_path = args.output_root / record["split"] / f"{record['pair_id']}.pt"
        if cache_path.exists() and not args.force:
            output_records.append({**record, "cache_path": str(cache_path), "status": "exists"})
            continue
        width, height = record.get("resolution", [832, 480])
        ref_image = cv2.imread(record["ref_file_path"])
        if ref_image is None:
            raise FileNotFoundError(record["ref_file_path"])
        ref_image = cv2.cvtColor(ref_image, cv2.COLOR_BGR2RGB)
        ref_image = cv2.resize(ref_image, (width, height), interpolation=cv2.INTER_AREA)
        ref_rgb = torch.from_numpy(ref_image.astype(np.float32) / 255.0).permute(2, 0, 1)[None, :, None].to(device)
        z_ref_i0 = encode(vae, ref_rgb[0])
        z_gt = encode(vae, load_rgb(record["gt_rgb_dir"], width, height).to(device))
        z_coarse = encode(vae, load_rgb(record["coarse_rgb_dir"], width, height).to(device))
        z_depth = encode(vae, load_depth(record["depth_dir"], width, height).to(device))
        z_normal = encode(vae, load_rgb(record["normal_dir"], width, height).to(device))
        z_inst = encode(vae, load_instance(record["instance_dir"], width, height).to(device))
        if z_gt.shape[2:] != z_depth.shape[2:]:
            raise AssertionError("encoded latent shapes do not match")
        z_mask, z_masked = build_inpaint(vae, ref_rgb, record["view_type"], z_gt.shape)
        y_inpaint = torch.cat((z_depth, z_mask, z_masked), dim=1)
        union = load_union_masks(
            record["fg_mask_dir"], width, height, z_gt.shape[2] * 4 - 3).to(device)
        fg_mask_latent = F.interpolate(
            union, size=z_gt.shape[2:], mode="trilinear", align_corners=True).clamp(0, 1)
        payload = {
            "z_gt": z_gt[0].to(torch.bfloat16).cpu(),
            "z_coarse": z_coarse[0].to(torch.bfloat16).cpu(),
            "z_depth": z_depth[0].to(torch.bfloat16).cpu(),
            "z_normal": z_normal[0].to(torch.bfloat16).cpu(),
            "z_inst": z_inst[0].to(torch.bfloat16).cpu(),
            "z_ref_i0": z_ref_i0[0].to(torch.bfloat16).cpu(),
            "y_inpaint": y_inpaint[0].to(torch.bfloat16).cpu(),
            "fg_mask_latent": fg_mask_latent[0].to(torch.bfloat16).cpu(),
            "prompt_embeds": prompt_embeds[0],
            "prompt_lengths": prompt_lengths,
            "negative_prompt_embeds": negative_embeds[0],
            "negative_prompt_lengths": negative_lengths,
            "metadata": {
                "pair_id": record["pair_id"], "split": record["split"],
                "dataset": record.get("dataset"), "sequence": record.get("sequence"),
                "view_type": record["view_type"], "vae_latent_mode": "mode",
                "vae_checkpoint": str(CHECKPOINT / config["vae_kwargs"]["vae_subpath"]),
                "prompt": args.prompt, "negative_prompt": args.negative_prompt,
            },
        }
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, cache_path)
        output_records.append({**record, "cache_path": str(cache_path), "status": "written"})
        print(index + 1, "/", len(records), record["pair_id"], tuple(z_gt.shape), flush=True)
    manifest_path = args.output_root / "cache_manifest.jsonl"
    manifest_path.write_text("".join(json.dumps(record) + "\n" for record in output_records),
                             encoding="utf-8")
    summary = {
        "pairs": len(output_records), "written": sum(r["status"] == "written" for r in output_records),
        "elapsed_sec": time.time() - started, "prompt": args.prompt,
        "negative_prompt": args.negative_prompt, "vae_latent_mode": "mode",
        "training_loads_t5_or_vae": False,
    }
    (args.output_root / "cache_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
