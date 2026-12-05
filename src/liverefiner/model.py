import json
import sys
import types
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
from diffusers import FlowMatchEulerDiscreteScheduler

from .contracts import (
    CONTROL_CHANNELS,
    LATENT_CHANNELS,
    PATCH_CHANNELS,
    assert_latent_contract,
    build_patch_input,
    build_y_blocks,
    flow_matching_sample,
    masked_flow_loss,
    validate_cached_pair,
)
from .modules import ZeroConv3d, inject_dit_lora, summarize_trainable, trainable_parameters


WORK = Path("/mnt/d/yunfei/LiveCrowd")
VIDEOX_FUN = WORK / "third_party/videox_fun"
DEFAULT_CHECKPOINT = Path("/mnt/d/yunfei/models/Wan2.2-Fun-5B-Control")
DEFAULT_CONFIG = WORK / "configs/wan22_fun5b_control.yaml"


def load_transformer_class():
    sys.path.insert(0, str(VIDEOX_FUN))
    import videox_fun

    models_package = types.ModuleType("videox_fun.models")
    models_package.__path__ = [str(VIDEOX_FUN / "videox_fun/models")]
    sys.modules["videox_fun.models"] = models_package
    from videox_fun.models.wan_transformer3d import Wan2_2Transformer3DModel
    return Wan2_2Transformer3DModel


def validate_checkpoint(checkpoint):
    checkpoint = Path(checkpoint)
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    expected = {
        "in_dim": PATCH_CHANNELS,
        "out_dim": LATENT_CHANNELS,
        "add_ref_conv": True,
        "in_dim_ref_conv": LATENT_CHANNELS,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise AssertionError(f"checkpoint config {key}={config.get(key)}, expected {value}")
    weights = checkpoint / "diffusion_pytorch_model.safetensors"
    with safe_open(str(weights), framework="pt", device="cpu") as handle:
        patch_shape = tuple(handle.get_slice("patch_embedding.weight").get_shape())
        ref_shape = tuple(handle.get_slice("ref_conv.weight").get_shape())
    if patch_shape[1] != PATCH_CHANNELS:
        raise AssertionError(f"checkpoint patch embedding channels={patch_shape[1]}, expected 148")
    if ref_shape[1] != LATENT_CHANNELS:
        raise AssertionError(f"checkpoint ref Conv2d channels={ref_shape[1]}, expected 48")
    return {"config": config, "patch_embedding_shape": patch_shape, "ref_conv_shape": ref_shape}


class LiveRefinerWan(nn.Module):
    def __init__(self, checkpoint=DEFAULT_CHECKPOINT, config_path=DEFAULT_CONFIG,
                 rank=32, lora_alpha=32, device="cuda", y_rgb_mode="coarse_anchored",
                 zero_conv_inputs="normal_inst"):
        super().__init__()
        self.y_rgb_mode = y_rgb_mode
        if zero_conv_inputs not in ("normal_inst", "coarse_normal_inst"):
            raise ValueError(f"unknown zero_conv_inputs: {zero_conv_inputs}")
        self.zero_conv_inputs = zero_conv_inputs
        self.checkpoint_info = validate_checkpoint(checkpoint)
        import yaml

        config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        transformer_class = load_transformer_class()
        transformer = transformer_class.from_pretrained(
            str(checkpoint),
            transformer_additional_kwargs=config["transformer_additional_kwargs"],
            low_cpu_mem_usage=True,
            torch_dtype=torch.bfloat16,
        )
        if transformer.config.in_dim != PATCH_CHANNELS:
            raise AssertionError(f"transformer in_dim={transformer.config.in_dim}, expected 148")
        if transformer.config.out_dim != LATENT_CHANNELS:
            raise AssertionError(f"transformer out_dim={transformer.config.out_dim}, expected 48")
        if not transformer.config.add_ref_conv:
            raise AssertionError("transformer must enable ref_conv")
        if transformer.config.in_dim_ref_conv != LATENT_CHANNELS:
            raise AssertionError("transformer ref_conv must accept 48 channels")
        inject_dit_lora(transformer, rank=rank, alpha=lora_alpha)
        self.transformer = transformer
        self.zero_conv = ZeroConv3d(
            LATENT_CHANNELS,
            num_inputs=3 if zero_conv_inputs == "coarse_normal_inst" else 2,
        )
        self.rank = int(rank)
        self.lora_alpha = int(lora_alpha)
        self.to(device=device, dtype=torch.bfloat16)
        self.transformer.train()
        self.zero_conv.train()

    def zero_conv_args(self, z_coarse, z_normal, z_inst):
        if self.zero_conv_inputs == "coarse_normal_inst":
            return (z_coarse, z_normal, z_inst)
        return (z_normal, z_inst)

    def build_condition(self, z_coarse, z_depth, z_normal, z_inst, y_inpaint, view_type):
        if y_inpaint.shape[1] != CONTROL_CHANNELS:
            raise AssertionError(f"y_inpaint channels={y_inpaint.shape[1]}, expected 100")
        if not torch.allclose(y_inpaint[:, :LATENT_CHANNELS], z_depth, atol=1e-5, rtol=1e-5):
            raise AssertionError("y_inpaint first 48 channels must equal z_depth")
        residual = self.zero_conv(*self.zero_conv_args(z_coarse, z_normal, z_inst))
        z_ctrl = z_depth + residual
        y = torch.cat((z_ctrl, build_y_blocks(view_type, z_coarse, y_inpaint,
                                              y_rgb_mode=self.y_rgb_mode)), dim=1)
        return y, z_ctrl, residual

    def degrade_coarse(self, z_coarse, generator, probability=0.10):
        if torch.rand(1, generator=generator, device=z_coarse.device).item() >= probability:
            return z_coarse
        blurred = F.avg_pool3d(z_coarse, kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1))
        blurred = 0.5 * z_coarse + 0.5 * blurred
        scale = 0.94 + 0.12 * torch.rand(1, generator=generator, device=z_coarse.device).item()
        shift = float(torch.randn(1, generator=generator, device=z_coarse.device).clamp(-0.02, 0.02))
        return blurred * scale + shift

    def predict_velocity(self, noisy, y, prompt_embeds, z_ref_i0, timestep,
                         prompt_lengths=None):
        assert_latent_contract(noisy, y, build_patch_input(noisy, y))
        patch = build_patch_input(noisy, y)
        if z_ref_i0.ndim != 5 or z_ref_i0.shape[1] != LATENT_CHANNELS or z_ref_i0.shape[2] != 1:
            raise AssertionError("z_ref_i0 must be [B,48,1,H,W]")
        if z_ref_i0.shape[0] != noisy.shape[0]:
            raise AssertionError("reference and noisy batch sizes must match")
        if prompt_embeds.ndim != 3 or prompt_embeds.shape[0] != noisy.shape[0]:
            raise AssertionError("prompt_embeds must be [B,tokens,hidden]")
        if noisy.shape[0] != 1:
            raise ValueError("the 48GB Phase 0 contract currently supports batch size 1")
        full_ref = z_ref_i0[:, :, 0]
        if full_ref.shape[-2:] != noisy.shape[-2:]:
            raise AssertionError("full_ref spatial shape must match noisy latent")
        seq_len = (noisy.shape[2] * ((noisy.shape[3] + 1) // 2) * ((noisy.shape[4] + 1) // 2))
        if timestep.ndim == 0:
            timestep = timestep[None]
        timestep = timestep.to(device=noisy.device, dtype=torch.float32)
        context_embed = prompt_embeds[0]
        if prompt_lengths is not None:
            context_embed = context_embed[:int(prompt_lengths[0])]
        output = self.transformer(
            x=noisy,
            t=timestep,
            context=[context_embed],
            seq_len=seq_len,
            y=y,
            full_ref=full_ref,
        )
        if isinstance(output, (tuple, list)):
            output = output[0]
        if output.shape != noisy.shape:
            raise AssertionError(f"velocity shape={tuple(output.shape)}, expected {tuple(noisy.shape)}")
        return output

    def training_loss(self, pair, z_gt, z_coarse, z_depth, z_normal, z_inst,
                      z_ref_i0, y_inpaint, fg_mask_latent, prompt_embeds,
                      negative_prompt_embeds=None, prompt_lengths=None,
                      cfg_dropout=0.05, generator=None, sigma=None):
        if not 0.0 <= cfg_dropout <= 0.05:
            raise ValueError("CFG dropout must not exceed 0.05")
        validate_cached_pair(
            pair, z_gt, z_coarse, z_depth, z_normal, z_inst,
            z_ref_i0, y_inpaint, fg_mask_latent, prompt_embeds, prompt_lengths)
        if generator is None:
            generator = torch.Generator(device=z_gt.device).manual_seed(0)
        if sigma is None:
            sigma = torch.rand(z_gt.shape[0], device=z_gt.device, generator=generator)
        elif sigma.ndim == 0:
            sigma = sigma.expand(z_gt.shape[0])
        noise = torch.randn(z_gt.shape, device=z_gt.device, dtype=z_gt.dtype, generator=generator)
        noisy, target = flow_matching_sample(z_gt, noise, sigma)
        z_coarse_fed = self.degrade_coarse(z_coarse, generator)
        y, _, residual = self.build_condition(
            z_coarse_fed, z_depth, z_normal, z_inst, y_inpaint, pair["view_type"])
        model_timestep = sigma * 1000.0
        loss_mask = fg_mask_latent
        if pair["view_type"] == "same_view":
            mask_conditions = torch.ones_like(fg_mask_latent, dtype=torch.bool)
            mask_conditions[:, :, 0] = 0
            noisy = torch.where(mask_conditions, noisy, y_inpaint[:, -LATENT_CHANNELS:])
            patch_h = (noisy.shape[3] + 1) // 2
            patch_w = (noisy.shape[4] + 1) // 2
            first_frame_t = mask_conditions[:, 0, :, ::2, ::2] * model_timestep[:, None, None, None]
            first_frame_t = first_frame_t.flatten(1)
            remaining_t = model_timestep[:, None].expand(-1, noisy.shape[2] * patch_h * patch_w - first_frame_t.shape[1])
            model_timestep = torch.cat((first_frame_t, remaining_t), dim=1)
            # The anchored frame is a clean condition, so it must not regress to
            # the random noise velocity target.
            loss_mask = fg_mask_latent * mask_conditions.to(fg_mask_latent.dtype)
        context = prompt_embeds
        if cfg_dropout > 0:
            drop = torch.rand(z_gt.shape[0], device=z_gt.device, generator=generator) < cfg_dropout
            if drop.any():
                if negative_prompt_embeds is None:
                    context = prompt_embeds * (~drop).to(prompt_embeds.dtype)[:, None, None]
                else:
                    if negative_prompt_embeds.shape != prompt_embeds.shape:
                        raise ValueError("negative prompt embedding shape mismatch")
                    context = torch.where(drop[:, None, None], negative_prompt_embeds, prompt_embeds)
        pred = self.predict_velocity(noisy, y, context, z_ref_i0, model_timestep,
                                     prompt_lengths=prompt_lengths)
        loss = masked_flow_loss(pred, target, loss_mask)
        return {
            "loss": loss,
            "pred_velocity": pred,
            "target_velocity": target,
            "noisy": noisy,
            "y": y,
            "zero_conv_residual": residual,
            "sigma": sigma,
        }

    @torch.no_grad()
    def infer(self, z_coarse, z_depth, z_normal, z_inst, z_ref_i0, y_inpaint,
              prompt_embeds, view_type, prompt_lengths=None, steps=50,
              generator=None, strength=1.0, negative_prompt_embeds=None,
              negative_prompt_lengths=None, guidance_scale=6.0):
        if not 0.0 < strength <= 1.0:
            raise ValueError("strength must fall in (0, 1]")
        if guidance_scale < 1.0:
            raise ValueError("guidance_scale must be at least 1.0")
        if guidance_scale > 1.0 and negative_prompt_embeds is None:
            raise ValueError("negative prompt embeddings are required for CFG")
        if view_type not in ("same_view", "cross_view"):
            raise ValueError(f"unknown view_type: {view_type}")
        if generator is None:
            generator = torch.Generator(device=z_coarse.device).manual_seed(0)
        scheduler = FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=1000, shift=5.0, use_dynamic_shifting=False)
        scheduler.set_timesteps(steps, device=z_coarse.device)
        timesteps = scheduler.timesteps
        sigmas = timesteps.float() / 1000.0
        allowed = torch.nonzero(sigmas <= strength + 1e-6).flatten()
        start = int(allowed[0]) if allowed.numel() else len(timesteps) - 1
        sigma_start = float(sigmas[start])
        noise = torch.randn(z_coarse.shape, device=z_coarse.device, dtype=z_coarse.dtype, generator=generator)
        if sigma_start >= 1.0:
            sample = noise
        else:
            sample = ((1.0 - sigma_start) * z_coarse.float() + sigma_start * noise.float()).to(z_coarse.dtype)
        y, _, _ = self.build_condition(z_coarse, z_depth, z_normal, z_inst, y_inpaint, view_type)
        self.transformer.eval()
        for timestep in timesteps[start:]:
            model_timestep = timestep.expand(sample.shape[0])
            if view_type == "same_view":
                mask_conditions = torch.ones_like(sample[:, :1], dtype=torch.bool)
                mask_conditions[:, :, 0] = 0
                sample = torch.where(mask_conditions, sample, y_inpaint[:, -LATENT_CHANNELS:])
                patch_h = (sample.shape[3] + 1) // 2
                patch_w = (sample.shape[4] + 1) // 2
                first_frame_t = mask_conditions[:, 0, :, ::2, ::2] * model_timestep[:, None, None, None]
                first_frame_t = first_frame_t.flatten(1)
                remaining_t = model_timestep[:, None].expand(-1, sample.shape[2] * patch_h * patch_w - first_frame_t.shape[1])
                model_timestep = torch.cat((first_frame_t, remaining_t), dim=1)
            with torch.autocast(device_type=sample.device.type, dtype=torch.bfloat16):
                pred = self.predict_velocity(
                    sample, y, prompt_embeds, z_ref_i0, model_timestep,
                    prompt_lengths=prompt_lengths)
                if guidance_scale > 1.0:
                    pred_uncond = self.predict_velocity(
                        sample, y, negative_prompt_embeds, z_ref_i0, model_timestep,
                        prompt_lengths=negative_prompt_lengths)
                    pred = pred_uncond + guidance_scale * (pred - pred_uncond)
            sample = scheduler.step(pred, timestep, sample).prev_sample
            del pred
            if guidance_scale > 1.0:
                del pred_uncond
        if view_type == "same_view":
            sample = torch.where(mask_conditions, sample, y_inpaint[:, -LATENT_CHANNELS:])
        return sample

    def trainable_state_dict(self):
        return {name: tensor.detach().cpu() for name, tensor in self.named_parameters()
                if tensor.requires_grad}

    def save_checkpoint(self, path, step, optimizer=None, scheduler=None, metadata=None):
        payload = {
            "step": int(step),
            "trainable": self.trainable_state_dict(),
            "rank": self.rank,
            "lora_alpha": self.lora_alpha,
            "checkpoint_info": self.checkpoint_info,
            "metadata": metadata or {},
        }
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        if scheduler is not None:
            payload["scheduler"] = scheduler.state_dict()
        torch.save(payload, path)

    def load_checkpoint(self, path, optimizer=None, scheduler=None):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        missing, unexpected = self.load_state_dict(payload["trainable"], strict=False)
        missing = [name for name in missing if "lora" in name or "zero_conv" in name]
        if missing:
            raise RuntimeError(f"missing trainable checkpoint keys: {missing[:10]}")
        if unexpected:
            raise RuntimeError(f"unexpected checkpoint keys: {unexpected[:10]}")
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        if scheduler is not None and "scheduler" in payload:
            scheduler.load_state_dict(payload["scheduler"])
        return payload
