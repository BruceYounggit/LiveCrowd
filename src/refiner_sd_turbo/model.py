import json
from pathlib import Path

import torch
from diffusers import AutoencoderKL, EulerDiscreteScheduler, UNet2DConditionModel
from peft import LoraConfig
from transformers import CLIPTextModel, CLIPTokenizer

SNAPSHOT = Path("/mnt/d/cache/huggingface/hub/models--stabilityai--sd-turbo/snapshots/b261bac6fd2cf515557d5d0707481eafa0485ec2")


class SDTurboRefiner(torch.nn.Module):
    def __init__(self, rank=32, lora_alpha=32, timestep=200, scaling_factor=0.18215,
                 prompt="a sharp realistic photo of a person, crisp fabric texture, studio neutral gray background"):
        super().__init__()
        vae = AutoencoderKL.from_pretrained(
            SNAPSHOT / "vae", local_files_only=True, variant="fp16", torch_dtype=torch.float32)
        unet = UNet2DConditionModel.from_pretrained(
            SNAPSHOT / "unet", local_files_only=True, variant="fp16", torch_dtype=torch.float32)
        text_encoder = CLIPTextModel.from_pretrained(
            SNAPSHOT / "text_encoder", local_files_only=True, variant="fp16", torch_dtype=torch.float32)
        tokenizer = CLIPTokenizer.from_pretrained(SNAPSHOT / "tokenizer", local_files_only=True)
        scheduler = EulerDiscreteScheduler.from_pretrained(SNAPSHOT / "scheduler", local_files_only=True)

        vae.requires_grad_(False)
        text_encoder.requires_grad_(False)
        text_encoder.eval()
        unet.requires_grad_(False)
        unet.add_adapter(LoraConfig(
            r=rank, lora_alpha=lora_alpha, lora_dropout=0.0, bias="none",
            target_modules=["to_q", "to_k", "to_v", "to_out.0"],
            init_lora_weights=True))
        unet.enable_gradient_checkpointing()

        with torch.no_grad():
            tokens = tokenizer([prompt], padding="max_length", truncation=True,
                               max_length=77, return_tensors="pt")
            prompt_embed = text_encoder(tokens.input_ids)[0]

        self.vae = vae
        self.unet = unet
        self.scheduler = scheduler
        self.zero_conv = torch.nn.Conv2d(4, 4, kernel_size=1)
        torch.nn.init.zeros_(self.zero_conv.weight)
        torch.nn.init.zeros_(self.zero_conv.bias)
        self.register_buffer("prompt_embed", prompt_embed)
        self.timestep = int(timestep)
        self.scaling_factor = float(scaling_factor)

    def _encode(self, images):
        latent = self.vae.encode(images * 2.0 - 1.0).latent_dist.mode()
        return latent * self.scaling_factor

    def forward(self, coarse_rgb, normal_rgb, gt_rgb=None, generator=None, scl_rho=0.2):
        batch_size = coarse_rgb.shape[0]
        device = coarse_rgb.device
        if generator is None:
            generator = torch.Generator(device=device).manual_seed(0)
        rgb_input = coarse_rgb
        if gt_rgb is not None and scl_rho > 0:
            scl_mask = torch.rand(batch_size, 1, 1, 1, device=device, generator=generator) < scl_rho
            rgb_input = torch.where(scl_mask, gt_rgb, coarse_rgb)
        with torch.no_grad():
            z_rgb = self._encode(rgb_input)
            z_normal = self._encode(normal_rgb)
        noise = torch.randn(z_rgb.shape, device=device, dtype=z_rgb.dtype, generator=generator)
        self.scheduler.set_timesteps(device=device, timesteps=[self.timestep])
        timestep = self.scheduler.timesteps[0]
        z_noisy = self.scheduler.add_noise(z_rgb, noise, timestep.expand(batch_size))
        z_input = self.scheduler.scale_model_input(z_noisy, timestep) + self.zero_conv(z_normal)
        noise_pred = self.unet(z_input, timestep, self.prompt_embed.expand(batch_size, -1, -1)).sample
        z_clean = self.scheduler.step(noise_pred, timestep, z_noisy).prev_sample
        pred = self.vae.decode(z_clean / self.scaling_factor).sample
        return (pred / 2.0 + 0.5).clamp(0, 1)

    @torch.no_grad()
    def infer(self, coarse_rgb, normal_rgb, generator=None):
        return self.forward(coarse_rgb, normal_rgb, gt_rgb=None, generator=generator, scl_rho=0.0)

    def trainable_state_dict(self):
        return {name: tensor.detach().cpu() for name, tensor in self.named_parameters()
                if tensor.requires_grad}

    def save_checkpoint(self, path, step, optimizer=None, scheduler=None, metadata=None):
        payload = {
            "step": int(step),
            "trainable": self.trainable_state_dict(),
            "timestep": self.timestep,
            "scaling_factor": self.scaling_factor,
            "metadata": metadata or {},
        }
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        if scheduler is not None:
            payload["scheduler"] = scheduler.state_dict()
        torch.save(payload, path)

    def load_checkpoint(self, path, optimizer=None, scheduler=None):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        missing, unexpected = self.load_state_dict(payload["trainable"], strict=False)
        if unexpected:
            raise RuntimeError(f"unexpected checkpoint keys: {unexpected[:10]}")
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        if scheduler is not None and "scheduler" in payload:
            scheduler.load_state_dict(payload["scheduler"])
        return payload
