import argparse
import json
import sys
from pathlib import Path

import torch

WORK = Path("/mnt/d/yunfei/LiveCrowd")
sys.path.insert(0, str(WORK / "src"))

from liverefiner.model import LiveRefinerWan
from liverefiner.modules import summarize_trainable, trainable_parameters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=WORK / "outputs/liverefiner/phase0/smoke_report.json")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the 48GB memory gate")
    torch.cuda.reset_peak_memory_stats()
    model = LiveRefinerWan(device=args.device)
    parameters = trainable_parameters(model)
    if not parameters:
        raise RuntimeError("no trainable LoRA/ZeroConv parameters")
    optimizer = torch.optim.AdamW(parameters, lr=1e-4, betas=(0.9, 0.99))
    device = torch.device(args.device)
    shape = (1, 48, 6, 30, 52)
    z_gt = torch.randn(shape, device=device, dtype=torch.bfloat16)
    z_coarse = torch.randn(shape, device=device, dtype=torch.bfloat16)
    z_depth = torch.randn(shape, device=device, dtype=torch.bfloat16)
    z_normal = torch.randn(shape, device=device, dtype=torch.bfloat16)
    z_inst = torch.randn(shape, device=device, dtype=torch.bfloat16)
    z_ref_i0 = torch.randn((1, 48, 1, 30, 52), device=device, dtype=torch.bfloat16)
    mask_block = torch.zeros((1, 4, 6, 30, 52), device=device, dtype=torch.bfloat16)
    mask_block[:, :, 1:] = 1.0
    video_block = torch.zeros((1, 48, 6, 30, 52), device=device, dtype=torch.bfloat16)
    video_block[:, :, :1] = z_coarse[:, :, :1]
    y_inpaint = torch.cat((z_depth, mask_block, video_block), dim=1)
    fg_mask_latent = (torch.rand((1, 1, 6, 30, 52), device=device) > 0.35).to(torch.bfloat16)
    prompt_embeds = torch.randn((1, 512, 4096), device=device, dtype=torch.bfloat16)
    pair = {
        "ref_file_path": "source_i0.png",
        "start_file_path": "source_i0.png",
        "target_gt_path": "target_gt.mp4",
        "view_type": "same_view",
    }
    cross_pair = {
        "ref_file_path": "source_i0.png",
        "start_file_path": None,
        "target_gt_path": "target_gt.mp4",
        "view_type": "cross_view",
    }
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        result = model.training_loss(
            pair, z_gt, z_coarse, z_depth, z_normal, z_inst,
            z_ref_i0, y_inpaint, fg_mask_latent, prompt_embeds,
            cfg_dropout=0.0, sigma=torch.tensor(1.0, device=device))
    y_same = result["y"]
    if y_same[:, 48:52, 0].abs().max() > 1e-3 or y_same[:, 48:52, 1:].min() < 1.0 - 1e-3:
        raise AssertionError("same_view y_mask must be f0=0, later=1")
    if not torch.equal(y_same[:, 52:, 1:], z_coarse[:, :, 1:]):
        raise AssertionError("same_view y_rgb f1..end must equal z_coarse")
    if torch.equal(y_same[:, 52:], z_gt) or torch.equal(y_same[:, 52:, 1:], z_gt[:, :, 1:]):
        raise AssertionError("y_rgb must not contain GT")
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        cross_result = model.training_loss(
            cross_pair, z_gt, z_coarse, z_depth, z_normal, z_inst,
            z_ref_i0, y_inpaint, fg_mask_latent, prompt_embeds,
            cfg_dropout=0.0, sigma=torch.tensor(1.0, device=device))
    y_cross = cross_result["y"]
    if y_cross[:, 48:52].min() < 1.0 - 1e-3:
        raise AssertionError("cross_view y_mask must be all 1.0")
    if not torch.equal(y_cross[:, 52:], z_coarse):
        raise AssertionError("cross_view y_rgb must equal z_coarse")
    if torch.equal(y_cross[:, 52:], z_gt):
        raise AssertionError("cross_view y_rgb must not contain GT")
    zero_conv_step0_nonzero = int(torch.count_nonzero(result["zero_conv_residual"]).detach())
    if zero_conv_step0_nonzero != 0:
        raise AssertionError("ZeroConv must be exactly zero before the first optimizer step")
    if not torch.isfinite(result["loss"]):
        raise AssertionError("non-finite loss")
    result["loss"].backward()
    zero_grad = float(model.zero_conv.conv.weight.grad.detach().float().abs().sum())
    zero_bias_grad = float(model.zero_conv.conv.bias.grad.detach().float().abs().sum())
    lora_grad_sums = {
        name: float(parameter.grad.detach().float().abs().sum())
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and "lora_" in name and parameter.grad is not None
    }
    nonzero_lora = {name: value for name, value in lora_grad_sums.items() if value > 0}
    if zero_grad <= 0 or zero_bias_grad <= 0:
        raise AssertionError("ZeroConv gradients did not propagate")
    if not nonzero_lora:
        raise AssertionError("LoRA gradients did not propagate")
    frozen_grads = [name for name, parameter in model.named_parameters()
                    if not parameter.requires_grad and parameter.grad is not None]
    if frozen_grads:
        raise AssertionError(f"frozen backbone received gradients: {frozen_grads[:5]}")
    optimizer.step()
    with torch.no_grad():
        residual_after = model.zero_conv(z_normal, z_inst)
    zero_conv_after_nonzero = int(torch.count_nonzero(residual_after))
    if zero_conv_after_nonzero == 0:
        raise AssertionError("ZeroConv did not update after optimizer step")
    smoke_checkpoint = args.output.parent / "smoke_checkpoint.pt"
    model.save_checkpoint(smoke_checkpoint, 0, metadata={"purpose": "phase0_contract_smoke"})
    inference_outputs = {}
    for view_type in ("same_view", "cross_view"):
        output = model.infer(
            z_coarse, z_depth, z_normal, z_inst, z_ref_i0, y_inpaint,
            prompt_embeds, view_type=view_type, steps=1,
            generator=torch.Generator(device=device).manual_seed(7),
            strength=1.0, guidance_scale=1.0)
        if output.shape != z_gt.shape or not torch.isfinite(output).all():
            raise AssertionError(f"invalid {view_type} inference output")
        inference_outputs[view_type] = {
            "shape": list(output.shape),
            "finite": True,
            "mean": float(output.float().mean()),
        }
    report = {
        "status": "passed",
        "device": torch.cuda.get_device_name(device),
        "latent_shape": list(shape),
        "noisy_channels": 48,
        "y_channels": 100,
        "patch_channels": 148,
        "zero_conv_step0_nonzero": zero_conv_step0_nonzero,
        "zero_conv_weight_grad_abs_sum": zero_grad,
        "zero_conv_bias_grad_abs_sum": zero_bias_grad,
        "nonzero_lora_gradient_tensors": len(nonzero_lora),
        "lora_grad_abs_sum": float(sum(nonzero_lora.values())),
        "frozen_backbone_gradient_tensors": len(frozen_grads),
        "zero_conv_after_step_nonzero": zero_conv_after_nonzero,
        "inference": inference_outputs,
        "loss": float(result["loss"].detach()),
        "trainable": summarize_trainable(model),
        "memory": {
            "max_allocated_mib": torch.cuda.max_memory_allocated() / 1024 ** 2,
            "max_reserved_mib": torch.cuda.max_memory_reserved() / 1024 ** 2,
            "total_mib": torch.cuda.get_device_properties(device).total_memory / 1024 ** 2,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
