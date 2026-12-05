import torch
from torch import nn
from peft import LoraConfig, inject_adapter_in_model


class ZeroConv3d(nn.Module):
    def __init__(self, latent_channels=48, kernel_size=3, num_inputs=2):
        super().__init__()
        self.num_inputs = int(num_inputs)
        self.conv = nn.Conv3d(
            latent_channels * self.num_inputs,
            latent_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, *tensors):
        if len(tensors) != self.num_inputs:
            raise AssertionError(f"zero-conv expected {self.num_inputs} inputs, got {len(tensors)}")
        return self.conv(torch.cat(tensors, dim=1))


def inject_dit_lora(transformer, rank=32, alpha=32,
                    target_modules=("q", "k", "v", "ffn.0", "ffn.2")):
    transformer.requires_grad_(False)
    inject_adapter_in_model(LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules=list(target_modules),
        init_lora_weights=True,
    ), transformer)
    transformer.enable_gradient_checkpointing()
    return transformer


def trainable_parameters(module):
    return [parameter for parameter in module.parameters() if parameter.requires_grad]


def summarize_trainable(module):
    parameters = trainable_parameters(module)
    return {
        "tensors": len(parameters),
        "parameters": sum(parameter.numel() for parameter in parameters),
    }
