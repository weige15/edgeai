"""Shared helpers for the Part 2 compression cases."""
import torch
import torch.nn as nn

FP_BITS = 16  # original storage of every weight (float16)


def target_linears(model):
    """Yield (name, module) for the Linear layers counted by the compression ratio:
    q/k/v/o/gate/up/down of every decoder layer. lm_head is excluded (TA)."""
    for i, layer in enumerate(model.model.layers):
        for name, module in layer.named_modules():
            if isinstance(module, nn.Linear):
                yield f"model.layers.{i}.{name}", module


def record_base(model):
    """Remember the target layers and their weight count before compressing."""
    names, numel = [], 0
    for name, module in target_linears(model):
        names.append(name)
        numel += module.weight.numel()
    model._base_linear_names = names
    model._base_linear_numel = numel
    return numel


def set_compressed_bits(module, bits):
    """Store how many bits this layer needs after compression (weights + extra parameters)."""
    module._compressed_bits = int(bits)


def group_quant_bits(numel, bits, group_size, scale_bits=FP_BITS, zero_bits=0):
    """Bits of a group-wise quantized weight: integer weights + one scale (and zero point) per group.
    Asymmetric quantization stores a zero point of `bits` bits per group (zero_bits=bits)."""
    return numel * bits + (numel // group_size) * (scale_bits + zero_bits)


@torch.no_grad()
def rtn_quantize_weight(weight, bits, group_size):
    """Symmetric group-wise round-to-nearest fake quantization (Part 1 Q7).
    Returns the dequantized weight in the original dtype."""
    oc, ic = weight.shape
    assert ic % group_size == 0
    q_max, q_min = 2 ** (bits - 1) - 1, -(2 ** (bits - 1))
    grouped = weight.float().view(oc, ic // group_size, group_size)
    scale = (grouped.abs().amax(dim=-1, keepdim=True) / q_max).clamp(min=1e-8)
    scale = scale.half().float()  # the scale is stored in fp16
    q = torch.clamp(torch.round(grouped / scale), q_min, q_max)
    return (q * scale).view(oc, ic).to(weight.dtype)
