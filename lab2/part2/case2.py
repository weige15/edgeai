"""Case 2: 3-bit GPTQ with group_size 128, asymmetric (zero point) + MSE clipping search,
except q_proj and v_proj (13% of the target weights) which use 2 bits with the same settings.

Each group of 128 weights stores one fp16 scale and one zero point (same bit width as the weights).
Average about 3.018 bits per weight -> about 81.1% compression.

Experiments that led here (see the report):
  A  3-bit per-channel, symmetric                          81.22%  PPL 28.31
  C  A, but gate_proj group_size 128                       81.04%  PPL 25.62
  D  3-bit per-channel, asymmetric + MSE clipping          81.21%  PPL 21.77
  F  D + act-order, gate_proj group_size 256               81.11%  PPL 21.74
  H  prune 6.6% MLP channels + 3-bit g128 asym + MSE        81.28%  PPL 15.10
  G  this file                                             81.14%  PPL 14.47
"""
from common import group_quant_bits, set_compressed_bits, target_linears
from gptq import gptq_quantize_model

BITS = 3
LOW_BITS = 2
LOW_BIT_PROJ = ("q_proj", "v_proj")
GROUP_SIZE = 128
OPTS = {"sym": False, "mse": True}


def plan(name, bits=BITS):
    return (LOW_BITS if name.endswith(LOW_BIT_PROJ) else bits, GROUP_SIZE, OPTS)


def compress(model, tokenizer, rate=None, wbits=None):
    bits = wbits or BITS
    done = gptq_quantize_model(model, tokenizer, plan=lambda name: plan(name, bits))
    for name, module in target_linears(model):
        if name in done:
            b, gs, opts = done[name]
            zero_bits = 0 if opts.get("sym", True) else b
            set_compressed_bits(module, group_quant_bits(module.weight.numel(), b, gs, zero_bits=zero_bits))
