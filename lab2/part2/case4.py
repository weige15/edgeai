"""Case 4: structured MLP channel pruning + 3-bit GPTQ.

1. Score every MLP intermediate channel (mean |activation| x ||down_proj column||) on calibration data
   and keep the top 7004 of 9728 channels in every layer (28% of MLP channels removed).
2. Quantize all target layers with 3-bit per-channel asymmetric GPTQ + MSE clipping (Case 2 variant D).
Pruning rate = 1 - (params after pruning) / (original params), over all target layers.
"""
from common import group_quant_bits, set_compressed_bits, target_linears
from gptq import gptq_quantize_model, log
from prune import channel_scores, prune_mlp_channels

KEEP = 7004
BITS = 3


def compress(model, tokenizer, rate=None, wbits=None):
    base = sum(m.weight.numel() for _, m in target_linears(model))
    prune_mlp_channels(model, channel_scores(model, tokenizer), KEEP)
    after = sum(m.weight.numel() for _, m in target_linears(model))
    model._pruning_rate = 1 - after / base
    log(f"  pruning rate (params): {model._pruning_rate:.2%}")

    bits = wbits or BITS
    cols = {name: m.weight.shape[1] for name, m in target_linears(model)}
    done = gptq_quantize_model(model, tokenizer, plan=lambda name: (bits, cols[name], {"sym": False, "mse": True}))
    for name, module in target_linears(model):
        if name in done:
            b, gs, opts = done[name]
            zero_bits = 0 if opts.get("sym", True) else b
            set_compressed_bits(module, group_quant_bits(module.weight.numel(), b, gs, zero_bits=zero_bits))
