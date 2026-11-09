"""Apply weight + activation fake quantization to the 7 projection types of every decoder layer.

Weights are quantized once. Activations are quantized on every forward pass by a pre-hook on each
Linear (the GEMM input), so the format choice of AdaptQuant is made per tile at run time from the
tile's own statistic -- no calibration data. lm_head and embeddings stay fp16.
"""
import torch
import torch.nn as nn

import mx

PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def proj_type(name):
    return next(p for p in PROJ if name.endswith(p))


def target_linears(model):
    for i, layer in enumerate(model.model.layers):
        for name, module in layer.named_modules():
            if isinstance(module, nn.Linear) and name.endswith(PROJ):
                yield f"model.layers.{i}.{name}", module


class BitMeter:
    """Element-weighted average of effective bits."""
    def __init__(self):
        self.bits = 0.0
        self.n = 0

    def add(self, n, bits):
        self.bits += n * bits
        self.n += n

    @property
    def mean(self):
        return self.bits / max(self.n, 1)


def _quantize(x2d, mode, t1):
    """x2d: [rows, K]. Returns (dequantized float32, average effective bits)."""
    if mode == "mxfp4":
        return mx.mx_quantize(x2d, "fp4"), mx.effective_bits("fp4")
    if mode == "nvfp4":
        return mx.nvfp4_quantize(x2d), mx.NVFP4_BITS
    if mode == "adaptquant":
        q, frac6 = mx.adaptive_quantize(x2d, t1)
        return q, (1 - frac6) * mx.effective_bits("fp4") + frac6 * mx.effective_bits("fp6")
    raise ValueError(mode)


@torch.no_grad()
def apply(model, mode, thresholds=None):
    """thresholds: {"weight": {proj: t1}, "activation": {proj: t1}} for mode 'adaptquant'.
    Returns (weight BitMeter, activation BitMeter); the activation meter fills up during evaluation."""
    wmeter, ameter = BitMeter(), BitMeter()
    handles = []
    for name, module in target_linears(model):
        p = proj_type(name)
        tw = thresholds["weight"][p] if thresholds else None
        ta = thresholds["activation"][p] if thresholds else None
        W = module.weight.data
        q, bits = _quantize(W.float(), mode, tw)
        module.weight.data = q.to(W.dtype)
        wmeter.add(W.numel(), bits)

        def hook(_module, args, ta=ta):
            x = args[0]
            shape = x.shape
            q, bits = _quantize(x.reshape(-1, shape[-1]), mode, ta)
            ameter.add(x.numel(), bits)
            return (q.to(x.dtype).reshape(shape),) + tuple(args[1:])

        handles.append(module.register_forward_pre_hook(hook))
    model._quant_handles = handles
    return wmeter, ameter
