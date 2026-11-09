"""Case 3: activation-aware SVD on the MLP + 8-bit factors (plan S1).

gate/up/down_proj: low rank r = 1280 (whitened SVD), both factors 8-bit RTN, group_size 128.
Attention projections stay fp16.
SVD compression = 1 - (params after SVD) / (original params), over all target layers.
"""
from common import group_quant_bits, rtn_quantize_weight, target_linears
from gptq import log
from svd import svd_compress_model

RANK = 1280
FACTOR_BITS = 8
GROUP_SIZE = 128
MLP = ("gate_proj", "up_proj", "down_proj")


def compress(model, tokenizer, rate=None, wbits=None):
    base = {name: m.weight.numel() for name, m in target_linears(model)}
    replaced = svd_compress_model(model, tokenizer, plan=lambda name: RANK if name.endswith(MLP) else None)
    bits = wbits or FACTOR_BITS
    params_after = sum(n for name, n in base.items() if name not in replaced)
    for name, low in replaced.items():
        for f in (low.A, low.B):
            f.weight.data = rtn_quantize_weight(f.weight.data, bits, GROUP_SIZE)
        params_after += low.A.weight.numel() + low.B.weight.numel()
        low._compressed_bits = sum(group_quant_bits(f.weight.numel(), bits, GROUP_SIZE) for f in (low.A, low.B))
    model._svd_ratio = 1 - params_after / sum(base.values())
    log(f"  SVD compression ratio (params): {model._svd_ratio:.2%}")
