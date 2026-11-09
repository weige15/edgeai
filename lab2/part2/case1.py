"""Case 1: mixed-precision GPTQ (symmetric, group_size 128, fp16 scales).

q_proj and o_proj use 3 bits (20.8% of the target weights); every other target layer uses 4 bits.
Chosen from the 3-bit RTN sensitivity screening on the validation split (sensitivity.py).
"""
from common import group_quant_bits, set_compressed_bits, target_linears
from gptq import gptq_quantize_model

GROUP_SIZE = 128
LOW_BIT_PROJ = ("q_proj", "o_proj")


def plan(name, wbits=4):
    return (3 if name.endswith(LOW_BIT_PROJ) else wbits, GROUP_SIZE)


def compress(model, tokenizer, rate=None, wbits=None):
    bits = wbits or 4
    done = gptq_quantize_model(model, tokenizer, plan=lambda name: plan(name, bits))
    for name, module in target_linears(model):
        if name in done:
            b, gs = done[name][:2]
            set_compressed_bits(module, group_quant_bits(module.weight.numel(), b, gs))
