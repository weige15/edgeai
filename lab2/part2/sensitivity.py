"""Screening tool (not an official result): 3-bit RTN on one proj type at a time,
all other layers kept in fp16, PPL measured on part of the WikiText-2 *validation* split."""
import json
import math
import sys

import torch
import torch.nn as nn
from datasets import load_dataset

from common import rtn_quantize_weight, target_linears
from evaluate import load_model

PROJ = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@torch.no_grad()
def val_ppl(model, ids, seqlen=2048):
    loss_fct = nn.CrossEntropyLoss(reduction="sum")
    nll, n = 0.0, 0
    for i in range(ids.shape[1] // seqlen):
        batch = ids[:, i * seqlen : (i + 1) * seqlen].cuda()
        logits = model(batch).logits.float()
        nll += loss_fct(logits[:, :-1].reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1)).item()
        n += seqlen - 1
    return math.exp(nll / n)


def main(bits=3, group_size=128, nseg=40):
    model, tok = load_model()
    text = "\n\n".join(load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")["text"])
    ids = tok(text, return_tensors="pt").input_ids[:, : nseg * 2048]
    result = {"bits": bits, "group_size": group_size, "segments": ids.shape[1] // 2048}
    result["fp16"] = val_ppl(model, ids)
    print("fp16", result["fp16"], file=sys.stderr, flush=True)
    for proj in PROJ:
        saved = {}
        for name, m in target_linears(model):
            if name.endswith(proj):
                saved[name] = m.weight.data.clone()
                m.weight.data = rtn_quantize_weight(m.weight.data, bits, group_size)
        result[proj] = val_ppl(model, ids)
        print(proj, result[proj], file=sys.stderr, flush=True)
        for name, m in target_linears(model):
            if name in saved:
                m.weight.data = saved[name]
        del saved
        torch.cuda.empty_cache()
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
