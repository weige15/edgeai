"""Part 3 entry: quantize Qwen3-4B (weights + activations) and report WikiText-2 PPL with the
provided evaluate.py (load_model / eval_ppl_wikitext2 unchanged)."""
import argparse
import contextlib
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import DEFAULT_MODEL, eval_ppl_wikitext2, load_model  # noqa: E402
import quant_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="adaptquant", choices=["fp16", "mxfp4", "nvfp4", "adaptquant"])
    ap.add_argument("--thresholds", default="thresholds.json")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()
    with contextlib.redirect_stdout(sys.stderr):
        torch.manual_seed(0)
        model, tok = load_model(args.model)
        wbits = abits = None
        if args.mode != "fp16":
            th = json.load(open(args.thresholds)) if args.mode == "adaptquant" else None
            wm, am = quant_model.apply(model, args.mode, th)
        ppl = eval_ppl_wikitext2(model, tok)
        if args.mode != "fp16":
            wbits, abits = wm.mean, am.mean
    print(f"mode: {args.mode}")
    print(f"ppl: {ppl:.4f}")
    if wbits is not None:
        print(f"weight_bits: {wbits:.4f}")
        print(f"activation_bits: {abits:.4f}")
        print(f"effective_bit_rate: {(wbits + abits) / 2:.4f}")


if __name__ == "__main__":
    main()
