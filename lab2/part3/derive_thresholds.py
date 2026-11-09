"""AdaptQuant threshold derivation (paper Algorithm 1), run ONCE, offline, on a reference model.

The target model (Qwen3-4B) is never touched here. The resulting thresholds.json is shipped and
loaded unchanged by run_part3.py, so quantizing the target needs no calibration data.

Steps
1. One forward pass of the reference model over one fixed 2048-token WikiText-2 *train* segment.
   For every eligible Linear (7 projection types):
   - activation tiles are scored with channel weights w_c = ||W[:, c]||^2,
   - M[l] = diag(X^T X) / T is stored for the weight side.
2. Weight tiles are scored with w_c = M[l]_c.
3. For each tile: stat, and the normalized output-space errors e(tile, f) / E_tile for
   f in {MXFP4, MXFP6} and for the NVFP4 reference.
4. SOLVE(operand, slack s), per projection type p: the largest t1 on the grid
   {0, 0.02, ..., 4.50, CAP} (more MXFP4 = fewer bits) such that every layer l in p satisfies
   sum err_l <= 10^(s/10) * sum ref_l  (layer SQNR >= NVFP4 SQNR - s dB).
   t2 is fixed to CAP (MXFP8 is never selected, as in the paper).
5. Activations: s = 0 (NVFP4 parity) -> bits b_a.
   Weights: bisect s >= 0 until weight bits <= 2 * b_target - b_a.
"""
import argparse
import json
import time

import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

import mx

PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
CAP = 99.0
GRID = [round(0.02 * i, 2) for i in range(226)] + [CAP]   # 0.00 ... 4.50, CAP


def proj_type(name):
    return next(p for p in PROJ if name.endswith(p))


def _tile_sum(t):
    r, k = t.shape
    return t.reshape(r // mx.TILE_ROWS, mx.TILE_ROWS, k // mx.BLOCK, mx.BLOCK).sum(dim=(1, 3))


@torch.no_grad()
def tile_errors(x, w_col):
    """x: [rows, K] float32; w_col: [K] channel weights. Returns flat (stat, e4/E, e6/E, env/E)."""
    wc = w_col.view(1, -1).float()
    stat = mx.tile_stat(x)
    E = _tile_sum(wc * x ** 2)
    out = [stat]
    for q in (mx.mx_quantize(x, "fp4"), mx.mx_quantize(x, "fp6"), mx.nvfp4_quantize(x)):
        out.append(_tile_sum(wc * (x - q) ** 2) / E.clamp(min=1e-30))
    keep = E > 0
    return [t[keep].cpu() for t in out]


@torch.no_grad()
def collect(model, ids):
    """Returns {operand: {proj: [per-layer (stat, e4, e6, env)]}}."""
    data = {"activation": {p: [] for p in PROJ}, "weight": {p: [] for p in PROJ}}
    moments = {}
    linears = [(f"{i}.{n}", m) for i, layer in enumerate(model.model.layers)
               for n, m in layer.named_modules() if isinstance(m, nn.Linear) and n.endswith(PROJ)]
    handles = []
    for name, module in linears:
        def hook(mod, args, name=name):
            x = args[0].reshape(-1, args[0].shape[-1]).float()
            moments[name] = (x ** 2).mean(dim=0)                       # diag(X^T X) / T
            w_col = mod.weight.float().pow(2).sum(dim=0)               # ||W[:, c]||^2
            data["activation"][proj_type(name)].append(tile_errors(x, w_col))
        handles.append(module.register_forward_pre_hook(hook))
    model(ids)
    for h in handles:
        h.remove()
    for name, module in linears:
        W = module.weight.float()
        data["weight"][proj_type(name)].append(tile_errors(W, moments[name]))
    return data


def solve_type(layers, s, device):
    """Largest t1 on GRID whose per-layer error stays within slack s of NVFP4. Returns (t1, bits, n_tiles, feasible)."""
    slack = 10 ** (s / 10)
    stats = [l[0].to(device) for l in layers]
    e4 = [l[1].to(device) for l in layers]
    e6 = [l[2].to(device) for l in layers]
    ref = [l[3].sum().to(device) for l in layers]
    n = sum(t.numel() for t in stats)
    for t1 in reversed(GRID):                                          # CAP first: cheapest
        ok = all(torch.where(st < t1, a, b).sum() <= slack * r for st, a, b, r in zip(stats, e4, e6, ref))
        if ok:
            n6 = sum((st >= t1).sum().item() for st in stats)
            bits = ((n - n6) * mx.effective_bits("fp4") + n6 * mx.effective_bits("fp6")) / n
            return t1, bits, n, True
    return 0.0, mx.effective_bits("fp6"), n, False                     # every tile in MXFP6


def solve(data_o, s, device):
    res = {p: solve_type(data_o[p], s, device) for p in PROJ}
    n = sum(r[2] for r in res.values())
    bits = sum(r[1] * r[2] for r in res.values()) / n
    return res, bits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-model", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--target-bits", type=float, default=5.2)
    ap.add_argument("--out", default="thresholds.json")
    args = ap.parse_args()
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.ref_model)
    model = AutoModelForCausalLM.from_pretrained(args.ref_model, dtype=torch.float16, device_map="cuda").eval()
    model.config.use_cache = False
    text = "\n\n".join(load_dataset("wikitext", "wikitext-2-raw-v1", split="train")["text"])
    ids = tok(text, return_tensors="pt").input_ids[:, :2048].cuda()   # one fixed segment: the first 2048 train tokens
    data = collect(model, ids)
    del model
    torch.cuda.empty_cache()
    dev = "cuda"

    act, b_a = solve(data["activation"], 0.0, dev)
    b_w_target = 2 * args.target_bits - b_a
    lo, hi = 0.0, 60.0
    wt, b_w = solve(data["weight"], 0.0, dev)
    if b_w > b_w_target:
        for _ in range(48):                                            # bits are non-increasing in s
            mid = (lo + hi) / 2
            _, bits = solve(data["weight"], mid, dev)
            if bits <= b_w_target:
                hi = mid
            else:
                lo = mid
        wt, b_w = solve(data["weight"], hi, dev)
        s_w = hi
    else:
        s_w = 0.0

    out = {
        "weight": {p: wt[p][0] for p in PROJ},
        "activation": {p: act[p][0] for p in PROJ},
        "meta": {
            "reference_model": args.ref_model,
            "corpus": "WikiText-2 raw train, first 2048 tokens (one sequence)",
            "target_bits": args.target_bits,
            "reference_activation_bits": round(b_a, 4),
            "reference_weight_bits": round(b_w, 4),
            "weight_bits_target": round(b_w_target, 4),
            "weight_slack_db": round(s_w, 4),
            "infeasible_types": {o: [p for p in PROJ if not r[p][3]] for o, r in (("weight", wt), ("activation", act))},
            "per_type_bits": {o: {p: round(r[p][1], 4) for p in PROJ} for o, r in (("weight", wt), ("activation", act))},
            "cap_means_never_promote": CAP,
            "seconds": round(time.time() - t0, 1),
        },
    }
    json.dump(out, open(args.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
