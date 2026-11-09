"""GPTQ (Frantar et al., 2022) with symmetric group-wise fake quantization.

Layers are processed one decoder block at a time. The input of block i+1 is the
output of the already-quantized block i, so later blocks see the real errors.
Calibration data only measures layer inputs; no weight is trained.
"""
import math
import sys

import torch
import torch.nn as nn
from datasets import load_dataset


def log(*args):
    print(*args, file=sys.stderr, flush=True)


@torch.no_grad()
def find_params(x, bits, sym=True, mse=False, grid=100, maxshrink=0.8, norm=2.4):
    """Per-row quantization parameters for x (rows x cols).
    sym:  scale = max|x| / q_max, zero = 0, integers in [-2^(b-1), 2^(b-1)-1]   (Part 1 Q3)
    asym: scale = (max - min) / (2^b - 1), integer zero point, integers in [0, 2^b - 1]   (Part 1 Q2)
    mse:  also try shrinking the range (clipping, Part 1 Q8) and keep the lowest error per row.
    Returns (scale, zero, q_min, q_max) with scale stored in fp16."""
    if sym:
        q_max, q_min = 2 ** (bits - 1) - 1, -(2 ** (bits - 1))
        xmax = x.abs().amax(dim=1)
        xmin = None
    else:
        q_min, q_max = 0, 2 ** bits - 1
        xmin = torch.clamp(x.amin(dim=1), max=0)
        xmax = torch.clamp(x.amax(dim=1), min=0)

    def params(lo, hi):
        if sym:
            scale = (hi / q_max).clamp(min=1e-8).half().float()
            zero = torch.zeros_like(scale)
        else:
            scale = ((hi - lo) / q_max).clamp(min=1e-8).half().float()
            zero = torch.round(-lo / scale)
        return scale, zero

    scale, zero = params(xmin, xmax)
    if mse:
        best = torch.full_like(xmax, float("inf"))
        for i in range(int(maxshrink * grid)):
            p = 1 - i / grid
            s1, z1 = params(None if sym else p * xmin, p * xmax)
            q = torch.clamp(torch.round(x / s1.unsqueeze(1)) + z1.unsqueeze(1), q_min, q_max)
            err = ((s1.unsqueeze(1) * (q - z1.unsqueeze(1)) - x).abs() ** norm).sum(dim=1)
            better = err < best
            best[better] = err[better]
            scale[better], zero[better] = s1[better], z1[better]
    return scale, zero, q_min, q_max


@torch.no_grad()
def get_calibration(tokenizer, nsamples=128, seqlen=2048, seed=0):
    """Random 2048-token segments from the WikiText-2 *train* split (never the test split)."""
    text = "\n\n".join(load_dataset("wikitext", "wikitext-2-raw-v1", split="train")["text"])
    ids = tokenizer(text, return_tensors="pt").input_ids[0]
    gen = torch.Generator().manual_seed(seed)
    starts = torch.randint(0, ids.numel() - seqlen - 1, (nsamples,), generator=gen)
    return torch.stack([ids[s : s + seqlen] for s in starts.tolist()])


class GPTQ:
    def __init__(self, layer):
        self.layer = layer
        cols = layer.weight.shape[1]
        self.H = torch.zeros(cols, cols, device=layer.weight.device, dtype=torch.float32)
        self.nsamples = 0

    def add_batch(self, inp):
        """Accumulate H = 2/N * sum(x x^T) over all calibration tokens."""
        inp = inp.reshape(-1, inp.shape[-1]).float()
        n = inp.shape[0]
        self.H *= self.nsamples / (self.nsamples + n)
        self.nsamples += n
        inp = math.sqrt(2 / self.nsamples) * inp
        self.H += inp.t() @ inp

    @torch.no_grad()
    def quantize(self, bits, group_size, blocksize=128, percdamp=0.01, sym=True, mse=False, actorder=False):
        W = self.layer.weight.data.clone().float()
        rows, cols = W.shape
        # groups must line up with blocks, unless one group covers the whole row (per-channel)
        assert blocksize % group_size == 0 or group_size % blocksize == 0 or group_size >= cols
        H = self.H
        self.H = None
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0
        perm = None
        if actorder:
            # static groups: parameters come from the original, contiguous groups
            n_groups = max(1, cols // group_size)
            gs = cols if group_size >= cols else group_size
            static = [find_params(W[:, g * gs : (g + 1) * gs], bits, sym=sym, mse=mse) for g in range(n_groups)]
            # quantize the columns with the largest input energy first
            perm = torch.argsort(torch.diag(H), descending=True)
            W = W[:, perm]
            H = H[perm][:, perm]
            group_of = (perm // gs).tolist()
        damp = percdamp * torch.mean(torch.diag(H))
        idx = torch.arange(cols, device=W.device)
        for attempt in range(5):  # raise dampening if H is not positive definite
            try:
                Hd = H.clone()
                Hd[idx, idx] += damp * (10 ** attempt)
                Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Hd)), upper=True)
                break
            except torch.linalg.LinAlgError:
                log(f"    cholesky failed, raising damp (attempt {attempt + 1})")
        else:
            raise RuntimeError("GPTQ: H is not positive definite")
        del H, Hd

        Q = torch.zeros_like(W)
        scale = zero = None
        for i1 in range(0, cols, blocksize):
            i2 = min(i1 + blocksize, cols)
            W1 = W[:, i1:i2].clone()
            Q1 = torch.zeros_like(W1)
            Err1 = torch.zeros_like(W1)
            Hinv1 = Hinv[i1:i2, i1:i2]
            for i in range(i2 - i1):
                col = i1 + i
                if perm is not None:
                    scale, zero, q_min, q_max = static[group_of[col]]
                elif col % group_size == 0:  # new group: scale from the error-updated weights
                    g = W1[:, i : i + group_size] if i + group_size <= i2 - i1 else W[:, col : col + group_size]
                    scale, zero, q_min, q_max = find_params(g, bits, sym=sym, mse=mse)
                w = W1[:, i]
                d = Hinv1[i, i]
                q = scale * (torch.clamp(torch.round(w / scale) + zero, q_min, q_max) - zero)
                Q1[:, i] = q
                err = (w - q) / d
                W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
                Err1[:, i] = err
            Q[:, i1:i2] = Q1
            W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
        if perm is not None:
            Q = Q[:, torch.argsort(perm)]  # back to the original column order
        self.layer.weight.data = Q.to(self.layer.weight.dtype)


@torch.no_grad()
def gptq_quantize_model(model, tokenizer, plan, nsamples=128, seqlen=2048, seed=0):
    """plan(name) -> (bits, group_size[, {"sym": bool, "mse": bool}]) or None (keep fp16).
    Returns {name: (bits, group_size, opts)} for the layers that were quantized."""
    device = next(model.parameters()).device
    calib = get_calibration(tokenizer, nsamples, seqlen, seed)
    layers = model.model.layers

    # capture the inputs (and keyword arguments) that reach decoder layer 0
    inps = torch.zeros(nsamples, seqlen, model.config.hidden_size, dtype=next(model.parameters()).dtype, device=device)
    state = {"i": 0, "kwargs": None}

    def catch(_module, args, kwargs):
        inps[state["i"]] = args[0] if args else kwargs["hidden_states"]
        state["i"] += 1
        if state["kwargs"] is None:
            state["kwargs"] = {k: v for k, v in kwargs.items() if k != "hidden_states"}
        raise ValueError("stop")

    handle = layers[0].register_forward_pre_hook(catch, with_kwargs=True)
    for j in range(nsamples):
        try:
            model(calib[j : j + 1].to(device))
        except ValueError:
            pass
    handle.remove()
    kwargs = state["kwargs"]

    def run_layer(layer, x):
        out = layer(x, **kwargs)
        return out[0] if isinstance(out, tuple) else out

    done = {}
    outs = torch.zeros_like(inps)
    for li, layer in enumerate(layers):
        targets = {}
        for name, module in layer.named_modules():
            if isinstance(module, nn.Linear):
                full = f"model.layers.{li}.{name}"
                cfg = plan(full)
                if cfg is not None:
                    targets[full] = (module, cfg)
        if targets:
            workers = {full: GPTQ(m) for full, (m, _) in targets.items()}
            hooks = [m.register_forward_hook(lambda mod, inp, out, w=workers[full]: w.add_batch(inp[0].data))
                     for full, (m, _) in targets.items()]
            for j in range(nsamples):
                run_layer(layer, inps[j : j + 1])
            for h in hooks:
                h.remove()
            for full, (_, cfg) in targets.items():
                bits, gs = cfg[0], cfg[1]
                opts = cfg[2] if len(cfg) > 2 else {}
                workers[full].quantize(bits, gs, **opts)
                done[full] = (bits, gs, opts)
            del workers
        for j in range(nsamples):  # inputs of the next layer come from the quantized layer
            outs[j : j + 1] = run_layer(layer, inps[j : j + 1])
        inps, outs = outs, inps
        log(f"  gptq layer {li + 1}/{len(layers)} done ({len(targets)} linears)")
        torch.cuda.empty_cache()
    return done
