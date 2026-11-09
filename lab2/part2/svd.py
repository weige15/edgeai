"""Activation-aware low-rank compression (whitening as in SVD-LLM).

For a Linear W (out x in) with calibration inputs X, H = X^T X = S S^T (Cholesky).
SVD of W S keeps the directions that matter most for the *output* W x, then
W ~= A B with A = U_r sqrt(Sigma_r), B = sqrt(Sigma_r) V_r^T S^-1.
Calibration data only measures inputs; nothing is trained.
"""
import torch
import torch.nn as nn

from gptq import get_calibration, log


class LowRankLinear(nn.Module):
    """y = A (B x): replaces one Linear by two smaller ones."""

    def __init__(self, A, B):
        super().__init__()
        self.B = nn.Linear(B.shape[1], B.shape[0], bias=False, device=B.device, dtype=B.dtype)
        self.A = nn.Linear(A.shape[1], A.shape[0], bias=False, device=A.device, dtype=A.dtype)
        self.B.weight.data = B
        self.A.weight.data = A

    def forward(self, x):
        return self.A(self.B(x))


class InputStats:
    def __init__(self, layer):
        cols = layer.weight.shape[1]
        self.H = torch.zeros(cols, cols, device=layer.weight.device, dtype=torch.float32)

    def add_batch(self, inp):
        inp = inp.reshape(-1, inp.shape[-1]).float()
        self.H += inp.t() @ inp


@torch.no_grad()
def whitened_low_rank(weight, H, rank, percdamp=0.01):
    """Return (A, B) in weight.dtype with A @ B ~= weight, error weighted by the input statistics H."""
    W = weight.float()
    H = H.clone()
    idx = torch.arange(H.shape[0], device=H.device)
    H[idx, idx] += percdamp * torch.mean(torch.diag(H)) + 1e-6
    S = torch.linalg.cholesky(H)  # H = S S^T, lower triangular
    U, sigma, Vh = torch.linalg.svd(W @ S, full_matrices=False)
    root = sigma[:rank].sqrt()
    A = U[:, :rank] * root
    Y = root.unsqueeze(1) * Vh[:rank]
    B = torch.linalg.solve_triangular(S, Y, upper=False, left=False)  # B S = Y  ->  B = Y S^-1
    return A.to(weight.dtype), B.to(weight.dtype)


@torch.no_grad()
def svd_compress_model(model, tokenizer, plan, nsamples=128, seqlen=2048, seed=0):
    """plan(name) -> rank or None. Layers are processed in order; each decoder layer is
    calibrated with the outputs of the already-compressed previous layer.
    Returns {name: LowRankLinear} for the replaced layers."""
    device = next(model.parameters()).device
    calib = get_calibration(tokenizer, nsamples, seqlen, seed)
    layers = model.model.layers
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

    replaced = {}
    outs = torch.zeros_like(inps)
    for li, layer in enumerate(layers):
        targets = {}
        for name, module in layer.named_modules():
            if isinstance(module, nn.Linear):
                full = f"model.layers.{li}.{name}"
                rank = plan(full)
                if rank is not None:
                    targets[full] = (name, module, rank)
        if targets:
            stats = {full: InputStats(m) for full, (_, m, _) in targets.items()}
            hooks = [m.register_forward_hook(lambda mod, inp, out, s=stats[full]: s.add_batch(inp[0].data))
                     for full, (_, m, _) in targets.items()]
            for j in range(nsamples):
                run_layer(layer, inps[j : j + 1])
            for h in hooks:
                h.remove()
            for full, (name, module, rank) in targets.items():
                A, B = whitened_low_rank(module.weight.data, stats[full].H, rank)
                new = LowRankLinear(A, B)
                parent_name, child = name.rsplit(".", 1)
                setattr(layer.get_submodule(parent_name), child, new)
                replaced[full] = new
            del stats
        for j in range(nsamples):
            outs[j : j + 1] = run_layer(layer, inps[j : j + 1])
        inps, outs = outs, inps
        log(f"  svd layer {li + 1}/{len(layers)} done ({len(targets)} linears)")
        torch.cuda.empty_cache()
    return replaced
