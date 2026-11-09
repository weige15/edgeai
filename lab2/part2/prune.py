"""Structured pruning of MLP intermediate channels.

Score of channel k in one MLP = mean |h_k| x ||down_proj[:, k]||_2, where h = act(gate(x)) * up(x)
is the input of down_proj, measured on calibration data. Low score = little signal written back.
Pruned channels are removed from gate/up (rows) and down (columns), so no mask is stored.
"""
import torch
import torch.nn as nn

from gptq import get_calibration, log


@torch.no_grad()
def channel_scores(model, tokenizer, nsamples=128, seqlen=2048, seed=0):
    device = next(model.parameters()).device
    calib = get_calibration(tokenizer, nsamples, seqlen, seed)
    sums = [torch.zeros(layer.mlp.down_proj.in_features, device=device) for layer in model.model.layers]
    count = {"tokens": 0}

    def hook(i):
        def fn(_module, inp):
            sums[i] += inp[0].reshape(-1, inp[0].shape[-1]).float().abs().sum(dim=0)
        return fn

    handles = [layer.mlp.down_proj.register_forward_pre_hook(hook(i)) for i, layer in enumerate(model.model.layers)]
    for j in range(nsamples):
        model.model(calib[j : j + 1].to(device))  # decoder only, no logits needed
        count["tokens"] += seqlen
    for h in handles:
        h.remove()
    scores = []
    for i, layer in enumerate(model.model.layers):
        mean_act = sums[i] / count["tokens"]
        scores.append(mean_act * layer.mlp.down_proj.weight.float().norm(dim=0))
    return scores


def _linear_from(weight):
    lin = nn.Linear(weight.shape[1], weight.shape[0], bias=False, device=weight.device, dtype=weight.dtype)
    lin.weight.data = weight.contiguous()
    return lin


@torch.no_grad()
def prune_mlp_channels(model, scores, keep):
    """Keep the `keep` highest-scoring intermediate channels in every MLP."""
    for layer, score in zip(model.model.layers, scores):
        idx = torch.topk(score, keep).indices.sort().values
        mlp = layer.mlp
        mlp.gate_proj = _linear_from(mlp.gate_proj.weight.data[idx])
        mlp.up_proj = _linear_from(mlp.up_proj.weight.data[idx])
        mlp.down_proj = _linear_from(mlp.down_proj.weight.data[:, idx])
    log(f"  pruned MLP to {keep} intermediate channels per layer")
