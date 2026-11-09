"""Time the parts of GPTQ on decoder layer 0 (diagnostic only)."""
import time, torch, torch.nn as nn
from evaluate import load_model
import gptq as G

def t(): torch.cuda.synchronize(); return time.time()
model, tok = load_model()
layer = model.model.layers[0]; dev = "cuda"
x = torch.randn(1, 2048, 2560, dtype=torch.float16, device=dev)
pos = torch.arange(2048, device=dev).unsqueeze(0)
pe = model.model.rotary_emb(x, pos)
kw = dict(position_embeddings=pe, position_ids=pos, attention_mask=None)
t0=t()
for _ in range(16): layer(x, **kw)
t1=t(); print(f"16 layer forwards: {t1-t0:.2f}s")
for name in ["self_attn.q_proj","mlp.down_proj"]:
    m = layer.get_submodule(name); w = G.GPTQ(m); inp = torch.randn(2048, m.weight.shape[1], dtype=torch.float16, device=dev)
    t0=t()
    for _ in range(16): w.add_batch(inp)
    t1=t()
    orig = m.weight.data.clone()
    w.quantize(4, 128)
    t2=t(); m.weight.data = orig
    print(f"{name}: 16 add_batch {t1-t0:.2f}s, quantize {t2-t1:.2f}s, cols={m.weight.shape[1]}")
