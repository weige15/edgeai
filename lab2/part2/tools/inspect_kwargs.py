"""Show what keyword arguments decoder layer 0 receives (diagnostic only)."""
import time, torch
from evaluate import load_model
model, tok = load_model()
layer = model.model.layers[0]; got = {}
def catch(_m, args, kwargs):
    got.update(kwargs); got["_args"] = args; raise ValueError
h = layer.register_forward_pre_hook(catch, with_kwargs=True)
ids = torch.randint(0, 1000, (1, 2048), device="cuda")
try: model(ids)
except ValueError: pass
h.remove()
for k, v in got.items():
    if torch.is_tensor(v): print(k, "tensor", tuple(v.shape), v.dtype)
    elif isinstance(v, tuple): print(k, "tuple", [tuple(x.shape) if torch.is_tensor(x) else type(x).__name__ for x in v])
    else: print(k, type(v).__name__, v if v is None or isinstance(v,(bool,int)) else "")
x = torch.randn(1, 2048, 2560, dtype=torch.float16, device="cuda")
kw = {k: v for k, v in got.items() if k not in ("hidden_states", "_args")}
torch.cuda.synchronize(); t0 = time.time()
for _ in range(16): layer(x, **kw)
torch.cuda.synchronize(); print(f"16 forwards with captured kwargs: {time.time()-t0:.2f}s")
