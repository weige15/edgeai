"""Learned predictive transform codec of the whole KV cache (question independent, keeps every token).
Units (K_0, V_0, K_1, ...) are coded in order: each unit is predicted from already decoded units by a low-rank linear
map, the residual is taken in a learned per-layer basis, quantised with learned steps and coded with static Laplace
tables (rANS).  decompress() uses only the payload and assets.pt.  All parameters were learned on public text
(BookSum, GovReport, MultiNews, C4, random records)."""
import os

import torch

NL, NH, HD, D = 36, 8, 128, 1024
RK, RV = 512, 768
R = RK + RV
THETA = 1000000.0
EDGE, EDGE_MULT = 4, 0.25
HEAD = 1          # leading positions stored on their own
ACTIVE_MIN = 0.02      # middle positions: components whose Laplace scale is below this many steps are not coded
PARTS = (("k", 0, RK), ("v", RK, R))

PB = 20
PM = 1 << PB
LB = 1 << 31
ESC = 255           # symbol index 0..254 <-> value -127..127 ; 255 = escape (|q| > 127, value stored separately)
QMAX = 127
NSTREAM = 16384
_M32 = (1 << 32) - 1


def rans_tables(logr):
    """logr float64 [C] (log2 of step/laplace-scale) -> (freq int64 [C,256], cum int64 [C,257]); CPU, deterministic."""
    r = torch.exp2(logr.double())[:, None]
    n = torch.arange(0, QMAX + 1, dtype=torch.float64)[None]
    pm = 0.5 * torch.exp(-(n - 0.5) * r) * (-torch.expm1(-r))              # P(+-n), n >= 1 (each sign)
    pm[:, 0] = -torch.expm1(-r[:, 0] / 2)                                  # P(0)
    pesc = torch.exp(-(QMAX + 0.5) * r)                                    # P(|q| > 127)
    p = torch.cat((pm[:, 1:].flip(1), pm, pesc), 1)                 # [C,256]: -127..-1, 0..127, ESC
    p = p / p.sum(1, keepdim=True)
    f = torch.floor(p * (PM - 256)).long() + 1
    f[torch.arange(f.shape[0]), p.argmax(1)] += PM - f.sum(1)
    cum = torch.zeros(f.shape[0], 257, dtype=torch.long)
    cum[:, 1:] = f.cumsum(1)
    return f, cum


class ClsMap:
    """Class index per element of the flat sequence (row-major per block of m rows x C columns), computed on demand so the
    full per-element class array (2 bytes/element) is never materialised."""

    def __init__(self, blocks):
        dev = blocks[0][1].device
        self.Cs = torch.tensor([c.numel() for _, c in blocks], dtype=torch.int64, device=dev)
        cmax = int(self.Cs.max())
        self.table = torch.zeros(len(blocks), cmax, dtype=torch.int16, device=dev)
        for i, (_, c) in enumerate(blocks):
            self.table[i, :c.numel()] = c.to(torch.int16)
        sizes = torch.tensor([m * c.numel() for m, c in blocks], dtype=torch.int64, device=dev)
        self.off = torch.cat((sizes.new_zeros(1), sizes.cumsum(0)))

    def get(self, a, b):
        p = torch.arange(a, b, device=self.table.device)
        bi = torch.searchsorted(self.off, p, right=True) - 1
        return self.table[bi, (p - self.off[bi]) % self.Cs[bi]].to(torch.int64)


def _flat_cls(blocks):
    return ClsMap(blocks) if blocks else None


def _cl(cls, a, b):
    return cls.get(a, b) if isinstance(cls, ClsMap) else cls[a:b].to(torch.int64)


@torch.no_grad()
def rans_encode(sym, cls, freq, cum, S=NSTREAM, chunk=64):
    """sym: int tensor [n] with values in 0..255 (device); cls: int [n] class per element; freq/cum: rans_tables output
    (on the same device).  Returns dict(w=int32 words, x=int64 [S] final states, ln=lengths per stream, n=n, S=S)."""
    dev = sym.device
    n = sym.numel()
    T = max(-(-n // S), 1)
    pad = T * S - n
    n_pad = T * S

    def rows(lo, hi):          # symbol / class rows lo..hi of the [T,S] layout, padded with zero-symbols past n
        a_, b_ = lo * S, min(hi * S, n)
        sy = sym[a_:b_].to(torch.int64)
        cl = _cl(cls, a_, b_)
        p_ = hi * S - b_
        if p_:
            sy = torch.cat((sy, torch.full((p_,), QMAX, dtype=torch.int64, device=dev)))
            cl = torch.cat((cl, cl[-1:].expand(p_) if cl.numel() else torch.zeros(p_, dtype=torch.int64, device=dev)))
        return (cl * 256 + sy).view(hi - lo, S)
    Ff, Cf = freq.reshape(-1).to(dev), cum[:, :256].reshape(-1).to(dev)
    x = torch.full((S,), LB, dtype=torch.int64, device=dev)
    ws, ss = [], []
    for hi in range(T, 0, -chunk):
        lo = max(hi - chunk, 0)
        ii = rows(lo, hi).flip(0)                     # row j = step hi-1-j
        f, c = Ff[ii], Cf[ii]
        xm = f << 43                                  # ((LB >> PB) << 32) * f
        k = hi - lo
        wb = torch.empty(k, S, dtype=torch.int64, device=dev)
        mb = torch.empty(k, S, dtype=torch.bool, device=dev)
        for j in range(k):
            torch.ge(x, xm[j], out=mb[j])
            torch.bitwise_and(x, _M32, out=wb[j])
            x = torch.where(mb[j], x >> 32, x)
            fj = f[j]
            q = x // fj
            x = (q << PB) + (x - q * fj) + c[j]
        pos = mb.reshape(-1).nonzero()[:, 0]
        ws.append(wb.reshape(-1)[pos].to(torch.int32))
        ss.append(pos % S)
    if ws:
        w = torch.cat(ws).flip(0)
        s = torch.cat(ss).flip(0)
    else:
        w, s = torch.zeros(0, dtype=torch.int32, device=dev), torch.zeros(0, dtype=torch.int64, device=dev)
    order = torch.sort(s, stable=True).indices
    w = w[order]
    ln = torch.bincount(s, minlength=S)
    return {"w": w, "x": x, "ln": ln.to(torch.int16 if T < 32767 else torch.int32),
            "n": n, "S": S}


@torch.no_grad()
def rans_decode(enc, cls, freq, cum, chunk=64):
    """Inverse of rans_encode; cls: int [n] on the target device.  Returns int16 symbols [n] (0..255)."""
    n, S = int(enc["n"]), int(enc["S"])
    dev = enc["x"].device
    if n == 0:
        return torch.zeros(0, dtype=torch.int16, device=dev)
    T = -(-n // S)
    pad = T * S - n
    Ff = freq.to(dev).reshape(-1)
    Cg = cum.to(dev).reshape(-1)                                   # [C*257]; entry c*257+j = cum of symbol j
    fg = torch.cat((freq.to(dev), torch.zeros(freq.shape[0], 1, dtype=torch.long, device=dev)), 1).reshape(-1)
    base = torch.arange(cum.shape[0], device=dev) * PM
    G = (cum.to(dev) + base[:, None]).reshape(-1)                  # sorted boundaries, c*PM + cum
    buf = torch.cat((enc["w"].to(dev), torch.zeros(1, dtype=torch.int32, device=dev)))
    ln = enc["ln"].to(dev).to(torch.int64)
    ptr = torch.cumsum(ln, 0) - ln
    x = enc["x"].clone()
    out = torch.empty(T, S, dtype=torch.int16, device=dev)
    for lo in range(0, T, chunk):
        hi = min(lo + chunk, T)
        a_, b_ = lo * S, min(hi * S, n)
        cc = _cl(cls, a_, b_)
        if hi * S > b_:
            cc = torch.cat((cc, cc[-1:].expand(hi * S - b_)))
        cc = cc.view(hi - lo, S)
        key0 = cc * PM
        jb = cc * 257
        k = hi - lo
        jg = torch.empty(k, S, dtype=torch.int64, device=dev)
        for j in range(k):
            slot = x & (PM - 1)
            g = torch.searchsorted(G, key0[j] + slot, right=True) - 1
            jg[j] = g
            x = fg[g] * (x >> PB) + slot - Cg[g]
            m = x < LB
            wd = buf[ptr].to(torch.int64) & _M32
            x = torch.where(m, (x << 32) | wd, x)
            ptr = ptr + m
        out[lo:hi] = (jg - jb).to(torch.int16)
    return out.reshape(-1)[:n]


def to_symbols(q):
    """int16/int tensor -> (sym int16 in 0..255 (ESC where |q|>127), esc int16 values)"""
    qa = q.reshape(-1)
    big = qa.abs() > QMAX
    sym = torch.where(big, torch.full_like(qa, ESC - QMAX), qa).to(torch.int16) + QMAX
    return sym, qa[big].to(torch.int16)


def from_symbols(sym, esc):
    q = sym.to(torch.int16) - QMAX
    big = sym == ESC
    if esc.numel():
        q[big] = esc.to(q.device)
    return q



def _rot_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def _cos_sin(n, device):
    inv = (THETA ** (-torch.arange(0, HD, 2, dtype=torch.float64) / HD)).float().to(device)
    f = torch.arange(n, device=device).float()[:, None] * inv[None]
    emb = torch.cat((f, f), dim=-1)
    return emb.cos(), emb.sin()


def _sources(l, part):
    """units that predict unit (l, part): both units of the two previous layers, plus K of this layer for V."""
    out = []
    for p in (l - 1, l - 2):
        if p >= 0:
            out += [(p, "k"), (p, "v")]
    if part == "v":
        out.append((l, "k"))
    return out


class KVCompressor:
    def __init__(self, model, tokenizer):
        self.a = torch.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets.pt"),
                            map_location="cpu", weights_only=True)
        self.rate = 1.0      # global factor on all quantiser steps
        self._dev = {}

    def set_rate(self, r):
        self.rate = float(r)

    def _weights(self, device):
        key = str(device)
        if key not in self._dev:
            a, w = self.a, {}
            for n in ("muk", "muv", "mean", "std", "sk", "sv", "delta"):
                w[n] = a[n].to(device).float()
            for n in a:
                if n + "_s" in a:                       # int8 matrix with a per-column scale
                    w[n] = a[n].to(device).float() * a[n + "_s"].to(device).float().unsqueeze(-2)
            self._dev[key] = w
        return self._dev[key]

    def _entropy(self):
        """(active components of the middle rows, their classes, classes of all components of the edge rows, rANS
        tables).  Computed on the CPU from assets.pt, deterministic."""
        step = self.a["delta"].double().reshape(-1) * self.rate
        b, be = self.a["b"].double().reshape(-1), self.a["be"].double().reshape(-1)
        act = (b / step >= ACTIVE_MIN).nonzero()[:, 0]
        ratio = torch.cat((step[act] / b[act], step * EDGE_MULT / be))
        grid = torch.round(torch.log2(ratio) * 16).clamp(-200, 200).long()
        uq, cls = torch.unique(grid, return_inverse=True)
        freq, cum = rans_tables(uq.double() / 16)
        return act, cls[:act.numel()], cls[act.numel():], freq, cum

    @staticmethod
    def _edge_rows(L, device):
        m = torch.zeros(L, dtype=torch.bool, device=device)
        m[:EDGE] = True
        m[-EDGE:] = True
        return m

    @staticmethod
    def _code(q, cls, freq, cum):
        """one rANS stream of q [rows, comps] (int16), row-major."""
        rows, na = q.shape
        sym = torch.empty(rows * na, dtype=torch.uint8, device=q.device)
        esc = []
        for i in range(0, rows, 256):                    # row chunks keep the row-major escape order
            s_, e_ = to_symbols(q[i:i + 256])
            sym[i * na:i * na + s_.numel()] = s_.to(torch.uint8)
            esc.append(e_)
        streams = max(64, min(16384, sym.numel() // 20000))     # about 20k coder steps; fewer streams, less overhead
        enc = rans_encode(sym, ClsMap([(rows, cls)]), freq, cum, S=streams)
        enc["esc"] = torch.cat(esc)
        return enc

    @staticmethod
    def _uncode(enc, rows, cls, freq, cum):
        sym = rans_decode(enc, ClsMap([(rows, cls)]), freq, cum)
        return from_symbols(sym, enc["esc"]).view(rows, cls.numel())

    @staticmethod
    def _mult(L, device):
        m = torch.ones(L, device=device)
        m[:EDGE] = EDGE_MULT
        m[-EDGE:] = EDGE_MULT
        return m[:, None]

    def _predict(self, w, l, part, dec):
        src = _sources(l, part)
        if not src:
            return None
        key = f"{l}{part}"
        Bm, z, o = w["Bm" + key], 0.0, 0
        for u in src:
            x = dec[u]
            z = z + x @ Bm[:, o:o + x.shape[1]].T
            o += x.shape[1]
        return z @ w["A" + key].T

    @torch.no_grad()
    def compress(self, kv, queries, info):
        dev = kv[0][0].device
        L = kv[0][0].shape[2]
        w = self._weights(dev)
        act, cls_m, cls_e, freq, cum = self._entropy()
        on = torch.zeros(NL * R, dtype=torch.bool, device=dev)
        on[act.to(dev)] = True
        on = on.view(NL, R)
        edge = self._edge_rows(L, dev)
        mid = ~edge
        mult = self._mult(L, dev)
        cos, sin = _cos_sin(L, dev)
        dec, syms_m, syms_e = {}, [], []
        for l, (k, v) in enumerate(kv):
            k = k[0].float()
            k = (k * cos - _rot_half(k) * sin).permute(1, 0, 2).reshape(L, D)
            v = v[0].float().permute(1, 0, 2).reshape(L, D)
            c = torch.cat((((k - w["muk"][l]) @ w["Bk" + str(l)]) / w["sk"][l],
                           ((v - w["muv"][l]) @ w["Bv" + str(l)]) / w["sv"][l]), 1) - w["mean"][l]
            for part, lo, hi in PARTS:
                nu = self._predict(w, l, part, dec)
                if nu is None:
                    nu = torch.zeros(L, hi - lo, device=dev)
                step = w["delta"][l, lo:hi][None] * self.rate * mult
                q = torch.round((c[:, lo:hi] - nu) / step).clamp_(-32767, 32767)
                q = q * (edge[:, None] | on[l, lo:hi][None])      # edge rows keep every component
                q[:HEAD] = 0                                      # overwritten by res["head"] after decoding
                dec[(l, part)] = (nu + q * step) / w["std"][l, lo:hi]
                syms_m.append(q[mid][:, on[l, lo:hi]].to(torch.int16))
                syms_e.append(q[edge].to(torch.int16))
            dec.pop((l - 2, "k"), None)                  # later layers only need layers l-1 and l
            dec.pop((l - 2, "v"), None)
        del dec
        res = {"L": L, "rate": self.rate, "edge": self._code(torch.cat(syms_e, 1), cls_e.to(dev), freq.to(dev), cum.to(dev))}
        head, scale = [], []                             # first position(s): int8 with one scale per layer, K/V, head
        for pair in kv:
            for x in pair:
                h = x[0, :, :HEAD].float()
                s = (h.abs().amax(dim=2, keepdim=True) / 127.0).clamp_min(1e-12).to(torch.bfloat16)
                head.append(torch.round(h / s.float()).clamp_(-127, 127).to(torch.int8))
                scale.append(s)
        res["head"], res["head_s"] = torch.stack(head), torch.stack(scale)
        del syms_e
        if bool(mid.any()) and act.numel():
            res["mid"] = self._code(torch.cat(syms_m, 1), cls_m.to(dev), freq.to(dev), cum.to(dev))
        return res

    @torch.no_grad()
    def decompress(self, compressed):
        dev = compressed["edge"]["x"].device
        L = int(compressed["L"])
        self.rate = float(compressed["rate"])
        w = self._weights(dev)
        act, cls_m, cls_e, freq, cum = self._entropy()
        edge = self._edge_rows(L, dev)
        mid = ~edge
        qe = self._uncode(compressed["edge"], int(edge.sum()), cls_e.to(dev), freq.to(dev), cum.to(dev))
        qm = None
        if "mid" in compressed:
            qm = self._uncode(compressed["mid"], int(mid.sum()), cls_m.to(dev), freq.to(dev), cum.to(dev))
        on = torch.zeros(NL * R, dtype=torch.bool, device=dev)
        on[act.to(dev)] = True
        on = on.view(NL, R)
        mult = self._mult(L, dev)
        cos, sin = _cos_sin(L, dev)
        dec, res, o = {}, [], 0
        for l in range(NL):
            parts = []
            for part, lo, hi in PARTS:
                nu = self._predict(w, l, part, dec)
                if nu is None:
                    nu = torch.zeros(L, hi - lo, device=dev)
                n = int(on[l, lo:hi].sum())
                full = torch.zeros(L, hi - lo, device=dev)
                full[edge] = qe[:, l * R + lo:l * R + hi].float()
                if qm is not None:
                    at = torch.zeros(int(mid.sum()), hi - lo, device=dev)
                    at[:, on[l, lo:hi]] = qm[:, o:o + n].float()
                    full[mid] = at
                o += n
                step = w["delta"][l, lo:hi][None] * self.rate * mult
                chat = nu + full * step
                dec[(l, part)] = chat / w["std"][l, lo:hi]
                parts.append(chat)
            dec.pop((l - 2, "k"), None)
            dec.pop((l - 2, "v"), None)
            c = torch.cat(parts, 1) + w["mean"][l]
            k = (c[:, :RK] * w["sk"][l]) @ w["Bk" + str(l)].T + w["muk"][l]
            v = (c[:, RK:] * w["sv"][l]) @ w["Bv" + str(l)].T + w["muv"][l]
            k = k.view(L, NH, HD).permute(1, 0, 2)
            k = (k * cos + _rot_half(k) * sin).to(torch.bfloat16)
            v = v.view(L, NH, HD).permute(1, 0, 2).to(torch.bfloat16)
            res.append((k[None], v[None]))
        head = (compressed["head"].float() * compressed["head_s"].float()).to(torch.bfloat16)
        for l, (k, v) in enumerate(res):
            k[0, :, :HEAD] = head[2 * l]
            v[0, :, :HEAD] = head[2 * l + 1]
        return res
