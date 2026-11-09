"""Fake quantizers for OCP MX formats (MXFP4 / MXFP6, E8M0 scale per 32 elements) and NVFP4.

All functions take a float tensor whose last dimension is the reduction (K) dimension and
return the dequantized tensor in float32. Rounding is round-to-nearest on the element grid.
"""
import torch

BLOCK = 32          # MX block: 1 x 32 elements share one E8M0 scale
TILE_ROWS = 16      # AdaptQuant tile: 16 rows x 32 columns (16 blocks)
SCALE_BITS = 8      # E8M0


def _fp_grid(exp_bits, man_bits, bias):
    """Non-negative values of a small float format (no inf/nan), including subnormals."""
    vals = {0.0}
    for e in range(2 ** exp_bits):
        for m in range(2 ** man_bits):
            if e == 0:
                v = (m / 2 ** man_bits) * 2.0 ** (1 - bias)
            else:
                v = (1 + m / 2 ** man_bits) * 2.0 ** (e - bias)
            vals.add(v)
    return torch.tensor(sorted(vals))


FORMATS = {
    # name: (grid, bits per element)
    "fp4": (_fp_grid(2, 1, 1), 4),   # E2M1: 0, 0.5, 1, 1.5, 2, 3, 4, 6
    "fp6": (_fp_grid(2, 3, 1), 6),   # E2M3: max 7.5, min subnormal 0.125
}


def effective_bits(fmt):
    return FORMATS[fmt][1] + SCALE_BITS / BLOCK  # 4.25 / 6.25


def _round_to_grid(x, grid):
    """Nearest grid value for |x| (keeps sign), ties to even as in the OCP MX spec.
    The grid is sorted by code, so an even index means an even (LSB = 0) element code.
    Values beyond the grid clamp to its max."""
    grid = grid.to(x.device)
    mid = (grid[1:] + grid[:-1]) / 2
    a = x.abs()
    idx = torch.bucketize(a, mid)                     # a == mid[j] -> j (the lower neighbour)
    tie = (idx < mid.numel()) & (a == mid[idx.clamp(max=mid.numel() - 1)])
    idx = torch.where(tie & (idx % 2 == 1), idx + 1, idx)
    return torch.sign(x) * grid[idx]


def mx_quantize(x, fmt):
    """MX fake quantization along the last dim in blocks of 32 (last dim must be a multiple of 32)."""
    grid, _ = FORMATS[fmt]
    shape = x.shape
    xb = x.float().reshape(-1, shape[-1] // BLOCK, BLOCK)
    amax = xb.abs().amax(dim=-1, keepdim=True)
    emax_elem = torch.floor(torch.log2(grid.max()))                    # floor(log2 V_f) = 2 for both
    sigma = torch.floor(torch.log2(amax.clamp(min=2.0 ** -126))) - emax_elem
    scale = torch.exp2(sigma.clamp(-127, 127))
    q = _round_to_grid(xb / scale, grid) * scale
    q = torch.where(amax == 0, torch.zeros_like(q), q)
    return q.reshape(shape)


def nvfp4_quantize(x):
    """NVFP4: FP4 E2M1 elements, one E4M3 scale per 16 elements, one fp32 scale per tensor."""
    grid, _ = FORMATS["fp4"]
    shape = x.shape
    xb = x.float().reshape(-1, shape[-1] // 16, 16)
    g = (xb.abs().amax() / (6.0 * 448.0)).clamp(min=1e-12)            # global scale
    bs = (xb.abs().amax(dim=-1, keepdim=True) / 6.0 / g)
    bs = bs.to(torch.float8_e4m3fn).float()                            # block scale stored in E4M3
    scale = bs * g
    q = _round_to_grid(xb / scale.clamp(min=1e-30), grid) * scale
    q = torch.where(scale == 0, torch.zeros_like(q), q)
    return q.reshape(shape)


NVFP4_BITS = 4 + 8 / 16  # 4.5


def tile_stat(x):
    """AdaptQuant statistic per 16 x 32 tile: log2(amax / rms). x: [rows, K], rows % 16 == 0.
    Returns [rows/16, K/32]."""
    r, k = x.shape
    t = x.float().reshape(r // TILE_ROWS, TILE_ROWS, k // BLOCK, BLOCK).permute(0, 2, 1, 3)
    t = t.reshape(r // TILE_ROWS, k // BLOCK, -1)
    amax = t.abs().amax(dim=-1)
    rms = t.pow(2).mean(dim=-1).sqrt()
    return torch.log2(amax.clamp(min=1e-30) / rms.clamp(min=1e-30))


def adaptive_quantize(x, t1):
    """Per-tile MXFP4 / MXFP6: tiles with stat < t1 use FP4, the rest FP6.
    x: [rows, K] with rows % 16 == 0. Returns (dequantized, fraction of FP6 tiles)."""
    stat = tile_stat(x)
    use6 = stat >= t1                                                  # [R/16, K/32]
    q4 = mx_quantize(x, "fp4")
    if not use6.any():
        return q4, 0.0
    q6 = mx_quantize(x, "fp6")
    mask = use6.repeat_interleave(TILE_ROWS, 0).repeat_interleave(BLOCK, 1)
    return torch.where(mask, q6, q4), use6.float().mean().item()


def sqnr_db(x, q):
    x = x.float(); q = q.float()
    return (10 * torch.log10(x.pow(2).sum() / (x - q).pow(2).sum())).item()
