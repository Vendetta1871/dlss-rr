"""Bit-exact fp16 arithmetic of the rr2 kernels on sm_80, in PyTorch.

Every value is an fp16 number held in float64 storage, so each rounding step
of the hardware is explicit and exact:

  rne16       round to the fp16 grid (round-to-nearest-even, subnormals,
              overflow to inf) - the rounding of HADD2/HMUL2/HFMA2/F2FP
  hmma        HMMA.1688.F16 accumulation chain: per 8-wide k-step, the 8
              products and the accumulator form one block-fused sum whose
              terms are aligned to the largest operand exponent and
              truncated to 24 fraction bits, then rounded once to fp16
              (validated on random sm_80 fragments)
  e4m3_code   the kernels' fp16 -> E4M3 activation store (round half away
              from zero through an fp16 bit trick, clamp to [2^-7, 448])
  e4m3_decode the activation load: +-2^(e-7) (1 + m/8) for every code
              (no subnormals; code 0 decodes to 2^-7)

  ex2_32/lg2_32/rcp32/sqrt32  the fp32 MUFU.EX2 / LG2 / RCP / SQRT approximations, from tables measured
              on sm_70 (local/hwtab_sm70.npz); sm_80 gives the same results
  tanh16/ex2_16  the sm_75+ MUFU.TANH.F16 / EX2.F16, tables over every fp16 input
              measured on sm_80 (local/hwtab_sm80.npz)

The transformer-block helpers (fexp16, softmax_sum, gelu16) follow the kernels'
instruction order exactly.
"""
import math
from pathlib import Path

import numpy as np
import torch

F64 = torch.float64


def rne16(x):
    x = x.to(F64)
    ax = x.abs()
    e = torch.floor(torch.log2(torch.where(ax > 0, ax, torch.ones_like(ax))))
    e = torch.where(torch.exp2(e) > ax, e - 1, e)          # guard log2 rounding at powers of two
    e = torch.where(torch.exp2(e + 1) <= ax, e + 1, e)
    ulp = torch.exp2(e.clamp(min=-14) - 10)
    r = torch.round(x / ulp) * ulp
    return torch.where(r.abs() > 65504, torch.sign(r) * math.inf, r)


def _exp16(x):
    """Exponent of an fp16 operand as the tensor core sees it: floor(log2|x|), -14 for subnormals."""
    ax = x.abs()
    _, e = torch.frexp(torch.where(ax > 0, ax, torch.ones_like(ax)))
    return (e - 1).clamp(min=-14)


def hmma8(a, b, c=None):
    """One k-step: a (..., M, 8), b (8, N) or (..., 8, N), c (..., M, N) or None -> (..., M, N)."""
    p = a.unsqueeze(-1) * b.unsqueeze(-3)                                  # exact products
    pe = _exp16(a).unsqueeze(-1) + _exp16(b).unsqueeze(-3)
    pe = torch.where(p != 0, pe, torch.full_like(pe, -1000))
    emax = pe.amax(-2)
    if c is not None:
        emax = torch.maximum(emax, torch.where(c != 0, _exp16(c), torch.full_like(c, -1000)))
    g = torch.exp2(emax.clamp(min=-80).to(F64) - 24)
    s = torch.trunc(p / g.unsqueeze(-2)).sum(-2)
    if c is not None:
        s = s + torch.trunc(c / g)
    return rne16(s * g)


def hmma(a, b, c=None):
    """HMMA chain over K in sequential 8-wide k-steps: a (..., M, K), b (K, N), c initial accumulator."""
    for k0 in range(0, a.shape[-1], 8):
        c = hmma8(a[..., k0:k0 + 8], b[..., k0:k0 + 8, :], c)
    return c


def rtz16(x):
    """Round to the fp16 grid toward zero (surface stores of fp32 values to fp16 formats)."""
    x = x.to(F64)
    r = rne16(x)
    over = r.abs() > x.abs()
    ulp = torch.exp2(_exp16(torch.where(over, r, x)).to(F64) - 10)
    r = torch.where(over, r - torch.sign(x) * torch.where(r.abs() == torch.exp2(_exp16(r).to(F64)), ulp / 2, ulp), r)
    return torch.where(x.abs() > 65504, torch.sign(x) * 65504.0, r)


def hfma(a, b, c):
    return rne16(a * b + c)


def hmul(a, b):
    return rne16(a * b)


def hadd(a, b):
    return rne16(a + b)


def bits16(x):
    """fp16 bit pattern (int32, 0..65535) of values on the fp16 grid."""
    return x.to(torch.float16).view(torch.int16).to(torch.int32) & 0xFFFF


def from_bits16(b):
    b = b & 0xFFFF
    return (b - ((b >> 15) << 16)).to(torch.int16).view(torch.float16).to(F64)


def e4m3_code(x):
    b = bits16(x)
    r = hadd(hadd(x, from_bits16(b & 0xFC40)), -from_bits16(b & 0xFC00))   # + half an E4M3 ulp
    m = r.abs().clamp(max=448.0)
    m = torch.maximum(m, torch.full_like(m, 0.00782012939453125))
    return (((bits16(m) >> 7) & 0xFF) - 0x40) | ((b >> 8) & 0x80)


def e4m3_decode(code):
    e = ((code >> 3) & 0xF).to(F64)
    v = torch.exp2(e - 7) * (1 + (code & 7).to(F64) / 8)
    return torch.where((code & 0x80) != 0, -v, v)


def e4q(x):
    """Store + reload of an activation tensor."""
    return e4m3_decode(e4m3_code(rne16(x)))


def fexp16(L):
    """Attention exponent: cubic in fp16 + exponent-field bit trick (~2^(32 p - 47))."""
    u = hmul(L, 0.017181396484375).clamp(-0.55615234375, 0.55615234375)
    p = hfma(u, hfma(u, -u, 0.92724609375), 1.375)
    return from_bits16((bits16(p) << 5) & 0x7FE0)


def softmax_sum(e):
    """Row sums over 64 keys in the kernel's HADD2 order: per lane (key = 8 tile + 2 c + h) a fixed
    tree over the 8 key tiles, then the two butterflies over the lane quad, then the two halves."""
    t = e.reshape(*e.shape[:-1], 8, 4, 2)
    a = lambda i: t[..., i, :, :]
    S = hadd(hadd(hadd(a(0), a(2)), hadd(a(4), a(6))), hadd(hadd(a(1), a(3)), hadd(a(5), a(7))))
    U = hadd(hadd(S[..., 0, :], S[..., 1, :]), hadd(S[..., 2, :], S[..., 3, :]))
    return hadd(U[..., 0], U[..., 1])


def rcp16(s):
    """F2FP(MUFU.RCP(fp32(s)))."""
    return rne16(rcp32(s))


def gelu16(h):
    c = h.clamp(-2.0, 2.0)
    return hmul(h, hfma(c, hfma(-c.abs(), 0.0810546875, 0.412109375), 0.5))


def f32(x):
    """Round to fp32 (one fp32 ALU result)."""
    return x.to(torch.float32).to(F64)


def fma32(a, b, c):
    """FFMA: a * b + c with one fp32 rounding (fp32 inputs in float64 storage). a * b is exact in
    float64; the float64 sum is rounded to odd, so the final fp32 rounding is correct."""
    p = a * b
    s = p + c
    bb = s - p
    err = (p - (s - bb)) + (c - bb)                                    # TwoSum error of p + c
    inf = torch.full_like(s, float("inf"))
    odd = (s.view(torch.int64) & 1) == 1
    s = torch.where((err != 0) & ~odd, torch.nextafter(s, torch.where(err > 0, inf, -inf)), s)
    return f32(s)


def sigmoid16(z):
    """Kernel sigmoid of an fp16 value: fp32 FMUL by -log2(e), MUFU.EX2, FADD 1, MUFU.RCP, F2FP to fp16."""
    t = f32(z * f32(torch.tensor(-1.4426950216293334961, dtype=F64)))
    return rne16(rcp32(f32(ex2_32(t) + 1)))


# ----------------------------------------------------------------------------- MUFU (fp32)
_MUFU = {}
_SM80 = ("TANH16", "EX216", "TANHRHO")      # tables of sm_75+ instructions, measured on sm_80


def hwtable(name, dev):
    f = "hwtab_sm80.npz" if name in _SM80 else "hwtab_sm70.npz"
    if f not in _MUFU:
        _MUFU[f] = np.load(Path(__file__).resolve().parent.parent / "local" / f)
    key = (name, str(dev))
    if key not in _MUFU:
        _MUFU[key] = torch.tensor(_MUFU[f][name].astype(np.float32), device=dev).to(F64)
    return _MUFU[key]


def tanh16(x):
    """MUFU.TANH.F16 of fp16-grid values (table over all 65536 inputs)."""
    return hwtable("TANH16", x.device)[bits16(x).long()]


def ex2_16(x):
    """MUFU.EX2.F16 of fp16-grid values (table over all 65536 inputs)."""
    return hwtable("EX216", x.device)[bits16(x).long()]


def _ftz(r):
    return torch.where(r.abs() < 2.0 ** -126, torch.zeros_like(r), r)


def _mant(ax):
    """|x| = 2^e (1 + M / 2^23) for normal fp32 values: (e, M)."""
    m, e = torch.frexp(ax)
    return (e - 1).to(F64), ((m * 2 - 1) * 2 ** 23).round().long().clamp(0, 2 ** 23 - 1)


def ex2_32(x):
    """MUFU.EX2: |x| in fixed point with 23 fraction bits (truncated); table of the fraction for each sign."""
    x = f32(x)
    X = torch.floor(x.abs().clamp(max=256.0) * 2 ** 23)
    n = torch.floor(X / 2 ** 23)
    f = (X - n * 2 ** 23).long()
    pos = x >= 0
    T = torch.where(pos, hwtable("EX2P", x.device)[f], hwtable("EX2N", x.device)[f])
    return f32(_ftz(T * torch.exp2(torch.where(pos, n, -n))))


def rcp32(x):
    """MUFU.RCP: 2^-e RCP[mantissa] (denormal inputs and results flush to zero)."""
    x = f32(x)
    ax = x.abs()
    e, M = _mant(torch.where(ax >= 2.0 ** -126, ax, torch.ones_like(ax)))
    r = torch.sign(x) * hwtable("RCP", x.device)[M] * torch.exp2(-e)
    r = torch.where(ax >= 2.0 ** -126, _ftz(r), torch.copysign(torch.full_like(x, math.inf), x))
    return f32(r)


def _trunc32(v):
    """Round a float64 value to fp32 toward zero."""
    r = v.to(torch.float32)
    over = r.to(F64).abs() > v.abs()
    r = torch.where(over, torch.nextafter(r, torch.zeros_like(r)), r)
    return r.to(F64)


def lg2_32(x):
    """MUFU.LG2: trunc32(e + LG2H[m]) for x >= 1, trunc32(e + 1 + LG2L[m]) for x < 1."""
    x = f32(x)
    ok = x >= 2.0 ** -126
    e, M = _mant(torch.where(ok, x, torch.ones_like(x)))
    v = torch.where(e >= 0, e + hwtable("LG2H", x.device)[M], e + 1 + hwtable("LG2L", x.device)[M])
    r = _trunc32(v)
    r = torch.where(ok, r, torch.where(x > -2.0 ** -126, torch.full_like(x, -math.inf), torch.full_like(x, math.nan)))
    return r


def sqrt32(x):
    """MUFU.SQRT: 2^j SQRT1/2[mantissa] for x = 2^(2j) m, m in [1, 4) (0 / subnormal -> 0, x < 0 -> NaN)."""
    x = f32(x)
    ok = x >= 2.0 ** -126
    e, M = _mant(torch.where(ok, x, torch.ones_like(x)))
    j = torch.floor(e / 2)
    T = torch.where(e - 2 * j == 1, hwtable("SQRT2", x.device)[M], hwtable("SQRT1", x.device)[M])
    r = T * torch.exp2(j)
    r = torch.where(ok, r, torch.where(x >= 0, torch.zeros_like(x), torch.full_like(x, math.nan)))
    return torch.where(torch.isinf(x) & (x > 0), x, r)


def min65504(x):
    return torch.minimum(x, torch.full_like(x, 65504.0))


def pool2x2(D):
    """DFN pyramid step: quarter each texel, add x-neighbours, then y-neighbours (SHFL order), clamp."""
    q = hmul(D, 0.25)
    return min65504(hadd(hadd(q[0::2, 0::2], q[0::2, 1::2]), hadd(q[1::2, 0::2], q[1::2, 1::2])))


def up2_blend(Pc, Ds, g, scale):
    """Decoder colour blend: bilinear 2x upsample of the coarse colour Pc (fixed HMUL2/HFMA2 order;
    neighbour pair (lo, lo+1) with weight 0.75/0.25 of lo+1 for even/odd pixels, weight 0 left of the
    image, clamped index right of it), times scale * g[0:3] and g[3], blended with Ds by HADD2(1, -g[3]) (rounded: g[3] < 0.5 at dec4 / dec0)."""
    Hc, Wc = Pc.shape[:2]

    def axis(n, nc):
        i = torch.arange(n, device=Pc.device)
        lo = torch.div(i - 1, 2, rounding_mode="floor")
        w = torch.where(i % 2 == 0, 0.75, 0.25).to(F64)
        w = torch.where(lo < 0, torch.zeros_like(w), w)
        return lo.clamp(0, nc - 1), (lo + 1).clamp(0, nc - 1), w
    y0, y1, wy = axis(2 * Hc, Hc)
    x0, x1, wx = axis(2 * Wc, Wc)
    WX, WY = wx[None, :, None], wy[:, None, None]
    acc = hmul(hmul(Pc[y0][:, x1], WX), 1 - WY)
    acc = hfma(hmul(Pc[y0][:, x0], 1 - WX), 1 - WY, acc)
    acc = hfma(hmul(Pc[y1][:, x0], 1 - WX), WY, acc)
    acc = hfma(hmul(Pc[y1][:, x1], WX), WY, acc)
    g3 = g[..., 3:4]
    return min65504(hfma(Ds, rne16(1 - g3), hmul(hmul(acc, hmul(g[..., :3], scale)), g3)))   # HADD2 1 - g3
