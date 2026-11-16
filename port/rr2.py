"""RR2 -- a real-time neural ray-tracing denoiser (Swin-transformer UNet with temporal
accumulation) in PyTorch.

One call of `RR2.frame()` runs the whole frame:

  exposure -> enc0 (input features, embed, block, history MV writes)
  -> enc1..enc5 -> dec4..dec0 (+ DFN colour pyramid) -> dec0 head (guide arrays)
  -> post (Gaussian-splat 1.5x upsample + temporal accumulation)
  -> downsample (back to the output resolution) -> pooled history pyramid.

Data layout: HWC float32 tensors.  Inputs are the guide buffers at render
resolution (colour, depth, motion vectors in pixels, normals, roughness,
diffuse/specular albedo) plus the sub-pixel jitter of the frame.  The network
works at render resolution and accumulates history at 1.5x that resolution;
the result is returned at render resolution.

RR2() emulates every sm_80 rounding step exactly (float64 emulation, seconds per frame);
RR2(exact=False) runs the same stages as fused CUDA kernels (rr2_kernels.cu:
one kernel per transformer block on the tensor cores; real-time, same quality,
not bit-exact).

Assets (not part of the repository): local/rr2_logical.safetensors (weights)
and local/rr2_tables.npz (enc0 stochastic-rounding noise table and the
bicubic phase table of the post kernel).
"""
from __future__ import annotations

from pathlib import Path
import zlib

import numpy as np
import torch
import torch.nn.functional as Fn

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
import hwmath as hw  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LOG = 0.30103000998497009277 * 0.36000001430511474609     # LC: 0.36 * log10
HUP = 2.7777776718139648438 * 3.3219280242919921875        # LC^-1: 2^(v / 0.36 * log2(10))
# fp32 constants of the LC / LC^-1 instruction sequences
LC_MIN, LC_K1, LC_K2 = 9.99999974737875163555e-05, 0.30103000998497009277, 0.36000001430511474609
LC_I1, LC_I2, LC_I3 = 2.7777776718139648438, 3.3219280242919921875, 0.0099999997764825820923

# Launch constants read from the device launch parameters (fp16 values, all
# frames identical): residual branch scales (a1 = attention, a2 = FFN), decoder
# skip scale h, and the even-frame window shift (sx, sy); odd frames swap sx/sy.
ENC = {0: (-0.012024, 0.033508, (2, 6)), 1: (-0.021637, -0.029007, (2, 6)), 2: (0.023361, 0.036987, (2, 6)),
       3: (0.020981, 0.042450, (2, 6)), 4: (0.018250, -0.042755, (2, 6)), 5: (0.031082, 0.040588, (4, 0))}
DEC = {4: (0.45239, (0.034302, 0.042633), (0.030289, 0.043640)),
       3: (-0.32129, (-0.026810, 0.045837), (-0.025055, 0.043121)),
       2: (0.35767, (0.026108, 0.044739), (0.028839, 0.047546)),
       1: (-0.46826, (-0.024353, -0.051147), (-0.027573, -0.056335)),
       0: (-1.03809, (0.024368, 0.068970), (-0.029663, 0.142578))}
DEC_SHIFT = ((4, 0), (0, 4))          # even-frame (sx, sy) of dec*_kernel_0 / _1
H16 = lambda v: float(np.float16(v))
POST_GAIN = 1.126047134399414          # post: alpha gain (launch constant)
HEAD_SIGMA, HEAD_RHO = 8.0, 0.3076750934123993   # dec0 head: Gaussian scale / correlation gain
PERM = [0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29, 2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31]


# ----------------------------------------------------------------------------- numerics
def f16(t):
    return t.half().float()


def e4(t):
    """Activation store + reload between kernels (E4M3 bytes, see hwmath.e4m3_code); returns float64."""
    return hw.e4q(t.to(hw.F64))


def unorm_store(t, bits):
    """Surface store to UNORM<bits>: the value is truncated to bits + 4 fraction bits, then rounded to
    nearest with ties toward zero (the only tie, t = 0.5, stores 127 / 511 / ...)."""
    m, K = (1 << bits) - 1, 2.0 ** (bits + 4)
    return torch.ceil(torch.floor(t.clamp(0, 1) * K) / K * m - 0.5) / m


def unorm8_store(t):
    return unorm_store(t, 8)


def snorm8_store(t):
    """Surface store to SNORM8: |t| truncated to 7 + 4 fraction bits, then rounded to /127 with ties
    toward zero (the only tie, |t| = 0.5, stores +-63)."""
    a = t.clamp(-1, 1)
    return torch.sign(a) * torch.ceil(torch.trunc(a.abs() * 2048) / 2048 * 127 - 0.5) / 127


def lc(v):
    """Log colour 0.36 log10(max(100 v + 1, 1e-4)) in the kernels' fp32 order:
    FFMA(v, 100, 1), FMNMX, MUFU.LG2, FMUL 0.30103, FMUL 0.36."""
    x = hw.f32(v.to(hw.F64) * 100 + 1)
    x = torch.maximum(x, torch.full_like(x, LC_MIN))
    return hw.f32(hw.f32(hw.lg2_32(x) * LC_K1) * LC_K2).float()


def lc_inv(v):
    """Inverse log colour (10^(min(v, 3) / 0.36) - 1) / 100: v <= 1e-4 (not NaN) -> 1e-4,
    FMUL 2.7777777, FMUL log2(10), MUFU.EX2, FADD -1, FMUL 0.01."""
    v = v.to(hw.F64)
    v = torch.where(v <= LC_MIN, torch.full_like(v, LC_MIN), torch.fmin(v, torch.full_like(v, 3.0)))
    e = hw.ex2_32(hw.f32(hw.f32(v * LC_I1) * LC_I2))
    return hw.f32(hw.f32(e - 1) * LC_I3).float()


def tex_bilinear(T, u, v, fmt="f16"):
    """Texture-unit bilinear fetch (normalised fp32 coords, clamp addressing), bit-exact to the
    hardware filter (fitted on sm_70).
    T holds the texel values of the stored format: 'f16' (half), 'unorm8', 'unorm10' (RGB10A2
    colour channels) or 'snorm8'."""
    H, W = T.shape[:2]

    def axis(c, n):
        x = torch.floor(c.float().to(hw.F64) * 2.0 ** 21) / 2.0 ** 21 * n - 0.5   # u: 21 fraction bits
        i0 = torch.floor(x)
        a = torch.floor((x - i0) * 256 + 0.5)                                     # 8-bit weight, half up
        i0 = i0 + (a == 256)
        return i0.long(), torch.where(a == 256, torch.zeros_like(a), a)
    ix, A = axis(u, W)
    iy, B = axis(v, H)
    w11 = torch.floor(A * B / 256 + 0.5)
    w = torch.stack([256 - A - B + w11, A - w11, B - w11, w11], -1)[..., None, :]    # integer weights, sum 256

    def at(yy, xx):
        return T[yy.clamp(0, H - 1), xx.clamp(0, W - 1)].to(hw.F64)
    M = torch.stack([at(iy, ix), at(iy, ix + 1), at(iy + 1, ix), at(iy + 1, ix + 1)], -1)
    if fmt == "f16":
        # texels aligned to the largest exponent among the weighted texels, truncated to 14 bits
        # below it; exact weighted sum; rounded to fp16 half away from zero
        E = torch.where((w > 0) & (M != 0), hw._exp16(M).to(hw.F64), torch.full_like(M, -1000.0)).amax(-1, keepdim=True)
        G = torch.exp2(E - 14)
        S = (torch.trunc(M / G) * G * w).sum(-1) / 256
        ulp = torch.exp2(hw._exp16(S).to(hw.F64) - 10)
        return (torch.sign(S) * torch.floor(S.abs() / ulp + 0.5) * ulp).float()
    if fmt == "snorm8":
        # filtered on the raw codes; the 16-bit SNORM result of the code sum is a measured table
        X = (torch.round(M * 127) * w).sum(-1).long()
        return (hw.hwtable("SNORM8F", T.device)[X + 32768] / 32767).float()
    # UNORM: codes widened to 16 bits by bit replication, filtered in 16-bit fixed point
    c = torch.round(M * (255 if fmt == "unorm8" else 1023)).long()
    e = c * 257 if fmt == "unorm8" else (c << 6) | (c >> 4)
    S = (e * w.long()).sum(-1)
    return (torch.div(S + 128, 256, rounding_mode="floor").to(hw.F64) / 65535).float()


def tex_point(T, ix, iy):
    H, W = T.shape[:2]
    return T[iy.clamp(0, H - 1).long(), ix.clamp(0, W - 1).long()]


def fp16_rtz(x):
    """Round a positive float to fp16 toward zero."""
    h = np.float16(x)
    if float(h) > x:
        h = (np.array([h]).view(np.uint16) - 1).view(np.float16)[0]
    return float(h)


# ----------------------------------------------------------------------------- exposure
def exposure(colour, k_prev, reset):
    """Histogram auto exposure -> state [k, k_prev, MUFU.RCP(k), d]."""
    H, W = colour.shape[:2]
    L = (0.25 * colour[..., 0] + 0.5 * colour[..., 1] + 0.25 * colour[..., 2]).clamp(0, 1e4)
    L = Fn.pad(L, (0, (-W) % 16, 0, (-H) % 16))
    blocks = L.reshape(L.shape[0] // 16, 16, L.shape[1] // 16, 16).sum((1, 3))
    fx = 2.0 ** 32 / 1e4
    acc = torch.floor(blocks.double() * fx).sum()
    mean = float(acc / (fx * H * W))
    k = fp16_rtz(float(np.float32(0.23547089) / np.float32(max(mean, 0.005))))
    k = k if k != 0 else 1.0
    kp = 1.0 if (reset or not k_prev) else float(k_prev)
    T = lambda v: torch.tensor(float(v), dtype=hw.F64)
    e8 = float(np.float32(1e-8))
    # d = f32(clamp(MUFU.LG2(f32(max(k, 1e-8) * MUFU.RCP(max(kp, 1e-8)))), -6, 6) * f32(1/6))
    ratio = hw.f32(T(max(k, e8)) * hw.rcp32(T(max(kp, e8))))
    d = 0.0 if reset else float(hw.f32(hw.lg2_32(ratio).clamp(-6, 6) * float(np.float32(1 / 6))))
    rk = hw.rcp32(T(k)).item()                                          # MUFU.RCP, not 1 / k
    return [k, kp, rk, d]


# ----------------------------------------------------------------------------- enc0 inputs
def dilate_mv(depth, mv, nearest=True):
    """MV of the min- (nearest) or max-depth texel of the 3x3 neighbourhood, kernel scan order."""
    H, W = depth.shape
    yy, xx = torch.meshgrid(torch.arange(H, device=depth.device), torch.arange(W, device=depth.device), indexing="ij")
    best, by, bx = depth.clone(), yy.clone(), xx.clone()
    for dy, dx in ((-1, -1), (0, -1), (-1, 0), (1, -1), (-1, 1), (1, 0), (1, 1), (0, 1)):
        y2, x2 = (yy + dy).clamp(0, H - 1), (xx + dx).clamp(0, W - 1)
        d = depth[y2, x2]
        s = d < best if nearest else d > best
        best = torch.where(s, d, best)
        by, bx = torch.where(s, y2, by), torch.where(s, x2, bx)
    return mv[by, bx]


def stochastic_e4(x, noise):
    """fp32 -> fp16 -> 3 mantissa bits with stochastic rounding (noise: int32 0..65535)."""
    h = x.half()
    hb = h.view(torch.int16).int() & 0xFFFF
    e = hb & 0xFC00
    r = ((e | (noise >> 9)[..., None]) & 0xFFFF).short().view(torch.float16)
    y = (h + r).half()
    y = (y - e.short().view(torch.float16)).half()
    return ((y.view(torch.int16).int() & 0xFF80) & 0xFFFF).short().view(torch.float16).float()


AUX_GAIN = float(np.float32(-0.21984863))         # aux4 feature gain (param +0x3a8)
PYR2_MV = ("near", "centre", "far", "centre")     # MV source of the pyramid copies 3-5, 6-8, 12-14, 35-37
PYR3_MV = "centre"                                 # MV source of the 96x96 copy 9-11
MVH_MV = ("near", "centre")                        # MV source of the MV-history features 25 / 38
AUX_MV = ("near", "centre")                        # MV source of the aux copies 26-29 / 39-42


def enc0_features(inp, hist, state, jc, jp, reset, frame_idx, noise_table):
    """The 43 embed inputs of enc0 in the kernel's fp32 op order (FFMA where the kernel fuses,
    MUFU tables, hardware texture filter)."""
    H, W = inp["depth"].shape[:2]
    dev = inp["depth"].device
    D = lambda t: t.to(hw.F64)
    F32 = hw.f32
    k, kprev, _, dlt = [float(np.float32(v)) for v in state]
    s15, s23 = 1.5, float(np.float32(2 / 3))
    OW, OH = int(W * 1.5), int(H * 1.5)
    rcp = lambda n: float(np.float32(1 / n))                       # fp32 1 / size launch parameters
    iox, ioy, ipx, ipy, iix, iiy = rcp(OW), rcp(OH), rcp(OW // 2), rcp(OH // 2), rcp(W), rcp(H)
    jcx, jcy, jpx, jpy = [float(np.float32(v)) for v in (*jc, *jp)]
    fmax = lambda a, b: torch.fmax(a, torch.full_like(a, b))           # FMNMX without .NAN

    def lc_of(c):                                                   # FFMA(c, 100, 1), max 1e-4, LG2, x0.30103, x0.36
        x = fmax(hw.fma32(c, 100.0, 1.0), LC_MIN)
        return F32(F32(hw.lg2_32(x) * LC_K1) * LC_K2)

    def nan0f(t):                                                   # FSEL(|t| GTU inf) -> 0
        return torch.where(torch.isnan(t), torch.zeros_like(t), t)

    F = torch.zeros(H, W, 43, device=dev, dtype=hw.F64)
    col = D(inp["colour"][..., :3])
    F[..., 0:3] = lc_of(torch.clamp(nan0f(F32(k * col)), max=65504.0))
    yy, xx = torch.meshgrid(torch.arange(H, device=dev, dtype=hw.F64), torch.arange(W, device=dev, dtype=hw.F64),
                            indexing="ij")
    tx, ty = F32((xx + 0.5) - jcx), F32((yy + 0.5) - jcy)
    mvi = inp["mv"][..., :2]
    MV = {"centre": D(mvi), "near": D(dilate_mv(inp["depth"][..., 0], mvi, True)),
          "far": D(dilate_mv(inp["depth"][..., 0], mvi, False))}

    def base(m):                                                    # output-space position of the history sample
        mx, my = F32(m[..., 0] * s15), F32(m[..., 1] * s15)
        return hw.fma32(tx, s15, mx), hw.fma32(ty, s15, my)

    def hist_colour(T, u, v):                                       # LC^-1 of the stored LC / 2.45, over k_prev
        t = D(tex_bilinear(T, u.float(), v.float(), "unorm10")[..., :3])
        a = F32(t * 2.4500000476837158203)
        a = torch.where((a > 1e-4) | torch.isnan(a), torch.minimum(a, torch.full_like(a, 3.0)),
                        torch.full_like(a, LC_MIN))
        e = hw.ex2_32(F32(F32(a * LC_I1) * LC_I2))
        r = hw.rcp32(torch.tensor(kprev, dtype=hw.F64, device=dev))
        return F32(F32(F32(e - 1) * LC_I3) * r)

    def hist_feature(lin, out):
        c = torch.where(out[..., None], col, lin)
        L = F32(lc_of(F32(k * c)) * -0.43359375)
        return torch.clamp(nan0f(L), max=1024.0)

    for sl, src in zip((slice(3, 6), slice(6, 9), slice(12, 15), slice(35, 38)), PYR2_MV):
        bx, by = base(MV[src])
        ok = ((bx >= 0) | torch.isnan(bx)) & ((by >= 0) | torch.isnan(by)) & ~(bx > 1.5 * W)
        out = ~ok | (by > 1.5 * H) | bool(reset)
        u2, v2 = F32(bx * iox), F32(by * ioy)
        F[..., sl] = hist_feature(hist_colour(hist["pyr2"], u2, v2), out)
    bx, by = base(MV[PYR3_MV])                                      # pyr3 level: pyr2 texel coords / pyr2 size
    ok = ((bx >= 0) | torch.isnan(bx)) & ((by >= 0) | torch.isnan(by)) & ~(bx > 1.5 * W)
    out = ~ok | (by > 1.5 * H) | bool(reset)
    u3, v3 = F32(F32(F32(bx * iox) * (OW // 2)) * ipx), F32(F32(F32(by * ioy) * (OH // 2)) * ipy)
    F[..., 9:12] = hist_feature(hist_colour(hist["pyr3"], u3, v3), out)
    F[..., 15:18] = torch.clamp(nan0f(D(inp["dalb"][..., :3])), max=2.0)
    F[..., 18:21] = torch.clamp(nan0f(D(inp["salb"][..., :3])), max=2.0)
    F[..., 21:24] = torch.clamp(nan0f(D(inp["normals"][..., :3])), max=2.0)
    F[..., 24] = torch.clamp(nan0f(D(inp["rough"][..., 0])), max=2.0)
    if not reset:
        for i0, (c0, c1), src in ((25, (0, 1), MVH_MV[0]), (38, (2, 3), MVH_MV[1])):
            m = MV[src]
            t67, t65 = F32(m[..., 0] * s15), F32(m[..., 1] * s15)
            t84, t85 = F32(t67 * s23), F32(t65 * s23)
            uh, vh = F32(F32(F32(tx + jpx) + t84) * iix), F32(F32(F32(ty + jpy) + t85) * iiy)
            mh = D(tex_bilinear(hist["mv"], uh.float(), vh.float(), "f16"))

            def dcomp(h, t):                                        # FFMA(-h, 2/3, t) x 1, clamp +-1000, x gain
                d = hw.fma32(-h, s23, t)
                d = torch.where((d > -1000) | torch.isnan(d), torch.clamp(d, max=1000.0), torch.full_like(d, -1000.0))
                return F32(d * 5.3836822509765625)
            dx, dy = dcomp(mh[..., c0], t84), dcomp(mh[..., c1], t85)
            r = hw.fma32(dx, dx, F32(dy * dy))
            sq = torch.where(r > 0, hw.sqrt32(r), torch.zeros_like(r))
            L = F32(F32(hw.lg2_32(F32(sq + 1)) * 0.69314718246459960938) * 0.13124117255210876)
            F[..., i0] = torch.clamp(L, max=1000.0)
        for sl, src in ((slice(26, 30), AUX_MV[0]), (slice(39, 43), AUX_MV[1])):
            bx, by = base(MV[src])
            ja, jb = float(np.float32(jpx * iix)), float(np.float32(jpy * iiy))
            ua, va = hw.fma32(bx, iox, ja), hw.fma32(by, ioy, jb)
            F[..., sl] = F32(D(tex_bilinear(hist["aux4"], ua.float(), va.float(), "snorm8")) * AUX_GAIN)
    F[..., 34] = dlt
    nz = noise_table[frame_idx & 7][yy.long() & 15, xx.long() & 15]
    return stochastic_e4(F.float(), nz)


# ----------------------------------------------------------------------------- transformer blocks
def reflect(i, n):
    i = i.abs()
    return torch.minimum(i, 2 * n - 2 - i)


def windows(H, W, sx, sy, dev):
    """Token coordinates (Nw, 64) of the shifted 8x8 window grid (window origin (8 j - sy, 8 i - sx))."""
    ny, nx = (H + sy + 7) // 8, (W + sx + 7) // 8
    wy = torch.arange(ny, device=dev)[:, None, None, None] * 8 - sy + torch.arange(8, device=dev)[None, None, :, None]
    wx = torch.arange(nx, device=dev)[None, :, None, None] * 8 - sx + torch.arange(8, device=dev)[None, None, None, :]
    wy, wx = torch.broadcast_tensors(wy, wx)
    return wy.reshape(-1, 64), wx.reshape(-1, 64)


def scatter_tokens(y, ys, xs, H, W):
    """Write window tokens back to an (H, W, C) map (padding tokens are dropped)."""
    out = torch.zeros(H, W, y.shape[-1], device=y.device, dtype=y.dtype)
    m = (ys >= 0) & (ys < H) & (xs >= 0) & (xs < W)
    out[ys[m], xs[m]] = y[m]
    return out


def subpixel_major(Wm, C):
    """Pool / patch-merge weights (O, 4C) in torch order c*4 + (2 dy + dx) -> kernel k-order (2 dy + dx)*C + c."""
    return Wm.reshape(Wm.shape[0], C, 4).permute(0, 2, 1).reshape(Wm.shape[0], 4 * C)


WIN_BATCH = 64          # windows per exact-arithmetic batch (bounds the k-step temporaries)


def _attn(L):
    """Attention weights from the logits: kernel exponent, HADD2 row sums, MUFU.RCP, HMUL2."""
    e = hw.fexp16(L)
    return hw.hmul(e, hw.rcp16(hw.softmax_sum(e))[..., None])


# ----------------------------------------------------------------------------- CUDA kernels (fast mode)
_KERNELS = None
CH = (32, 64, 96, 128, 160, 160)       # channels of stage s


def kernels():
    """The fused CUDA kernels of the fast mode (port/rr2_kernels.cu), JIT-built into build/ on first use
    (needs nvcc via CUDA_HOME / CUDA_PATH; NVCC_CCBIN if the default host compiler is too new for it)."""
    global _KERNELS
    if _KERNELS is None:
        from torch.utils.cpp_extension import load
        bd = ROOT / "build" / "rr2_kernels"
        bd.mkdir(parents=True, exist_ok=True)
        src = Path(__file__).resolve().parent
        # the JIT build hashes the sources only: the header's hash as a define rebuilds on its changes
        hh = zlib.crc32((src / "rr2_params.h").read_bytes())
        _KERNELS = load("rr2_kernels", [str(src / "rr2_kernels.cu")], build_directory=str(bd),
                        extra_cuda_cflags=["-O3", "-lineinfo", f"-DRR2_PARAMS_CRC={hh}"])
    return _KERNELS


def _swz(Wm):
    """(N, K) matrix -> fp16 [N/8][K/8][8][8]: the B-fragment order of the block kernels (rr2_kernels.cu,
    rgemm_f: one 16-byte load per lane gives two k-steps of an mma.m8n8k4 B fragment)."""
    N, K = Wm.shape
    return Wm.half().reshape(N // 8, 8, K // 8, 8).permute(0, 2, 1, 3).contiguous()


def _pos_reg(P):
    """Position bias (NH, 64, 64) [head, query, key] -> (NH, 2, 2, 4, 32, 8): the initial accumulators of
    the block kernels' logit tiles [head][query set s][key set t][quadpair xor d][lane][key] (rhead)."""
    tok = lambda q, c4, hi, s: 8 * (2 * (2 * s + hi) + (q >> 1)) + 2 * c4 + (q & 1)
    s, t, d = [torch.arange(n).view(*([1] * i), n, *([1] * (4 - i))) for i, n in ((0, 2), (1, 2), (2, 4))]
    L, k = torch.arange(32).view(1, 1, 1, 32, 1), torch.arange(8).view(1, 1, 1, 1, 8)
    q = (L >> 2) & 3
    tq, tk = torch.broadcast_tensors(tok(q, L & 3, L >> 4, s), tok(q ^ d, k & 3, k >> 2, t))
    return P[:, tq.to(P.device), tk.to(P.device)].half().contiguous()


class RR2:
    def __init__(self, weights=ROOT / "local/rr2_logical.safetensors", tables=ROOT / "local/rr2_tables.npz",
                 device=None, exact=True):
        """exact=True: float64 emulation of every sm_80 rounding step (bit-exact, slow).
        exact=False: the fused CUDA kernels of rr2_kernels.cu (fp16 tensor cores); real-time, same
        quality, not bit-exact."""
        from safetensors.numpy import load_file
        self.exact = exact
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.Wt = load_file(str(weights))
        tb = np.load(tables)
        self.noise = torch.tensor(tb["enc0_noise"].astype(np.int32), device=self.dev)
        self.lut = torch.tensor(tb["bicubic_lut"], device=self.dev)
        self._w, self._we, self._wx, self._wh = {}, {}, {}, {}
        self._E = torch.empty(0, device=self.dev, dtype=torch.float16)
        self.reset_history()

    # weights: plain fp32 and E4M3-rounded (matrices are stored E4M3 on the device)
    def W(self, n):
        if n not in self._w:
            self._w[n] = torch.tensor(self.Wt[n].astype(np.float32), device=self.dev)
        return self._w[n]

    def We(self, n):
        if n not in self._we:
            self._we[n] = self.W(n).clamp(-448, 448).to(torch.float8_e4m3fn).float()
        return self._we[n]

    def Wx(self, n, kind="w"):
        """float64 copies for the exact path: 'w' E4M3-rounded matrix, 'b' fp16 bias, 'pos' the per-head
        attention bias table rne16(sqrt(2) (R + R^T)) that the kernels load as the logit accumulator."""
        key = (n, kind)
        if key not in self._wx:
            if kind == "w":
                v = self.We(n).to(hw.F64)
            elif kind == "b":
                v = hw.rne16(self.W(n).to(hw.F64))
            else:
                R = self.W(n).to(hw.F64).reshape(-1, 64, 64)
                v = hw.rne16(2 ** 0.5 * (R + R.transpose(1, 2)))
            self._wx[key] = v
        return self._wx[key]

    def reset_history(self):
        self.hist = None
        self.k_prev = None
        self.jit_prev = (0.0, 0.0)
        self.frame_idx = 0

    # ---------------------------------------------------------------- network (bit-exact)
    def linear(self, x, wname, bname=None, subpixel=None):
        """Tensor-core linear layer: fp16 HMMA chain over the input features, bias as initial accumulator."""
        Wm = self.Wx(wname)
        if subpixel is not None:
            Wm = subpixel_major(Wm, subpixel)
        c = None if bname is None else self.Wx(bname, "b").expand(*x.shape[:-1], Wm.shape[0]).clone()
        return hw.hmma(x, Wm.T, c)

    def block(self, x, pre, a1, a2):
        """One windowed transformer block on (Nw, 64, C) fp16 tokens, bit-exact to the sm_80 kernels."""
        B = WIN_BATCH
        if x.shape[0] > B:
            return torch.cat([self.block(x[i:i + B], pre, a1, a2) for i in range(0, x.shape[0], B)])
        q = self.linear(x, pre + "q_proj.weight")
        k = self.linear(x, pre + "k_proj.weight")
        pos = self.Wx(pre + "pos_embedding", "pos")                       # (heads, 64, 64) logit accumulator
        N, nh = x.shape[0], pos.shape[0]
        qh = q.reshape(N, 64, nh, 32).transpose(1, 2)                     # (N, heads, 64, 32): all heads at once
        kh = k.reshape(N, 64, nh, 32).transpose(1, 2)
        P = _attn(hw.hmma(qh, qh.transpose(-1, -2), pos.expand(N, -1, -1, -1)))
        O = hw.hmma(P, kh).transpose(1, 2).reshape(N, 64, nh * 32)       # keys double as values
        y = self.linear(O, pre + "out_proj.weight", pre + "out_proj.bias")
        x1 = hw.hfma(y, a1, x)
        f = self.linear(hw.gelu16(self.linear(x1, pre + "ffn.0.weight", pre + "ffn.0.bias")),
                        pre + "ffn.2.weight", pre + "ffn.2.bias")
        return hw.hfma(f, a2, x1)

    def embed(self, F):
        """enc0 embed: conv0 (43 -> 64), GELU, conv1 (64 -> 32); fp16 HMMA with fp16 (not E4M3) weights."""
        H, W, Cin = F.shape
        f = F.reshape(-1, Cin).to(hw.F64)
        pad = (-Cin) % 8
        f = torch.cat([f, f.new_zeros(f.shape[0], pad)], -1)
        W0 = hw.rne16(self.W("embed_conv0.weight").to(hw.F64))
        W0 = torch.cat([W0, W0.new_zeros(W0.shape[0], pad)], -1)
        W1 = hw.rne16(self.W("embed_conv1.weight").to(hw.F64))
        b0, b1 = self.Wx("embed_conv0.bias", "b"), self.Wx("embed_conv1.bias", "b")
        out = []
        for i in range(0, f.shape[0], 8192):
            fi = f[i:i + 8192]
            h = hw.hmma(fi, W0.T, b0.expand(fi.shape[0], -1).clone())
            out.append(hw.hmma(hw.gelu16(h), W1.T, b1.expand(fi.shape[0], -1).clone()))
        return torch.cat(out).reshape(H, W, -1)

    def small_head(self, x, name):
        """hkpn / kpn: (3 or 4) x C linear on the fp16 block output, padded to an 8-wide HMMA tile."""
        Wm = self.Wx(name + ".weight")
        n = Wm.shape[0]
        W8 = torch.cat([Wm, Wm.new_zeros(8 - n, Wm.shape[1])])
        b8 = torch.cat([self.Wx(name + ".bias", "b"), Wm.new_zeros(8 - n)])
        return hw.hmma(x, W8.T, b8.expand(*x.shape[:-1], 8).clone())[..., :n]

    def dfn(self, s, Dp, Tpre):
        """Encoder DFN colour: D_s = min(Dp * (scale_s * sigmoid(hkpn_s(T_s))), 65504) in fp16."""
        w = hw.hmul(hw.sigmoid16(self.small_head(Tpre, f"enc.stage{s}.hkpn")), H16(float(self.Wt[f"enc.stage{s}.scale"][0])))
        return hw.min65504(hw.hmul(Dp, w))

    def window_pool(self, y, ys, xs, s, H, W):
        """Patch-merge pool of stage s inside each window: 4x4 outputs per window."""
        C = y.shape[-1]
        yw = y.reshape(-1, 4, 2, 4, 2, C).permute(0, 1, 3, 2, 4, 5).reshape(-1, 16, 4 * C)
        B = WIN_BATCH
        Py = torch.cat([self.linear(yw[i:i + B], f"enc.stage{s}.pool.weight", f"enc.stage{s}.pool.bias", C)
                        for i in range(0, yw.shape[0], B)])
        sy_ = ys.reshape(-1, 8, 8)[:, 0::2, 0::2].reshape(-1, 16)
        sx_ = xs.reshape(-1, 8, 8)[:, 0::2, 0::2].reshape(-1, 16)
        P = scatter_tokens(Py, torch.div(sy_, 2, rounding_mode="floor"), torch.div(sx_, 2, rounding_mode="floor"),
                           H // 2, W // 2)
        return P

    def enc_stage(self, s, inp, shift):
        """enc_s kernel: (enc1: 2x2 patch merge of T0 per window token) -> block -> T_s, pool -> P_s (pre-store)."""
        a1, a2 = H16(ENC[s][0]), H16(ENC[s][1])
        if s == 1:
            H, W = inp.shape[0] // 2, inp.shape[1] // 2
        else:
            H, W = inp.shape[:2]
        ys, xs = windows(H, W, shift[0], shift[1], inp.device)
        ty, tx = reflect(ys, H), reflect(xs, W)                       # padding reflects whole tokens
        if s == 1:
            x = torch.cat([inp[2 * ty + dy, 2 * tx + dx] for dy in (0, 1) for dx in (0, 1)], -1)
            B = WIN_BATCH
            x = torch.cat([self.linear(x[i:i + B], "enc.stage0.pool.weight", "enc.stage0.pool.bias", 32)
                           for i in range(0, x.shape[0], B)])
        else:
            x = inp[ty, tx]
        y = self.block(x, f"enc.stage{s}.block0.", a1, a2)
        T = scatter_tokens(y, ys, xs, H, W)
        P = self.window_pool(y, ys, xs, s, H, W) if f"enc.stage{s}.pool.weight" in self.Wt else None
        return T, P

    def dec_stage0(self, s, D, skip, h, shift, a1, a2):
        """dec_s_kernel_0: per window token x = h * skip + up(D)[parent, subpixel], then block0."""
        H, W = skip.shape[:2]
        ys, xs = windows(H, W, shift[0], shift[1], skip.device)
        fl = lambda t: torch.div(t, 2, rounding_mode="floor")
        par = D[reflect(fl(ys), H // 2), reflect(fl(xs), W // 2)]    # parent reflects on the coarse grid
        sub = (ys % 2) * 2 + (xs % 2)
        C = skip.shape[-1]
        Wu, bu = self.Wx(f"dec.stage{s}.up.weight"), self.Wx(f"dec.stage{s}.up.bias", "b")   # rows c*4 + sub
        # every 8x8 window holds 16 tokens of each subpixel: group them and project each group with its rows
        order = torch.argsort(sub, dim=1, stable=True)
        ps = torch.gather(par, 1, order[..., None].expand(-1, -1, par.shape[-1]))
        U = torch.empty(*ys.shape, C, device=skip.device, dtype=par.dtype)
        B = WIN_BATCH
        for i in range(0, ys.shape[0], B):
            for sp in range(4):
                p = ps[i:i + B, 16 * sp:16 * sp + 16]
                U[i:i + B, 16 * sp:16 * sp + 16] = hw.hmma(p, Wu[sp::4].T, bu[sp::4].expand(*p.shape[:-1], C).clone())
        U = torch.empty_like(U).scatter_(1, order[..., None].expand(-1, -1, C), U)
        x = hw.hfma(skip[reflect(ys, H), reflect(xs, W)], h, U)
        return scatter_tokens(self.block(x, f"dec.stage{s}.block0.", a1, a2), ys, xs, H, W)

    def win_block(self, x, pre, shift, a1, a2):
        """Apply a block over the shifted window grid of an (H, W, C) map."""
        H, W = x.shape[:2]
        ys, xs = windows(H, W, shift[0], shift[1], x.device)
        return scatter_tokens(self.block(x[reflect(ys, H), reflect(xs, W)], pre, a1, a2), ys, xs, H, W)

    # ---------------------------------------------------------------- fused kernels (fast mode)
    def kw(self, pre):
        """Block weights in the kernel layout: swizzled fp16 matrices (_swz), fp16 bias vectors, the position
        bias in logit-tile order (_pos_reg)."""
        key = ("blk", pre)
        if key not in self._wh:
            m = lambda n: _swz(self.Wx(pre + n))
            b = lambda n: self.Wx(pre + n, "b").half().contiguous()
            self._wh[key] = [m("q_proj.weight"), m("k_proj.weight"), _pos_reg(self.Wx(pre + "pos_embedding", "pos")),
                             m("out_proj.weight"), b("out_proj.bias"), m("ffn.0.weight"), b("ffn.0.bias"),
                             m("ffn.2.weight"), b("ffn.2.bias")]
        return self._wh[key]

    def kpro(self, mode, s):
        """Prologue weights: 1 enc1 patch merge, 2 decoder up-projection (one matrix per subpixel), 3 enc0
        embed; kernel layout as in kw."""
        key = ("pro", mode, s)
        if key not in self._wh:
            E = self._E
            b = lambda n: self.Wx(n, "b").half().contiguous()
            if mode == 1:
                v = [_swz(subpixel_major(self.Wx("enc.stage0.pool.weight"), 32)), b("enc.stage0.pool.bias"), E, E]
            elif mode == 2:
                Wu, bu = self.Wx(f"dec.stage{s}.up.weight"), self.Wx(f"dec.stage{s}.up.bias", "b")   # rows c*4 + sub
                v = [torch.stack([_swz(Wu[sp::4]) for sp in range(4)]).contiguous(),
                     torch.stack([bu[sp::4] for sp in range(4)]).half().contiguous(), E, E]
            elif mode == 3:
                v = [_swz(Fn.pad(self.W("embed_conv0.weight"), (0, 5))), b("embed_conv0.bias"),
                     _swz(self.W("embed_conv1.weight")), b("embed_conv1.bias")]
            else:
                v = [E] * 4
            self._wh[key] = v
        return self._wh[key]

    def kpool(self, s, C):
        """Encoder window pool of stage s (C channels): subpixel-major swizzled matrix, fp16 bias."""
        key = ("pool", s)
        if key not in self._wh:
            self._wh[key] = (_swz(subpixel_major(self.Wx(f"enc.stage{s}.pool.weight"), C)),
                             self.Wx(f"enc.stage{s}.pool.bias", "b").half().contiguous())
        return self._wh[key]

    def kblock(self, mode, src, pre, H, W, shift, a1, a2, C, s=0, skip=None, hs=0.0, pool=False,
               out_pre=True, out_e4=True, epi=0, et=(), ef=()):
        """One fused block over the shifted window grid of an (H, W) map (rr2_kernels.cu: rblock / mblock,
        modes there; epi / et / ef: the per-token epilogue, see block_fwd). Returns [block output, its E4M3
        store, E4M3 store of the window pool]."""
        E = self._E
        new = lambda h, w, c: torch.empty(h, w, c, device=self.dev, dtype=torch.float16)
        o = [new(H, W, C) if out_pre else E, new(H, W, C) if out_e4 else E, E]
        Wp, bp = self.kpool(s, C) if pool else (E, E)
        if pool:
            o[2] = new(H // 2, W // 2, bp.shape[0])
        kernels().block_fwd(mode, C, src.half().contiguous(), E if skip is None else skip.half().contiguous(),
                            self.kpro(mode, s), self.kw(pre), Wp, bp, o, H, W, shift[0], shift[1], a1, a2, hs,
                            epi, list(et), list(ef))
        return o

    def network(self, Fm, col, sw):
        """enc0 embed + block, encoder, decoder and the DFN colour pyramid. Fm: enc0 features, col: k colour
        (fp16), sw: the frame's window-shift swap. Returns T0 (E4M3), the pre-store encoder outputs, the DFN
        colours, dfn0 and the dec0 output X1."""
        a = lambda t: (H16(t[0]), H16(t[1]))
        Tp0 = self.win_block(self.embed(Fm), "enc.stage0.block0.", sw(ENC[0][2]), *a(ENC[0]))
        T0 = e4(Tp0)
        Tpre, Ts = {0: Tp0}, {0: T0}
        Ds = {0: self.dfn(0, col, Tp0)}                            # D_0 = k colour * scale_0 * sigmoid(hkpn_0)
        DP = {0: hw.pool2x2(Ds[0])}

        # encoder (T_s stored as E4M3; the DFN branch reads the block output before the store)
        x = T0
        for s in range(1, 6):
            Tpre[s], P = self.enc_stage(s, x, sw(ENC[s][2]))
            Ts[s] = e4(Tpre[s])
            x = e4(P) if P is not None else None
            Ds[s] = self.dfn(s, DP[s - 1], Tpre[s])
            if s < 5:                                              # the decoder starts from D_5 itself
                DP[s] = hw.pool2x2(Ds[s])

        # decoder + DFN colour pyramid
        D, Dcol = Ts[5], Ds[5]
        for s in (4, 3, 2, 1, 0):
            hs, (a1, a2), (b1, b2) = DEC[s]
            pre = f"dec.stage{s}."
            X0 = e4(self.dec_stage0(s, D, Ts[s], H16(hs), sw(DEC_SHIFT[0]), H16(a1), H16(a2)))
            X1 = self.win_block(X0, pre + "block1.", sw(DEC_SHIFT[1]), H16(b1), H16(b2))
            D = e4(X1)
            z = X1[..., :4] if s == 0 else self.small_head(X1, pre + "kpn")
            Dcol = hw.up2_blend(Dcol, Ds[s], hw.sigmoid16(z), H16(float(self.Wt[pre + "scale"][0])))
        return T0, Tpre, Ds, Dcol.float(), X1.float()

    # ---------------------------------------------------------------- one frame
    def frame(self, inp, jitter, reset=False):
        """inp: dict of (H, W, C) tensors: colour (>=3), depth (1), mv (2, pixels), normals (>=3),
        rough (1), dalb (>=3), salb (>=3).  jitter: (x, y) sub-pixel offset of this frame.
        Returns the reconstructed linear colour (H, W, 3).  Sizes that are not multiples of 32 (the
        encoder halves the map five times) are padded by edge replication and the result cropped."""
        dev = self.dev
        inp = {k: v.to(dev).float() for k, v in inp.items()}
        H0, W0 = inp["depth"].shape[:2]
        colour0 = inp["colour"][..., :3]
        ph, pw = (-H0) % 32, (-W0) % 32
        if (ph or pw) and self.exact:                                   # (the fast enc0 kernel pads itself)
            inp = {k: Fn.pad(v.permute(2, 0, 1)[None], (0, pw, 0, ph), mode="replicate")[0].permute(1, 2, 0)
                   for k, v in inp.items()}
        H, W = H0 + ph, W0 + pw
        OH, OW = int(H * 1.5), int(W * 1.5)
        reset = reset or self.hist is None or self.hist["mv"].shape[:2] != (H, W)
        if reset:
            # fast mode: fp16 arrays as fp16, 4-channel textures
            h, c = (torch.float32, 3) if self.exact else (torch.float16, 4)
            z = lambda h, w, c, dt=torch.float32: torch.zeros(h, w, c, device=dev, dtype=dt)
            self.hist = dict(lc=z(OH, OW, c, h), pyr2=z(OH // 2, OW // 2, c), pyr3=z(OH // 4, OW // 4, c),
                             mv=z(H, W, 4, h), aux4=z(H, W, 4))
            self.k_prev, self.jit_prev, self.frame_idx = None, (0.0, 0.0), 0
        sw = (lambda s: (s[1], s[0])) if self.frame_idx & 1 else (lambda s: s)
        jc = (float(np.float32(jitter[0])), float(np.float32(jitter[1])))   # fp32 launch parameters
        if self.exact:
            st = exposure(colour0, self.k_prev, reset)                 # over the unpadded frame
        else:                                                          # state stays on the device
            st = torch.empty(4, device=dev)
            kernels().exposure_fwd(inp["colour"].contiguous(), self._E if reset else self.k_prev, st, int(reset))
        out = (self._frame_exact if self.exact else self._frame_fast)(inp, st, jc, reset, sw, H, W)
        self.k_prev, self.jit_prev = (st[0] if self.exact else st), jc
        self.frame_idx += 1
        return out[:H0, :W0]

    def _frame_exact(self, inp, st, jc, reset, sw, H, W):
        OH, OW = int(H * 1.5), int(W * 1.5)
        k = st[0]

        # enc0: features -> embed -> block; history MV writes; DFN base colour
        Fm = enc0_features(inp, self.hist, st, jc, self.jit_prev, reset, self.frame_idx, self.noise)
        depth, mv = inp["depth"][..., 0], inp["mv"][..., :2]
        mv_near, mv_far = dilate_mv(depth, mv, True), dilate_mv(depth, mv, False)
        mv_now = f16(torch.cat([mv_near, mv], -1) * 1.5)          # arrays 5/6 (ping-pong)
        arr9 = f16(mv * 1.5)                                       # centre MV
        arr10 = f16(mv_far * 1.5)                                  # farthest-texel MV
        col = hw.rne16(hw.f32(k * inp["colour"][..., :3].to(hw.F64)))
        T0, Tpre, Ds, dfn0, X1 = self.network(Fm, col, sw)

        # dec0 head -> guide arrays for post (and arr4 for the next enc0); fp16/fp32 op order of the
        # kernel epilogue with the sm_80 MUFU.TANH.F16 / EX2.F16 / TANH tables
        Xh = X1.to(hw.F64)
        aux4 = snorm8_store(hw.tanh16(Xh[..., 14:18])).float()
        a11 = unorm8_store(torch.cat([hw.sigmoid16(Xh[..., 4:7]), torch.zeros_like(Xh[..., :1])], -1)).float()
        xs = Xh[..., 10:14]
        mx = torch.maximum(torch.maximum(xs[..., 0], xs[..., 1]), torch.maximum(xs[..., 2], xs[..., 3]))[..., None]
        e = hw.ex2_16(hw.hmul(hw.hadd(xs, -mx), 1.4423828125))
        esum = hw.hadd(hw.hadd(e[..., 0], e[..., 2]), hw.hadd(e[..., 1], e[..., 3]))
        a12 = unorm8_store(hw.hmul(e, hw.rne16(hw.rcp32(esum))[..., None])).float()
        s1 = hw.f32(hw.sigmoid16(Xh[..., 7]) * HEAD_SIGMA)
        s2 = hw.f32(hw.sigmoid16(Xh[..., 8]) * HEAD_SIGMA)
        rho = hw.hwtable("TANHRHO", Xh.device)[hw.bits16(Xh[..., 9]).long()]   # MUFU.TANH(f32(X9 * HEAD_RHO))
        a13 = hw.rne16(torch.stack([hw.f32(s1 * s1), hw.f32(s2 * s2), hw.f32(hw.f32(s1 * s2) * rho)], -1)).float()

        # post: 1.5x upsample + temporal accumulation; downsample; pooled history
        F32 = lambda v: float(np.float32(v))
        prm = dict(sx=F32(W / OW), sy=F32(H / OH), ox=jc[0], oy=jc[1], out_w=OW, out_h=OH, inv_in_w=F32(1 / W),
                   inv_in_h=F32(1 / H), gain=POST_GAIN, reset=reset)
        hist_lc, disp_lc, pyr = post(dfn0, a11, a12, a13, mv_now, arr9, arr10, st, prm, self.lut, self.hist["lc"])
        out = downsample(disp_lc, k, (H, W))
        pyr2 = pyr
        pyr3 = pooled_history(pyr2)

        self.hist = dict(lc=f16(hist_lc), pyr2=pyr2, pyr3=pyr3, mv=mv_now, aux4=aux4)
        self.debug = dict(state=st, T0=T0, D0=Ds[0], dfn0=dfn0, Tpre=Tpre, Ds=Ds, X1=X1, a4=aux4, a11=a11, a12=a12, a13=a13, disp=disp_lc)
        return out

    def khead(self, name):
        """kpn / hkpn head for the per-pixel kernels: fp16 (n, C) matrix and the fp16 biases."""
        key = ("head", name)
        if key not in self._wh:
            self._wh[key] = (self.Wx(name + ".weight").half().contiguous(),
                             [float(v) for v in self.Wx(name + ".bias", "b").cpu()])
        return self._wh[key]

    def _frame_fast(self, inp, st, jc, reset, sw, H, W):
        """One frame with the fused CUDA kernels (rr2_kernels.cu): the same stages as _frame_exact.
        inp is unpadded; (H, W) is the padded size."""
        K, dev, E = kernels(), self.dev, self._E
        OH, OW = int(H * 1.5), int(W * 1.5)
        new = lambda h, w, c, dt=torch.float16: torch.empty(h, w, c, device=dev, dtype=dt)
        F32 = lambda v: float(np.float32(v))
        a = lambda t: (H16(t[0]), H16(t[1]))
        scale = lambda n: H16(float(self.Wt[n + "scale"][0]))

        # enc0 features, history MV arrays, k colour
        F, mv_now, arr9, arr10, colk = new(H, W, 48), new(H, W, 4), new(H, W, 2), new(H, W, 2), new(H, W, 3)
        iox, ioy, ipx, ipy, iix, iiy = [F32(1 / n) for n in (OW, OH, OW // 2, OH // 2, W, H)]
        jpx, jpy = [F32(v) for v in self.jit_prev]
        K.enc0_fwd([inp[n].contiguous() for n in ("colour", "depth", "mv", "normals", "rough", "dalb", "salb")],
                   [self.hist[n] for n in ("pyr2", "pyr3", "aux4", "mv")], self.noise[self.frame_idx & 7].contiguous(),
                   st, [F, mv_now, arr9, arr10, colk],
                   [jc[0], jc[1], jpx, jpy, iox, ioy, ipx, ipy, iix, iiy, F32(jpx * iix), F32(jpy * iiy)], H, W,
                   int(reset))

        # encoder; the DFN colour pyramid in the block epilogues
        Ts, Ds = {}, {}
        x, Dp = F, colk
        for s in range(6):
            Hs, Ws = H >> s, W >> s
            Ds[s], DP = new(Hs, Ws, 3), (new(Hs // 2, Ws // 2, 3) if s < 5 else E)
            Wk, bk = self.khead(f"enc.stage{s}.hkpn")
            _, Ts[s], x = self.kblock((3, 1, 0, 0, 0, 0)[s], x, f"enc.stage{s}.block0.", Hs, Ws, sw(ENC[s][2]),
                                      *a(ENC[s]), CH[s], s=s, pool=0 < s < 5, out_pre=False, epi=1,
                                      et=[Wk, Dp, E, Ds[s], DP] + [E] * 6, ef=bk + [0.0, scale(f"enc.stage{s}.")])
            x = Ts[0] if s == 0 else x
            Dp = DP

        # decoder; the colour blend (and at dec0 the head: guide arrays of post, aux4 of the next enc0)
        # in the block1 epilogues
        if "tabs" not in self._wh:
            self._wh["tabs"] = [hw.hwtable(n, dev).float().contiguous() for n in ("TANH16", "EX216", "TANHRHO")]
        D, Dcol = Ts[5], Ds[5]
        for s in (4, 3, 2, 1, 0):
            hs, (a1, a2), (b1, b2) = DEC[s]
            pre, Hs, Ws = f"dec.stage{s}.", H >> s, W >> s
            X0 = self.kblock(2, D, pre + "block0.", Hs, Ws, sw(DEC_SHIFT[0]), H16(a1), H16(a2), CH[s], s=s,
                             skip=Ts[s], hs=H16(hs), out_pre=False)[1]
            out = new(Hs, Ws, 3)
            Wk, bk = self.khead(pre + "kpn") if s else (E, [0.0] * 4)
            head = [new(H, W, 4, torch.float32), new(H, W, 4, torch.float32), new(H, W, 16)] if s == 0 else [E] * 3
            _, D, _ = self.kblock(0, X0, pre + "block1.", Hs, Ws, sw(DEC_SHIFT[1]), H16(b1), H16(b2), CH[s],
                                  out_pre=False, out_e4=s > 0, epi=3 if s == 0 else 2,
                                  et=[Wk, Dcol, Ds[s], out, E] + (self._wh["tabs"] if s == 0 else [E] * 3) + head,
                                  ef=bk + [scale(pre)])
            Dcol = out
        aux4, a12, tap = head

        # post, downsample, pooled history
        hist_lc, disp, pyr2 = new(OH, OW, 4), new(OH, OW, 3), new(OH // 2, OW // 2, 4, torch.float32)
        K.post_fwd([tap, mv_now, arr9, arr10, self.hist["lc"], a12, self.lut], [hist_lc, disp, pyr2], st,
                   [F32(W / OW), F32(H / OH), jc[0], jc[1], F32(1 / W), F32(1 / H), POST_GAIN, F32(1 / OW),
                    F32(1 / OH)], int(reset))
        out = new(H, W, 3, torch.float32)
        K.downsample_fwd(disp, new(OH, W, 3), out, [H16(w) for w in _W_ODD], st)
        pyr3 = new(OH // 4, OW // 4, 4, torch.float32)
        K.pooled_fwd(pyr2, pyr3)
        self.hist = dict(lc=hist_lc, pyr2=pyr2, pyr3=pyr3, mv=mv_now, aux4=aux4)
        self.debug = dict(state=st)
        return out


# ----------------------------------------------------------------------------- post / downsample
def _upsample(dfn0, a11, a13, xin, yinA, yin, gain):
    """16-tap anisotropic-Gaussian splat in LC space (window anchored on the even output row)."""
    H, W = dfn0.shape[:2]
    D = lambda t: t.to(hw.F64)
    C = D(torch.cat([f16(lc(dfn0[..., :3])), f16(a11[..., :3])], -1))
    ca = D(f16(-0.72132498025894165039 * a13[..., 0]))
    cb = D(f16(-0.72132498025894165039 * a13[..., 1]))
    cc = D(f16(-1.4426499605178833008 * a13[..., 2]))
    bx, by = torch.floor(xin - 0.5), torch.floor(yinA - 0.5)
    dx0 = D(f16(bx + 0.5 - xin))
    fy = torch.floor(yin - 0.5)
    dy0 = hw.rne16(D(f16(fy + 0.5 - yin)) - D(fy - by))      # odd rows: fp16 add of the row offset
    Wsum = torch.zeros_like(dx0)
    acc = torch.zeros(xin.shape + (6,), device=xin.device, dtype=hw.F64)
    for kx in range(-1, 3):
        dx = hw.rne16(dx0 + kx)
        xx = (bx + kx).clamp(0, W - 1).long()
        for ky in range(-1, 3):
            dy = hw.rne16(dy0 + ky)
            yy = (by + ky).clamp(0, H - 1).long()
            # logit = HFMA(dx dy, c, HFMA(dy^2, b, dx^2 a)) with every product an HMUL; weight = MUFU.EX2
            # in fp32 (the fp32 value feeds the weight sum, its fp16 rounding the HFMA2 accumulation)
            logit = hw.hfma(hw.hmul(dx, dy), cc[yy, xx], hw.hfma(hw.hmul(dy, dy), cb[yy, xx], hw.hmul(hw.hmul(dx, dx), ca[yy, xx])))
            w = hw.ex2_32(logit)
            Wsum = hw.f32(Wsum + w)
            acc = hw.hfma(hw.rne16(w)[..., None], C[yy, xx], acc)
    r = hw.rcp32(torch.clamp(Wsum, min=1.00000001335143196e-10))             # MUFU.RCP
    avg = hw.f32(acc * r[..., None])
    A = hw.f32(hw.f32(acc[..., 3] * r) * hw.f32(Wsum * gain))                 # FFMA.SAT(acc r, W gain, 0)
    A = torch.where(torch.isnan(A), torch.zeros_like(A), A).clamp(0, 1)
    e1 = _post_ex2m1(avg[..., :3])
    return hw.f32(e1 * LC_I3), e1, A, avg[..., 4], avg[..., 5]


def _post_ex2m1(v):
    """post's LC^-1 without the final x 0.01: v > 1e-4 or NaN -> FMNMX.NAN(v, 3), else 1e-4;
    x 2.7777777, x log2(10), MUFU.EX2, - 1."""
    v = v.to(hw.F64)
    v = torch.where((v > LC_MIN) | torch.isnan(v), torch.minimum(v, torch.full_like(v, 3.0)), torch.full_like(v, LC_MIN))
    return hw.f32(hw.ex2_32(hw.f32(hw.f32(v * LC_I1) * LC_I2)) - 1)


def _sort4(w, mv):
    """The kernel's comparator network over the 4 history-candidate weights (descending)."""
    x, y, z, wv = w.unbind(-1)
    m0, m1, m2, m3 = mv
    W_ = lambda p, a, b: torch.where(p, a, b)
    M_ = lambda p, a, b: torch.where(p[..., None], a, b)
    p4, p3 = x >= y, z >= wv
    max1, min1, max1m, min1m = W_(p4, x, y), W_(p4, y, x), M_(p4, m0, m1), M_(p4, m1, m0)
    max2, min2, max2m, min2m = W_(p3, z, wv), W_(p3, wv, z), M_(p3, m2, m3), M_(p3, m3, m2)
    # second level compares the z/w pair against the x/y pair (FSETP.GEU max2, max1 and min2, min1):
    # on a tie the z/w candidate wins
    p1, p0 = max2 >= max1, min2 >= min1
    top, topm = W_(p1, max2, max1), M_(p1, max2m, max1m)
    lom, lomm = W_(p1, max1, max2), M_(p1, max1m, max2m)
    him, himm = W_(p0, min2, min1), M_(p0, min2m, min1m)
    last, lastm = W_(p0, min1, min2), M_(p0, min1m, min2m)
    p2 = him >= lom
    return ((top, W_(p2, him, lom), W_(p2, lom, him), last),
            (topm, M_(p2, himm, lomm), M_(p2, lomm, himm), lastm))


def _bicubic5(hist, lut, px, py, inv_w, inv_h):
    """5-tap Catmull-Rom history fetch (corners dropped) with bilinear taps; weights from the LUT."""
    def axis(p):
        c = torch.floor(p - 0.5) + 0.5
        idx = torch.clamp(torch.trunc(torch.clamp(p - c, 0, 1) * 512 + 0.5), max=512).long()
        return c, lut[idx]
    cx, lx = axis(px)
    cy, ly = axis(py)
    xm, xc, xp = (cx - 1) * inv_w, (cx + lx[..., 3]) * inv_w, (cx + 2) * inv_w
    ym, yc, yp = (cy - 1) * inv_h, (cy + ly[..., 3]) * inv_h, (cy + 2) * inv_h
    lx, ly = lx.to(hw.F64), ly.to(hw.F64)
    T = lambda u, v: tex_bilinear(hist, u, v, "f16")[..., :3].to(hw.F64)
    w_ym, w_xm, w_c = hw.f32(lx[..., 1] * ly[..., 0]), hw.f32(lx[..., 0] * ly[..., 1]), hw.f32(lx[..., 1] * ly[..., 1])
    w_yp, w_xp = hw.f32(lx[..., 1] * ly[..., 2]), hw.f32(lx[..., 2] * ly[..., 1])
    acc = hw.f32(T(xc, ym) * w_ym[..., None])                          # FMUL, then FFMA in this tap order
    for (u, v), w in (((xm, yc), w_xm), ((xc, yc), w_c), ((xc, yp), w_yp), ((xp, yc), w_xp)):
        acc = hw.fma32(T(u, v), w[..., None], acc)
    r = hw.rcp32(hw.f32(w_xp + hw.f32(w_yp + hw.f32(w_c + hw.f32(w_xm + w_ym)))))
    return hw.f32(acc * r[..., None])


def post(dfn0, a11, a12, a13, mv_now, arr9, arr10, state, prm, lut, hist_in):
    """rr2_post_kernel_3_2.  Returns (history LC, display LC, colour pyramid LC/2.45)."""
    k, kp, rk = state[0], state[1], state[2]
    OH, OW = prm["out_h"], prm["out_w"]
    dev = dfn0.device
    y, x = torch.meshgrid(torch.arange(OH, dtype=torch.float32, device=dev),
                          torch.arange(OW, dtype=torch.float32, device=dev), indexing="ij")
    ff = lambda a, b, c: hw.fma32((a + 0.5).to(hw.F64), float(np.float32(b)), float(np.float32(c))).float()
    xin = ff(x, prm["sx"], prm["ox"])                                  # FFMA(x + 0.5, sx, ox)
    yin = ff(y, prm["sy"], prm["oy"])
    yinA = ff(y - (y % 2), prm["sy"], prm["oy"])
    cur, cur_e1, A, bh, bp = _upsample(dfn0, a11, a13, xin, yinA, yin, prm["gain"])
    u, v = xin * prm["inv_in_w"], yin * prm["inv_in_h"]
    q = torch.clamp(tex_bilinear(a12, u, v, "unorm8"), 0, 1)
    ix, iy = torch.floor(xin), torch.floor(yin)                       # point fetches: the pixel's own row
    m5 = tex_point(mv_now, ix, iy)
    m10 = tex_point(arr10, ix, iy)[..., :2]
    m9 = tex_bilinear(arr9, u, v, "f16")[..., :2]
    ws, cands = _sort4(q, (m5[..., :2], m9, m10, m5[..., 2:4]))
    w1, w2, w3, w4 = [t.to(hw.F64) for t in ws]
    rs = hw.rcp32(torch.clamp(hw.f32(hw.f32(hw.f32(w2 + w1) + w3) + w4), min=1.00000001335143196e-10))
    wn = [hw.f32(w * rs) for w in (w1, w2, w3, w4)]
    fall = lc((cur.float() * rk) * kp).to(hw.F64)

    def hist_at(m):
        px, py = x + 0.5 + m[..., 0], y + 0.5 + m[..., 1]
        ok = (px >= 0) & (py >= 0) & (px <= OW) & (py <= OH) & (not prm["reset"])
        return torch.where(ok[..., None], _bicubic5(hist_in, lut, px, py, 1.0 / OW, 1.0 / OH), fall)
    # candidates in weight order until the running weight reaches 0.9 (FSETP.GEU, NaN stops too)
    R = wn[0]
    comb = hw.f32(wn[0][..., None] * hist_at(cands[0]))
    done = ~(R < 0.89999997615814208984)
    for wi, m in zip(wn[1:], cands[1:]):
        comb = torch.where(done[..., None], comb, hw.fma32(wi[..., None], hist_at(m), comb))
        R = torch.where(done, R, hw.f32(wi + R))
        done = done | ~(R < 0.89999997615814208984)
    Hc = hw.f32(hw.rcp32(R)[..., None] * comb)
    hc = hw.f32(hw.f32(hw.f32(_post_ex2m1(Hc) * LC_I3) * hw.rcp32(torch.tensor(float(kp), dtype=hw.F64, device=dev)))
                * float(k))

    def blend(b):
        al = hw.fma32(A, hw.f32(1 - b), b)[..., None]                     # FFMA(A, 1 - b, b)
        o = hw.fma32(al, hw.fma32(cur_e1, LC_I3, -hc), hc)              # FFMA(al, FFMA(e1, 0.01, -hc), hc)
        return torch.where(torch.isnan(o.sum(-1))[..., None], cur, o)
    oh, op = blend(bh), blend(bp)
    # colour pyramid: 2x2 sum (row pair per thread, then the neighbouring column pair by shuffle),
    # x 0.25, LC, x 1/2.45, stored as RGB10 (returned as stored)
    o = oh.to(hw.F64)
    rows = hw.f32(o[0::2] + o[1::2])
    S = hw.f32(rows[:, 0::2] + rows[:, 1::2])
    mm = hw.f32(S * 0.25)
    x = hw.f32(mm * 100 + 1)
    l = hw.lg2_32(torch.maximum(x, torch.full_like(x, LC_MIN)))
    v = hw.f32(hw.f32(hw.f32(l * LC_K1) * LC_K2) * 0.40816324949264526367)
    pyr = unorm_store(v, 10).float()
    return lc(oh), lc(op), pyr


_W_ODD = [-0.038284853100776672363, 0.37212863564491271973, 0.6201171875, 0.087289415299892425537,
          -0.041347626596689224243]


def _ds_pass(v, axis, n_out):
    """One separable pass on fp16 LC values (float64 storage): HMUL + 4 HFMA2 over the 5 taps, then
    clamped to the taps' min / max (anti-ringing)."""
    n_in = v.shape[axis]
    X = torch.arange(n_out, device=v.device)
    c = torch.floor((X.to(torch.float32) + 0.5) * (n_in / n_out)).long()
    wo = hw.rne16(torch.tensor(_W_ODD, device=v.device, dtype=hw.F64))
    odd = (X % 2 == 1)[:, None]
    w = torch.where(odd, wo[None, :], wo.flip(0)[None, :])
    idx = (c[:, None] + torch.arange(-2, 3, device=v.device)[None, :]).clamp(0, n_in - 1)
    taps = v.index_select(axis, idx.reshape(-1))
    shp = list(v.shape)
    shp[axis:axis + 1] = [n_out, 5]
    taps = taps.reshape(shp)
    ws = [1] * len(shp)
    ws[axis], ws[axis + 1] = n_out, 5
    w = w.reshape(ws)
    t = lambda j: taps.select(axis + 1, j)
    s = hw.hmul(t(0), w.select(axis + 1, 0))
    for j in range(1, 5):
        s = hw.hfma(t(j), w.select(axis + 1, j), s)
    mn = torch.minimum(taps.amin(axis + 1), torch.full_like(s, 65504.0))
    mx = torch.maximum(taps.amax(axis + 1), torch.full_like(s, -65504.0))
    return torch.minimum(torch.maximum(s, mn), mx)


def downsample(disp_lc, k, out_hw):
    """rr2_downsample_kernel_static_hdr_no_transparency: separable 5-tap LC filter, clamped,
    LC^-1 times MUFU.RCP(k), stored as fp16."""
    v = _ds_pass(hw.rne16(disp_lc.to(hw.F64)), 1, out_hw[1])
    v = _ds_pass(v, 0, out_hw[0])
    rk = hw.rcp32(torch.tensor(float(k), dtype=hw.F64, device=v.device))
    return hw.rtz16(hw.f32(lc_inv(v).to(hw.F64) * rk)).float()          # SUST to fp16: round toward zero


def pooled_history(pyr2):
    """rr2_pooled_history2_kernel: arr3 = LC(mean_2x2 LC^-1(2.45 arr2)) / 2.45 (RGB10 store); bit-exact."""
    lin = lc_inv(hw.f32(pyr2.to(hw.F64) * 2.45)).to(hw.F64)
    S = hw.f32(hw.f32(lin[0::2, 0::2] + lin[0::2, 1::2]) + hw.f32(lin[1::2, 0::2] + lin[1::2, 1::2]))
    x = hw.f32(hw.f32(S * 0.25) * 100 + 1)
    l = hw.lg2_32(torch.maximum(x, torch.full_like(x, LC_MIN)))
    return unorm_store(hw.f32(hw.f32(hw.f32(l * LC_K1) * LC_K2) * 0.40816324949264526367), 10).float()
