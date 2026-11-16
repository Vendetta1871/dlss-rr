// Fused CUDA kernels of the RR2 fast mode (RR2(exact=False), RR2._frame_fast), for the Volta tensor cores
// (mma.m8n8k4, sm_70). One frame is 23 launches:
//
//   exposure_sum / exposure_state   auto exposure; the frame state stays on the device
//   enc0_kernel                     the 43 enc0 input features, dilated MVs, k colour
//   rblock / mblock (x 16)          one whole windowed transformer block per launch
//   post_kernel                     1.5x Gaussian-splat upsample + temporal accumulation
//   ds_kernel (x 2), pooled_kernel  downsample to the output resolution, pooled history
//
// A block launch covers the shifted, reflect-padded window grid: the window tokens (with an optional
// prologue: enc0 embed, enc1 patch merge or the decoder's skip + up-projection), Q/K projections, attention
// with the per-head position bias, out projection, FFN, both residuals, scatter back to the map (fp16 and /
// or E4M3-rounded), the encoder's window pool and a per-token epilogue (DFN colour + pool, the decoder's
// colour blend, the dec0 head). rblock (C = 32, 64) runs one window per warp with the attention in
// registers, mblock (C >= 96) one window per CTA with one warp per head. All matrix
// products use fp16 accumulators with the bias as the initial accumulator (the hardware's HMMA.F16
// chains); the element-wise steps (attention exponent, GELU, residual HFMA2, E4M3 store) are the
// kernels' fp16 instruction sequences, the fp32 MUFU instructions the same hardware instructions. Not
// bit-exact: the HMMA accumulation order (k-steps of 4 instead of 8) and the summation order of the window
// pool differ, the hkpn / kpn heads of the register blocks accumulate in fp16, and the bilinear history
// fetches (tex_bl: the texture unit's filter in software, no texture objects, so that the Vulkan runtime
// rr2vk/ can launch the same code) filter fp16 / fp32 texels instead of the stored formats.
//
// RR2_CUBIN builds the kernels alone (no torch wrappers) for rr2vk; launch parameters: rr2_params.h.
#include "rr2_params.h"
#ifndef RR2_CUBIN
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <ATen/cuda/CUDAContext.h>
#endif

__device__ __forceinline__ int reflect_i(int i, int n) {
    i = abs(i);
    return min(i, 2 * n - 2 - i);
}

// ----------------------------------------------------------------------------- element-wise helpers
// The closed forms of rr2.py: fp32 math for the fp32 instruction sequences, fp16 intrinsics for the
// HADD2 / HMUL2 / HFMA2 ones. The fp32 MUFU instructions of the kernels (hwmath.ex2_32 / lg2_32 / rcp32 /
// sqrt32) are the same hardware instructions here (the .approx.ftz PTX forms compile to the bare MUFU).
__device__ __forceinline__ float mufu_ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float mufu_lg2(float x) { float r; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float mufu_rcp(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float mufu_sqrt(float x) { float r; asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
constexpr float LC_MIN = 9.99999974737875163555e-05f, LC_K1 = 0.30103000998497009277f, LC_K2 = 0.36000001430511474609f;
constexpr float LC_I1 = 2.7777776718139648438f, LC_I2 = 3.3219280242919921875f, LC_I3 = 0.0099999997764825820923f;

__device__ __forceinline__ float tf(float v) { return v; }
__device__ __forceinline__ float tf(half v) { return __half2float(v); }
__device__ __forceinline__ half h16(float v) { return __float2half_rn(v); }
__device__ __forceinline__ float nan0(float v) { return isnan(v) ? 0.f : v; }
__device__ __forceinline__ float hmin65504(float v) { return fminf(v, 65504.f); }

// LC with FMNMX (no NaN propagation): lc_of in enc0_features
__device__ __forceinline__ float lc_of(float c) { return mufu_lg2(fmaxf(fmaf(c, 100.f, 1.f), LC_MIN)) * LC_K1 * LC_K2; }
// rr2.lc
__device__ __forceinline__ float lc_f(float v) {
    const float x = v * 100.f + 1.f;
    return mufu_lg2(isnan(x) ? x : fmaxf(x, LC_MIN)) * LC_K1 * LC_K2;
}
// rr2.lc_inv
__device__ __forceinline__ float lc_inv_f(float v) {
    v = v <= LC_MIN ? LC_MIN : fminf(v, 3.f);
    return (mufu_ex2(v * LC_I1 * LC_I2) - 1.f) * LC_I3;
}
// rr2._post_ex2m1
__device__ __forceinline__ float post_ex2m1(float v) {
    v = (v > LC_MIN || isnan(v)) ? (isnan(v) ? v : fminf(v, 3.f)) : LC_MIN;
    return mufu_ex2(v * LC_I1 * LC_I2) - 1.f;
}
__device__ __forceinline__ half sigmoid16(half z) {
    return h16(mufu_rcp(mufu_ex2(__half2float(z) * -1.4426950216293334961f) + 1.f));
}
// n / m for an integer-valued n in [-m, m]: the product with 1 / m and one FMA correction (equal to the
// IEEE quotient for every such n, checked exhaustively for m = 127 .. 1023; no division subroutine)
__device__ __forceinline__ float idiv(float n, float m) {
    const float r = 1.f / m, q = n * r;
    return fmaf(fmaf(-q, m, n), r, q);
}
// rr2.unorm_store
__device__ __forceinline__ float unorm_store(float t, int bits) {
    const float m = (float)((1 << bits) - 1), K = (float)(1 << (bits + 4));
    return idiv(ceilf(floorf(fminf(fmaxf(t, 0.f), 1.f) * K) * (1.f / K) * m - 0.5f), m);
}
__device__ __forceinline__ float snorm8_store(float t) {
    const float a = fminf(fmaxf(t, -1.f), 1.f);
    const float s = a > 0.f ? 1.f : (a < 0.f ? -1.f : 0.f);
    return idiv(s * ceilf(truncf(fabsf(a) * 2048.f) * (1.f / 2048.f) * 127.f - 0.5f), 127.f);
}

// Sector-complete stores. With ECC on, the V100 pays a read-modify-write for every partially written
// 32-byte sector (half the store bandwidth), so the per-pixel outputs leave a warp in contiguous runs:
// each group of L lanes (consecutive pixels, lane j of group g at stage + (g L + j) B) stores its B bytes
// per lane into the warp's shared-memory slice `stage` (32 B bytes, 16-byte aligned), then copies the
// group's run to dst (the group's first pixel, 16-byte aligned) with 16-byte stores; nb: the bytes of the
// run that lie inside the image (a multiple of 16). All 32 lanes call it.
template <int B, int L = 32>
__device__ __forceinline__ void wstore(void *dst, const void *src, char *stage, int lane, int nb = L * B) {
    static_assert(B % 2 == 0 && (L * B) % 16 == 0, "bad run");
    if (B % 4 == 0)
        for (int j = 0; j < B / 4; j++) reinterpret_cast<unsigned *>(stage + lane * B)[j] = reinterpret_cast<const unsigned *>(src)[j];
    else
        for (int j = 0; j < B / 2; j++) reinterpret_cast<unsigned short *>(stage + lane * B)[j] = reinterpret_cast<const unsigned short *>(src)[j];
    __syncwarp();
    const int g = lane / L, j = lane % L;
    const uint4 *st = reinterpret_cast<const uint4 *>(stage + g * L * B);
    for (int c = j; c < nb / 16; c += L) reinterpret_cast<uint4 *>(dst)[c] = st[c];
    __syncwarp();
}

// ----------------------------------------------------------------------------- block epilogues
// Per-token work after a block, on one token row of the block output (fast-mode versions of RR2.dfn +
// hw.pool2x2, hw.up2_blend and the dec0 head of RR2._frame_exact).
// (EpiParams and the epilogue modes: rr2_params.h)

// zp: the products x Wk^T computed elsewhere (the register blocks: on the tensor cores), else here in fp32
template <int C, int NO>
__device__ __forceinline__ void small_head(const half *x, const half *Wk, const float *b, half *g, const float *zp) {
    float z[NO];
#pragma unroll
    for (int o = 0; o < NO; o++) z[o] = zp ? zp[o] : 0.f;
#pragma unroll
    for (int c = 0; c < (zp ? 0 : C / 2); c++) {
        const float2 v = __half22float2(reinterpret_cast<const half2 *>(x)[c]);
#pragma unroll
        for (int o = 0; o < NO; o++) {
            const float2 w = __half22float2(reinterpret_cast<const half2 *>(Wk + o * C)[c]);
            z[o] = fmaf(v.x, w.x, fmaf(v.y, w.y, z[o]));
        }
    }
#pragma unroll
    for (int o = 0; o < NO; o++) g[o] = sigmoid16(h16(z[o] + b[o]));
}

// The per-token epilogues load their inputs first (all tokens of a thread, before any store: the loads'
// latencies overlap), then compute and store.
struct DfnIn { half dp[3]; };
__device__ __forceinline__ void dfn_load(const EpiParams &e, size_t i, DfnIn &in) {
    for (int o = 0; o < 3; o++) in.dp[o] = __ldg(e.Dp + i * 3 + o);
}
// D_s = min(Dp * (scale * sigmoid(hkpn(T))), 65504)
template <int C>
__device__ __forceinline__ void dfn_token(const EpiParams &e, const half *x, size_t i, const DfnIn &in, half *D,
                                          const float *zp = nullptr) {
    half g[3];
    small_head<C, 3>(x, e.Wk, e.b, g, zp);
    const half sc = h16(e.scale);
    for (int o = 0; o < 3; o++) {
        D[o] = h16(hmin65504(__half2float(__hmul(in.dp[o], __hmul(g[o], sc)))));
        e.D[i * 3 + o] = D[o];
    }
}

// up2_blend inputs: the coarse colour's 4 bilinear taps (y0 x1, y0 x0, y1 x0, y1 x1), D_s, and for the
// dec0 head its table lookups
struct BlendIn {
    half p[4][3], dsk[3];
    half wx, wy;
    float th[4], ex[4], rho;
};
__device__ __forceinline__ void blend_load(const EpiParams &e, const half *X, int x, int y, int H, int W, BlendIn &in) {
    const size_t i = (size_t)y * W + x;
    const int Hc = H / 2, Wc = W / 2;
    auto axis = [](int i, int nc, int &lo, int &hi, half &w) {
        const int l = (i - 1) >> 1;
        w = h16(l < 0 ? 0.f : ((i & 1) ? 0.25f : 0.75f));
        lo = min(max(l, 0), nc - 1);
        hi = min(max(l + 1, 0), nc - 1);
    };
    int y0, y1, x0, x1;
    axis(y, Hc, y0, y1, in.wy);
    axis(x, Wc, x0, x1, in.wx);
    const size_t t[4] = {(size_t)y0 * Wc + x1, (size_t)y0 * Wc + x0, (size_t)y1 * Wc + x0, (size_t)y1 * Wc + x1};
    for (int j = 0; j < 4; j++)
        for (int c = 0; c < 3; c++) in.p[j][c] = __ldg(e.Dp + t[j] * 3 + c);
    for (int c = 0; c < 3; c++) in.dsk[c] = __ldg(e.Dsk + i * 3 + c);
    if (e.mode != EPI_HEAD) return;
    for (int c = 0; c < 4; c++) in.th[c] = __ldg(e.tanh16 + __half_as_ushort(X[14 + c]));
    const float mx = fmaxf(fmaxf(__half2float(X[10]), __half2float(X[11])), fmaxf(__half2float(X[12]), __half2float(X[13])));
    for (int c = 0; c < 4; c++) in.ex[c] = __ldg(e.ex216 + __half_as_ushort(__hmul(__hsub(X[10 + c], h16(mx)), h16(1.4423828125f))));
    in.rho = __ldg(e.tanhrho + __half_as_ushort(X[9]));
}
// up2_blend of the coarse colour with D_s (+ the dec0 head)
template <int C>
__device__ __forceinline__ void blend_token(const EpiParams &e, const half *X, int x, int y, int H, int W, const BlendIn &in,
                                            const float *zp = nullptr) {
    const size_t i = (size_t)y * W + x;
    half g[4];
    if (e.Wk) small_head<C, 4>(X, e.Wk, e.b, g, zp);
    else for (int o = 0; o < 4; o++) g[o] = sigmoid16(X[o]);
    // bilinear 2x upsample of the coarse colour in the kernel's HMUL2 / HFMA2 order
    const half one = h16(1.f), wx = in.wx, wy = in.wy, wx1 = __hsub(one, wx), wy1 = __hsub(one, wy), sc = h16(e.scale);
    const half g3 = g[3], g31 = __hsub(one, g3);
    half dcol[3];
    for (int c = 0; c < 3; c++) {
        half acc = __hmul(__hmul(in.p[0][c], wx), wy1);
        acc = __hfma(__hmul(in.p[1][c], wx1), wy1, acc);
        acc = __hfma(__hmul(in.p[2][c], wx1), wy, acc);
        acc = __hfma(__hmul(in.p[3][c], wx), wy, acc);
        const half o = __hfma(in.dsk[c], g31, __hmul(__hmul(acc, __hmul(g[c], sc)), g3));
        dcol[c] = h16(hmin65504(__half2float(o)));
        e.D[i * 3 + c] = dcol[c];
    }
    if (e.mode != EPI_HEAD) return;
    // dec0 head: guide arrays of post
    {
        float a[4];
        for (int c = 0; c < 4; c++) a[c] = snorm8_store(in.th[c]);
        reinterpret_cast<float4 *>(e.aux4)[i] = make_float4(a[0], a[1], a[2], a[3]);
    }
    __align__(16) half tp[16];
    for (int c = 0; c < 3; c++) {
        tp[c] = h16(lc_f(__half2float(dcol[c])));
        tp[3 + c] = h16(unorm_store(__half2float(sigmoid16(X[4 + c])), 8));
    }
    {
        half ex[4];
        for (int c = 0; c < 4; c++) ex[c] = h16(in.ex[c]);
        const half es = __hadd(__hadd(ex[0], ex[2]), __hadd(ex[1], ex[3]));
        const half r = h16(mufu_rcp(__half2float(es)));
        float a[4];
        for (int c = 0; c < 4; c++) a[c] = unorm_store(__half2float(__hmul(ex[c], r)), 8);
        reinterpret_cast<float4 *>(e.a12)[i] = make_float4(a[0], a[1], a[2], a[3]);
    }
    const float s1 = __half2float(sigmoid16(X[7])) * 8.f, s2 = __half2float(sigmoid16(X[8])) * 8.f;
    const float rho = in.rho;
    const float a13[3] = {__half2float(h16(s1 * s1)), __half2float(h16(s2 * s2)), __half2float(h16(s1 * s2 * rho))};
    tp[6] = h16(-0.72132498025894165039f * a13[0]);
    tp[7] = h16(-0.72132498025894165039f * a13[1]);
    tp[8] = h16(-1.4426499605178833008f * a13[2]);
    for (int c = 9; c < 16; c++) tp[c] = __float2half(0.f);
    reinterpret_cast<int4 *>(e.tap + i * 16)[0] = reinterpret_cast<const int4 *>(tp)[0];
    reinterpret_cast<int4 *>(e.tap + i * 16)[1] = reinterpret_cast<const int4 *>(tp)[1];
}

// (BlockParams, Parent, rwin, MSmem: rr2_params.h)

// ----------------------------------------------------------------------------- register blocks (C = 32, 64)
// The blocks with two heads (C = 32, 64) as one warp per 8x8 window, the attention in registers,
// on the native Volta instruction mma.m8n8k4 (fp16 accumulators); only the block
// input / first residual and the waiting head outputs go through shared memory. Each quadpair q = (lane >> 2) & 3 computes its own 8x8 tiles; inside it
// a thread owns row r = (lane & 3) + 4 (lane >> 4). Its two tokens (sets s = 0, 1) are
//   (ty, tx) = (2 (2 s + (lane >> 4)) + (q >> 1), 2 (lane & 3) + (q & 1)),
// so every quadpair holds one subpixel class of the window's 2x2 groups (the decoder's per-subpixel
// up-projection becomes a per-quadpair weight, the 2x2 pools a shuffle over the quadpairs). A thread keeps
// both token rows; the f16 accumulator layout of mma.m8n8k4 (8 consecutive columns of one row per thread)
// equals its row-major A layout, so every product feeds the next one in place and the softmax row sums
// stay inside the thread. The attention's key-side operands come from the other quadpairs by shuffles.
// Weights are pre-swizzled to [N/8][K/8][8][8] (rr2.py, _swz): one 16-byte load per lane gives two
// k-steps of a B fragment; the position bias comes in the tile order of the logits (_pos_reg).

__device__ __forceinline__ void mma884(unsigned *d, unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f16.f16.f16.f16 {%0,%1,%2,%3}, {%4,%5}, {%6,%7}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma884rr(unsigned *d, unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.row.f16.f16.f16.f16 {%0,%1,%2,%3}, {%4,%5}, {%6,%7}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
__device__ __forceinline__ half2 H2(unsigned u) { half2 h; memcpy(&h, &u, 4); return h; }
__device__ __forceinline__ unsigned U2(half2 h) { unsigned u; memcpy(&u, &h, 4); return u; }

// window token of (lane, set s)
__device__ __forceinline__ int rtok(int lane, int s) {
    const int q = (lane >> 2) & 3;
    return 8 * (2 * (2 * s + (lane >> 4)) + (q >> 1)) + 2 * (lane & 3) + (q & 1);
}

// clamp of both halves to [-b, b] (b: fp16 bits): |v| > b (HSET2 mask) -> b with the sign of v
__device__ __forceinline__ unsigned hclamp2(unsigned v, unsigned short b) {
    const unsigned bb = b * 0x10001u, m = __hgt2_mask(H2(v & 0x7FFF7FFFu), H2(bb));
    return (v & ~m) | ((bb | (v & 0x80008000u)) & m);
}
__device__ __forceinline__ unsigned fexp2x(unsigned L) {   // hwmath.fexp16 on both halves
    const half2 u = H2(hclamp2(U2(__hmul2(H2(L), __float2half2_rn(0.017181396484375f))), 0x3873));   // 0.55615234375
    const half2 p = __hfma2(u, __hfma2(u, __hneg2(u), __float2half2_rn(0.92724609375f)), __float2half2_rn(1.375f));
    return (U2(p) << 5) & 0x7FE07FE0u;
}
// Activation store + reload through E4M3 (hwmath.e4m3_code / e4m3_decode) of both halves: + half an E4M3
// ulp by the fp16 bit trick, clamp |r| to [2^-7, 448], truncate to 3 mantissa bits; fp16 results.
__device__ __forceinline__ unsigned e4q2(unsigned b) {
    const unsigned r = U2(__hsub2(__hadd2(H2(b), H2(b & 0xFC40FC40u)), H2(b & 0xFC00FC00u)));
    unsigned a = r & 0x7FFF7FFFu, m = __hgt2_mask(H2(a), H2(0x5F005F00u));   // 448
    a = (a & ~m) | (0x5F005F00u & m);
    m = __hlt2_mask(H2(a), H2(0x20012001u));                                  // 0.00782012939453125
    a = (a & ~m) | (0x20012001u & m);
    return (a & 0xFF80FF80u) | (b & 0x80008000u);
}
__device__ __forceinline__ unsigned gelu2x(unsigned hv) {   // hwmath.gelu16 on both halves
    const half2 h = H2(hv), c = H2(hclamp2(hv, 0x4000)), ac = H2(U2(c) & 0x7FFF7FFFu);
    return U2(__hmul2(h, __hfma2(c, __hfma2(__hneg2(ac), __float2half2_rn(0.0810546875f), __float2half2_rn(0.412109375f)),
                                  __float2half2_rn(0.5f))));
}

// Loads and products are volatile asm so that they keep the program order: the compiler would
// otherwise hoist every weight load of a product to its start (tens of registers) and spill. The
// products prefetch their weight fragments PF steps ahead instead.
__device__ __forceinline__ uint4 ldg128(const void *a) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a));
    return v;
}
__device__ __forceinline__ uint4 lds128(const uint4 *a) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"((unsigned)__cvta_generic_to_shared(a)));
    return v;
}
__device__ __forceinline__ unsigned shfl_x(unsigned v, int m) {   // __shfl_xor_sync in program order
    unsigned r;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(r) : "r"(v), "r"(m));
    return r;
}
template <int K>   // K halves of a row (16-byte aligned) -> K / 2 words
__device__ __forceinline__ void rload(unsigned *x, const half *src) {
#pragma unroll
    for (int v = 0; v < K / 8; v++) {
        const uint4 w = ldg128(reinterpret_cast<const uint4 *>(src) + v);
        x[4 * v] = w.x; x[4 * v + 1] = w.y; x[4 * v + 2] = w.z; x[4 * v + 3] = w.w;
    }
}
template <int NS, int N>   // bias b[0..N) (null: zero) as the initial accumulator of NS rows
__device__ __forceinline__ void rbias(unsigned (&acc)[NS][N / 2], const half *b) {
#pragma unroll
    for (int nt = 0; nt < N / 8; nt++) {
        const uint4 w = b ? ldg128(reinterpret_cast<const uint4 *>(b) + nt) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int s = 0; s < NS; s++) {
            acc[s][4 * nt] = w.x; acc[s][4 * nt + 1] = w.y; acc[s][4 * nt + 2] = w.z; acc[s][4 * nt + 3] = w.w;
        }
    }
}
constexpr int PF = 2;   // weight-fragment prefetch distance (steps of 16 bytes per lane)

// acc[s] (N columns) += A[s] (K columns) x W^T for the n-tiles nt0, nt0 + nts, .. and the k-chunks (8
// columns) kc0.. of the swizzled W (Ktot columns); the k-steps of every accumulator run in order (an HMMA chain). af(s, kc)
// returns the 8 A columns of k-chunk kc of row set s (from registers, shared or global memory).
template <int NS, int N, int K, class AF>
__device__ __forceinline__ void rgemm_f(unsigned (&acc)[NS][N / 2], AF af, const half *Wsw, int Ktot, int nt0, int kc0,
                                        int r, int nts = 1, int ntmax = 1 << 30, int kcmax = 1 << 30) {
    constexpr int NN = N / 8, NSTEP = (K / 8) * NN;
    const uint4 *W = reinterpret_cast<const uint4 *>(Wsw) + r;
    // n-tile nt0 + i * nts (clamped to ntmax - 1), k-chunk kc0 + kc (clamped to kcmax - 1: zero A columns)
    auto wadr = [&](int i) {
        return W + (min(nt0 + (i % NN) * nts, ntmax - 1) * (Ktot / 8) + min(kc0 + i / NN, kcmax - 1)) * 8;
    };
    uint4 b[PF], ax[NS];
#pragma unroll
    for (int i = 0; i < PF; i++) b[i] = ldg128(wadr(i));
#pragma unroll
    for (int i = 0; i < NSTEP; i++) {
        const int kc = i / NN, nt = i % NN;
        if (nt == 0)
#pragma unroll
            for (int s = 0; s < NS; s++) ax[s] = af(s, kc);
        const uint4 w = b[i % PF];
        if (i + PF < NSTEP) b[i % PF] = ldg128(wadr(i + PF));
#pragma unroll
        for (int s = 0; s < NS; s++) {
            mma884(acc[s] + 4 * nt, ax[s].x, ax[s].y, w.x, w.y);
            mma884(acc[s] + 4 * nt, ax[s].z, ax[s].w, w.z, w.w);
        }
    }
}
template <int NS, int N, int K>
__device__ __forceinline__ void rgemm(unsigned (&acc)[NS][N / 2], const unsigned (&a)[NS][K / 2], const half *Wsw,
                                      int Ktot, int nt0, int kc0, int r) {
    rgemm_f<NS, N, K>(acc, [&](int s, int kc) { return make_uint4(a[s][4 * kc], a[s][4 * kc + 1], a[s][4 * kc + 2], a[s][4 * kc + 3]); },
                      Wsw, Ktot, nt0, kc0, r);
}
template <int N, int K>
__device__ __forceinline__ void rgemm1(unsigned (&acc)[N / 2], const unsigned (&a)[K / 2], const half *Wsw, int Ktot,
                                       int kc0, int r) {
    rgemm_f<1, N, K>(reinterpret_cast<unsigned(&)[1][N / 2]>(acc),
                     [&](int, int kc) { return make_uint4(a[4 * kc], a[4 * kc + 1], a[4 * kc + 2], a[4 * kc + 3]); },
                     Wsw, Ktot, 0, kc0, r);
}
template <int N, int K>   // A = the window's shared-memory stash xs[k-chunk][token tk[s]]
__device__ __forceinline__ void rgemm_x(unsigned (&acc)[2][N / 2], const uint4 (*xs)[64], const int (&tk)[2],
                                        const half *Wsw, int Ktot, int nt0, int r) {
    rgemm_f<2, N, K>(acc, [&](int s, int kc) { return lds128(&xs[kc][tk[s]]); }, Wsw, Ktot, nt0, 0, r);
}

// One attention head of the window: O[s] = softmax(Q_h Q_h^T + pos_h) K_h for the thread's two tokens (the
// rows of K_h double as the values), Q_h / K_h projected from the block input in the stash xs.
template <int C>
__device__ __forceinline__ void rhead(const BlockParams &p, const uint4 (*xs)[64], const int (&tk)[2], int h, int lane,
                                      unsigned (&O)[2][16]) {
    const int hi = lane >> 4, r = (lane & 3) | (hi << 2);
    // logits L = Q Q^T + pos: tile (s, t, d) = queries of set s against the keys of set t held by
    // quadpair q ^ d (their rows arrive by shuffles); 64 keys per thread and set
    unsigned S[2][2][4][4];
    {
        unsigned qh[2][16];
        rbias<2, 32>(qh, nullptr);
        rgemm_x<32, C>(qh, xs, tk, p.Wq, C, 4 * h, r);
        const uint4 *P = reinterpret_cast<const uint4 *>(p.pos) + h * 512 + lane;
#pragma unroll
        for (int s = 0; s < 2; s++)
#pragma unroll
            for (int t = 0; t < 2; t++)
#pragma unroll
                for (int d = 0; d < 4; d++) {
                    const uint4 w = ldg128(P + ((s * 2 + t) * 4 + d) * 32);
                    S[s][t][d][0] = w.x; S[s][t][d][1] = w.y; S[s][t][d][2] = w.z; S[s][t][d][3] = w.w;
                }
        // key tile i = 4 t + d; the shuffles of the next tile are issued half a tile ahead
        unsigned kb[2][16];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const int t = i >> 2, d = i & 3;
#pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                if (i == 0 && ks == 0)
#pragma unroll
                    for (int j = 0; j < 16; j++) kb[0][j] = qh[0][j];
                if (ks < 4 && i < 7) {   // tile i + 1, words 4 ks .. 4 ks + 3
                    const int t1 = (i + 1) >> 2, d1 = (i + 1) & 3;
#pragma unroll
                    for (int j = 4 * ks; j < 4 * ks + 4; j++) kb[(i + 1) & 1][j] = d1 ? shfl_x(qh[t1][j], 4 * d1) : qh[t1][j];
                }
#pragma unroll
                for (int s = 0; s < 2; s++)
                    mma884(S[s][t][d], qh[s][2 * ks], qh[s][2 * ks + 1], kb[i & 1][2 * ks], kb[i & 1][2 * ks + 1]);
            }
        }
    }
    // softmax: exponent, fp16 row sum, MUFU.RCP, HMUL2
#pragma unroll
    for (int s = 0; s < 2; s++) {
        half2 a[2][4];
#pragma unroll
        for (int t = 0; t < 2; t++)
#pragma unroll
            for (int d = 0; d < 4; d++) {
#pragma unroll
                for (int k = 0; k < 4; k++) S[s][t][d][k] = fexp2x(S[s][t][d][k]);
                a[t][d] = __hadd2(__hadd2(H2(S[s][t][d][0]), H2(S[s][t][d][1])), __hadd2(H2(S[s][t][d][2]), H2(S[s][t][d][3])));
            }
        const half2 b = __hadd2(__hadd2(__hadd2(a[0][0], a[0][1]), __hadd2(a[0][2], a[0][3])),
                                __hadd2(__hadd2(a[1][0], a[1][1]), __hadd2(a[1][2], a[1][3])));
        float rs;   // MUFU.RCP
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rs) : "f"(__half2float(__hadd(__low2half(b), __high2half(b)))));
        const half2 rc = __float2half2_rn(rs);
#pragma unroll
        for (int t = 0; t < 2; t++)
#pragma unroll
            for (int d = 0; d < 4; d++)
#pragma unroll
                for (int k = 0; k < 4; k++) S[s][t][d][k] = U2(__hmul2(H2(S[s][t][d][k]), rc));
    }
    // values = keys: B (row-major) of k-step (t, d, g) is chunk (lane >> 4) of key row (lane & 3) + 4 g of
    // quadpair q ^ d; first swap chunks with lane ^ 16 so that every lane holds its chunk of both rows
    unsigned K0[2][8], K1[2][8];
    {
        unsigned kh[2][16];
        rbias<2, 32>(kh, nullptr);
        rgemm_x<32, C>(kh, xs, tk, p.Wk, C, 4 * h, r);
#pragma unroll
        for (int t = 0; t < 2; t++)
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    const unsigned own = hi ? kh[t][4 * nt + 2 + i] : kh[t][4 * nt + i];
                    const unsigned snd = hi ? kh[t][4 * nt + i] : kh[t][4 * nt + 2 + i];
                    const unsigned rcv = shfl_x(snd, 16);
                    K0[t][2 * nt + i] = hi ? rcv : own;
                    K1[t][2 * nt + i] = hi ? own : rcv;
                }
    }
#pragma unroll
    for (int s = 0; s < 2; s++) {
#pragma unroll
        for (int j = 0; j < 16; j++) O[s][j] = 0u;
        // k-step i = (t, d, g); the shuffles of the next k-step are issued during the current one
        auto kv = [&](int i, int j) {
            const int t = i >> 3, d = (i >> 1) & 3, g = i & 1;
            const unsigned v = g ? K1[t][j] : K0[t][j];
            return d ? shfl_x(v, 4 * d) : v;
        };
        unsigned b[2][8];
#pragma unroll
        for (int j = 0; j < 8; j++) b[0][j] = kv(0, j);
#pragma unroll
        for (int i = 0; i < 16; i++) {
            const int t = i >> 3, d = (i >> 1) & 3, g = i & 1;
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                if (i < 15) {
                    b[(i + 1) & 1][2 * nt] = kv(i + 1, 2 * nt);
                    b[(i + 1) & 1][2 * nt + 1] = kv(i + 1, 2 * nt + 1);
                }
                mma884rr(O[s] + 4 * nt, S[s][t][d][2 * g], S[s][t][d][2 * g + 1], b[i & 1][2 * nt], b[i & 1][2 * nt + 1]);
            }
        }
    }
}

// C = 32 or 64 (two heads of 32; the template also covers more heads). MODE 0: tokens from `in` (H, W, C); MODE 1 (C = 64): enc1 2x2 patch merge
// of T0 (2H, 2W, 32) by wp1 (swizzled 64 x 128) + bp1; MODE 2: decoder skip + up-projection of the parent
// token of `in` (H/2, W/2, CP) by the quadpair's subpixel weights wp1 (4, swizzled C x CP) + bp1 (4, C);
// MODE 3 (C = 32): enc0 embed of `in` (H, W, 48): wp1 (swizzled 64 x 48) + bp1, GELU, wp2 (swizzled 32 x 64)
// + bp2. Weights: Wq, Wk (64 x C), Wo (C x 64), W1 (4C x C), W2 (C x 4C), the window pool Wpool (CP x 4C,
// subpixel-major) swizzled, biases plain vectors, pos in the logit tile order (2 heads x 2 x 2 x 4 x 32
// lanes x 8). The block input / first residual stays in shared memory, the token rows of the attention
// and FFN products are read from there.
template <int C, int NH, int MODE>
__global__ void __launch_bounds__(rwin<C, NH>() * 32) rblock(const BlockParams p) {
    constexpr int FF = 4 * C, CP = Parent<C>::v, RW = rwin<C, NH>();
    const int lane = threadIdx.x & 31, wi = blockIdx.x * RW + (threadIdx.x >> 5);
    if (wi >= p.nwin) return;
    const int q = (lane >> 2) & 3, hi = lane >> 4, r = (lane & 3) | (hi << 2);
    const int oy = (wi / p.nx) * 8 - p.sy, ox = (wi % p.nx) * 8 - p.sx;
    // the block input stays in shared memory during the attention ([k-chunk][token]: conflict-free)
    __shared__ uint4 Xs[RW][C / 8][64];
    const uint4 (*xs)[64] = Xs[threadIdx.x >> 5];
    int gy[2], gx[2], tk[2];
#pragma unroll
    for (int s = 0; s < 2; s++) {
        tk[s] = rtok(lane, s);
        gy[s] = oy + (tk[s] >> 3);
        gx[s] = ox + (tk[s] & 7);
    }

    // ---------------------------------------------------------------- prologue: tokens -> x
    unsigned x[2][C / 2];
    const half *row[2];   // the token's input row (MODE 1: its first T0 subpixel row; MODE 2: the parent row)
#pragma unroll
    for (int s = 0; s < 2; s++) {
        const int ry = reflect_i(gy[s], p.H), rx = reflect_i(gx[s], p.W);
        row[s] = MODE == 1 ? p.in + ((size_t)(2 * ry) * (2 * p.W) + 2 * rx) * 32
               : MODE == 2 ? p.in + ((size_t)reflect_i(gy[s] >> 1, p.H >> 1) * (p.W >> 1) + reflect_i(gx[s] >> 1, p.W >> 1)) * CP
                           : p.in + ((size_t)ry * p.W + rx) * (MODE == 3 ? 48 : C);
    }
    auto grow = [&](int s, int kc) { return ldg128(row[s] + 8 * kc); };
    if (MODE == 0) {
#pragma unroll
        for (int s = 0; s < 2; s++) rload<C>(x[s], row[s]);
    } else if (MODE == 1) {   // k = subpixel * 32 + c
        rbias<2, C>(x, p.bp1);
        rgemm_f<2, C, 128>(x, [&](int s, int kc) {
            return ldg128(row[s] + ((kc >> 3) * 2 * p.W + ((kc >> 2) & 1)) * 32 + 8 * (kc & 3)); }, p.wp1, 128, 0, 0, r);
    } else if (MODE == 3) {
        rbias<2, C>(x, p.bp2);
#pragma unroll 1
        for (int ch = 0; ch < 2; ch++) {
            unsigned hc[2][16];
            rbias<2, 32>(hc, p.bp1 + 32 * ch);
            rgemm_f<2, 32, 48>(hc, grow, p.wp1, 48, 4 * ch, 0, r);
#pragma unroll
            for (int s = 0; s < 2; s++)
#pragma unroll
                for (int j = 0; j < 16; j++) hc[s][j] = gelu2x(hc[s][j]);
            rgemm<2, C, 32>(x, hc, p.wp2, 64, 0, 4 * ch, r);
        }
    } else if (MODE == 2) {
        rbias<2, C>(x, p.bp1 + q * C);
        rgemm_f<2, C, CP>(x, grow, p.wp1 + q * C * CP, CP, 0, 0, r);
        const half2 hs = __float2half2_rn(p.hs);
#pragma unroll
        for (int s = 0; s < 2; s++) {
            const half *sk = p.skip + ((size_t)reflect_i(gy[s], p.H) * p.W + reflect_i(gx[s], p.W)) * C;
#pragma unroll
            for (int v = 0; v < C / 8; v++) {
                const uint4 w = ldg128(sk + 8 * v);
                const unsigned sv[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
                for (int j = 0; j < 4; j++) x[s][4 * v + j] = U2(__hfma2(H2(sv[j]), hs, H2(x[s][4 * v + j])));
            }
        }
    }

#pragma unroll
    for (int s = 0; s < 2; s++)
#pragma unroll
        for (int v = 0; v < C / 8; v++) Xs[threadIdx.x >> 5][v][tk[s]] = make_uint4(x[s][4 * v], x[s][4 * v + 1], x[s][4 * v + 2], x[s][4 * v + 3]);
    __syncwarp();

    // ---------------------------------------------------------------- attention, one head at a time
    // the out projection follows both heads: head 0's output waits in shared memory, head 1's in registers
    __shared__ uint4 Os[RW][4 * (NH - 1)][64];
    unsigned O1[2][16];
#pragma unroll 1
    for (int h = 0; h < NH; h++) {
        unsigned O[2][16];
        rhead<C>(p, xs, tk, h, lane, O);
#pragma unroll
        for (int s = 0; s < 2; s++) {
            if (h < NH - 1)
#pragma unroll
                for (int v = 0; v < 4; v++) Os[threadIdx.x >> 5][4 * h + v][tk[s]] = make_uint4(O[s][4 * v], O[s][4 * v + 1], O[s][4 * v + 2], O[s][4 * v + 3]);
            else
#pragma unroll
                for (int j = 0; j < 16; j++) O1[s][j] = O[s][j];
        }
    }
    __syncwarp();
    unsigned y[2][C / 2];
    rbias<2, C>(y, p.bo);
    rgemm_x<C, 32 * (NH - 1)>(y, Os[threadIdx.x >> 5], tk, p.Wo, 32 * NH, 0, r);
    rgemm<2, C, 32>(y, O1, p.Wo, 32 * NH, 0, 4 * (NH - 1), r);
    const half2 a1 = __float2half2_rn(p.a1), a2 = __float2half2_rn(p.a2);
    // x1 = HFMA2(y, a1, x), back into the stash
#pragma unroll
    for (int s = 0; s < 2; s++)
#pragma unroll
        for (int v = 0; v < C / 8; v++) {
            const uint4 w = lds128(&xs[v][tk[s]]);
            const unsigned xv[4] = {w.x, w.y, w.z, w.w};
            unsigned o[4];
#pragma unroll
            for (int j = 0; j < 4; j++) o[j] = U2(__hfma2(H2(y[s][4 * v + j]), a1, H2(xv[j])));
            Xs[threadIdx.x >> 5][v][tk[s]] = make_uint4(o[0], o[1], o[2], o[3]);
        }
    __syncwarp();

    // ---------------------------------------------------------------- FFN in 32-wide hidden chunks
    rbias<2, C>(y, p.b2);
#pragma unroll 1
    for (int ch = 0; ch < FF / 32; ch++) {
        unsigned hc[2][16];
        rbias<2, 32>(hc, p.b1 + 32 * ch);
        rgemm_x<32, C>(hc, xs, tk, p.W1, C, 4 * ch, r);
#pragma unroll
        for (int s = 0; s < 2; s++)
#pragma unroll
            for (int j = 0; j < 16; j++) hc[s][j] = gelu2x(hc[s][j]);
        rgemm<2, C, 32>(y, hc, p.W2, FF, 0, 4 * ch, r);
    }
#pragma unroll
    for (int s = 0; s < 2; s++)
#pragma unroll
        for (int v = 0; v < C / 8; v++) {
            const uint4 w = lds128(&xs[v][tk[s]]);
            const unsigned xv[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (int j = 0; j < 4; j++) x[s][4 * v + j] = U2(__hfma2(H2(y[s][4 * v + j]), a2, H2(xv[j])));
            // the block output, for the scatter and the window pool
            Xs[threadIdx.x >> 5][v][tk[s]] = make_uint4(x[s][4 * v], x[s][4 * v + 1], x[s][4 * v + 2], x[s][4 * v + 3]);
        }

    // ---------------------------------------------------------------- epilogue: scatter, per-token work
    // the hkpn / kpn head x Wk^T (Wk: 3 or 4 rows of C) on the tensor cores, one n-tile
    float zf[2][4];
    if (p.e.mode != EPI_NONE && p.e.Wk) {
        const int no = p.e.mode == EPI_DFN ? 3 : 4;
        unsigned z[2][4] = {};
#pragma unroll
        for (int kc = 0; kc < C / 8; kc++) {
            const uint4 b = r < no ? ldg128(p.e.Wk + r * C + 8 * kc) : make_uint4(0, 0, 0, 0);
#pragma unroll
            for (int s = 0; s < 2; s++) {
                mma884(z[s], x[s][4 * kc], x[s][4 * kc + 1], b.x, b.y);
                mma884(z[s], x[s][4 * kc + 2], x[s][4 * kc + 3], b.z, b.w);
            }
        }
#pragma unroll
        for (int s = 0; s < 2; s++) {
            const float2 z01 = __half22float2(H2(z[s][0])), z23 = __half22float2(H2(z[s][1]));
            zf[s][0] = z01.x; zf[s][1] = z01.y; zf[s][2] = z23.x; zf[s][3] = z23.y;
        }
    }
    half D[2][3];
    bool tin[2];
    DfnIn din[2];
    BlendIn bin[2];
#pragma unroll
    for (int s = 0; s < 2; s++) {
        D[s][0] = D[s][1] = D[s][2] = __float2half(0.f);
        tin[s] = gy[s] >= 0 && gy[s] < p.H && gx[s] >= 0 && gx[s] < p.W;
        if (!tin[s] || p.e.mode == EPI_NONE) continue;
        if (p.e.mode == EPI_DFN) {
            dfn_load(p.e, (size_t)gy[s] * p.W + gx[s], din[s]);
        } else {
            half xr[C];
            memcpy(xr, x[s], sizeof(xr));
            blend_load(p.e, xr, gx[s], gy[s], p.H, p.W, bin[s]);
        }
    }
#pragma unroll
    for (int s = 0; s < 2; s++) {
        if (!tin[s] || p.e.mode == EPI_NONE) continue;
        half xr[C];
        memcpy(xr, x[s], sizeof(xr));
        if (p.e.mode == EPI_DFN) dfn_token<C>(p.e, xr, (size_t)gy[s] * p.W + gx[s], din[s], D[s], zf[s]);
        else blend_token<C>(p.e, xr, gx[s], gy[s], p.H, p.W, bin[s], p.e.Wk ? zf[s] : nullptr);
    }
    if (p.e.mode == EPI_DFN && p.e.DP) {   // hw.pool2x2: the 2x2 group is one lane of each quadpair
        const half qq = __float2half(0.25f);
#pragma unroll
        for (int s = 0; s < 2; s++) {
            half v[3];
#pragma unroll
            for (int o = 0; o < 3; o++) {
                const half m = __hmul(D[s][o], qq);
                const half s1 = __hadd(m, __shfl_xor_sync(0xffffffffu, m, 4));
                v[o] = __hadd(s1, __shfl_xor_sync(0xffffffffu, s1, 8));
            }
            const int py = gy[s] >> 1, px = gx[s] >> 1;
            if (q == 0 && py >= 0 && py < p.H / 2 && px >= 0 && px < p.W / 2)
#pragma unroll
                for (int o = 0; o < 3; o++) p.e.DP[((size_t)py * (p.W / 2) + px) * 3 + o] = h16(hmin65504(__half2float(v[o])));
        }
    }
    if (C > 32 && MODE != 3 && p.Wpool) {
        // window pool: 2x2 merge (k = subpixel * C + c) -> CP. The 2x2 group is one lane of each quadpair:
        // every quadpair multiplies its own token by its k-range of Wpool, the partial sums meet by shuffles.
        const int Hp = p.H >> 1, Wp = p.W >> 1;
        __syncwarp();
        constexpr int PS = CP <= 96 ? 2 : 1;   // row sets per pass
#pragma unroll
        for (int s0 = 0; s0 < 2; s0 += PS) {
            unsigned pa[PS][CP / 2];
            rbias<PS, CP>(pa, q == 0 ? p.bpool : nullptr);
            rgemm_f<PS, CP, C>(pa, [&](int s, int kc) { return lds128(&xs[kc][tk[s0 + s]]); }, p.Wpool, 4 * C, 0, q * (C / 8), r);
#pragma unroll
            for (int si = 0; si < PS; si++) {
                const int s = s0 + si;
#pragma unroll
                for (int j = 0; j < CP / 2; j++) {
                    const half2 v = __hadd2(H2(pa[si][j]), H2(shfl_x(pa[si][j], 4)));
                    pa[si][j] = U2(__hadd2(v, H2(shfl_x(U2(v), 8))));
                }
                const int py = gy[s] >> 1, px = gx[s] >> 1;   // quadpair q writes 16-byte chunks q, q + 4, ..
                if (py >= 0 && py < Hp && px >= 0 && px < Wp) {
                    uint4 *o = reinterpret_cast<uint4 *>(p.out_pool + ((size_t)py * Wp + px) * CP);
#pragma unroll
                    for (int v = 0; v < CP / 8; v += 4) {
                        unsigned w[4];
#pragma unroll
                        for (int j = 0; j < 4; j++) {   // chunk v + q, selected without dynamic indexing
                            unsigned c = pa[si][4 * v + j];
#pragma unroll
                            for (int k = 1; k < 4; k++) c = q == k ? pa[si][4 * (v + k) + j] : c;
                            w[j] = e4q2(c);
                        }
                        o[v + q] = make_uint4(w[0], w[1], w[2], w[3]);
                    }
                }
            }
        }
    }
    // scatter of the block output from the stash: consecutive lanes store consecutive 16-byte chunks of a
    // window row (whole sectors)
    if (p.out_pre || p.out_e4) {
        __syncwarp();
        constexpr int CT = C / 8;
#pragma unroll 1
        for (int f = lane; f < 64 * CT; f += 32) {
            const int t = f / CT, v = f % CT, y = oy + (t >> 3), xx = ox + (t & 7);
            if (y < 0 || y >= p.H || xx < 0 || xx >= p.W) continue;
            const uint4 val = lds128(&xs[v][t]);
            const size_t o = ((size_t)y * p.W + xx) * C + 8 * v;
            if (p.out_pre) *reinterpret_cast<uint4 *>(p.out_pre + o) = val;
            if (p.out_e4) *reinterpret_cast<uint4 *>(p.out_e4 + o) = make_uint4(e4q2(val.x), e4q2(val.y), e4q2(val.z), e4q2(val.w));
        }
    }
}
#ifndef RR2_CUBIN

template <int C, int NH, int MODE>
static void rlaunch(const BlockParams &p, int nwin) {
    constexpr int RW = rwin<C, NH>();
    rblock<C, NH, MODE><<<(nwin + RW - 1) / RW, RW * 32, 0, c10::cuda::getCurrentCUDAStream()>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
#endif   // !RR2_CUBIN

// ----------------------------------------------------------------------------- multi-warp blocks (C >= 96)
// The deep stages: one CTA per window, one warp per head. Warp h runs head h of the
// attention (rhead, all 64 tokens); the token-row products (out projection, FFN, window pool) are split
// between the warps by n-tiles (8 output columns: n-tile j to warp j % NH), the FFN hidden layer goes
// through shared memory in blocks of 32 (C = 160: 16) columns per warp (MSmem, rr2_params.h). Stash layout as
// in rblock: [16-byte chunk][token].
template <int NS, int NTL>   // strided bias tiles nt0 + i * nts (clamped to ntmax - 1) as the initial accumulator
__device__ __forceinline__ void mbias(unsigned (&acc)[NS][4 * NTL], const half *b, int nt0, int nts, int ntmax) {
#pragma unroll
    for (int i = 0; i < NTL; i++) {
        const uint4 w = b ? ldg128(reinterpret_cast<const uint4 *>(b) + min(nt0 + i * nts, ntmax - 1)) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int s = 0; s < NS; s++) {
            acc[s][4 * i] = w.x; acc[s][4 * i + 1] = w.y; acc[s][4 * i + 2] = w.z; acc[s][4 * i + 3] = w.w;
        }
    }
}

template <int C, int NH, int MODE>
__global__ void __launch_bounds__(NH * 32) mblock(const BlockParams p) {
    constexpr int FF = 4 * C, CP = Parent<C>::v, NTC = C / 8, NPW = (NTC + NH - 1) / NH, NTP = CP / 8,
                  NPP = (NTP + NH - 1) / NH, UW = MSmem<C, NH>::UW, NHB = (FF / (8 * UW) + NH - 1) / NH,
                  NPH = 4 / UW, HPP = NH / NPH;   // head-output phases, heads per phase
    extern __shared__ __align__(16) uint4 msm[];
    uint4 (*xs)[64] = reinterpret_cast<uint4 (*)[64]>(msm);
    uint4 (*us)[64] = reinterpret_cast<uint4 (*)[64]>(msm + MSmem<C, NH>::X);
    half *Dsm = reinterpret_cast<half *>(msm + MSmem<C, NH>::X + MSmem<C, NH>::U);
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, wi = blockIdx.x;
    const int q = (lane >> 2) & 3, r = (lane & 3) | ((lane >> 4) << 2);
    const int oy = (wi / p.nx) * 8 - p.sy, ox = (wi % p.nx) * 8 - p.sx;
    int gy[2], gx[2], tk[2];
#pragma unroll
    for (int s = 0; s < 2; s++) {
        tk[s] = rtok(lane, s);
        gy[s] = oy + (tk[s] >> 3);
        gx[s] = ox + (tk[s] & 7);
    }
    auto xsA = [&](int s, int kc) { return lds128(&xs[kc][tk[s]]); };
    auto usA = [&](int s, int kc) { return lds128(&us[kc][tk[s]]); };

    // ---------------------------------------------------------------- prologue: tokens -> stash
    if (MODE == 0) {
        for (int i = tid; i < 64 * NTC; i += NH * 32) {
            const int t = i / NTC, v = i % NTC;
            const int ry = reflect_i(oy + (t >> 3), p.H), rx = reflect_i(ox + (t & 7), p.W);
            xs[v][t] = ldg128(p.in + ((size_t)ry * p.W + rx) * C + 8 * v);
        }
    } else {   // MODE 2: skip + up-projection of the parent token by the quadpair's subpixel rows
        const half *prow[2];
#pragma unroll
        for (int s = 0; s < 2; s++)
            prow[s] = p.in + ((size_t)reflect_i(gy[s] >> 1, p.H >> 1) * (p.W >> 1) + reflect_i(gx[s] >> 1, p.W >> 1)) * CP;
        unsigned u[2][4 * NPW];
        mbias<2, NPW>(u, p.bp1 + q * C, w, NH, NTC);
        rgemm_f<2, 8 * NPW, CP>(u, [&](int s, int kc) { return ldg128(prow[s] + 8 * kc); }, p.wp1 + q * C * CP, CP, w, 0, r,
                                NH, NTC);
        const half2 hs = __float2half2_rn(p.hs);
#pragma unroll
        for (int s = 0; s < 2; s++) {
            const half *sk = p.skip + ((size_t)reflect_i(gy[s], p.H) * p.W + reflect_i(gx[s], p.W)) * C;
#pragma unroll
            for (int i = 0; i < NPW; i++) {
                const int j = w + i * NH;
                if (j >= NTC) break;
                const uint4 v = ldg128(sk + 8 * j);
                xs[j][tk[s]] = make_uint4(U2(__hfma2(H2(v.x), hs, H2(u[s][4 * i]))), U2(__hfma2(H2(v.y), hs, H2(u[s][4 * i + 1]))),
                                          U2(__hfma2(H2(v.z), hs, H2(u[s][4 * i + 2]))), U2(__hfma2(H2(v.w), hs, H2(u[s][4 * i + 3]))));
            }
        }
    }
    __syncthreads();

    // ---------------------------------------------------------------- attention: warp w = head w
    // residual into the warp's n-tiles of the stash: x += a * acc
    auto resid = [&](unsigned (&acc)[2][4 * NPW], half2 a) {
#pragma unroll
        for (int s = 0; s < 2; s++)
#pragma unroll
            for (int i = 0; i < NPW; i++) {
                const int j = w + i * NH;
                if (j >= NTC) break;
                const uint4 v = lds128(&xs[j][tk[s]]);
                xs[j][tk[s]] = make_uint4(U2(__hfma2(H2(acc[s][4 * i]), a, H2(v.x))), U2(__hfma2(H2(acc[s][4 * i + 1]), a, H2(v.y))),
                                          U2(__hfma2(H2(acc[s][4 * i + 2]), a, H2(v.z))), U2(__hfma2(H2(acc[s][4 * i + 3]), a, H2(v.w))));
            }
    };
    {   // head outputs through us (NPH phases of HPP heads), out projection, x1 = HFMA2(y, a1, x)
        unsigned O[2][16];
        rhead<C>(p, xs, tk, w, lane, O);
        unsigned y[2][4 * NPW];
        mbias<2, NPW>(y, p.bo, w, NH, NTC);
#pragma unroll
        for (int ph = 0; ph < NPH; ph++) {
            if (w / HPP == ph)
#pragma unroll
                for (int s = 0; s < 2; s++)
#pragma unroll
                    for (int v = 0; v < 4; v++)
                        us[4 * (w % HPP) + v][tk[s]] = make_uint4(O[s][4 * v], O[s][4 * v + 1], O[s][4 * v + 2], O[s][4 * v + 3]);
            __syncthreads();
            rgemm_f<2, 8 * NPW, 32 * HPP>(y, usA, p.Wo, 32 * NH, w, 4 * HPP * ph, r, NH, NTC);
            if (ph + 1 < NPH) __syncthreads();
        }
        resid(y, __float2half2_rn(p.a1));
    }
    __syncthreads();

    // ---------------------------------------------------------------- FFN: hidden blocks of 8 UW NH columns
    {
        unsigned f[2][4 * NPW];
        mbias<2, NPW>(f, p.b2, w, NH, NTC);
#pragma unroll 1
        for (int hb = 0; hb < NHB; hb++) {
            const int ch = hb * NH + w;   // the warp's hidden chunk of 8 UW columns (zero beyond the hidden layer)
            unsigned hc[2][4 * UW];
            if (ch < FF / (8 * UW)) {
                rbias<2, 8 * UW>(hc, p.b1 + 8 * UW * ch);
                rgemm_f<2, 8 * UW, C>(hc, xsA, p.W1, C, UW * ch, 0, r);
#pragma unroll
                for (int s = 0; s < 2; s++)
#pragma unroll
                    for (int j = 0; j < 4 * UW; j++) hc[s][j] = gelu2x(hc[s][j]);
            } else {
                rbias<2, 8 * UW>(hc, nullptr);
            }
#pragma unroll
            for (int s = 0; s < 2; s++)
#pragma unroll
                for (int v = 0; v < UW; v++) us[UW * w + v][tk[s]] = make_uint4(hc[s][4 * v], hc[s][4 * v + 1], hc[s][4 * v + 2], hc[s][4 * v + 3]);
            __syncthreads();
            rgemm_f<2, 8 * NPW, 8 * UW * NH>(f, usA, p.W2, FF, w, UW * NH * hb, r, NH, NTC, FF / 8);
            __syncthreads();
        }
        resid(f, __float2half2_rn(p.a2));
    }
    __syncthreads();

    // ---------------------------------------------------------------- epilogue: scatter, per-token work, pools
    for (int i = tid; i < 64 * NTC; i += NH * 32) {
        const int t = i / NTC, v = i % NTC, y = oy + (t >> 3), x = ox + (t & 7);
        if (y < 0 || y >= p.H || x < 0 || x >= p.W) continue;
        const uint4 val = lds128(&xs[v][t]);
        const size_t o = ((size_t)y * p.W + x) * C + 8 * v;
        if (p.out_pre) *reinterpret_cast<uint4 *>(p.out_pre + o) = val;
        if (p.out_e4) *reinterpret_cast<uint4 *>(p.out_e4 + o) = make_uint4(e4q2(val.x), e4q2(val.y), e4q2(val.z), e4q2(val.w));
    }
    if (p.e.mode != EPI_NONE) {
        if (tid < 64) {   // one thread per token (the fp32 small head)
            const int y = oy + (tid >> 3), x = ox + (tid & 7);
            if (y >= 0 && y < p.H && x >= 0 && x < p.W) {
                half xr[C];
#pragma unroll
                for (int v = 0; v < NTC; v++) {
                    const uint4 val = lds128(&xs[v][tid]);
                    memcpy(xr + 8 * v, &val, 16);
                }
                const size_t i = (size_t)y * p.W + x;
                if (p.e.mode == EPI_DFN) {
                    DfnIn in;
                    dfn_load(p.e, i, in);
                    dfn_token<C>(p.e, xr, i, in, Dsm + 4 * tid);
                } else {
                    BlendIn in;
                    blend_load(p.e, xr, x, y, p.H, p.W, in);
                    blend_token<C>(p.e, xr, x, y, p.H, p.W, in);
                }
            }
        }
        if (p.e.mode == EPI_DFN && p.e.DP) {   // hw.pool2x2 over the 4x4 quads of the window
            __syncthreads();
            if (tid < 16) {
                const int y = (oy >> 1) + (tid >> 2), x = (ox >> 1) + (tid & 3);
                if (y >= 0 && y < p.H / 2 && x >= 0 && x < p.W / 2) {
                    const int t = 16 * (tid >> 2) + 2 * (tid & 3);
                    const half qq = h16(0.25f);
                    for (int o = 0; o < 3; o++) {
                        const half *d = Dsm + o;
                        const half sm = __hadd(__hadd(__hmul(d[t * 4], qq), __hmul(d[(t + 1) * 4], qq)),
                                               __hadd(__hmul(d[(t + 8) * 4], qq), __hmul(d[(t + 9) * 4], qq)));
                        p.e.DP[((size_t)y * (p.W / 2) + x) * 3 + o] = h16(hmin65504(__half2float(sm)));
                    }
                }
            }
        }
    }
    if (p.Wpool) {   // window pool: split-K over the quadpairs (rblock), n-tiles over the warps
        unsigned pa[2][4 * NPP];
        mbias<2, NPP>(pa, q == 0 ? p.bpool : nullptr, w, NH, NTP);
        rgemm_f<2, 8 * NPP, C>(pa, xsA, p.Wpool, 4 * C, w, q * (C / 8), r, NH, NTP);
        const int Hp = p.H >> 1, Wp = p.W >> 1;
#pragma unroll
        for (int s = 0; s < 2; s++) {
#pragma unroll
            for (int j = 0; j < 4 * NPP; j++) {
                const half2 v = __hadd2(H2(pa[s][j]), H2(shfl_x(pa[s][j], 4)));
                pa[s][j] = U2(__hadd2(v, H2(shfl_x(U2(v), 8))));
            }
            const int py = gy[s] >> 1, px = gx[s] >> 1;
            if (py >= 0 && py < Hp && px >= 0 && px < Wp)
#pragma unroll
                for (int i = 0; i < NPP; i++) {
                    const int j = w + i * NH;
                    if (j < NTP && (i & 3) == q)
                        reinterpret_cast<uint4 *>(p.out_pool + ((size_t)py * Wp + px) * CP)[j] =
                            make_uint4(e4q2(pa[s][4 * i]), e4q2(pa[s][4 * i + 1]), e4q2(pa[s][4 * i + 2]), e4q2(pa[s][4 * i + 3]));
                }
        }
    }
}

#ifndef RR2_CUBIN
template <int C, int NH, int MODE>
static void mlaunch(const BlockParams &p, int nwin) {
    mblock<C, NH, MODE><<<nwin, NH * 32, MSmem<C, NH>::bytes, c10::cuda::getCurrentCUDAStream()>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static const half *cp(const torch::Tensor &t) {
    if (!t.numel()) return nullptr;
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kHalf && t.is_contiguous(), "expected a contiguous cuda half tensor");
    return reinterpret_cast<const half *>(t.data_ptr<at::Half>());
}
static half *mp(const torch::Tensor &t) { return const_cast<half *>(cp(t)); }
static const float *cpf(const torch::Tensor &t) {
    if (!t.numel()) return nullptr;
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kFloat && t.is_contiguous(), "expected a contiguous cuda float tensor");
    return t.data_ptr<float>();
}
static float *mpf(const torch::Tensor &t) { return const_cast<float *>(cpf(t)); }

// w: Wq, Wk, pos, Wo, bo, W1, b1, W2, b2;  pro: wp1, bp1, wp2, bp2;  out: pre, e4, pool
void block_fwd(int64_t mode, int64_t C, torch::Tensor in, torch::Tensor skip, std::vector<torch::Tensor> pro,
               std::vector<torch::Tensor> w, torch::Tensor Wpool, torch::Tensor bpool, std::vector<torch::Tensor> out,
               int64_t H, int64_t W, int64_t sx, int64_t sy, double a1, double a2, double hs, int64_t epi,
               std::vector<torch::Tensor> et, std::vector<double> ef) {
    TORCH_CHECK(pro.size() == 4 && w.size() == 9 && out.size() == 3, "bad argument lists");
    BlockParams p = {};
    // epilogue: et = Wk, Dp, Dsk, D, DP, tanh16, ex216, tanhrho, aux4, a12, tap (empty: unused); ef = b0-b3, scale
    EpiParams &e = p.e;
    e.mode = epi;
    if (epi != EPI_NONE) {
        TORCH_CHECK(et.size() == 11 && ef.size() == 5, "bad epilogue arguments");
        e.Wk = cp(et[0]); e.Dp = cp(et[1]); e.Dsk = cp(et[2]); e.D = mp(et[3]); e.DP = mp(et[4]);
        e.tanh16 = cpf(et[5]); e.ex216 = cpf(et[6]); e.tanhrho = cpf(et[7]);
        e.aux4 = mpf(et[8]); e.a12 = mpf(et[9]); e.tap = mp(et[10]);
        for (int j = 0; j < 4; j++) e.b[j] = ef[j];
        e.scale = ef[4];
    }
    p.in = cp(in); p.skip = cp(skip);
    p.wp1 = cp(pro[0]); p.bp1 = cp(pro[1]); p.wp2 = cp(pro[2]); p.bp2 = cp(pro[3]);
    p.Wq = cp(w[0]); p.Wk = cp(w[1]); p.pos = cp(w[2]); p.Wo = cp(w[3]); p.bo = cp(w[4]);
    p.W1 = cp(w[5]); p.b1 = cp(w[6]); p.W2 = cp(w[7]); p.b2 = cp(w[8]);
    p.Wpool = cp(Wpool); p.bpool = cp(bpool);
    p.out_pre = mp(out[0]); p.out_e4 = mp(out[1]); p.out_pool = mp(out[2]);
    p.H = H; p.W = W; p.sx = sx; p.sy = sy;
    p.nx = (W + sx + 7) / 8;
    const int ny = (H + sy + 7) / 8;
    p.a1 = a1; p.a2 = a2; p.hs = hs;
    const int nwin = ny * p.nx;
    p.nwin = nwin;
    // register blocks: rblock (one warp per window) for C <= 64, mblock (one warp per head) above
    switch (C) {
        case 32:
            switch (mode) {
                case 0: rlaunch<32, 2, 0>(p, nwin); break;
                case 2: rlaunch<32, 2, 2>(p, nwin); break;
                case 3: rlaunch<32, 2, 3>(p, nwin); break;
                default: TORCH_CHECK(false, "bad mode for C = 32");
            }
            break;
        case 64:
            switch (mode) {
                case 0: rlaunch<64, 2, 0>(p, nwin); break;
                case 1: rlaunch<64, 2, 1>(p, nwin); break;
                case 2: rlaunch<64, 2, 2>(p, nwin); break;
                default: TORCH_CHECK(false, "bad mode for C = 64");
            }
            break;
        case 96:
        case 128:
        case 160:
            TORCH_CHECK(mode == 0 || mode == 2, "bad mode for C >= 96");
            if (C == 96) mode ? mlaunch<96, 4, 2>(p, nwin) : mlaunch<96, 4, 0>(p, nwin);
            else if (C == 128) mode ? mlaunch<128, 4, 2>(p, nwin) : mlaunch<128, 4, 0>(p, nwin);
            else mode ? mlaunch<160, 8, 2>(p, nwin) : mlaunch<160, 8, 0>(p, nwin);
            break;
        default: TORCH_CHECK(false, "unsupported channel count");
    }
}
#endif   // !RR2_CUBIN

// ----------------------------------------------------------------------------- exposure
// rr2.exposure on the device: the frame state [k, k_prev, MUFU.RCP(k), d] stays in device memory
// (no host synchronisation per frame). 16x16 block sums of the luminance, accumulated as fixed point.
__global__ void exposure_sum_kernel(const float *colour, int ld, int H, int W, double *acc) {
    __shared__ float red[256];
    const int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y, t = threadIdx.y * 16 + threadIdx.x;
    float L = 0.f;
    if (x < W && y < H) {
        const float *c = colour + ((size_t)y * W + x) * ld;
        L = fminf(fmaxf(0.25f * c[0] + 0.5f * c[1] + 0.25f * c[2], 0.f), 1e4f);
    }
    red[t] = L;
    __syncthreads();
    for (int n = 128; n > 0; n >>= 1) {
        if (t < n) red[t] += red[t + n];
        __syncthreads();
    }
    if (t == 0) atomicAdd(acc, floor((double)red[0] * (4294967296.0 / 1e4)));
}

__global__ void exposure_state_kernel(const double *acc, int H, int W, const float *prev, int reset, float *st) {
    const double mean = *acc / ((4294967296.0 / 1e4) * H * W);
    float k = __half2float(__float2half_rz(0.23547089f / fmaxf((float)mean, 0.005f)));
    k = k != 0.f ? k : 1.f;
    const float kp = (reset || !prev) ? 1.f : prev[0];
    const float e8 = 9.99999993922529029e-09f;
    const float ratio = fmaxf(k, e8) * mufu_rcp(fmaxf(kp, e8));
    st[0] = k;
    st[1] = kp;
    st[2] = mufu_rcp(k);
    st[3] = reset ? 0.f : fminf(fmaxf(mufu_lg2(ratio), -6.f), 6.f) * 0.16666667163372039795f;
}

// ----------------------------------------------------------------------------- enc0 features
// Bilinear fetch of a Tex (rr2_params.h) the way the texture unit filters (rr2.tex_bilinear): normalised
// coordinates, clamp addressing, the texel coordinate u w - 0.5 in 8-bit fixed point (half up), integer
// weights with the rounded corner product; the weighted sum of the texels of non-zero weight in fp32,
// rounded to fp16 for fp16 texels.
template <int FMT>
__device__ __forceinline__ float4 tex_texel(const Tex &t, int x, int y) {
    const int i = y * t.w + x;   // 32-bit texel index (images below 2^31 texels)
    if (FMT == TEX_F4) return __ldg(reinterpret_cast<const float4 *>(t.p) + i);
    if (FMT == TEX_H4) {
        const uint2 v = __ldg(reinterpret_cast<const uint2 *>(t.p) + i);
        const float2 a = __half22float2(H2(v.x)), b = __half22float2(H2(v.y));
        return make_float4(a.x, a.y, b.x, b.y);
    }
    const float2 a = __half22float2(H2(__ldg(reinterpret_cast<const unsigned *>(t.p) + i)));
    return make_float4(a.x, a.y, 0.f, 0.f);
}
// texels a (x0, y0), b (x1, y0), c (x0, y1), d (x1, y1) weighted with the 8-bit fractions A (x), B (y)
template <int FMT>
__device__ __forceinline__ float4 tex_blend(float4 a, float4 b, float4 c, float4 d, int A, int B) {
    const int w11 = (A * B + 128) >> 8;
    const float f00 = 256 - A - B + w11, f01 = A - w11, f10 = B - w11, f11 = w11;
    float4 r = make_float4((a.x * f00 + b.x * f01 + c.x * f10 + d.x * f11) * (1.f / 256.f),
                           (a.y * f00 + b.y * f01 + c.y * f10 + d.y * f11) * (1.f / 256.f),
                           (a.z * f00 + b.z * f01 + c.z * f10 + d.z * f11) * (1.f / 256.f),
                           (a.w * f00 + b.w * f01 + c.w * f10 + d.w * f11) * (1.f / 256.f));
    if (FMT != TEX_F4)
        r = make_float4(tf(h16(r.x)), tf(h16(r.y)), tf(h16(r.z)), tf(h16(r.w)));
    return r;
}
// u w - 0.5 in 8-bit fixed point, half up: texel index q >> 8, fraction q & 255
__device__ __forceinline__ int tex_fix(float u, int w) { return (int)floorf(fmaf(u, w * 256.f, -127.5f)); }
template <int FMT>
__device__ __forceinline__ float4 tex_bl(const Tex &t, float u, float v) {
    const int qx = tex_fix(u, t.w), qy = tex_fix(v, t.h);
    const int ix = qx >> 8, iy = qy >> 8, A = qx & 255, B = qy & 255;
    const int x0 = min(max(ix, 0), t.w - 1), x1 = min(max(ix + 1, 0), t.w - 1);
    const int y0 = min(max(iy, 0), t.h - 1), y1 = min(max(iy + 1, 0), t.h - 1);
    // texels of zero weight are not read
    const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
    return tex_blend<FMT>(tex_texel<FMT>(t, x0, y0), A ? tex_texel<FMT>(t, x1, y0) : z, B ? tex_texel<FMT>(t, x0, y1) : z,
                          A && B ? tex_texel<FMT>(t, x1, y1) : z, A, B);
}

// (Enc0Params: rr2_params.h)

// block (32, 4): a warp is 32 pixels of a row (W is a multiple of 32)
__global__ void enc0_kernel(const Enc0Params p) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y >= p.H) return;
    __shared__ __align__(16) char stage[4][32 * 96];
    char *stg = stage[threadIdx.y];
    const int lane = threadIdx.x;
    const int H = p.H, W = p.W;
    const size_t i = (size_t)y * W + x;
    const float k = p.st[0], kprev = p.st[1], dlt = p.st[3];
    // the inputs are (H0, W0): the padded frame replicates their last row / column
    auto src = [&](int yy, int xx) { return (size_t)min(yy, p.H0 - 1) * p.W0 + min(xx, p.W0 - 1); };
    const size_t si = src(y, x);
    const float *depth = p.in[1], *mv = p.in[2];
    const int ldd = p.ld[1], ldm = p.ld[2];
    // dilated MVs: min / max depth of the 3x3 neighbourhood in the kernel's scan order
    float bn = depth[si * ldd], bf = bn;
    size_t jn = si, jf = si;
    const int D[8][2] = {{-1, -1}, {0, -1}, {-1, 0}, {1, -1}, {-1, 1}, {1, 0}, {1, 1}, {0, 1}};
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const int y2 = min(max(y + D[j][0], 0), H - 1), x2 = min(max(x + D[j][1], 0), W - 1);
        const size_t j2 = src(y2, x2);
        const float d = depth[j2 * ldd];
        if (d < bn) { bn = d; jn = j2; }
        if (d > bf) { bf = d; jf = j2; }
    }
    const float2 mc = make_float2(mv[si * ldm], mv[si * ldm + 1]);
    const float2 mn = make_float2(mv[jn * ldm], mv[jn * ldm + 1]);
    const float2 mf = make_float2(mv[jf * ldm], mv[jf * ldm + 1]);
    {
        const half2 n2 = __halves2half2(h16(mn.x * 1.5f), h16(mn.y * 1.5f)), c2 = __halves2half2(h16(mc.x * 1.5f), h16(mc.y * 1.5f));
        reinterpret_cast<uint2 *>(p.mv_now)[i] = make_uint2(U2(n2), U2(c2));
        reinterpret_cast<half2 *>(p.arr9)[i] = c2;
        reinterpret_cast<half2 *>(p.arr10)[i] = __halves2half2(h16(mf.x * 1.5f), h16(mf.y * 1.5f));
    }

    float F[43];
#pragma unroll
    for (int c = 0; c < 43; c++) F[c] = 0.f;
    float col[3];
    {
        half ck[3];
        for (int c = 0; c < 3; c++) {
            col[c] = p.in[0][si * p.ld[0] + c];
            ck[c] = h16(k * col[c]);
            F[c] = lc_of(fminf(nan0(k * col[c]), 65504.f));
        }
        wstore<6>(p.colk + (i - lane) * 3, ck, stg, lane);
    }
    const float tx = (x + 0.5f) - p.jcx, ty = (y + 0.5f) - p.jcy;
    const float2 MV[3] = {mn, mc, mf};   // near, centre, far
    const float rkp = mufu_rcp(kprev);
    auto hist_feature = [&](const Tex &T, float u, float v, bool out, float *o) {
        const float4 f = tex_bl<TEX_F4>(T, u, v);
        const float t[3] = {f.x, f.y, f.z};
        for (int c = 0; c < 3; c++) {
            float a = t[c] * 2.4500000476837158203f;
            a = (a > 1e-4f || isnan(a)) ? fminf(a, 3.f) : LC_MIN;
            const float lin = (mufu_ex2(a * LC_I1 * LC_I2) - 1.f) * LC_I3 * rkp;
            const float L = lc_of(k * (out ? col[c] : lin)) * -0.43359375f;
            o[c] = fminf(nan0(L), 1024.f);
        }
    };
    auto base = [&](float2 m, float &bx, float &by) {
        bx = fmaf(tx, 1.5f, m.x * 1.5f);
        by = fmaf(ty, 1.5f, m.y * 1.5f);
    };
    auto outside = [&](float bx, float by) {
        const bool ok = (bx >= 0.f || isnan(bx)) && (by >= 0.f || isnan(by)) && !(bx > 1.5f * W);
        return !ok || by > 1.5f * H || p.reset;
    };
    const int PS[4] = {3, 6, 12, 35}, PM[4] = {0, 1, 2, 1};   // pyramid copies: near, centre, far, centre
    for (int j = 0; j < 4; j++) {
        float bx, by;
        base(MV[PM[j]], bx, by);
        hist_feature(p.pyr2, bx * p.iox, by * p.ioy, outside(bx, by), F + PS[j]);
    }
    {
        float bx, by;
        base(mc, bx, by);
        const float u3 = bx * p.iox * (float)(p.OW / 2) * p.ipx, v3 = by * p.ioy * (float)(p.OH / 2) * p.ipy;
        hist_feature(p.pyr3, u3, v3, outside(bx, by), F + 9);
    }
    for (int c = 0; c < 3; c++) {
        F[15 + c] = fminf(nan0(p.in[5][si * p.ld[5] + c]), 2.f);
        F[18 + c] = fminf(nan0(p.in[6][si * p.ld[6] + c]), 2.f);
        F[21 + c] = fminf(nan0(p.in[3][si * p.ld[3] + c]), 2.f);
    }
    F[24] = fminf(nan0(p.in[4][si * p.ld[4]]), 2.f);
    if (!p.reset) {
        const float s23 = 0.666666686534881591796875f;
        for (int j = 0; j < 2; j++) {   // MV-history features 25 (near) / 38 (centre)
            const float2 m = j ? mc : mn;
            const float t84 = m.x * 1.5f * s23, t85 = m.y * 1.5f * s23;
            const float uh = ((tx + p.jpx) + t84) * p.iix, vh = ((ty + p.jpy) + t85) * p.iiy;
            const float4 f = tex_bl<TEX_H4>(p.hmv, uh, vh);
            const float mh[4] = {f.x, f.y, f.z, f.w};
            auto dcomp = [&](float h, float t) {
                float d = fmaf(-h, s23, t);
                d = (d > -1000.f || isnan(d)) ? fminf(d, 1000.f) : -1000.f;
                return d * 5.3836822509765625f;
            };
            const float dx = dcomp(mh[2 * j], t84), dy = dcomp(mh[2 * j + 1], t85);
            const float r = fmaf(dx, dx, dy * dy);
            const float sq = r > 0.f ? mufu_sqrt(r) : 0.f;
            F[j ? 38 : 25] = fminf(mufu_lg2(sq + 1.f) * 0.69314718246459960938f * 0.13124117255210876f, 1000.f);
        }
        for (int j = 0; j < 2; j++) {   // aux copies 26-29 (near) / 39-42 (centre)
            float bx, by;
            base(j ? mc : mn, bx, by);
            const float4 f = tex_bl<TEX_F4>(p.aux4, fmaf(bx, p.iox, p.ja), fmaf(by, p.ioy, p.jb));
            const float a[4] = {f.x, f.y, f.z, f.w};
            for (int c = 0; c < 4; c++) F[(j ? 39 : 26) + c] = a[c] * -0.21984863281250f;
        }
    }
    F[34] = dlt;
    // stochastic rounding to fp16 with 3 mantissa bits
    const unsigned nz = (unsigned)p.noise[(y & 15) * 16 + (x & 15)] >> 9;
    __align__(16) half out[48];
#pragma unroll
    for (int c = 0; c < 48; c++) {
        if (c >= 43) { out[c] = __float2half(0.f); continue; }
        const half h = h16(F[c]);
        const unsigned short e = __half_as_ushort(h) & 0xFC00;
        half yv = __hadd(h, __ushort_as_half((unsigned short)(e | nz)));
        yv = __hsub(yv, __ushort_as_half(e));
        out[c] = __ushort_as_half(__half_as_ushort(yv) & 0xFF80);
    }
    wstore<96>(p.F + (i - lane) * 48, out, stg, lane);
}

// ----------------------------------------------------------------------------- post
// (PostParams: rr2_params.h)

// 5-tap Catmull-Rom history fetch (corners dropped) with bilinear taps, weights from the LUT
struct HistSrc { Tex hist; const float *lut; float inv_ow, inv_oh; int OW, OH; };
__device__ __forceinline__ void bicubic5(const HistSrc &p, float px, float py, float *o) {
    auto axis = [&](float q, float &c, float4 &l) {
        c = floorf(q - 0.5f) + 0.5f;
        const int idx = min((int)truncf(fminf(fmaxf(q - c, 0.f), 1.f) * 512.f + 0.5f), 512);
        l = __ldg(reinterpret_cast<const float4 *>(p.lut) + idx);
    };
    float cx, cy;
    float4 lx, ly;
    axis(px, cx, lx);
    axis(py, cy, ly);
    const float w_ym = lx.y * ly.x, w_xm = lx.x * ly.y, w_c = lx.y * ly.y, w_yp = lx.y * ly.z, w_xp = lx.z * ly.y;
    // The taps (xc, ym), (xm, yc), (xc, yc), (xc, yp), (xp, yc) as bilinear fetches (tex_bl) from their common
    // footprint of 12 texels: xm, xp, ym, yp sit on the texel centres i - 1, i + 2, j - 1, j + 2 (fraction 0
    // in tex_fix), xc, yc share the fractions A, B.
    const int i = (int)(cx - 0.5f), j = (int)(cy - 0.5f);
    const int qx = tex_fix((cx + lx.w) * p.inv_ow, p.OW), qy = tex_fix((cy + ly.w) * p.inv_oh, p.OH);
    const int ax = qx >> 8, A = qx & 255, ay = qy >> 8, B = qy & 255;
    // clamped footprint columns i - 1, ax, ax + 1, i + 2 and row offsets j - 1, ay, ay + 1, j + 2; every
    // texel is read (a zero weight leaves the sum unchanged)
    auto cl = [](int v, int n) { return min(max(v, 0), n - 1); };
    const int c0 = cl(i - 1, p.OW), c1 = cl(ax, p.OW), c2 = cl(ax + 1, p.OW), c3 = cl(i + 2, p.OW);
    const int r0 = cl(j - 1, p.OH) * p.OW, r1 = cl(ay, p.OH) * p.OW, r2 = cl(ay + 1, p.OH) * p.OW,
              r3 = cl(j + 2, p.OH) * p.OW;
    const uint2 *hp = reinterpret_cast<const uint2 *>(p.hist.p);
    auto T = [&](int o) {
        const uint2 v = __ldg(hp + o);
        const float2 a = __half22float2(H2(v.x)), b = __half22float2(H2(v.y));
        return make_float4(a.x, a.y, b.x, b.y);
    };
    // the texel weights of the taps with the 1 / 256 folded in (a power of two: the same sums); a 1D tap
    // (x: 256 - A, A; y: 256 - B, B) has no zero terms
    const int w11 = (A * B + 128) >> 8;
    const float s = 1.f / 256.f, fx0 = (256 - A) * s, fx1 = A * s, fy0 = (256 - B) * s, fy1 = B * s;
    const float f00 = (256 - A - B + w11) * s, f01 = (A - w11) * s, f10 = (B - w11) * s, f11 = w11 * s;
    auto b2 = [](float4 a, float4 b, float wa, float wb) {
        return make_float4(tf(h16(fmaf(b.x, wb, a.x * wa))), tf(h16(fmaf(b.y, wb, a.y * wa))),
                           tf(h16(fmaf(b.z, wb, a.z * wa))), 0.f);
    };
    float4 t[5];
    t[0] = b2(T(r0 + c1), T(r0 + c2), fx0, fx1);
    t[1] = b2(T(r1 + c0), T(r2 + c0), fy0, fy1);
    {
        const float4 a = T(r1 + c1), b = T(r1 + c2), c = T(r2 + c1), d = T(r2 + c2);
        t[2] = make_float4(tf(h16(fmaf(d.x, f11, fmaf(c.x, f10, fmaf(b.x, f01, a.x * f00))))),
                           tf(h16(fmaf(d.y, f11, fmaf(c.y, f10, fmaf(b.y, f01, a.y * f00))))),
                           tf(h16(fmaf(d.z, f11, fmaf(c.z, f10, fmaf(b.z, f01, a.z * f00))))), 0.f);
    }
    t[3] = b2(T(r3 + c1), T(r3 + c2), fx0, fx1);
    t[4] = b2(T(r1 + c3), T(r2 + c3), fy0, fy1);
    const float w[5] = {w_ym, w_xm, w_c, w_yp, w_xp};
    o[0] = t[0].x * w[0]; o[1] = t[0].y * w[0]; o[2] = t[0].z * w[0];
#pragma unroll
    for (int k = 1; k < 5; k++) {
        o[0] = fmaf(t[k].x, w[k], o[0]); o[1] = fmaf(t[k].y, w[k], o[1]); o[2] = fmaf(t[k].z, w[k], o[2]);
    }
    const float r = mufu_rcp(w_xp + (w_yp + (w_c + (w_xm + w_ym))));
    for (int c = 0; c < 3; c++) o[c] *= r;
}

// 16-tap anisotropic-Gaussian splat in LC space for the 4 pixels of quad (qx, qy): the windows are anchored
// on the even output row, so both rows share the 4 tap rows, and the two columns' windows overlap (5 tap
// columns, each loaded once). Every pixel keeps its tap order (kx outer, ky inner).
__device__ __forceinline__ void post_splat(const PostParams &p, int qx, int qy, float (&Ws)[2][2], half2 (&ac)[2][2][3]) {
    const int H = p.H, W = p.W;
    const float by = floorf((2 * qy + 0.5f) * p.sy + p.oy - 0.5f);
    float bx[2];
    half dx0[2], dy0[2];
#pragma unroll
    for (int d = 0; d < 2; d++) {
        const float xin = (2 * qx + d + 0.5f) * p.sx + p.ox, yin = (2 * qy + d + 0.5f) * p.sy + p.oy;
        bx[d] = floorf(xin - 0.5f);
        dx0[d] = h16(bx[d] + 0.5f - xin);
        const float fy = floorf(yin - 0.5f);
        dy0[d] = h16(__half2float(h16(fy + 0.5f - yin)) - (fy - by));
#pragma unroll
        for (int e = 0; e < 2; e++) {
            Ws[d][e] = 0.f;
#pragma unroll
            for (int c = 0; c < 3; c++) ac[d][e][c] = __float2half2_rn(0.f);
        }
    }
    const int b0 = (int)bx[0], db = (int)bx[1] - b0;   // db = 0 or 1: the input step is 2/3 of an output pixel
#pragma unroll
    for (int j = 0; j < 5; j++) {
        const int xx = min(max(b0 - 1 + j, 0), W - 1);
        uint4 tv[4];
        half tc[4];
#pragma unroll
        for (int ky = 0; ky < 4; ky++) {
            const half *t = p.tap + ((size_t)min(max((int)by + ky - 1, 0), H - 1) * W + xx) * 16;
            tv[ky] = *reinterpret_cast<const uint4 *>(t);
            tc[ky] = t[8];
        }
#pragma unroll
        for (int dx = 0; dx < 2; dx++) {
            const int kx = j - 1 - (dx ? db : 0);
            if (kx < -1 || kx > 2) continue;
            const half dxh = __hadd(dx0[dx], h16((float)kx)), dxx = __hmul(dxh, dxh);
#pragma unroll
            for (int dy = 0; dy < 2; dy++)
#pragma unroll
                for (int ky = 0; ky < 4; ky++) {
                    const half dyh = __hadd(dy0[dy], h16((float)(ky - 1)));
                    const half v6 = __low2half(H2(tv[ky].w)), v7 = __high2half(H2(tv[ky].w));
                    const half lg = __hfma(__hmul(dxh, dyh), tc[ky], __hfma(__hmul(dyh, dyh), v7, __hmul(dxx, v6)));
                    const float w = mufu_ex2(__half2float(lg));
                    Ws[dy][dx] += w;
                    const half2 wh = __half2half2(h16(w));
                    ac[dy][dx][0] = __hfma2(wh, H2(tv[ky].x), ac[dy][dx][0]);
                    ac[dy][dx][1] = __hfma2(wh, H2(tv[ky].y), ac[dy][dx][1]);
                    ac[dy][dx][2] = __hfma2(wh, H2(tv[ky].z), ac[dy][dx][2]);
                }
        }
    }
}

// The history candidates of a pixel (weights cw in weight order, MVs m0..m3) until the running weight
// reaches 0.9 (the first: R = w, comb = w h as fmaf(w, h, 0) and w + 0); returns comb / R. Out of line,
// with the fetch code once (one rolled loop over the candidates): inlined into the four pixels of a
// quad, the software bilinear fetches overflowed the instruction cache.
__device__ __noinline__ float3 hist_combine(const HistSrc hs, float cx, float cy, int reset, float4 cw, float2 m0,
                                            float2 m1, float2 m2, float2 m3, float3 fall) {
    float comb[3] = {0.f, 0.f, 0.f}, h[3], R = 0.f;
    bool done = false;
#pragma unroll 1
    for (int j = 0; j < 4 && !done; j++) {
        const float wj = j == 0 ? cw.x : j == 1 ? cw.y : j == 2 ? cw.z : cw.w;
        const float2 m = j == 0 ? m0 : j == 1 ? m1 : j == 2 ? m2 : m3;
        const float px = cx + m.x, py = cy + m.y;
        if (px >= 0.f && py >= 0.f && px <= (float)hs.OW && py <= (float)hs.OH && !reset) {
            bicubic5(hs, px, py, h);
        } else {
            h[0] = fall.x; h[1] = fall.y; h[2] = fall.z;
        }
        for (int c = 0; c < 3; c++) comb[c] = fmaf(wj, h[c], comb[c]);
        R = wj + R;
        done = !(R < 0.89999997615814208984f);
    }
    const float rR = mufu_rcp(R);
    return make_float3(rR * comb[0], rR * comb[1], rR * comb[2]);
}

// the rest of a post pixel from its splat sums (Wsum, acc: LC colour 0-2, a11 3-5)
__device__ __forceinline__ void post_pixel(const PostParams &p, int x, int y, float Wsum, const half2 (&ac)[3], float *oh,
                                           float *op) {
    const int H = p.H, W = p.W;
    const float k = p.st[0], kp = p.st[1], rk = p.st[2], rkp = mufu_rcp(kp);
    const float xin = (x + 0.5f) * p.sx + p.ox, yin = (y + 0.5f) * p.sy + p.oy;
    half acc[6];
#pragma unroll
    for (int c = 0; c < 3; c++) {
        acc[2 * c] = __low2half(ac[c]);
        acc[2 * c + 1] = __high2half(ac[c]);
    }
    const float r = mufu_rcp(fmaxf(Wsum, 1.00000001335143196e-10f));
    float A = (__half2float(acc[3]) * r) * (Wsum * p.gain);
    A = isnan(A) ? 0.f : fminf(fmaxf(A, 0.f), 1.f);
    float e1[3], cur[3];
    for (int c = 0; c < 3; c++) {
        e1[c] = post_ex2m1(__half2float(acc[c]) * r);
        cur[c] = e1[c] * LC_I3;
    }
    const float bh = __half2float(acc[4]) * r, bp = __half2float(acc[5]) * r;

    // history candidates: weights from a12, MVs from the guide arrays, sorted by weight
    const float u = xin * p.inv_in_w, v = yin * p.inv_in_h;
    const float4 qa = tex_bl<TEX_F4>(p.a12, u, v);
    float q[4] = {qa.x, qa.y, qa.z, qa.w};
    for (int c = 0; c < 4; c++) q[c] = fminf(fmaxf(q[c], 0.f), 1.f);
    const int ix = min(max((int)floorf(xin), 0), W - 1), iy = min(max((int)floorf(yin), 0), H - 1);
    const size_t ii = (size_t)iy * W + ix;
    const float4 m9t = tex_bl<TEX_H2>(p.arr9, u, v);
    const float2 m9 = make_float2(m9t.x, m9t.y);
    const float2 M0 = make_float2(tf(p.mv_now[ii * 4]), tf(p.mv_now[ii * 4 + 1]));
    const float2 M3 = make_float2(tf(p.mv_now[ii * 4 + 2]), tf(p.mv_now[ii * 4 + 3]));
    const float2 M1 = m9;
    const float2 M2 = make_float2(tf(p.arr10[ii * 2]), tf(p.arr10[ii * 2 + 1]));
    // comparator network (descending; on ties the z/w pair wins the second level)
    const bool p4 = q[0] >= q[1], p3 = q[2] >= q[3];
    const float max1 = p4 ? q[0] : q[1], min1 = p4 ? q[1] : q[0], max2 = p3 ? q[2] : q[3], min2 = p3 ? q[3] : q[2];
    const float2 max1m = p4 ? M0 : M1, min1m = p4 ? M1 : M0, max2m = p3 ? M2 : M3, min2m = p3 ? M3 : M2;
    const bool p1 = max2 >= max1, p0 = min2 >= min1;
    const float top = p1 ? max2 : max1, lom = p1 ? max1 : max2, him = p0 ? min2 : min1, last = p0 ? min1 : min2;
    const float2 topm = p1 ? max2m : max1m, lomm = p1 ? max1m : max2m, himm = p0 ? min2m : min1m, lastm = p0 ? min1m : min2m;
    const bool p2 = him >= lom;
    const float ws[4] = {top, p2 ? him : lom, p2 ? lom : him, last};
    const float2 ms[4] = {topm, p2 ? himm : lomm, p2 ? lomm : himm, lastm};
    const float rs = mufu_rcp(fmaxf(((ws[1] + ws[0]) + ws[2]) + ws[3], 1.00000001335143196e-10f));
    const float3 fall = make_float3(lc_f((cur[0] * rk) * kp), lc_f((cur[1] * rk) * kp), lc_f((cur[2] * rk) * kp));
    const float4 cw = make_float4(ws[0] * rs, ws[1] * rs, ws[2] * rs, ws[3] * rs);
    const HistSrc hs = {p.hist, p.lut, p.inv_ow, p.inv_oh, p.OW, p.OH};
    const float3 cb = hist_combine(hs, (x + 0.5f), (y + 0.5f), p.reset, cw, ms[0], ms[1], ms[2], ms[3], fall);
    const float comb[3] = {cb.x, cb.y, cb.z};
    float hc[3];
    for (int c = 0; c < 3; c++) hc[c] = post_ex2m1(comb[c]) * LC_I3 * rkp * k;
    auto blend = [&](float b, float *o) {
        const float al = fmaf(A, 1.f - b, b);
        for (int c = 0; c < 3; c++) o[c] = fmaf(al, fmaf(e1[c], LC_I3, -hc[c]), hc[c]);
        if (isnan(o[0] + o[1] + o[2]))
            for (int c = 0; c < 3; c++) o[c] = cur[c];
    };
    blend(bh, oh);
    blend(bp, op);
}

// block (16, 8), one thread per 2x2 output quad: a warp is two rows of 16 quads (OW, OH are multiples of 48)
// (at most 128 registers: 4 CTAs per SM; the history candidates are latency-bound)
__global__ void __launch_bounds__(128, 4) post_kernel(const PostParams p) {
    const int qx = blockIdx.x * blockDim.x + threadIdx.x, qy = blockIdx.y * blockDim.y + threadIdx.y;
    if (2 * qy >= p.OH) return;
    __shared__ __align__(16) char stage[4][32 * 12];
    const int lane = (threadIdx.y & 1) * 16 + threadIdx.x;
    char *stg = stage[threadIdx.y >> 1];
    const bool in = 2 * qx < p.OW;
    float Ws[2][2];
    half2 ac[2][2][3];
    if (in) post_splat(p, qx, qy, Ws, ac);
    float r0[2][3], S[3];   // the top row's history colours, the 2x2 sum
#pragma unroll 1
    for (int dy = 0; dy < 2; dy++) {
        const int y = 2 * qy + dy;
        float oh[2][3], op[2][3];
#pragma unroll 1
        for (int dx = 0; dx < 2; dx++)   // rolled (instruction cache); constant indices in both branches
            if (in) {
                const half2 a3[3] = {dy ? (dx ? ac[1][1][0] : ac[1][0][0]) : (dx ? ac[0][1][0] : ac[0][0][0]),
                                     dy ? (dx ? ac[1][1][1] : ac[1][0][1]) : (dx ? ac[0][1][1] : ac[0][0][1]),
                                     dy ? (dx ? ac[1][1][2] : ac[1][0][2]) : (dx ? ac[0][1][2] : ac[0][0][2])};
                const float ws = dy ? (dx ? Ws[1][1] : Ws[1][0]) : (dx ? Ws[0][1] : Ws[0][0]);
                float h3[3], p3[3];
                post_pixel(p, 2 * qx + dx, y, ws, a3, h3, p3);
                for (int c = 0; c < 3; c++) {
                    if (dx) { oh[1][c] = h3[c]; op[1][c] = p3[c]; }
                    else { oh[0][c] = h3[c]; op[0][c] = p3[c]; }
                }
            }
        const size_t i = (size_t)y * p.OW + 2 * qx;
        __align__(16) half hh[8];
        __align__(4) half dd[6];
#pragma unroll
        for (int dx = 0; dx < 2; dx++) {
#pragma unroll
            for (int c = 0; c < 3; c++) {
                hh[4 * dx + c] = in ? h16(lc_f(oh[dx][c])) : __float2half(0.f);
                dd[3 * dx + c] = in ? h16(lc_f(op[dx][c])) : __float2half(0.f);
                if (dy == 0) r0[dx][c] = oh[dx][c];   // S: row pairs, then the column pair
                else if (dx == 0) S[c] = r0[0][c] + oh[0][c];
                else S[c] = S[c] + (r0[1][c] + oh[1][c]);
            }
            hh[4 * dx + 3] = __float2half(0.f);
        }
        if (in) *reinterpret_cast<uint4 *>(p.hist_out + i * 4) = *reinterpret_cast<const uint4 *>(hh);
        // the half-warp's run of 16 quads (12 bytes of disp per quad row)
        const int q0 = blockIdx.x * blockDim.x;
        wstore<12, 16>(p.disp + (i - 2 * threadIdx.x) * 3, dd, stg, lane, min(16, p.OW / 2 - q0) * 12);
    }
    if (!in) return;
    // colour pyramid: 2x2 sum (row pairs, then the column pair), x 0.25, LC, x 1/2.45, RGB10
    float pv[3];
    for (int c = 0; c < 3; c++) {
        const float xv = S[c] * 0.25f * 100.f + 1.f;
        const float l = mufu_lg2(isnan(xv) ? xv : fmaxf(xv, LC_MIN));
        pv[c] = unorm_store(l * LC_K1 * LC_K2 * 0.40816324949264526367f, 10);
    }
    reinterpret_cast<float4 *>(p.pyr)[(size_t)qy * (p.OW / 2) + qx] = make_float4(pv[0], pv[1], pv[2], 0.f);
}

// ----------------------------------------------------------------------------- downsample, pooled history
// (DsParams: rr2_params.h)

// block (32, 4): a warp is 32 pixels of an output row (W is a multiple of 32)
template <bool VERT>
__global__ void ds_kernel(const DsParams p) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    // horizontal pass: (OH, OW) -> (OH, W); vertical pass: (OH, W) -> (H, W)
    const int Ho = VERT ? p.H : p.OH;
    if (y >= Ho) return;
    __shared__ __align__(16) char stage[4][32 * 12];
    half th[3];
    float tf3[3];
    const int n_in = VERT ? p.OH : p.OW, n_out = VERT ? p.H : p.W, X = VERT ? y : x;
    const int c0 = (int)floorf((X + 0.5f) * ((float)n_in / (float)n_out));
    const bool odd = X & 1;
#pragma unroll
    for (int ch = 0; ch < 3; ch++) {
        half t[5];
        float mn = 65504.f, mx = -65504.f;
#pragma unroll
        for (int j = 0; j < 5; j++) {
            const int k = min(max(c0 - 2 + j, 0), n_in - 1);
            t[j] = VERT ? p.tmp[((size_t)k * p.W + x) * 3 + ch] : p.in[((size_t)y * p.OW + k) * 3 + ch];
            mn = fminf(mn, __half2float(t[j]));
            mx = fmaxf(mx, __half2float(t[j]));
        }
        half s = __hmul(t[0], odd ? p.w[0] : p.w[4]);
#pragma unroll
        for (int j = 1; j < 5; j++) s = __hfma(t[j], odd ? p.w[j] : p.w[4 - j], s);
        const float v = fminf(fmaxf(__half2float(s), mn), mx);
        if (!VERT) {
            th[ch] = h16(v);
        } else {
            const float o = lc_inv_f(v) * p.st[2];
            tf3[ch] = fabsf(o) > 65504.f ? copysignf(65504.f, o) : __half2float(__float2half_rz(o));
        }
    }
    const size_t i0 = (size_t)y * p.W + x - threadIdx.x;
    if (!VERT) wstore<6>(p.tmp + i0 * 3, th, stage[threadIdx.y], threadIdx.x);
    else wstore<12>(p.out + i0 * 3, tf3, stage[threadIdx.y], threadIdx.x);
}

__global__ void pooled_kernel(const float *pyr2, float *pyr3, int H3, int W3) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W3 || y >= H3) return;
    const int W2 = 2 * W3;
    float o[3];
    for (int c = 0; c < 3; c++) {
        float l[4];
        for (int j = 0; j < 4; j++)
            l[j] = lc_inv_f(pyr2[((size_t)(2 * y + (j >> 1)) * W2 + 2 * x + (j & 1)) * 4 + c] * 2.4500000476837158203f);
        const float S = (l[0] + l[1]) + (l[2] + l[3]);
        const float xv = S * 0.25f * 100.f + 1.f;
        const float lg = mufu_lg2(isnan(xv) ? xv : fmaxf(xv, LC_MIN));
        o[c] = unorm_store(lg * LC_K1 * LC_K2 * 0.40816324949264526367f, 10);
    }
    reinterpret_cast<float4 *>(pyr3)[(size_t)y * W3 + x] = make_float4(o[0], o[1], o[2], 0.f);
}

#ifdef RR2_CUBIN
// The cubin of the native Vulkan runtime (rr2vk/): every kernel the frame launches (rr2vk.cpp, kernel names).
template __global__ void rblock<32, 2, 0>(const BlockParams);
template __global__ void rblock<32, 2, 2>(const BlockParams);
template __global__ void rblock<32, 2, 3>(const BlockParams);
template __global__ void rblock<64, 2, 0>(const BlockParams);
template __global__ void rblock<64, 2, 1>(const BlockParams);
template __global__ void rblock<64, 2, 2>(const BlockParams);
template __global__ void mblock<96, 4, 0>(const BlockParams);
template __global__ void mblock<96, 4, 2>(const BlockParams);
template __global__ void mblock<128, 4, 0>(const BlockParams);
template __global__ void mblock<128, 4, 2>(const BlockParams);
template __global__ void mblock<160, 8, 0>(const BlockParams);
template __global__ void mblock<160, 8, 2>(const BlockParams);
template __global__ void ds_kernel<false>(const DsParams);
template __global__ void ds_kernel<true>(const DsParams);
#else

// ----------------------------------------------------------------------------- host wrappers
static dim3 grid2(int w, int h, dim3 b) { return dim3((w + b.x - 1) / b.x, (h + b.y - 1) / b.y); }
#define STREAM c10::cuda::getCurrentCUDAStream()

// Bilinear fetch source (tex_bl) over an (H, W, C) half / float tensor: C = 2 (half) or 4.
static Tex tex2d(const torch::Tensor &t) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.dim() == 3 && (t.size(2) == 2 || t.size(2) == 4) &&
                (t.scalar_type() == at::kHalf || t.scalar_type() == at::kFloat), "bad texture tensor");
    TORCH_CHECK(t.scalar_type() == at::kHalf || t.size(2) == 4, "float textures have 4 channels");
    return Tex{t.data_ptr(), (int)t.size(1), (int)t.size(0)};
}

// inp: colour, depth, mv, normals, rough, dalb, salb (float, (H0, W0, C)); hist: pyr2, pyr3, aux4 (float), mv
// (half), all (., ., 4);
// out: F (H, W, 48), mv_now (H, W, 4), arr9, arr10 (H, W, 2), colk (H, W, 3) (half);
// state: [k, k_prev, 1 / k, d]; sc: jcx, jcy, jpx, jpy, iox, ioy, ipx, ipy, iix, iiy, ja, jb
void enc0_fwd(std::vector<torch::Tensor> inp, std::vector<torch::Tensor> hist, torch::Tensor noise, torch::Tensor state,
              std::vector<torch::Tensor> out, std::vector<double> sc, int64_t H, int64_t W, int64_t reset) {
    Enc0Params p;
    for (int j = 0; j < 7; j++) { p.in[j] = cpf(inp[j]); p.ld[j] = inp[j].size(-1); }
    p.H0 = inp[1].size(0); p.W0 = inp[1].size(1); p.H = H; p.W = W;
    p.OW = (int)(W * 1.5); p.OH = (int)(H * 1.5); p.reset = reset;
    TORCH_CHECK(H % 32 == 0 && W % 32 == 0, "the padded size must be a multiple of 32");
    p.pyr2 = tex2d(hist[0]); p.pyr3 = tex2d(hist[1]); p.aux4 = tex2d(hist[2]); p.hmv = tex2d(hist[3]);
    TORCH_CHECK(noise.is_cuda() && noise.scalar_type() == at::kInt && noise.is_contiguous() && noise.numel() == 256);
    p.noise = noise.data_ptr<int>();
    p.F = mp(out[0]); p.mv_now = mp(out[1]); p.arr9 = mp(out[2]); p.arr10 = mp(out[3]); p.colk = mp(out[4]);
    TORCH_CHECK(sc.size() == 12);
    p.st = cpf(state);
    p.jcx = sc[0]; p.jcy = sc[1]; p.jpx = sc[2]; p.jpy = sc[3];
    p.iox = sc[4]; p.ioy = sc[5]; p.ipx = sc[6]; p.ipy = sc[7]; p.iix = sc[8]; p.iiy = sc[9]; p.ja = sc[10]; p.jb = sc[11];
    const dim3 b(32, 4);
    enc0_kernel<<<grid2(p.W, p.H, b), b, 0, STREAM>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void post_fwd(std::vector<torch::Tensor> in, std::vector<torch::Tensor> out, torch::Tensor state, std::vector<double> sc,
              int64_t reset) {
    PostParams p;
    p.tap = cp(in[0]); p.mv_now = cp(in[1]); p.arr9 = tex2d(in[2]); p.arr10 = cp(in[3]); p.hist = tex2d(in[4]);
    p.a12 = tex2d(in[5]); p.lut = cpf(in[6]);
    p.hist_out = mp(out[0]); p.disp = mp(out[1]); p.pyr = mpf(out[2]);
    p.H = in[0].size(0); p.W = in[0].size(1); p.OH = in[4].size(0); p.OW = in[4].size(1); p.reset = reset;
    TORCH_CHECK(p.OH % 48 == 0 && p.OW % 48 == 0, "the output size must be a multiple of 48");
    TORCH_CHECK(sc.size() == 9);
    p.st = cpf(state);
    p.sx = sc[0]; p.sy = sc[1]; p.ox = sc[2]; p.oy = sc[3]; p.inv_in_w = sc[4]; p.inv_in_h = sc[5]; p.gain = sc[6];
    p.inv_ow = sc[7]; p.inv_oh = sc[8];
    const dim3 b(16, 8);
    post_kernel<<<grid2(p.OW / 2, p.OH / 2, b), b, 0, STREAM>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void downsample_fwd(torch::Tensor disp, torch::Tensor tmp, torch::Tensor out, std::vector<double> w, torch::Tensor state) {
    DsParams p;
    p.in = cp(disp); p.tmp = mp(tmp); p.out = mpf(out);
    p.OH = disp.size(0); p.OW = disp.size(1); p.H = out.size(0); p.W = out.size(1);
    TORCH_CHECK(p.W % 32 == 0, "the width must be a multiple of 32");
    p.st = cpf(state);
    for (int j = 0; j < 5; j++) p.w[j] = __float2half_rn((float)w[j]);
    const dim3 b(32, 4);
    ds_kernel<false><<<grid2(p.W, p.OH, b), b, 0, STREAM>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    ds_kernel<true><<<grid2(p.W, p.H, b), b, 0, STREAM>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// colour (H0, W0, >= 3) float; prev: the previous state (empty: none); state: output [k, k_prev, 1 / k, d]
void exposure_fwd(torch::Tensor colour, torch::Tensor prev, torch::Tensor state, int64_t reset) {
    const int H = colour.size(0), W = colour.size(1);
    auto acc = torch::zeros({1}, colour.options().dtype(at::kDouble));
    exposure_sum_kernel<<<dim3((W + 15) / 16, (H + 15) / 16), dim3(16, 16), 0, STREAM>>>(
        cpf(colour), colour.size(2), H, W, acc.data_ptr<double>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    exposure_state_kernel<<<1, 1, 0, STREAM>>>(acc.data_ptr<double>(), H, W, cpf(prev), reset, mpf(state));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void pooled_fwd(torch::Tensor pyr2, torch::Tensor pyr3) {
    const dim3 b(32, 4);
    pooled_kernel<<<grid2(pyr3.size(1), pyr3.size(0), b), b, 0, STREAM>>>(cpf(pyr2), mpf(pyr3), pyr3.size(0), pyr3.size(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("block_fwd", &block_fwd, "fused windowed transformer block");
    m.def("enc0_fwd", &enc0_fwd, "enc0 input features");
    m.def("post_fwd", &post_fwd, "post: upsample + temporal accumulation");
    m.def("downsample_fwd", &downsample_fwd, "downsample to the output resolution");
    m.def("pooled_fwd", &pooled_fwd, "pooled history pyramid");
    m.def("exposure_fwd", &exposure_fwd, "auto exposure: frame state on the device");
}
#endif   // !RR2_CUBIN
