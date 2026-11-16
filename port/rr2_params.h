// Launch parameters and launch geometry of the fast-mode kernels (rr2_kernels.cu), shared by the kernels,
// the torch wrappers and the native Vulkan runtime (rr2vk/), which builds the same structs on the host and
// launches the kernels from a cubin through VK_NV_cuda_kernel_launch. Every pointer is a device address.
#pragma once
#ifdef __CUDACC__
#include <cuda_fp16.h>
#define RR2_HD __host__ __device__
#else
#include <cstdint>
struct half { uint16_t x; };   // the layout of cuda_fp16's __half (2 bytes, 2-byte aligned)
#define RR2_HD
#endif

// ----------------------------------------------------------------------------- block epilogues
enum { EPI_NONE = 0, EPI_DFN = 1, EPI_BLEND = 2, EPI_HEAD = 3 };

struct EpiParams {
    int mode;
    const half *Wk;                    // small head (3 or 4, C): hkpn / kpn (null: z = X[0:4], dec0)
    float b[4], scale;
    const half *Dp;                    // DFN: colour of the stage (H, W, 3); blend: coarse colour (H/2, W/2, 3)
    const half *Dsk;                   // blend: DFN colour D_s (H, W, 3)
    half *D, *DP;                      // DFN: D_s and its pool (H/2, W/2, 3) (null: none); blend: new colour
    const float *tanh16, *ex216, *tanhrho;   // dec0 head: sm_80 MUFU tables
    float *aux4, *a12;                 // (H, W, 4)
    half *tap;                         // (H, W, 16): LC(dfn0) 0-2, a11 3-5, Gaussian coefficients 6-8
};

// ----------------------------------------------------------------------------- transformer blocks
struct BlockParams {
    const half *in, *skip, *wp1, *bp1, *wp2, *bp2;                 // input map, decoder skip, prologue weights
    const half *Wq, *Wk, *pos, *Wo, *bo, *W1, *b1, *W2, *b2;       // block weights (rr2.py: kw, kpro)
    const half *Wpool, *bpool;                                      // encoder window pool (null: none)
    half *out_pre, *out_e4, *out_pool;                              // outputs (null: not written)
    int H, W, sx, sy, nx, nwin;
    float a1, a2, hs;
    EpiParams e;
};

template <int C> struct Parent { static constexpr int v = C == 32 ? 64 : C == 64 ? 96 : C == 96 ? 128 : 160; };

// rblock: windows (warps) per CTA, as many as the 48 KB of static shared memory hold (1 KB per 16-byte
// column chunk of the input stash and of the waiting head outputs), at most 4
template <int C, int NH> RR2_HD constexpr int rwin() {
    return (48 / (C / 8 + 4 * (NH - 1))) < 4 ? (48 / (C / 8 + 4 * (NH - 1))) : 4;
}

// mblock: dynamic shared memory per CTA (one window): stash, head outputs / hidden block, DFN colours.
// It stays within the 48 KB a launch gets without a per-function opt-in (VK_NV_cuda_kernel_launch has
// none): where four 16-byte chunks per warp for the head outputs and the FFN hidden block do not fit
// (C = 160, 8 heads), the warps use two (UW), the head outputs go through in two phases and the hidden
// blocks are 16 columns per warp; the k-steps of every product keep their order.
template <int C, int NH> struct MSmem {
    static constexpr int X = C / 8 * 64, D = 64 * 4 * 2;
    static constexpr int UW = (X + 4 * NH * 64) * 16 + D <= 48 * 1024 ? 4 : 2;   // chunks per warp
    static constexpr int U = UW * NH * 64, bytes = (X + U) * 16 + D;
    static_assert(bytes <= 48 * 1024, "shared memory above 48 KB");
};

// ----------------------------------------------------------------------------- bilinear history fetches
// A (w, h) image of 4 (TEX_H2: 2) channels read with the texture unit's bilinear filter in software
// (tex_bl<format>): normalised coordinates, clamp addressing, 8-bit weights.
enum { TEX_H2 = 0, TEX_H4 = 1, TEX_F4 = 2 };   // texel formats: half x 2, half x 4, float x 4
struct Tex {
    const void *p;
    int w, h;
};

// ----------------------------------------------------------------------------- enc0 features
struct Enc0Params {
    const float *in[7];   // colour, depth, mv, normals, rough, dalb, salb at (H0, W0)
    int ld[7];
    Tex pyr2, pyr3, aux4, hmv;   // history: float x 4 (hmv: half x 4)
    const int *noise;     // 16 x 16 noise of this frame
    half *F, *mv_now, *arr9, *arr10, *colk;
    int H, W, H0, W0, OW, OH, reset;
    const float *st;      // frame state [k, k_prev, 1 / k, d]
    float jcx, jcy, jpx, jpy, iox, ioy, ipx, ipy, iix, iiy, ja, jb;
};

// ----------------------------------------------------------------------------- post
struct PostParams {
    const half *tap, *mv_now, *arr10;
    Tex arr9, hist, a12;   // half x 2, half x 4, float x 4
    const float *lut;
    half *hist_out, *disp;
    float *pyr;
    int H, W, OH, OW, reset;
    const float *st;   // frame state [k, k_prev, 1 / k, d]
    float sx, sy, ox, oy, inv_in_w, inv_in_h, gain, inv_ow, inv_oh;
};

// ----------------------------------------------------------------------------- downsample
struct DsParams {
    const half *in;
    half *tmp;
    float *out;
    int OH, OW, H, W;
    const float *st;   // frame state; the vertical pass scales by 1 / k
    half w[5];
};
