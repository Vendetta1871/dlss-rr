// rr2vk: the fast-mode RR2 frame (port/rr2.py, RR2._frame_fast and the torch wrappers of
// port/rr2_kernels.cu) recorded into a Vulkan command buffer with VK_NV_cuda_kernel_launch. The launch
// sequence, the parameter structs (port/rr2_params.h) and the launch geometry are those of the torch path,
// so both run the same kernels on the same data. Vulkan comes from the loader the caller already uses
// (libvulkan.so.1 / vulkan-1.dll), resolved at creation: the library links no Vulkan import library and
// builds for Linux and (mingw-w64) Windows alike.
#define VK_NO_PROTOTYPES
#include "rr2vk.h"

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

#include "../port/rr2_params.h"

namespace {

constexpr int CH[6] = {32, 64, 96, 128, 160, 160};   // channels of stage s (rr2.CH)
constexpr int ENC_MODE[6] = {3, 1, 0, 0, 0, 0};      // block prologue of the encoder stages

half f2h(float f) {   // round to nearest even (normal and zero values)
    uint32_t u;
    memcpy(&u, &f, 4);
    const uint32_t s = u >> 16 & 0x8000, a = u & 0x7fffffff;
    half h;
    if (a < 0x38800000) { h.x = (uint16_t)s; return h; }   // below the fp16 normal range: 0
    const uint32_t m = a - 0x38000000, r = (m >> 13) + ((m >> 12 & 1) & ((m & 0xfff) != 0 || (m >> 13 & 1)));
    h.x = (uint16_t)(s | (r > 0x7bff ? 0x7c00 : r));
    return h;
}
template <class T> T *P(VkDeviceAddress a) { return reinterpret_cast<T *>(static_cast<uintptr_t>(a)); }
float F32(double v) { return (float)v; }   // rr2.py F32: the fp32 rounding of a float64 value

struct Ent { int dt; uint32_t count; uint64_t off; };

}   // namespace

// The Vulkan entry points used here, resolved from the loader by load_vulkan().
#define RR2VK_FNS(X) X(vkAllocateCommandBuffers) X(vkAllocateMemory) X(vkBeginCommandBuffer) X(vkBindBufferMemory) \
    X(vkCmdCopyBuffer) X(vkCmdFillBuffer) X(vkCmdPipelineBarrier) X(vkCreateBuffer) X(vkCreateCommandPool) \
    X(vkDestroyBuffer) X(vkDestroyCommandPool) X(vkEndCommandBuffer) X(vkFreeMemory) X(vkGetBufferDeviceAddress) \
    X(vkGetBufferMemoryRequirements) X(vkGetDeviceProcAddr) X(vkGetPhysicalDeviceMemoryProperties) \
    X(vkGetPhysicalDeviceProperties2) X(vkMapMemory) X(vkQueueSubmit) X(vkQueueWaitIdle)
namespace vkfn {
#define X(n) PFN_##n n = nullptr;
RR2VK_FNS(X)
#undef X
}   // namespace vkfn
using namespace vkfn;

static bool load_vulkan() {
    static bool ok = false;
    if (ok) return true;
#ifdef _WIN32
    HMODULE m = GetModuleHandleA("vulkan-1.dll");
    if (!m) m = LoadLibraryA("vulkan-1.dll");
    auto sym = [&](const char *n) { return m ? reinterpret_cast<void *>(GetProcAddress(m, n)) : nullptr; };
#else
    void *m = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_NOLOAD);
    if (!m) m = dlopen("libvulkan.so.1", RTLD_NOW);
    auto sym = [&](const char *n) { return m ? dlsym(m, n) : nullptr; };
#endif
    bool all = true;
#define X(n) if (!(n = reinterpret_cast<PFN_##n>(sym(#n)))) { fprintf(stderr, "rr2vk: no %s in the Vulkan loader\n", #n); all = false; }
    RR2VK_FNS(X)
#undef X
    return ok = all;
}

// UTF-8 path (Windows paths outside the ANSI code page included)
static std::filesystem::path fspath(const std::string &p) { return std::filesystem::u8path(p); }

struct RR2VK {
    VkPhysicalDevice pd;
    VkDevice dev;
    PFN_vkCreateCudaModuleNV createModule;
    PFN_vkCreateCudaFunctionNV createFunction;
    PFN_vkCmdCudaLaunchKernelNV launch;
    PFN_vkDestroyCudaFunctionNV destroyFunction;
    PFN_vkDestroyCudaModuleNV destroyModule;
    VkCudaModuleNV module = VK_NULL_HANDLE;
    std::map<std::string, VkCudaFunctionNV> fn;

    // weights: one buffer, entries by name; host copies of the pack for the launch constants
    std::vector<char> pack;
    std::map<std::string, Ent> ent;
    const char *pdata = nullptr;
    VkBuffer wbuf = VK_NULL_HANDLE, abuf = VK_NULL_HANDLE;
    VkDeviceMemory wmem = VK_NULL_HANDLE, amem = VK_NULL_HANDLE;
    VkDeviceAddress wbase = 0, abase = 0;

    int H0, W0, H, W, OH, OW;
    // arena offsets (bytes) of the frame arrays
    struct Hist { uint64_t lc, pyr2, pyr3, mv, aux4; } hist[2];
    uint64_t st[2], acc, F, arr9, arr10, colk, Ts[6], Ds[6], DP[6], pool[6], X0[6], D1[6], dout[6], a12, tap,
        disp, dstmp, out;
    uint64_t asize = 0;

    // history state (RR2.frame)
    bool fresh = true;
    int frame_idx = 0, par = 0;
    float jpx = 0.f, jpy = 0.f;

    uint64_t take(size_t bytes) {
        const uint64_t o = (asize + 255) & ~255ull;
        asize = o + bytes;
        return o;
    }
    VkDeviceAddress A(uint64_t off) const { return abase + off; }
    VkDeviceAddress Wt(const std::string &n) const {
        auto it = ent.find(n);
        if (it == ent.end()) { fprintf(stderr, "rr2vk: no array %s in the pack\n", n.c_str()); return 0; }
        return wbase + it->second.off;
    }
    const float *C(const std::string &n) const {   // f32 constant array of the pack
        auto it = ent.find(n);
        if (it == ent.end() || it->second.dt != 1) { fprintf(stderr, "rr2vk: no f32 array %s\n", n.c_str()); return nullptr; }
        return reinterpret_cast<const float *>(pdata + it->second.off);
    }

    void barrier(VkCommandBuffer cb) const {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0,
                             nullptr, 0, nullptr);
    }
    void go(VkCommandBuffer cb, const char *name, unsigned gx, unsigned gy, unsigned bx, unsigned by, unsigned smem,
            std::vector<const void *> args) const {
        VkCudaLaunchInfoNV li{VK_STRUCTURE_TYPE_CUDA_LAUNCH_INFO_NV};
        li.function = fn.at(name);
        li.gridDimX = gx; li.gridDimY = gy; li.gridDimZ = 1;
        li.blockDimX = bx; li.blockDimY = by; li.blockDimZ = 1;
        li.sharedMemBytes = smem;
        li.paramCount = args.size();
        li.pParams = args.data();
        launch(cb, &li);
        barrier(cb);
    }
    void fill0(VkCommandBuffer cb, uint64_t off, size_t bytes) const { vkCmdFillBuffer(cb, abuf, off, (bytes + 3) & ~3ull, 0); }

    // one fused block (rr2_kernels.cu block_fwd): BlockParams, the kernel by channels and mode, its geometry
    void block(VkCommandBuffer cb, BlockParams &p, int C, int mode) const {
        p.nx = (p.W + p.sx + 7) / 8;
        p.nwin = (p.H + p.sy + 7) / 8 * p.nx;
        char name[96];
        unsigned grid, threads, smem = 0;
        if (C <= 64) {
            const int RW = C == 32 ? rwin<32, 2>() : rwin<64, 2>();
            snprintf(name, sizeof name, "_Z6rblockILi%dELi2ELi%dEEv11BlockParams", C, mode);
            grid = (p.nwin + RW - 1) / RW;
            threads = RW * 32;
        } else {
            const int NH = C == 160 ? 8 : 4;
            snprintf(name, sizeof name, "_Z6mblockILi%dELi%dELi%dEEv11BlockParams", C, NH, mode);
            grid = p.nwin;
            threads = NH * 32;
            smem = C == 96 ? MSmem<96, 4>::bytes : C == 128 ? MSmem<128, 4>::bytes : MSmem<160, 8>::bytes;
        }
        go(cb, name, grid, 1, threads, 1, smem, {&p});
    }
    void weights(BlockParams &p, const std::string &pre) const {
        p.Wq = P<const half>(Wt(pre + "Wq")); p.Wk = P<const half>(Wt(pre + "Wk")); p.pos = P<const half>(Wt(pre + "pos"));
        p.Wo = P<const half>(Wt(pre + "Wo")); p.bo = P<const half>(Wt(pre + "bo"));
        p.W1 = P<const half>(Wt(pre + "W1")); p.b1 = P<const half>(Wt(pre + "b1"));
        p.W2 = P<const half>(Wt(pre + "W2")); p.b2 = P<const half>(Wt(pre + "b2"));
    }

    void record(VkCommandBuffer cb, const RR2VKInputs &in, float jx, float jy, bool reset);
};

void RR2VK::record(VkCommandBuffer cb, const RR2VKInputs &in, float jx, float jy, bool reset) {
    reset = reset || fresh;
    fresh = false;
    if (reset) { frame_idx = 0; jpx = jpy = 0.f; }
    const Hist &R = hist[par], &Wr = hist[par ^ 1];   // history read / written by this frame
    const bool swap = frame_idx & 1;                    // odd frames swap the window shifts
    const VkDeviceAddress ins[7] = {in.colour, in.depth, in.mv, in.normals, in.rough, in.dalb, in.salb};
    const uint64_t stc = st[par], stp = st[par ^ 1];

    barrier(cb);
    if (reset) {
        fill0(cb, R.lc, (size_t)OH * OW * 4 * 2);
        fill0(cb, R.pyr2, (size_t)(OH / 2) * (OW / 2) * 16);
        fill0(cb, R.pyr3, (size_t)(OH / 4) * (OW / 4) * 16);
        fill0(cb, R.mv, (size_t)H * W * 4 * 2);
        fill0(cb, R.aux4, (size_t)H * W * 16);
    }
    fill0(cb, acc, 8);
    barrier(cb);

    // auto exposure: state [k, k_prev, 1 / k, d] of this frame from the colour and the previous state
    {
        const float *colour = P<const float>(ins[0]);
        double *pacc = P<double>(A(acc));
        int ld = in.ld[0], h0 = H0, w0 = W0, rs = reset;
        const float *prev = reset ? nullptr : P<const float>(A(stp));
        float *pst = P<float>(A(stc));
        go(cb, "_Z19exposure_sum_kernelPKfiiiPd", (W0 + 15) / 16, (H0 + 15) / 16, 16, 16, 0, {&colour, &ld, &h0, &w0, &pacc});
        const double *cacc = pacc;
        go(cb, "_Z21exposure_state_kernelPKdiiPKfiPf", 1, 1, 1, 1, 0, {&cacc, &h0, &w0, &prev, &rs, &pst});
    }
    const float *pst = P<const float>(A(stc));

    // enc0 features, history MV arrays, k colour
    {
        Enc0Params p{};
        for (int j = 0; j < 7; j++) { p.in[j] = P<const float>(ins[j]); p.ld[j] = in.ld[j]; }
        p.H0 = H0; p.W0 = W0; p.H = H; p.W = W; p.OW = OW; p.OH = OH; p.reset = reset;
        p.pyr2 = Tex{P<const void>(A(R.pyr2)), OW / 2, OH / 2};
        p.pyr3 = Tex{P<const void>(A(R.pyr3)), OW / 4, OH / 4};
        p.aux4 = Tex{P<const void>(A(R.aux4)), W, H};
        p.hmv = Tex{P<const void>(A(R.mv)), W, H};
        p.noise = P<const int>(Wt("noise")) + (frame_idx & 7) * 256;
        p.F = P<half>(A(F)); p.mv_now = P<half>(A(Wr.mv)); p.arr9 = P<half>(A(arr9)); p.arr10 = P<half>(A(arr10));
        p.colk = P<half>(A(colk));
        p.st = pst;
        p.jcx = jx; p.jcy = jy; p.jpx = jpx; p.jpy = jpy;
        p.iox = F32(1.0 / OW); p.ioy = F32(1.0 / OH); p.ipx = F32(1.0 / (OW / 2)); p.ipy = F32(1.0 / (OH / 2));
        p.iix = F32(1.0 / W); p.iiy = F32(1.0 / H);
        p.ja = F32((double)p.jpx * p.iix); p.jb = F32((double)p.jpy * p.iiy);
        go(cb, "_Z11enc0_kernel10Enc0Params", W / 32, H / 4, 32, 4, 0, {&p});
    }

    // encoder; the DFN colour pyramid in the block epilogues
    const float *ce = C("const.enc"), *cd = C("const.dec"), *cs = C("const.dec_shift");
    for (int s = 0; s < 6; s++) {
        const int Hs = H >> s, Ws = W >> s, mode = ENC_MODE[s];
        const std::string pre = "enc.stage" + std::to_string(s) + ".";
        BlockParams p{};
        p.in = P<const half>(A(s == 0 ? F : s == 1 ? Ts[0] : pool[s - 1]));
        if (mode == 3) {
            p.wp1 = P<const half>(Wt("pro3.0.0")); p.bp1 = P<const half>(Wt("pro3.0.1"));
            p.wp2 = P<const half>(Wt("pro3.0.2")); p.bp2 = P<const half>(Wt("pro3.0.3"));
        }
        if (mode == 1) { p.wp1 = P<const half>(Wt("pro1.1.0")); p.bp1 = P<const half>(Wt("pro1.1.1")); }
        weights(p, pre + "block0.");
        if (0 < s && s < 5) {
            p.Wpool = P<const half>(Wt("pool" + std::to_string(s) + ".W"));
            p.bpool = P<const half>(Wt("pool" + std::to_string(s) + ".b"));
            p.out_pool = P<half>(A(pool[s]));
        }
        p.out_e4 = P<half>(A(Ts[s]));
        p.H = Hs; p.W = Ws;
        const int sx = (int)ce[4 * s + 2], sy = (int)ce[4 * s + 3];
        p.sx = swap ? sy : sx; p.sy = swap ? sx : sy;
        p.a1 = ce[4 * s]; p.a2 = ce[4 * s + 1];
        EpiParams &e = p.e;
        e.mode = EPI_DFN;
        e.Wk = P<const half>(Wt(pre + "hkpn.W"));
        e.Dp = P<const half>(A(s == 0 ? colk : DP[s - 1]));
        e.D = P<half>(A(Ds[s]));
        e.DP = s < 5 ? P<half>(A(DP[s])) : nullptr;
        const float *bk = C(pre + "hkpn.b");
        for (int j = 0; j < 3; j++) e.b[j] = bk[j];
        e.b[3] = 0.f;
        e.scale = C(pre + "scale")[0];
        block(cb, p, CH[s], mode);
    }

    // decoder; the colour blend (and at dec0 the head: guide arrays of post, aux4 of the next enc0) in the
    // block1 epilogues
    uint64_t D = Ts[5], Dcol = Ds[5];
    for (int s = 4; s >= 0; s--) {
        const int Hs = H >> s, Ws = W >> s;
        const std::string pre = "dec.stage" + std::to_string(s) + ".";
        const float *c = cd + 5 * s;
        for (int b = 0; b < 2; b++) {
            BlockParams p{};
            p.H = Hs; p.W = Ws;
            const int sx = (int)cs[2 * b], sy = (int)cs[2 * b + 1];
            p.sx = swap ? sy : sx; p.sy = swap ? sx : sy;
            p.a1 = c[1 + 2 * b]; p.a2 = c[2 + 2 * b];
            weights(p, pre + "block" + std::to_string(b) + ".");
            if (b == 0) {   // up-projection of D + skip
                p.in = P<const half>(A(D));
                p.skip = P<const half>(A(Ts[s]));
                p.wp1 = P<const half>(Wt("pro2." + std::to_string(s) + ".0"));
                p.bp1 = P<const half>(Wt("pro2." + std::to_string(s) + ".1"));
                p.hs = c[0];
                p.out_e4 = P<half>(A(X0[s]));
                block(cb, p, CH[s], 2);
            } else {
                p.in = P<const half>(A(X0[s]));
                p.out_e4 = s > 0 ? P<half>(A(D1[s])) : nullptr;
                EpiParams &e = p.e;
                e.mode = s == 0 ? EPI_HEAD : EPI_BLEND;
                if (s) {
                    e.Wk = P<const half>(Wt(pre + "kpn.W"));
                    const float *bk = C(pre + "kpn.b");
                    for (int j = 0; j < 4; j++) e.b[j] = bk[j];
                }
                e.scale = C(pre + "scale")[0];
                e.Dp = P<const half>(A(Dcol));
                e.Dsk = P<const half>(A(Ds[s]));
                e.D = P<half>(A(dout[s]));
                if (s == 0) {
                    e.tanh16 = P<const float>(Wt("tab.TANH16"));
                    e.ex216 = P<const float>(Wt("tab.EX216"));
                    e.tanhrho = P<const float>(Wt("tab.TANHRHO"));
                    e.aux4 = P<float>(A(Wr.aux4));
                    e.a12 = P<float>(A(a12));
                    e.tap = P<half>(A(tap));
                }
                block(cb, p, CH[s], 0);
                D = D1[s];
                Dcol = dout[s];
            }
        }
    }

    // post: 1.5x upsample + temporal accumulation
    {
        PostParams p{};
        p.tap = P<const half>(A(tap)); p.mv_now = P<const half>(A(Wr.mv)); p.arr10 = P<const half>(A(arr10));
        p.arr9 = Tex{P<const void>(A(arr9)), W, H};
        p.hist = Tex{P<const void>(A(R.lc)), OW, OH};
        p.a12 = Tex{P<const void>(A(a12)), W, H};
        p.lut = P<const float>(Wt("lut"));
        p.hist_out = P<half>(A(Wr.lc)); p.disp = P<half>(A(disp)); p.pyr = P<float>(A(Wr.pyr2));
        p.H = H; p.W = W; p.OH = OH; p.OW = OW; p.reset = reset;
        p.st = pst;
        p.sx = F32((double)W / OW); p.sy = F32((double)H / OH); p.ox = jx; p.oy = jy;
        p.inv_in_w = F32(1.0 / W); p.inv_in_h = F32(1.0 / H); p.gain = C("const.post_gain")[0];
        p.inv_ow = F32(1.0 / OW); p.inv_oh = F32(1.0 / OH);
        go(cb, "_Z11post_kernel10PostParams", (OW / 2 + 15) / 16, (OH / 2 + 7) / 8, 16, 8, 0, {&p});
    }
    // downsample to the render resolution, pooled history
    {
        DsParams p{};
        p.in = P<const half>(A(disp)); p.tmp = P<half>(A(dstmp)); p.out = P<float>(A(out));
        p.OH = OH; p.OW = OW; p.H = H; p.W = W; p.st = pst;
        const float *w = C("const.ds_w");
        for (int j = 0; j < 5; j++) p.w[j] = f2h(w[j]);
        go(cb, "_Z9ds_kernelILb0EEv8DsParams", W / 32, (OH + 3) / 4, 32, 4, 0, {&p});
        go(cb, "_Z9ds_kernelILb1EEv8DsParams", W / 32, (H + 3) / 4, 32, 4, 0, {&p});
        const float *pyr2 = P<const float>(A(Wr.pyr2));
        float *pyr3 = P<float>(A(Wr.pyr3));
        int H3 = OH / 4, W3 = OW / 4;
        go(cb, "_Z13pooled_kernelPKfPfii", (W3 + 31) / 32, (H3 + 3) / 4, 32, 4, 0, {&pyr2, &pyr3, &H3, &W3});
    }
    jpx = jx; jpy = jy;
    frame_idx++;
    par ^= 1;
}

// ----------------------------------------------------------------------------- creation
static int memtype(VkPhysicalDevice pd, uint32_t bits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((bits >> i & 1) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
    return -1;
}

// a buffer with its own memory; device address if BDA, mapped pointer if host-visible
static bool mkbuf(VkPhysicalDevice pd, VkDevice dev, VkDeviceSize size, VkBufferUsageFlags usage,
                  VkMemoryPropertyFlags props, VkBuffer &b, VkDeviceMemory &m, VkDeviceAddress *addr, void **map) {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = usage;
    if (vkCreateBuffer(dev, &bi, nullptr, &b) != VK_SUCCESS) return false;
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, b, &mr);
    const int t = memtype(pd, mr.memoryTypeBits, props);
    if (t < 0) return false;
    VkMemoryAllocateFlagsInfo fi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, addr ? &fi : nullptr};
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = t;
    if (vkAllocateMemory(dev, &ai, nullptr, &m) != VK_SUCCESS) return false;
    vkBindBufferMemory(dev, b, m, 0);
    if (addr) {
        VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        da.buffer = b;
        *addr = vkGetBufferDeviceAddress(dev, &da);
    }
    if (map && vkMapMemory(dev, m, 0, size, 0, map) != VK_SUCCESS) return false;
    return true;
}

static const char *KERNELS[] = {
    "_Z19exposure_sum_kernelPKfiiiPd", "_Z21exposure_state_kernelPKdiiPKfiPf", "_Z11enc0_kernel10Enc0Params",
    "_Z6rblockILi32ELi2ELi0EEv11BlockParams", "_Z6rblockILi32ELi2ELi2EEv11BlockParams",
    "_Z6rblockILi32ELi2ELi3EEv11BlockParams", "_Z6rblockILi64ELi2ELi0EEv11BlockParams",
    "_Z6rblockILi64ELi2ELi1EEv11BlockParams", "_Z6rblockILi64ELi2ELi2EEv11BlockParams",
    "_Z6mblockILi96ELi4ELi0EEv11BlockParams", "_Z6mblockILi96ELi4ELi2EEv11BlockParams",
    "_Z6mblockILi128ELi4ELi0EEv11BlockParams", "_Z6mblockILi128ELi4ELi2EEv11BlockParams",
    "_Z6mblockILi160ELi8ELi0EEv11BlockParams", "_Z6mblockILi160ELi8ELi2EEv11BlockParams",
    "_Z11post_kernel10PostParams", "_Z9ds_kernelILb0EEv8DsParams", "_Z9ds_kernelILb1EEv8DsParams",
    "_Z13pooled_kernelPKfPfii"};

static std::vector<char> readfile(const std::string &path) {
    std::ifstream f(fspath(path), std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(f)), {});
}

extern "C" RR2VK *rr2vk_create(VkPhysicalDevice pd, VkDevice dev, VkQueue queue, uint32_t family, const char *cubin,
                               const char *packpath, int W0, int H0) {
    auto fail = [](const char *m) -> RR2VK * { fprintf(stderr, "rr2vk: %s\n", m); return nullptr; };
    if (!load_vulkan()) return fail("no Vulkan loader");
    RR2VK *r = new RR2VK;
    r->pd = pd;
    r->dev = dev;
#define LOADFN(f, n) r->f = (PFN_##n)vkGetDeviceProcAddr(dev, #n); if (!r->f) { delete r; return fail("no " #n " (VK_NV_cuda_kernel_launch)"); }
    LOADFN(createModule, vkCreateCudaModuleNV) LOADFN(createFunction, vkCreateCudaFunctionNV)
    LOADFN(launch, vkCmdCudaLaunchKernelNV) LOADFN(destroyFunction, vkDestroyCudaFunctionNV)
    LOADFN(destroyModule, vkDestroyCudaModuleNV)
#undef LOADFN

    // kernels: `cubin` is a cubin or PTX file, or a directory with rr2_sm<NN>.cubin and rr2.ptx. A cubin runs
    // on its major compute capability from its minor version up; other devices get the PTX (driver JIT).
    // RR2VK_PTX=1 forces the PTX.
    std::string kpath = cubin;
    std::error_code ec;
    if (std::filesystem::is_directory(fspath(kpath), ec)) {
        VkPhysicalDeviceCudaKernelLaunchPropertiesNV kp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUDA_KERNEL_LAUNCH_PROPERTIES_NV};
        VkPhysicalDeviceProperties2 pp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &kp};
        vkGetPhysicalDeviceProperties2(pd, &pp);
        const std::string dir = kpath;
        kpath = dir + "/rr2.ptx";
        const char *ptx = getenv("RR2VK_PTX");
        if (!(ptx && *ptx == '1'))
            for (uint32_t sm : {120u, 90u, 80u, 70u})
                if (sm / 10 == kp.computeCapabilityMajor && sm % 10 <= kp.computeCapabilityMinor) {
                    const std::string c = dir + "/rr2_sm" + std::to_string(sm) + ".cubin";
                    if (std::filesystem::is_regular_file(fspath(c), ec)) kpath = c;
                    break;
                }
    }
    std::vector<char> code = readfile(kpath);
    if (code.empty()) { delete r; return fail("cannot read the kernels"); }
    if (kpath.size() > 4 && kpath.compare(kpath.size() - 4, 4, ".ptx") == 0) code.push_back(0);   // PTX: a C string
    VkCudaModuleCreateInfoNV mci{VK_STRUCTURE_TYPE_CUDA_MODULE_CREATE_INFO_NV};
    mci.dataSize = code.size();
    mci.pData = code.data();
    if (r->createModule(dev, &mci, nullptr, &r->module) != VK_SUCCESS) { rr2vk_destroy(r); return fail("vkCreateCudaModuleNV failed"); }
    for (const char *k : KERNELS) {
        VkCudaFunctionCreateInfoNV fci{VK_STRUCTURE_TYPE_CUDA_FUNCTION_CREATE_INFO_NV};
        fci.module = r->module;
        fci.pName = k;
        VkCudaFunctionNV f;
        if (r->createFunction(dev, &fci, nullptr, &f) != VK_SUCCESS) { rr2vk_destroy(r); return fail(k); }
        r->fn[k] = f;
    }

    // weight pack
    r->pack = readfile(packpath);
    const std::vector<char> &pk = r->pack;
    if (pk.size() < 16 || memcmp(pk.data(), "RR2VKPK1", 8)) { rr2vk_destroy(r); return fail("bad weight pack"); }
    uint32_t n;
    memcpy(&n, pk.data() + 8, 4);
    const size_t data0 = 16 + (size_t)n * 72;
    for (uint32_t i = 0; i < n; i++) {
        const char *e = pk.data() + 16 + i * 72;
        Ent x;
        uint32_t dt;
        memcpy(&dt, e + 56, 4); memcpy(&x.count, e + 60, 4); memcpy(&x.off, e + 64, 8);
        x.dt = dt;
        r->ent[std::string(e, strnlen(e, 56))] = x;
    }
    r->pdata = pk.data() + data0;
    const size_t wsize = pk.size() - data0;

    // frame arrays
    r->H0 = H0; r->W0 = W0;
    const int H = r->H = (H0 + 31) / 32 * 32, W = r->W = (W0 + 31) / 32 * 32;
    const int OH = r->OH = H * 3 / 2, OW = r->OW = W * 3 / 2;
    const size_t HW = (size_t)H * W, OHW = (size_t)OH * OW;
    for (auto &h : r->hist) {
        h.lc = r->take(OHW * 8); h.pyr2 = r->take(OHW / 4 * 16); h.pyr3 = r->take(OHW / 16 * 16);
        h.mv = r->take(HW * 8); h.aux4 = r->take(HW * 16);
    }
    r->st[0] = r->take(16); r->st[1] = r->take(16); r->acc = r->take(8);
    r->F = r->take(HW * 48 * 2); r->arr9 = r->take(HW * 4); r->arr10 = r->take(HW * 4); r->colk = r->take(HW * 6);
    for (int s = 0; s < 6; s++) {
        const size_t n_s = HW >> (2 * s);
        r->Ts[s] = r->take(n_s * CH[s] * 2);
        r->Ds[s] = r->take(n_s * 6);
        if (s < 5) r->DP[s] = r->take(n_s / 4 * 6);
        if (0 < s && s < 5) r->pool[s] = r->take(n_s / 4 * CH[s + 1] * 2);
        if (s < 5) { r->X0[s] = r->take(n_s * CH[s] * 2); r->D1[s] = r->take(n_s * CH[s] * 2); r->dout[s] = r->take(n_s * 6); }
    }
    r->a12 = r->take(HW * 16); r->tap = r->take(HW * 32);
    r->disp = r->take(OHW * 6); r->dstmp = r->take((size_t)OH * W * 6); r->out = r->take(HW * 12);

    const VkBufferUsageFlags use = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    if (!mkbuf(pd, dev, wsize, use, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, r->wbuf, r->wmem, &r->wbase, nullptr) ||
        !mkbuf(pd, dev, r->asize, use, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, r->abuf, r->amem, &r->abase, nullptr)) {
        rr2vk_destroy(r);
        return fail("cannot allocate device memory");
    }

    // upload the weights through a staging buffer
    VkBuffer sb;
    VkDeviceMemory sm;
    void *map;
    if (!mkbuf(pd, dev, wsize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, sb, sm, nullptr, &map)) {
        rr2vk_destroy(r);
        return fail("cannot allocate the staging buffer");
    }
    memcpy(map, r->pdata, wsize);
    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.queueFamilyIndex = family;
    VkCommandPool cp;
    vkCreateCommandPool(dev, &cpi, nullptr, &cp);
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = cp;
    cai.commandBufferCount = 1;
    VkCommandBuffer cb;
    vkAllocateCommandBuffers(dev, &cai, &cb);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb, &bi);
    VkBufferCopy bc{0, 0, wsize};
    vkCmdCopyBuffer(cb, sb, r->wbuf, 1, &bc);
    vkEndCommandBuffer(cb);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    const bool ok = vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS && vkQueueWaitIdle(queue) == VK_SUCCESS;
    vkDestroyCommandPool(dev, cp, nullptr);
    vkDestroyBuffer(dev, sb, nullptr);
    vkFreeMemory(dev, sm, nullptr);
    if (!ok) { rr2vk_destroy(r); return fail("weight upload failed"); }
    return r;
}

extern "C" void rr2vk_destroy(RR2VK *r) {
    if (!r) return;
    for (auto &f : r->fn) r->destroyFunction(r->dev, f.second, nullptr);
    if (r->module) r->destroyModule(r->dev, r->module, nullptr);
    if (r->wbuf) vkDestroyBuffer(r->dev, r->wbuf, nullptr);
    if (r->abuf) vkDestroyBuffer(r->dev, r->abuf, nullptr);
    if (r->wmem) vkFreeMemory(r->dev, r->wmem, nullptr);
    if (r->amem) vkFreeMemory(r->dev, r->amem, nullptr);
    delete r;
}

extern "C" void rr2vk_record(RR2VK *r, VkCommandBuffer cb, const RR2VKInputs *in, float jx, float jy, int reset) {
    r->record(cb, *in, jx, jy, reset != 0);
}

extern "C" VkDeviceAddress rr2vk_output(const RR2VK *r, int *H, int *W) {
    if (H) *H = r->H;
    if (W) *W = r->W;
    return r->A(r->out);
}

extern "C" VkBuffer rr2vk_output_buffer(const RR2VK *r, VkDeviceSize *offset) {
    if (offset) *offset = r->out;
    return r->abuf;
}

extern "C" int rr2vk_create_args(RR2VKCreateArgs *a) {
    static_assert(offsetof(RR2VKCreateArgs, out) == 56 && offsetof(RR2VKCreateArgs, W) == 92, "layout");
    a->out = rr2vk_create(a->pd, a->dev, a->queue, a->family, a->cubin, a->pack, a->W0, a->H0);
    if (!a->out) return 1;
    a->outAddr = rr2vk_output(a->out, &a->H, &a->W);
    a->outBuf = rr2vk_output_buffer(a->out, &a->outOff);
    return 0;
}

extern "C" void rr2vk_record_args(const RR2VKRecordArgs *a) {
    static_assert(offsetof(RR2VKRecordArgs, jx) == 104 && offsetof(RR2VKRecordArgs, reset) == 112, "layout");
    a->r->record(a->cb, a->in, a->jx, a->jy, a->reset != 0);
}
