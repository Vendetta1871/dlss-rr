// rr2vk: the RR2 fast mode (port/rr2_kernels.cu) as a native Vulkan runtime. The kernels come from a cubin
// (make -C rr2vk) and run through VK_NV_cuda_kernel_launch on Vulkan buffers (buffer device addresses):
// every launch of a frame is recorded into the caller's command buffer, so the network runs inside the
// renderer's own frame, with no CUDA context and no interop.
//
// Device requirements: VK_NV_cuda_kernel_launch (a beta extension: VK_ENABLE_BETA_EXTENSIONS) with the
// cudaKernelLaunchFeatures feature, and the bufferDeviceAddress feature, both enabled at device creation.
// Kernels: rr2_sm<NN>.cubin per major compute capability and rr2.ptx for the others (Makefile).
//
// Frame contract (port/rr2.py, RR2.frame, fast mode):
//  - inputs: float32 arrays (H0, W0, ld) in device memory: colour (ld >= 3), depth (1), motion vectors in
//    pixels (2), normals (>= 3), roughness (1), diffuse albedo (>= 3), specular albedo (>= 3);
//  - output: float32 (H, W, 3) linear colour at the padded size H, W (H0, W0 rounded up to multiples of 32;
//    the image is its top-left H0 x W0 corner), valid once the recorded commands have executed;
//  - rr2vk_record advances the history: every recorded frame must be submitted exactly once, in order.
//    It starts and ends with a full memory barrier, so the inputs may be written by the commands before it
//    and the output read by the commands after it in the same queue.
#pragma once
#define VK_ENABLE_BETA_EXTENSIONS
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_beta.h>

#ifdef _WIN32
#define RR2VK_API __declspec(dllexport)
#else
#define RR2VK_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RR2VK RR2VK;

typedef struct {
    VkDeviceAddress colour, depth, mv, normals, rough, dalb, salb;
    int ld[7];   // channels per pixel of each input, in that order
} RR2VKInputs;

// Load the kernels (`cubin`: a cubin / PTX file, or the directory of rr2_sm<NN>.cubin and rr2.ptx, picked by
// the device's compute capability) and the weight pack for frames of W0 x H0. The weights are uploaded
// through `queue` (of family `family`), which the call waits on. Returns null on failure (message on stderr).
RR2VK_API RR2VK *rr2vk_create(VkPhysicalDevice pd, VkDevice dev, VkQueue queue, uint32_t family, const char *cubin,
                    const char *pack, int W0, int H0);
RR2VK_API void rr2vk_destroy(RR2VK *r);

// Record one frame: jitter (x, y) is this frame's sub-pixel offset, reset drops the history.
RR2VK_API void rr2vk_record(RR2VK *r, VkCommandBuffer cb, const RR2VKInputs *in, float jx, float jy, int reset);

// The output buffer: float32 (H, W, 3); H, W: the padded size.
RR2VK_API VkDeviceAddress rr2vk_output(const RR2VK *r, int *H, int *W);
RR2VK_API VkBuffer rr2vk_output_buffer(const RR2VK *r, VkDeviceSize *offset);

// The same calls with all arguments in one struct, for callers that can only pass pointers (Vesu, through
// LWJGL's JNI.callPI / callPV). Layouts are fixed (64-bit): see net.vesu.vulkan.Rr2Denoiser.
typedef struct {
    VkPhysicalDevice pd;      // 0
    VkDevice dev;             // 8
    VkQueue queue;            // 16
    const char *cubin;        // 24
    const char *pack;         // 32
    uint32_t family;          // 40
    int W0, H0;               // 44, 48
    RR2VK *out;               // 56: the instance, null on failure
    VkDeviceAddress outAddr;  // 64: rr2vk_output
    VkBuffer outBuf;          // 72: rr2vk_output_buffer
    VkDeviceSize outOff;      // 80
    int H, W;                 // 88, 92: the padded size
} RR2VKCreateArgs;
// Returns 0 on success.
RR2VK_API int rr2vk_create_args(RR2VKCreateArgs *a);

typedef struct {
    RR2VK *r;                 // 0
    VkCommandBuffer cb;       // 8
    RR2VKInputs in;           // 16 (7 addresses, 7 ints, 4 bytes padding)
    float jx, jy;             // 104, 108
    int reset;                // 112
} RR2VKRecordArgs;
RR2VK_API void rr2vk_record_args(const RR2VKRecordArgs *a);

// Build the weight pack `out` (written through out.tmp, then renamed) from the pinned source library `src`
// (size and every byte range checked against rr2vk_src.h) and the base pack `base` (rr2vk/export.py
// --base). Needs no GPU. Returns 0 on success (message on stderr otherwise).
RR2VK_API int rr2vk_build_pack(const char *src, const char *base, const char *out);

#ifdef __cplusplus
}
#endif
