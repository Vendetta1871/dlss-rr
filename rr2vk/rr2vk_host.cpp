// Standalone host for rr2vk (tests and benchmarks, rr2vk/verify.py through ctypes): its own Vulkan instance
// and device with VK_NV_cuda_kernel_launch, the inputs uploaded from host arrays, the output read back.
#include "rr2vk.h"

#include <cstdio>
#include <cstring>
#include <vector>

namespace {

struct Buf {
    VkBuffer b = VK_NULL_HANDLE;
    VkDeviceMemory m = VK_NULL_HANDLE;
    VkDeviceAddress a = 0;
    void *p = nullptr;
    size_t size = 0;
};

struct Host {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q;
    uint32_t family = 0;
    VkCommandPool pool;
    VkCommandBuffer cb;
    VkFence fence;
    VkQueryPool qp;
    float tperiod = 1.f;
    RR2VK *r = nullptr;
    int H0, W0, H, W, ld[7];
    Buf in[7], stage_in[7], stage_out;

    bool buf(Buf &b, size_t size, bool host) {
        b.size = size;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = size;
        bi.usage = host ? VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                        : VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (vkCreateBuffer(dev, &bi, nullptr, &b.b) != VK_SUCCESS) return false;
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(dev, b.b, &mr);
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(pd, &mp);
        const VkMemoryPropertyFlags want = host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                                      VK_MEMORY_PROPERTY_HOST_CACHED_BIT
                                                : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        int t = -1;
        for (uint32_t i = 0; i < mp.memoryTypeCount && t < 0; i++)
            if ((mr.memoryTypeBits >> i & 1) && (mp.memoryTypes[i].propertyFlags & want) == want) t = i;
        if (t < 0) return false;
        VkMemoryAllocateFlagsInfo fi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, host ? nullptr : &fi};
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = t;
        if (vkAllocateMemory(dev, &ai, nullptr, &b.m) != VK_SUCCESS) return false;
        vkBindBufferMemory(dev, b.b, b.m, 0);
        if (host) return vkMapMemory(dev, b.m, 0, size, 0, &b.p) == VK_SUCCESS;
        VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        da.buffer = b.b;
        b.a = vkGetBufferDeviceAddress(dev, &da);
        return true;
    }
    void freebuf(Buf &b) {
        if (b.b) vkDestroyBuffer(dev, b.b, nullptr);
        if (b.m) vkFreeMemory(dev, b.m, nullptr);
        b = Buf{};
    }
    bool submit() {
        vkEndCommandBuffer(cb);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        vkResetFences(dev, 1, &fence);
        if (vkQueueSubmit(q, 1, &si, fence) != VK_SUCCESS) return false;
        const VkResult w = vkWaitForFences(dev, 1, &fence, VK_TRUE, 60000000000ull);
        if (w != VK_SUCCESS) { fprintf(stderr, "rr2vk_host: frame failed (%d)\n", w); return false; }
        return true;
    }
    void begin() {
        vkResetCommandBuffer(cb, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cb, &bi);
        vkCmdResetQueryPool(cb, qp, 0, 2);
    }
    double elapsed() {
        uint64_t t[2];
        vkGetQueryPoolResults(dev, qp, 0, 2, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        return (t[1] - t[0]) * tperiod * 1e-6;
    }
    RR2VKInputs inputs() const {
        RR2VKInputs x;
        VkDeviceAddress *a = &x.colour;
        for (int j = 0; j < 7; j++) { a[j] = in[j].a; x.ld[j] = ld[j]; }
        return x;
    }
};

}   // namespace

extern "C" void rr2vkh_close(void *hp);

// a Vulkan device with VK_NV_cuda_kernel_launch and buffer device addresses; frames of W0 x H0 with the
// input channel counts ld (colour, depth, mv, normals, rough, dalb, salb)
extern "C" void *rr2vkh_open(const char *cubin, const char *pack, int W0, int H0, const int *ld) {
    Host *h = new Host;
    h->H0 = H0; h->W0 = W0;
    memcpy(h->ld, ld, sizeof h->ld);
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ii{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ii.pApplicationInfo = &app;
    if (vkCreateInstance(&ii, nullptr, &h->inst) != VK_SUCCESS) { delete h; return nullptr; }
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(h->inst, &n, nullptr);
    std::vector<VkPhysicalDevice> pds(n);
    vkEnumeratePhysicalDevices(h->inst, &n, pds.data());
    for (VkPhysicalDevice p : pds) {   // the first device that has the extension
        uint32_t ne = 0;
        vkEnumerateDeviceExtensionProperties(p, nullptr, &ne, nullptr);
        std::vector<VkExtensionProperties> ex(ne);
        vkEnumerateDeviceExtensionProperties(p, nullptr, &ne, ex.data());
        for (auto &e : ex)
            if (!strcmp(e.extensionName, VK_NV_CUDA_KERNEL_LAUNCH_EXTENSION_NAME)) h->pd = p;
        if (h->pd) break;
    }
    if (!h->pd) { fprintf(stderr, "rr2vk_host: no device with %s\n", VK_NV_CUDA_KERNEL_LAUNCH_EXTENSION_NAME); rr2vkh_close(h); return nullptr; }
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(h->pd, &props);
    h->tperiod = props.limits.timestampPeriod;

    vkGetPhysicalDeviceQueueFamilyProperties(h->pd, &n, nullptr);
    std::vector<VkQueueFamilyProperties> qf(n);
    vkGetPhysicalDeviceQueueFamilyProperties(h->pd, &n, qf.data());
    while (!(qf[h->family].queueFlags & VK_QUEUE_COMPUTE_BIT)) h->family++;
    float prio = 1.f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = h->family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkPhysicalDeviceCudaKernelLaunchFeaturesNV ckf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUDA_KERNEL_LAUNCH_FEATURES_NV};
    ckf.cudaKernelLaunchFeatures = VK_TRUE;
    VkPhysicalDeviceBufferDeviceAddressFeatures bda{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES, &ckf};
    bda.bufferDeviceAddress = VK_TRUE;
    const char *ext[] = {VK_NV_CUDA_KERNEL_LAUNCH_EXTENSION_NAME};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &bda};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = ext;
    if (vkCreateDevice(h->pd, &dci, nullptr, &h->dev) != VK_SUCCESS) { rr2vkh_close(h); return nullptr; }
    vkGetDeviceQueue(h->dev, h->family, 0, &h->q);
    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = h->family;
    vkCreateCommandPool(h->dev, &cpi, nullptr, &h->pool);
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = h->pool;
    cai.commandBufferCount = 1;
    vkAllocateCommandBuffers(h->dev, &cai, &h->cb);
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    vkCreateFence(h->dev, &fci, nullptr, &h->fence);
    VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpi.queryCount = 2;
    vkCreateQueryPool(h->dev, &qpi, nullptr, &h->qp);

    h->r = rr2vk_create(h->pd, h->dev, h->q, h->family, cubin, pack, W0, H0);
    if (!h->r) { rr2vkh_close(h); return nullptr; }
    rr2vk_output(h->r, &h->H, &h->W);
    for (int j = 0; j < 7; j++) {
        const size_t bytes = (size_t)H0 * W0 * ld[j] * 4;
        if (!h->buf(h->in[j], bytes, false) || !h->buf(h->stage_in[j], bytes, true)) { rr2vkh_close(h); return nullptr; }
    }
    if (!h->buf(h->stage_out, (size_t)h->H * h->W * 12, true)) { rr2vkh_close(h); return nullptr; }
    return h;
}

extern "C" void rr2vkh_close(void *hp) {
    Host *h = static_cast<Host *>(hp);
    if (!h) return;
    if (h->dev) {
        vkDeviceWaitIdle(h->dev);
        rr2vk_destroy(h->r);
        for (int j = 0; j < 7; j++) { h->freebuf(h->in[j]); h->freebuf(h->stage_in[j]); }
        h->freebuf(h->stage_out);
        if (h->qp) vkDestroyQueryPool(h->dev, h->qp, nullptr);
        if (h->fence) vkDestroyFence(h->dev, h->fence, nullptr);
        if (h->pool) vkDestroyCommandPool(h->dev, h->pool, nullptr);
        vkDestroyDevice(h->dev, nullptr);
    }
    if (h->inst) vkDestroyInstance(h->inst, nullptr);
    delete h;
}

// one frame: upload the 7 inputs (float32 (H0, W0, ld)), run, read the output (float32 (H, W, 3), the padded
// size); gpu_ms: the GPU time of the frame's commands (timestamps around rr2vk_record)
extern "C" int rr2vkh_frame(void *hp, const float *const *in, float jx, float jy, int reset, float *out, double *gpu_ms) {
    Host *h = static_cast<Host *>(hp);
    h->begin();
    for (int j = 0; j < 7; j++) {
        memcpy(h->stage_in[j].p, in[j], h->in[j].size);
        VkBufferCopy bc{0, 0, h->in[j].size};
        vkCmdCopyBuffer(h->cb, h->stage_in[j].b, h->in[j].b, 1, &bc);
    }
    const RR2VKInputs x = h->inputs();
    vkCmdWriteTimestamp(h->cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, h->qp, 0);
    rr2vk_record(h->r, h->cb, &x, jx, jy, reset);
    vkCmdWriteTimestamp(h->cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, h->qp, 1);
    VkDeviceSize off;
    VkBuffer ob = rr2vk_output_buffer(h->r, &off);
    VkBufferCopy bc{off, 0, h->stage_out.size};
    vkCmdCopyBuffer(h->cb, ob, h->stage_out.b, 1, &bc);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(h->cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    if (!h->submit()) return 1;
    if (gpu_ms) *gpu_ms = h->elapsed();
    memcpy(out, h->stage_out.p, h->stage_out.size);
    return 0;
}

// n frames of the inputs of the last rr2vkh_frame in one command buffer: mean GPU ms per frame
extern "C" double rr2vkh_bench(void *hp, int n, float jx, float jy) {
    Host *h = static_cast<Host *>(hp);
    h->begin();
    const RR2VKInputs x = h->inputs();
    vkCmdWriteTimestamp(h->cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, h->qp, 0);
    for (int i = 0; i < n; i++) rr2vk_record(h->r, h->cb, &x, jx, jy, 0);
    vkCmdWriteTimestamp(h->cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, h->qp, 1);
    if (!h->submit()) return -1.0;
    return h->elapsed() / n;
}
