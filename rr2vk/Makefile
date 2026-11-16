# rr2vk: the kernel cubin (port/rr2_kernels.cu without the torch wrappers) and the runtime with its
# standalone test host as a shared library (rr2vk/verify.py). Output: build/rr2vk/.
NVCC ?= /opt/cuda/bin/nvcc
ARCH ?= sm_70
OUT ?= ../build/rr2vk

all: $(OUT)/rr2.cubin $(OUT)/librr2vk_host.so $(OUT)/librr2vk.so

$(OUT)/rr2.cubin: ../port/rr2_kernels.cu ../port/rr2_params.h
	@mkdir -p $(OUT)
	$(NVCC) -arch=$(ARCH) -cubin -O3 -DRR2_CUBIN -o $@ $<

$(OUT)/librr2vk_host.so: rr2vk.cpp rr2vk_host.cpp rr2vk.h ../port/rr2_params.h
	@mkdir -p $(OUT)
	$(CXX) -O2 -std=c++17 -Wall -shared -fPIC -o $@ rr2vk.cpp rr2vk_host.cpp -lvulkan

# The runtime alone (no test host), loaded by Vesu (net.vesu.vulkan.Rr2Denoiser).
$(OUT)/librr2vk.so: rr2vk.cpp rr2vk.h ../port/rr2_params.h
	@mkdir -p $(OUT)
	$(CXX) -O2 -std=c++17 -Wall -shared -fPIC -o $@ rr2vk.cpp -lvulkan

clean:
	rm -f $(OUT)/rr2.cubin $(OUT)/librr2vk_host.so $(OUT)/librr2vk.so

.PHONY: all clean
