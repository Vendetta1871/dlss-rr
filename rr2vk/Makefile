# rr2vk: the kernels (port/rr2_kernels.cu without the torch wrappers) as cubins per major compute capability
# plus PTX for the others, the runtime for Linux and Windows (mingw-w64 cross build), its standalone test host
# (rr2vk/verify.py) and the base pack. Output: build/rr2vk/.
#   make           kernels, librr2vk.so, librr2vk_host.so
#   make dist      also rr2vk.dll and rr2vk.base: everything a distribution ships
NVCC ?= /opt/cuda/bin/nvcc
MINGW ?= x86_64-w64-mingw32-g++
PYTHON ?= ../.venv313/bin/python
OUT ?= ../build/rr2vk
SMS := 70 80 90 120
KERNELS := $(foreach s,$(SMS),$(OUT)/rr2_sm$(s).cubin) $(OUT)/rr2.ptx
CU := ../port/rr2_kernels.cu ../port/rr2_params.h
RT := rr2vk.cpp rr2vk_pack.cpp
HDR := rr2vk.h rr2vk_src.h ../port/rr2_params.h
CXXFLAGS := -O2 -std=c++17 -Wall -shared

all: $(KERNELS) $(OUT)/librr2vk_host.so $(OUT)/librr2vk.so
dist: all $(OUT)/rr2vk.dll $(OUT)/rr2vk.base

$(OUT)/rr2_sm%.cubin: $(CU)
	@mkdir -p $(OUT)
	$(NVCC) -arch=sm_$* -cubin -O3 -DRR2_CUBIN -Wno-deprecated-gpu-targets -o $@ $<

$(OUT)/rr2.ptx: $(CU)
	@mkdir -p $(OUT)
	$(NVCC) -arch=compute_70 -ptx -O3 -DRR2_CUBIN -Wno-deprecated-gpu-targets -o $@ $<

# The runtime with the test host (links the system Vulkan loader for its own device).
$(OUT)/librr2vk_host.so: $(RT) rr2vk_host.cpp $(HDR)
	@mkdir -p $(OUT)
	$(CXX) $(CXXFLAGS) -fPIC -o $@ $(RT) rr2vk_host.cpp -lvulkan -ldl

# The runtime alone, loaded by Vesu (net.vesu.vulkan.Rr2Denoiser): resolves Vulkan from the loaded loader.
$(OUT)/librr2vk.so: $(RT) $(HDR)
	@mkdir -p $(OUT)
	$(CXX) $(CXXFLAGS) -fPIC -fvisibility=hidden -o $@ $(RT) -ldl

# Windows: the Vulkan headers alone (not the rest of /usr/include) and a static C++ runtime.
$(OUT)/rr2vk.dll: $(RT) $(HDR)
	@mkdir -p $(OUT)/winhdr
	ln -sfn /usr/include/vulkan $(OUT)/winhdr/vulkan
	ln -sfn /usr/include/vk_video $(OUT)/winhdr/vk_video
	$(MINGW) $(CXXFLAGS) -isystem $(OUT)/winhdr -static -static-libgcc -static-libstdc++ -s -o $@ $(RT)

$(OUT)/rr2vk.base: export.py ../port/rr2.py ../port/hwmath.py
	@mkdir -p $(OUT)
	$(PYTHON) export.py --base $@

clean:
	rm -rf $(KERNELS) $(OUT)/rr2.cubin $(OUT)/librr2vk_host.so $(OUT)/librr2vk.so $(OUT)/rr2vk.dll $(OUT)/rr2vk.base $(OUT)/winhdr

.PHONY: all dist clean
