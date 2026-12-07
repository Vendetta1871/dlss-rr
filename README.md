# rr2

> **Archived.** This project is no longer developed: it turned out to be a dead
> end for Vesu. The code is published as is under the GPL-3.0 for anyone who
> wants to continue it; issues and pull requests are not handled.

A real-time neural denoiser for path-traced rendering: a Swin-transformer UNet
over the noisy frame and its guide buffers (depth, motion vectors, normals,
roughness, diffuse / specular albedo), with temporal accumulation at 1.5x the
render resolution. It was written as the denoiser of
[Vesu](https://github.com/Vendetta1871/vulkanmod-legacy), a Vulkan renderer for
Minecraft 1.12.2.

Three implementations of the same network:

- **`port/rr2.py`, `RR2()`** — PyTorch reference. Emulates every fp16 / fp32
  rounding step of the GPU kernels in float64 (`port/hwmath.py`), so its output
  is bit-exact; seconds per frame.
- **`RR2(exact=False)`** — fused CUDA kernels (`port/rr2_kernels.cu`) for the
  Volta tensor cores (`mma.m8n8k4`): one kernel per transformer block with the
  attention in registers, 23 launches per frame, no host synchronisation.
- **`rr2vk/`** — native Vulkan runtime for Linux and Windows: the same kernels
  (cubins for compute capability 7.x / 8.x / 9.x / 12.x, PTX for the others),
  launched through `VK_NV_cuda_kernel_launch` on Vulkan buffers and recorded into
  the renderer's own command buffer (no CUDA context, no interop, no Vulkan
  import library). Bit-identical to the torch fast mode.

Fast mode on a Tesla V100: 4.5 ms at 960x540, 6.7 ms at 1280x720, 13.8 ms at
1920x1080. Any input size works (padded to multiples of 32 and cropped).

## Weights

Trained weights are **not** part of this repository. `RR2` loads
`local/rr2_logical.safetensors` and `local/rr2_tables.npz`; `rr2vk/export.py`
turns them into the runtime's weight pack (`local/rr2vk.pack`, format in the
script header).

The runtime can also build the pack itself, without Python or a GPU:
`rr2vk_build_pack(src, base, out)` (`rr2vk/rr2vk_pack.cpp`) reads the weights
from a pinned source library (byte ranges and hashes in `rr2vk/rr2vk_src.h`)
and adds the tables and constants of `rr2vk.base` (`rr2vk/export.py --base`).
Its output is byte-identical to `export.py`. Vesu calls it on first use.

The exact mode additionally needs the hardware approximation tables
`local/hwtab_sm70.npz` and `local/hwtab_sm80.npz` (MUFU EX2/LG2/RCP/SQRT/TANH
results and the SNORM8 texture filter, measured on the GPUs).

## Usage

```sh
# PyTorch (torch with sm_70 kernels, e.g. 2.6.0+cu124)
python port/bench_synth.py                 # synthetic scene: PSNR / SSIM / flicker
python port/verify_ref.py --fast           # recorded sequence vs reference output

# Vulkan runtime
make -C rr2vk                              # build/rr2vk: rr2_sm{70,80,90,120}.cubin, rr2.ptx,
                                           #   librr2vk.so, librr2vk_host.so
make -C rr2vk dist                         # + rr2vk.dll (mingw-w64) and rr2vk.base
python rr2vk/export.py                     # weight pack
python rr2vk/verify.py                     # rr2vk vs torch fast mode + timing
```

The CUDA kernels are JIT-built into `build/` on first use (~3 min; nvcc via
`CUDA_PATH`, plus `NVCC_CCBIN` when the host compiler is newer than nvcc
supports). The C API is in `rr2vk/rr2vk.h`.

## Layout

- `port/rr2.py` — the network and the frame pipeline (auto exposure, input
  features, encoder / decoder, colour pyramid, post upsample and temporal
  accumulation, history pyramids)
- `port/hwmath.py` — bit-exact fp16 / fp32 GPU arithmetic in PyTorch
- `port/rr2_kernels.cu`, `port/rr2_params.h` — fused CUDA kernels
- `rr2vk/` — Vulkan runtime, weight-pack export, verification

## License

The code is licensed under the GNU General Public License v3.0 (`LICENSE`).
NVIDIA's weights, tables and binaries are not part of the repository and are
not covered by it; they stay under NVIDIA's own license.
