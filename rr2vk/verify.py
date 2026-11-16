# rr2vk against the torch fast mode: the recorded test sequence through both (port/verify_ref.py
# loader), the outputs compared value by value and with the reference output; then the GPU time of a
# frame at --bench-res through Vulkan.
#
# Usage: make -C rr2vk && .venv313/bin/python rr2vk/export.py && .venv313/bin/python rr2vk/verify.py
import argparse
import ctypes
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "port"))
from rr2 import RR2  # noqa: E402
from verify_ref import DUMP, jitter, load, psnr  # noqa: E402

NAMES = ("colour", "depth", "mv", "normals", "rough", "dalb", "salb")


class RR2VK:
    """The standalone rr2vk host (librr2vk_host.so) for frames of W0 x H0."""

    def __init__(self, W0, H0, ld, build=ROOT / "build/rr2vk", pack=ROOT / "local/rr2vk.pack"):
        self.lib = ctypes.CDLL(str(build / "librr2vk_host.so"))
        self.lib.rr2vkh_open.restype = ctypes.c_void_p
        self.lib.rr2vkh_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
                                         ctypes.POINTER(ctypes.c_int)]
        self.lib.rr2vkh_frame.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_float,
                                          ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
                                          ctypes.POINTER(ctypes.c_double)]
        self.lib.rr2vkh_bench.restype = ctypes.c_double
        self.lib.rr2vkh_bench.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_float]
        self.lib.rr2vkh_close.argtypes = [ctypes.c_void_p]
        self.ld = list(ld)
        self.h = self.lib.rr2vkh_open(str(build / "rr2.cubin").encode(), str(pack).encode(), W0, H0,
                                      (ctypes.c_int * 7)(*self.ld))
        if not self.h:
            raise RuntimeError("rr2vk: initialisation failed")
        self.H, self.W = (H0 + 31) // 32 * 32, (W0 + 31) // 32 * 32
        self.H0, self.W0 = H0, W0

    def frame(self, inp, jit, reset):
        arrs = [np.ascontiguousarray(inp[n].cpu().numpy(), np.float32) for n in NAMES]
        assert [a.shape[-1] for a in arrs] == self.ld
        out = np.empty((self.H, self.W, 3), np.float32)
        ms = ctypes.c_double()
        ptrs = (ctypes.c_void_p * 7)(*[a.ctypes.data for a in arrs])
        jx, jy = (float(np.float32(v)) for v in jit)
        if self.lib.rr2vkh_frame(self.h, ptrs, jx, jy, int(reset), out.ctypes.data, ctypes.byref(ms)):
            raise RuntimeError("rr2vk: frame failed")
        return out[:self.H0, :self.W0], ms.value

    def bench(self, n, jit=(0.25, -0.25)):
        return self.lib.rr2vkh_bench(self.h, n, *jit)

    def close(self):
        self.lib.rr2vkh_close(self.h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--bench-res", default="1920x1080", help="WxH of the timing run (empty: none)")
    args = ap.parse_args()
    indir, outdir = DUMP / "inputs", DUMP / "out"
    model = RR2(exact=False)
    vk = None
    for t in range(args.frames):
        inp = load(t, args.res, indir)
        if vk is None:
            vk = RR2VK(args.res, args.res, [inp[n].shape[-1] for n in NAMES])
        with torch.no_grad():
            ref = model.frame(inp, jitter(t), reset=(t == 0)).cpu().numpy()
        out, ms = vk.frame(inp, jitter(t), t == 0)
        off = np.fromfile(outdir / f"f{t}_official.f32", np.float32).reshape(args.res, args.res, 3)
        nd = int(np.sum(out.view(np.uint32) != ref.view(np.uint32)))
        print(f"f{t}: rr2vk vs torch fast: {nd} differing values (max |d| {np.abs(out - ref).max():.3g}) | "
              f"rr2vk vs reference {psnr(out, off):.2f} dB, torch fast {psnr(ref, off):.2f} dB | {ms:.2f} ms")
    if vk is not None:
        vk.close()
    if args.bench_res:
        W, H = map(int, args.bench_res.split("x"))
        g = torch.Generator().manual_seed(0)
        inp = {n: torch.rand(H, W, c, generator=g) for n, c in zip(NAMES, (4, 1, 2, 4, 1, 4, 4))}
        inp["mv"] = (inp["mv"] - 0.5) * 4
        vk = RR2VK(W, H, [4, 1, 2, 4, 1, 4, 4])
        vk.frame(inp, (0.1, -0.2), True)
        for _ in range(3):
            vk.frame(inp, (0.1, -0.2), False)
        print(f"{W}x{H}: {vk.bench(20):.2f} ms per frame (GPU, 20 frames in one command buffer)")
        vk.close()


if __name__ == "__main__":
    main()
