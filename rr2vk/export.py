# Weight pack of the native Vulkan runtime (rr2vk.cpp): every device array and launch constant of the
# fast-mode frame (port/rr2.py, RR2._frame_fast), taken from the same RR2 methods the torch path uses, so
# both paths launch the kernels on identical data.
#
# Usage: .venv313/bin/python rr2vk/export.py [out]   (default: local/rr2vk.pack; weights are not part of
# the repository: the pack is built from local/rr2_logical.safetensors on the target machine.)
#        .venv313/bin/python rr2vk/export.py --base [out]   (default: build/rr2vk/rr2vk.base): only the
# arrays that do not come from the weights (hardware tables, launch constants); rr2vk_build_pack
# (rr2vk_pack.cpp) adds the weight arrays to it.
#
# Format (little endian): "RR2VKPK1", u32 n, u32 0, n entries {char name[56], u32 dtype (0 f16, 1 f32,
# 2 i32), u32 count, u64 offset}, then the data; offsets are relative to the end of the entry table and
# 256-byte aligned.
import struct
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "port"))
from rr2 import CH, DEC, DEC_SHIFT, ENC, H16, POST_GAIN, RR2, _W_ODD  # noqa: E402
import hwmath as hw  # noqa: E402

BLOCK_ARRAYS = ("Wq", "Wk", "pos", "Wo", "bo", "W1", "b1", "W2", "b2")   # RR2.kw order


def weights(m, add):
    """The arrays that come from the weights, in pack order (rr2vk_build_pack writes the same ones)."""
    pres = [f"enc.stage{s}.block0." for s in range(6)] + \
           [f"dec.stage{s}.block{b}." for s in range(5) for b in range(2)]
    for pre in pres:
        for n, t in zip(BLOCK_ARRAYS, m.kw(pre)):
            add(pre + n, t)
    # block prologues (RR2.kpro): enc0 embed (mode 3), enc1 patch merge (1), decoder up-projections (2)
    for mode, s in ((3, 0), (1, 1)) + tuple((2, s) for s in range(5)):
        for j, t in enumerate(m.kpro(mode, s)):
            if t.numel():
                add(f"pro{mode}.{s}.{j}", t)
    for s in range(1, 5):
        Wp, bp = m.kpool(s, CH[s])
        add(f"pool{s}.W", Wp)
        add(f"pool{s}.b", bp)
    for name in [f"enc.stage{s}.hkpn" for s in range(6)] + [f"dec.stage{s}.kpn" for s in range(1, 5)]:
        Wk, bk = m.khead(name)
        add(name + ".W", Wk)
        add(name + ".b", np.array(bk, np.float32))
    for pre in [f"enc.stage{s}." for s in range(6)] + [f"dec.stage{s}." for s in range(5)]:
        add(pre + "scale", np.array([H16(float(m.Wt[pre + "scale"][0]))], np.float32))
    add("noise", m.noise)
    add("lut", m.lut)


def base_arrays(add):
    """The arrays that do not come from the weights: hardware tables and launch constants."""
    for n in ("TANH16", "EX216", "TANHRHO"):
        add("tab." + n, hw.hwtable(n, "cpu").float())
    # launch constants: ENC rows a1, a2, sx, sy; DEC rows hs, a1, a2, b1, b2; DEC_SHIFT; the post gain; the
    # downsample filter (all fp16 values except the gain)
    add("const.enc", np.array([[H16(ENC[s][0]), H16(ENC[s][1]), *ENC[s][2]] for s in range(6)], np.float32))
    add("const.dec", np.array([[H16(DEC[s][0]), *map(H16, DEC[s][1]), *map(H16, DEC[s][2])] for s in range(5)],
                              np.float32))
    add("const.dec_shift", np.array(DEC_SHIFT, np.float32))
    add("const.post_gain", np.array([POST_GAIN], np.float32))
    add("const.ds_w", np.array([H16(w) for w in _W_ODD], np.float32))


def main():
    base = "--base" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--base"]
    out = Path(args[0]) if args else ROOT / ("build/rr2vk/rr2vk.base" if base else "local/rr2vk.pack")
    ents = []

    def add(name, t):
        a = t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)
        a = a.astype({np.float16: np.float16, np.float32: np.float32, np.float64: np.float32,
                      np.int32: np.int32, np.int64: np.int32}[a.dtype.type])
        assert len(name) < 56 and a.size, name
        ents.append((name, a))

    if not base:
        weights(RR2(exact=False), add)
    base_arrays(add)

    table, data = [], bytearray()
    for name, a in ents:
        off = (len(data) + 255) & ~255
        data += bytes(off - len(data)) + a.tobytes()
        dt = {np.float16: 0, np.float32: 1, np.int32: 2}[a.dtype.type]
        table.append(struct.pack("<56sIIQ", name.encode(), dt, a.size, off))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        f.write(b"RR2VKPK1" + struct.pack("<II", len(table), 0) + b"".join(table) + bytes(data))
    print(f"{out}: {len(table)} arrays, {len(data) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
