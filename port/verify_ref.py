# Run RR2 over a recorded test sequence and compare every frame with the
# reference output (<outdir>/f*_official.f32) and with the ground truth
# (<indir>/f*_gt.f32). The sequence is not part of the repository.
#
# Usage: .venv313/bin/python port/verify_ref.py [--frames 8] [--fast]
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rr2 import RR2

ROOT = Path(__file__).resolve().parent.parent
DUMP = ROOT / "dump"


def halton(i, b):
    f, r = 1.0, 0.0
    while i > 0:
        f /= b
        r += f * (i % b)
        i //= b
    return r


JITTER_TXT = Path(__file__).resolve().parent.parent / "dump/inputs/jitter.txt"


def jitter(t):
    """Jitter of the test sequence: Halton(2, 3) from index 1, minus 0.5. The sequence was rendered
    with the values of <indir>/jitter.txt (6 decimals) parsed with sscanf("%f"), so that file, rounded
    to fp32, is used; the exact Halton value is the fallback."""
    if JITTER_TXT.exists():
        rows = JITTER_TXT.read_text().split("\n")
        if t < len(rows) and rows[t].strip():
            return tuple(float(np.float32(v)) for v in rows[t].split()[:2])
    return halton(t + 1, 2) - 0.5, halton(t + 1, 3) - 0.5


def load(t, res, indir):
    def r(name, dt, ch):
        return torch.from_numpy(np.fromfile(indir / f"f{t}_{name}", dtype=dt).reshape(res, res, ch).astype(np.float32))
    return {"colour": r("color.f16", np.float16, 4), "depth": r("depth.f32", np.float32, 1),
            "mv": r("mv.f32", np.float32, 2), "normals": r("normals.f32", np.float32, 4),
            "rough": r("rough.f32", np.float32, 1), "dalb": r("dalb.f16", np.float16, 4),
            "salb": r("salb.f16", np.float16, 4)}


def psnr(a, b):
    mse = np.mean((np.clip(a, 0, 1) - np.clip(b, 0, 1)) ** 2)
    return 10 * np.log10(1.0 / mse) if mse > 0 else 99.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--indir", default=str(DUMP / "inputs"))
    ap.add_argument("--outdir", default=str(DUMP / "out"))
    ap.add_argument("--fast", action="store_true", help="fast (not bit-exact) mode")
    args = ap.parse_args()
    indir, outdir = Path(args.indir), Path(args.outdir)
    model = RR2(exact=not args.fast)
    print("device", model.dev, "mode", "fast" if args.fast else "exact")
    rows = []
    for t in range(args.frames):
        inp = load(t, args.res, indir)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.frame(inp, jitter(t), reset=(t == 0)).cpu().numpy()
        dt = time.perf_counter() - t0
        off = np.fromfile(outdir / f"f{t}_official.f32", np.float32).reshape(args.res, args.res, 3)
        gt = np.fromfile(indir / f"f{t}_gt.f32", np.float32).reshape(args.res, args.res, 3)
        noisy = np.fromfile(indir / f"f{t}_color.f16", np.float16).reshape(args.res, args.res, 4)[..., :3].astype(np.float32)
        r = (psnr(out, off), psnr(out, gt), psnr(off, gt), psnr(noisy, gt))
        rows.append(r)
        print(f"f{t}: vs reference {r[0]:6.2f} dB | vs GT: rr2 {r[1]:6.2f}  reference {r[2]:6.2f}  noisy {r[3]:6.2f}"
              f" | k {model.debug['state'][0]:.6f} | {dt:.2f} s")
    m = np.mean(rows, 0)
    print(f"mean: vs reference {m[0]:.2f} dB | vs GT: rr2 {m[1]:.2f}  reference {m[2]:.2f}  noisy {m[3]:.2f}")


if __name__ == "__main__":
    main()
