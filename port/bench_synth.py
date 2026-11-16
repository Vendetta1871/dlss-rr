# Synthetic denoising benchmark for the RR2 PyTorch implementation.
#
# Renders a tiny analytic scene (moving shapes, depth, normals, known motion
# vectors), simulates a 1spp noisy render, runs the port, and reports:
#   - PSNR/SSIM of (noisy vs GT), (denoised vs GT)
#   - temporal flicker: mean |diff| between consecutive denoised frames on
#     static background regions (where GT frames are identical)
#
# This validates that the network *denoises*; bit-level checks against a recorded
# reference sequence are in verify_ref.py.

import argparse
import math

import numpy as np
import torch

from rr2 import RR2


def render_gt(t: int, res: int, device):
    """Analytic scene: sky gradient + 2 moving spheres + static quad."""
    y, x = torch.meshgrid(
        torch.linspace(0, 1, res, device=device),
        torch.linspace(0, 1, res, device=device), indexing="ij")
    tt = t * 0.05
    rgb = torch.stack([0.25 + 0.5 * y, 0.35 + 0.2 * x, 0.6 - 0.4 * y], 0)
    depth = torch.full((1, res, res), 0.9, device=device)
    normal = torch.zeros(3, res, res, device=device)
    normal[2] = 1.0  # facing camera
    mv = torch.zeros(2, res, res, device=device)

    # sphere 1: moves diagonally, has proper-ish depth + normals
    cx, cy, r = 0.3 + 0.35 * math.sin(tt), 0.45 + 0.25 * math.cos(tt * 0.7), 0.18
    d2 = (x - cx) ** 2 + (y - cy) ** 2
    m = (d2 < r * r)
    z = torch.sqrt(torch.clamp(r * r - d2, min=0)) / r
    depth[0][m] = 0.5 - 0.2 * z[m]
    nx, ny = (x - cx) / r, (y - cy) / r
    normal[0][m] = nx[m] * z[m]
    normal[1][m] = ny[m] * z[m]
    normal[2][m] = torch.sqrt(torch.clamp(1 - nx[m] ** 2 - ny[m] ** 2, min=0))
    rgb[:, m] = torch.stack([0.9 - 0.4 * z[m], 0.3 + 0.5 * x[m], 0.2 + 0.6 * z[m]], 0)
    # analytic motion of the sphere surface (camera-static, object moves)
    vx = 0.35 * 0.05 * math.cos(tt)
    vy = -0.25 * 0.05 * 0.7 * math.sin(tt * 0.7)
    mv[0][m] = vx
    mv[1][m] = vy

    # static quad at bottom
    qm = y > 0.8
    rgb[:, qm] = torch.tensor([0.7, 0.6, 0.45], device=device)[:, None]
    depth[0][qm] = 0.6
    normal[:, qm] = torch.tensor([0.0, 0.3, 0.95], device=device)[:, None]

    return rgb, depth, normal, mv, (~m & ~qm)  # mask of static background


def add_noise(rgb, t, sigma=0.08):
    g = torch.Generator(device=rgb.device).manual_seed(1234 + t)
    return (rgb + torch.randn(rgb.shape, generator=g, device=rgb.device) * sigma).clamp(0, 1)


def psnr(a, b):
    mse = torch.mean((a - b) ** 2)
    return -10 * torch.log10(mse.clamp_min(1e-10))


def ssim(a, b):
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu1, mu2 = a.mean(), b.mean()
    v1, v2 = a.var(), b.var()
    cov = ((a - mu1) * (b - mu2)).mean()
    return ((2 * mu1 * mu2 + c1) * (2 * cov + c2)) / ((mu1 ** 2 + mu2 ** 2 + c1) * (v1 + v2 + c2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--sigma", type=float, default=0.08)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = RR2(device=device)
    print(f"device={device} res={args.res} frames={args.frames}")

    prev_out = None
    rows = []
    for t in range(args.frames):
        gt_rgb, depth, normal, mv, static = render_gt(t, args.res, device)
        noisy = add_noise(gt_rgb, t, args.sigma)

        hwc = lambda t: t.permute(1, 2, 0)
        one = torch.ones(1, args.res, args.res, device=device)
        inp = {"colour": hwc(noisy), "depth": hwc(depth), "mv": hwc(mv * args.res),  # MVs in pixels
               "normals": hwc(normal), "rough": hwc(0.5 * one), "dalb": hwc(gt_rgb * 0.9),
               "salb": hwc(0.04 * one.expand(3, -1, -1))}
        with torch.no_grad():
            out = model.frame(inp, (0.0, 0.0), reset=(t == 0)).clamp(0, 1).permute(2, 0, 1)[None]

        p_n = psnr(noisy, gt_rgb).item()
        p_d = psnr(out[0], gt_rgb).item()
        s_d = ssim(out[0], gt_rgb).item()
        flick = None
        if prev_out is not None:
            d = (out[0] - prev_out).abs()[:, static].mean().item()
            flick = d
        rows.append((t, p_n, p_d, s_d, flick))
        print(f"f{t}: noisy={p_n:6.2f} dB  denoised={p_d:6.2f} dB  ssim={s_d:.4f}"
              + (f"  flick(static)={flick:.5f}" if flick is not None else ""))
        prev_out = out[0]

    pd = [r[2] for r in rows]
    print(f"\nmean denoised PSNR: {sum(pd)/len(pd):.2f} dB")


if __name__ == "__main__":
    main()
