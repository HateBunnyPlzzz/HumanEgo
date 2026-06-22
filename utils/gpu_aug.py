"""GPU-batched photometric augmentation — drop-in replacement for the CPU
``apply_photometric_aug`` hot path (the #1 remaining dataloader bottleneck,
~28% of per-sample time, proven un-speedable bit-identically on CPU).

This module ports every op of ``utils.utils_math.apply_photometric_aug`` to a
single fully-vectorized, on-device pass over a batch ``(B, 3, H, W)`` of float
images in [0, 1]. Per-sample randomness is preserved: each image in the batch
draws its OWN parameters / gates from the SAME distributions the CPU per-image
loop uses, so the augmentation DISTRIBUTION (aug set, probabilities, magnitude
ranges) is identical and training converges the same.

Pure torch only (torch / cv2 / numpy / scipy are the deploy image). No kornia,
no external CV deps.

=========================  PORT MAP (CPU -> GPU)  ============================
CPU op order (utils_math.apply_photometric_aug), per image:
    0. master gate           rand() > AUG_IMG_PROB  -> return input unchanged
    1. grayscale  (gate AUG_GRAY_PROB)   luma 0.2989/0.5870/0.1140
    2. hue+sat    (gate 0.5)             cv2 BGR2HSV, H += U(-delta,delta) %180,
                                         S *= U(*sat_range), clip[0,255]
    3. brightness  x += U(-1,1)*delta
    4. contrast    x = (x-mean)*c+mean,  c=1+U(-1,1)*delta, mean over (H,W) per-img
    5. gamma       g=clip(1+U(-1,1)*delta, .5, 1.5); x = clip01(x)**g
    6. noise       x += randn()*noise_std            (if noise_std>0)
    7. blur   (gate AUG_BLUR_PROB)        cv2.GaussianBlur ksize sigma=0 (auto)
    8. final clamp x = clip01(x)

GPU equivalents below keep the SAME order, SAME gate probabilities, and SAME
parameter distributions. Each gated op is applied via a per-sample boolean mask
(masked blend), so the FRACTION of images receiving each op matches the CPU
expectation exactly. Differences from the CPU path (all distribution-preserving)
are documented inline and summarized in ``gpu_photometric_aug.__doc__``.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch


# ----------------------------------------------------------------------------
# RGB <-> HSV in OpenCV's convention (H in [0,180), S,V in [0,255]).
#
# We replicate the cv2 ranges exactly so the hue-delta (degrees on the 0..180
# scale) and saturation-range (multiplicative on the 0..255 S channel) act with
# identical magnitude to the CPU path. Math is the standard hexcone HSV; cv2's
# H is degrees/2, S = (max-min)/max * 255, V = max*255 (for 8-bit input).
# We operate on float [0,1] RGB -> float HSV (no uint8 round-trip), which is the
# one and only deviation from cv2 here: cv2 quantizes to uint8 before/after the
# transform. That quantization is value noise, not a distribution shift; the
# scaling/offset applied (hue add, sat multiply) is identical, so aggregate
# statistics match within tolerance.
# ----------------------------------------------------------------------------
def rgb_to_hsv_cv2(rgb: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """rgb: (B,3,H,W) float in [0,1] -> hsv (B,3,H,W) with H in [0,180), S,V in [0,255]."""
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    cmax, argmax = rgb.max(dim=1)          # (B,H,W)
    cmin, _ = rgb.min(dim=1)
    delta = cmax - cmin

    # Hue in degrees [0,360), then halved to cv2's [0,180).
    h = torch.zeros_like(cmax)
    safe = delta > eps
    # piecewise by which channel is the max
    rc = (argmax == 0) & safe
    gc = (argmax == 1) & safe
    bc = (argmax == 2) & safe
    dd = torch.where(safe, delta, torch.ones_like(delta))  # avoid div-by-zero
    h = torch.where(rc, ((g - b) / dd) % 6.0, h)
    h = torch.where(gc, ((b - r) / dd) + 2.0, h)
    h = torch.where(bc, ((r - g) / dd) + 4.0, h)
    h = h * 60.0                # degrees [0,360)
    h = h % 360.0
    h = h * 0.5                 # cv2 scale -> [0,180)

    s = torch.where(cmax > eps, delta / torch.where(cmax > eps, cmax, torch.ones_like(cmax)), torch.zeros_like(cmax))
    s = s * 255.0
    v = cmax * 255.0
    return torch.stack([h, s, v], dim=1)


def hsv_to_rgb_cv2(hsv: torch.Tensor) -> torch.Tensor:
    """hsv: (B,3,H,W) with H in [0,180), S,V in [0,255] -> rgb (B,3,H,W) float [0,1]."""
    h = hsv[:, 0] * 2.0          # back to degrees [0,360)
    s = hsv[:, 1] / 255.0
    v = hsv[:, 2] / 255.0

    c = v * s
    hp = (h / 60.0) % 6.0
    x = c * (1.0 - torch.abs(hp % 2.0 - 1.0))
    m = v - c

    z = torch.zeros_like(c)
    # sector by floor(hp)
    seg = torch.floor(hp).long().clamp(0, 5)
    r = torch.where(seg == 0, c, torch.where(seg == 1, x, torch.where(seg == 2, z,
        torch.where(seg == 3, z, torch.where(seg == 4, x, c)))))
    g = torch.where(seg == 0, x, torch.where(seg == 1, c, torch.where(seg == 2, c,
        torch.where(seg == 3, x, torch.where(seg == 4, z, z)))))
    b = torch.where(seg == 0, z, torch.where(seg == 1, z, torch.where(seg == 2, x,
        torch.where(seg == 3, c, torch.where(seg == 4, c, x)))))
    rgb = torch.stack([r + m, g + m, b + m], dim=1)
    return rgb.clamp(0.0, 1.0)


# ----------------------------------------------------------------------------
# Depthwise Gaussian blur (one shared kernel; cv2.GaussianBlur with sigma=0 uses
# sigma = 0.3*((ksize-1)*0.5 - 1) + 0.8 — we reproduce that exact sigma so the
# blur magnitude matches). Applied per-sample via a mask so only the gated
# fraction of the batch is blurred.
# ----------------------------------------------------------------------------
def _gaussian_kernel1d(ksize: int, device, dtype) -> torch.Tensor:
    sigma = 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8   # cv2's sigma=0 auto formula
    ax = torch.arange(ksize, device=device, dtype=dtype) - (ksize - 1) / 2.0
    k = torch.exp(-(ax ** 2) / (2.0 * sigma * sigma))
    return k / k.sum()


def _gaussian_blur(x: torch.Tensor, ksize: int) -> torch.Tensor:
    """Separable depthwise gaussian blur on (B,3,H,W). Reflect padding (cv2 default
    is BORDER_REFLECT_101)."""
    if ksize not in (3, 5, 7):
        return x
    C = x.shape[1]
    k1d = _gaussian_kernel1d(ksize, x.device, x.dtype)
    kx = k1d.view(1, 1, 1, ksize).expand(C, 1, 1, ksize)
    ky = k1d.view(1, 1, ksize, 1).expand(C, 1, ksize, 1)
    p = ksize // 2
    x = torch.nn.functional.pad(x, (p, p, 0, 0), mode="reflect")
    x = torch.nn.functional.conv2d(x, kx, groups=C)
    x = torch.nn.functional.pad(x, (0, 0, p, p), mode="reflect")
    x = torch.nn.functional.conv2d(x, ky, groups=C)
    return x


def _u(shape, lo, hi, *, generator, device, dtype) -> torch.Tensor:
    """Per-sample uniform in [lo, hi) of given shape."""
    return torch.rand(shape, generator=generator, device=device, dtype=dtype) * (hi - lo) + lo


def gpu_photometric_aug(
    x: torch.Tensor,
    prob: float = 0.8,
    brightness_delta: float = 0.20,
    contrast_delta: float = 0.20,
    gamma_delta: float = 0.15,
    noise_std: float = 0.02,
    blur_prob: float = 0.15,
    blur_ksize: int = 3,
    gray_prob: float = 0.10,
    hue_delta: float = 10.0,
    sat_range: Tuple[float, float] = (0.6, 1.4),
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """GPU-batched photometric augmentation, distribution-matched to the CPU
    ``apply_photometric_aug``.

    Args:
        x: (B, 3, H, W) float tensor in [0, 1] on any device (GPU in prod).
        prob: master per-image apply probability (AUG_IMG_PROB). Images that fail
            this gate are returned UNCHANGED, exactly like the CPU `return rgb01`.
        brightness_delta/contrast_delta/gamma_delta/noise_std/blur_prob/
        blur_ksize/gray_prob/hue_delta/sat_range: same params as the CPU fn
            (pass the AUG_* dataloader constants straight through).
        generator: optional torch.Generator for reproducible per-call randomness.
            None -> uses the global RNG state (seed at the call site with
            torch.manual_seed for determinism).

    Returns:
        (B, 3, H, W) float tensor in [0, 1], same dtype/device as ``x``.

    Per-sample randomness: every image draws its own gates and magnitudes from
    the same distributions as the CPU per-image loop, vectorized across the batch.

    Distribution-preserving deviations from the CPU path (documented per R2/R8):
      * HSV runs in float (no uint8 round-trip). cv2 quantizes to uint8 before/
        after cvtColor; we skip that. The hue-add and sat-multiply magnitudes are
        identical -> aggregate stats match; only sub-1/255 quantization noise drops.
      * Gaussian blur uses a separable depthwise conv with cv2's auto-sigma
        (sigma=0 formula) and reflect padding, in float (cv2 blurs uint8). Same
        kernel, same magnitude; quantization noise dropped.
      * Op ORDER, gate PROBABILITIES, and parameter RANGES are identical to CPU.
    """
    assert x.dim() == 4 and x.shape[1] == 3, f"expected (B,3,H,W), got {tuple(x.shape)}"
    B, C, H, W = x.shape
    dev, dt = x.device, x.dtype

    def rand_b(shape=(B,)):
        return torch.rand(shape, generator=generator, device=dev, dtype=dt)

    out = x.clone()

    # ---- master gate: which images get augmented at all (prob AUG_IMG_PROB) ----
    apply_mask = (rand_b() < prob)                      # (B,)
    am = apply_mask.view(B, 1, 1, 1).to(dt)

    work = out  # we compute the fully-augmented image, then blend by apply_mask

    # ---- 1. Grayscale (gate gray_prob) ------------------------------------
    gray_mask = (rand_b() < gray_prob).view(B, 1, 1, 1).to(dt)
    luma = (0.2989 * work[:, 0] + 0.5870 * work[:, 1] + 0.1140 * work[:, 2])  # (B,H,W)
    gray = luma.unsqueeze(1).expand(-1, 3, -1, -1)
    work = gray_mask * gray + (1.0 - gray_mask) * work

    # ---- 2. Hue + Saturation (gate 0.5) -----------------------------------
    hs_mask = (rand_b() < 0.5).view(B, 1, 1, 1).to(dt)
    hsv = rgb_to_hsv_cv2(work)                                   # H[0,180) S,V[0,255]
    h_noise = _u((B, 1, 1), -hue_delta, hue_delta, generator=generator, device=dev, dtype=dt)
    s_scale = _u((B, 1, 1), sat_range[0], sat_range[1], generator=generator, device=dev, dtype=dt)
    hsv[:, 0] = (hsv[:, 0] + h_noise) % 180.0
    hsv[:, 1] = (hsv[:, 1] * s_scale).clamp(0.0, 255.0)
    hs_rgb = hsv_to_rgb_cv2(hsv)
    work = hs_mask * hs_rgb + (1.0 - hs_mask) * work

    # ---- 3. Brightness: x += U(-1,1)*brightness_delta ---------------------
    b = (rand_b() * 2.0 - 1.0).view(B, 1, 1, 1) * brightness_delta
    work = work + b

    # ---- 4. Contrast: (x-mean)*c+mean, mean per-image over (H,W) per chan? --
    #     CPU mean is over axes (0,1) on an (H,W,3) image = spatial mean PER CHANNEL.
    c = (1.0 + (rand_b() * 2.0 - 1.0) * contrast_delta).view(B, 1, 1, 1)
    mean = work.mean(dim=(2, 3), keepdim=True)                   # (B,3,1,1) per-channel
    work = (work - mean) * c + mean

    # ---- 5. Gamma: g=clip(1+U(-1,1)*delta,.5,1.5); clip01 then **g ---------
    g = (1.0 + (rand_b() * 2.0 - 1.0) * gamma_delta).clamp(0.5, 1.5).view(B, 1, 1, 1)
    work = work.clamp(0.0, 1.0).pow(g)

    # ---- 6. Noise: x += randn()*noise_std ---------------------------------
    if noise_std > 0:
        n = torch.randn(work.shape, generator=generator, device=dev, dtype=dt) * noise_std
        work = work + n

    # ---- 7. Blur (gate blur_prob, ksize in {3,5,7}) -----------------------
    if blur_ksize in (3, 5, 7):
        blur_mask = (rand_b() < blur_prob).view(B, 1, 1, 1).to(dt)
        # only compute the conv if at least one image is gated in (cheap guard)
        if bool(blur_mask.any()):
            blurred = _gaussian_blur(work.clamp(0.0, 1.0), blur_ksize)
            work = blur_mask * blurred + (1.0 - blur_mask) * work

    # ---- 8. Final clamp ---------------------------------------------------
    work = work.clamp(0.0, 1.0)

    # ---- blend augmented `work` over un-augmented `out` by the master gate -
    result = am * work + (1.0 - am) * out
    return result
