"""Synthetic camera and driving-scene corruptions on [0, 1] pixel tensors.

All corruption functions operate on BCHW float tensors in [0, 1] and take an
explicit CPU torch.Generator so evaluations are deterministic without mutating
global RNG state.

Limitation: for 32x32 classifiers (including GTSRB resized before evaluation),
corruptions are applied at the 32x32 model input resolution rather than on raw
high-resolution camera frames.
"""

import math

import torch
import torch.nn.functional as F
from torchvision.io import decode_jpeg, encode_jpeg


def _check_severity(severity: int) -> int:
    if severity not in (1, 2, 3, 4, 5):
        raise ValueError(f"severity must be in 1..5, got {severity}")
    return severity


def gaussian_noise(
    x: torch.Tensor, severity: int, generator: torch.Generator
) -> torch.Tensor:
    _check_severity(severity)
    sd = (0.02, 0.04, 0.06, 0.08, 0.10)[severity - 1]
    noise = torch.randn(x.shape, dtype=x.dtype, generator=generator).to(x.device) * sd
    return (x + noise).clamp(0.0, 1.0)


def defocus_blur(
    x: torch.Tensor, severity: int, generator: torch.Generator
) -> torch.Tensor:
    _check_severity(severity)
    sigma = (0.5, 0.75, 1.0, 1.25, 1.5)[severity - 1]
    ksize = 2 * math.ceil(2 * sigma) + 1
    coords = torch.arange(ksize, dtype=x.dtype, device=x.device) - (ksize - 1) / 2.0
    weights = torch.exp(-(coords**2) / (2.0 * sigma**2))
    weights = weights / weights.sum()
    kernel = torch.outer(weights, weights).view(1, 1, ksize, ksize).repeat(3, 1, 1, 1)
    pad = ksize // 2
    padded = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    return F.conv2d(padded, kernel, groups=3).clamp(0.0, 1.0)


def motion_blur(
    x: torch.Tensor, severity: int, generator: torch.Generator
) -> torch.Tensor:
    _check_severity(severity)
    length = (3, 5, 7, 9, 11)[severity - 1]
    kernel = torch.full(
        (1, 1, 1, length), 1.0 / length, dtype=x.dtype, device=x.device
    ).repeat(3, 1, 1, 1)
    pad = length // 2
    padded = F.pad(x, (pad, pad, 0, 0), mode="replicate")
    return F.conv2d(padded, kernel, groups=3).clamp(0.0, 1.0)


def low_light(
    x: torch.Tensor, severity: int, generator: torch.Generator
) -> torch.Tensor:
    _check_severity(severity)
    factor = (0.7, 0.55, 0.4, 0.3, 0.2)[severity - 1]
    noise_sd = 0.01 * severity
    noise = torch.randn(x.shape, dtype=x.dtype, generator=generator).to(x.device) * noise_sd
    return (x * factor + noise).clamp(0.0, 1.0)


def contrast(
    x: torch.Tensor, severity: int, generator: torch.Generator
) -> torch.Tensor:
    _check_severity(severity)
    factor = (0.75, 0.6, 0.45, 0.3, 0.2)[severity - 1]
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    return ((x - mean) * factor + mean).clamp(0.0, 1.0)


def fog(
    x: torch.Tensor, severity: int, generator: torch.Generator
) -> torch.Tensor:
    _check_severity(severity)
    alpha = (0.2, 0.3, 0.4, 0.5, 0.6)[severity - 1]
    b, _, h, w = x.shape
    low = torch.rand((b, 1, 4, 4), dtype=x.dtype, generator=generator).to(x.device)
    field = F.interpolate(low, size=(h, w), mode="bilinear", align_corners=False)
    t = alpha * (0.6 + 0.4 * field)
    return (x * (1.0 - t) + t * 0.8).clamp(0.0, 1.0)


def rain(
    x: torch.Tensor, severity: int, generator: torch.Generator
) -> torch.Tensor:
    _check_severity(severity)
    prob = 0.01 * severity
    b, _, h, w = x.shape
    seeds = (
        torch.rand((b, 1, h, w), dtype=x.dtype, generator=generator) < prob
    ).to(dtype=x.dtype, device=x.device)
    kernel = torch.zeros((1, 1, 5, 5), dtype=x.dtype, device=x.device)
    for row, col in ((0, 1), (1, 1), (2, 2), (3, 3), (4, 3)):
        kernel[0, 0, row, col] = 1.0
    streaks = F.conv2d(seeds, kernel, padding=2).clamp(0.0, 1.0)
    return (x * 0.9 + 0.6 * streaks).clamp(0.0, 1.0)


def glare(
    x: torch.Tensor, severity: int, generator: torch.Generator
) -> torch.Tensor:
    _check_severity(severity)
    amp = (0.3, 0.45, 0.6, 0.75, 0.9)[severity - 1]
    b, _, h, w = x.shape
    cy = torch.rand((b, 1, 1, 1), dtype=x.dtype, generator=generator).to(x.device) * (h - 1)
    cx = torch.rand((b, 1, 1, 1), dtype=x.dtype, generator=generator).to(x.device) * (w - 1)
    yy = torch.arange(h, dtype=x.dtype, device=x.device).view(1, 1, h, 1)
    xx = torch.arange(w, dtype=x.dtype, device=x.device).view(1, 1, 1, w)
    sigma = h / 4.0
    blob = torch.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sigma**2))
    return (1.0 - (1.0 - x) * (1.0 - amp * blob)).clamp(0.0, 1.0)


def jpeg(
    x: torch.Tensor, severity: int, generator: torch.Generator
) -> torch.Tensor:
    _check_severity(severity)
    quality = (80, 60, 40, 25, 10)[severity - 1]
    u8 = (x.detach().cpu() * 255.0).round().clamp(0, 255).to(torch.uint8)
    decoded = [decode_jpeg(encode_jpeg(img, quality=quality)) for img in u8]
    out = torch.stack(decoded, dim=0).to(dtype=x.dtype, device=x.device) / 255.0
    return out.clamp(0.0, 1.0)


def low_res(
    x: torch.Tensor, severity: int, generator: torch.Generator
) -> torch.Tensor:
    _check_severity(severity)
    size = (24, 20, 16, 12, 8)[severity - 1]
    _, _, h, w = x.shape
    small = F.interpolate(
        x, size=(size, size), mode="bilinear", align_corners=False, antialias=True
    )
    return F.interpolate(
        small, size=(h, w), mode="bilinear", align_corners=False
    ).clamp(0.0, 1.0)


CORRUPTIONS = {
    "gaussian_noise": gaussian_noise,
    "defocus_blur": defocus_blur,
    "motion_blur": motion_blur,
    "low_light": low_light,
    "contrast": contrast,
    "fog": fog,
    "rain": rain,
    "glare": glare,
    "jpeg": jpeg,
    "low_res": low_res,
}


def corrupt(
    x: torch.Tensor, name: str, severity: int, seed: int = 0
) -> torch.Tensor:
    """Apply named corruption at severity 1..5 using an isolated CPU Generator."""
    if name not in CORRUPTIONS:
        raise ValueError(f"unknown corruption: {name}")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return CORRUPTIONS[name](x, severity, generator)
