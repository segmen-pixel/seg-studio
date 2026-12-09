# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The last steps of SegDataset.__getitem__ for a training batch, on the GPU.

SegDataset runs the photometric step of its augmentation (brightness,
contrast, Gaussian noise) and the normalisation in the DataLoader process,
one patch at a time. Timed in 2026-11 on a 113-image project (stdc, 128
channels, batch 8, 256-pixel patches), the data side took about 57 ms of a
97 ms training step, and the noise alone about a fifth of the epoch. On an
RTX 3090 the GPU was busy 44 % of the time.

With ``finish_on_device`` set, the dataset hands over the uint8 HWC patch
and a flag saying whether its photometric step is still to run, and
DeviceFinisher does both for the whole batch on the device: the same order
(brightness, then contrast around the per-channel mean, then noise), the
same clip to [0, 1] and the same rounding down to 8 bits, then the same
normalisation. Only the random draws differ: they come from a torch
generator seeded per epoch instead of the dataset's numpy stream.

On the same card the same 20-epoch run took 6.1 s per epoch instead of
10.2 s, at 74 % GPU use, and the largest memory PyTorch allocated did not
move (1683 MB against 1686 MB in the training steps). With an online
distillation teacher, a 91-image project (stdc, 64 channels) took 4.3 s
instead of 7.7 s. At 160 epochs on eight projects without distillation
the test F1 moved by -0.027 to +0.040 against the CPU path, mean -0.001;
training the same config again on the CPU path alone moved it by up to
0.143.
"""
from __future__ import annotations

import torch

#: The dataset's numpy stream starts from 42; the offset keeps this one apart.
_SEED_BASE = 42_000_000


def apply_photometric(x: torch.Tensor, brightness, contrast, noise) -> torch.Tensor:
    """The photometric step of SegDataset._apply_augment on a float NCHW batch in [0, 1].

    *brightness* and *contrast* are per-sample factors of shape (N, 1, 1, 1)
    and *noise* is per element; None skips that part. The result is rounded
    down to 8 bits, as the dataset's round trip through a uint8 image is.
    """
    if brightness is not None:
        x = x * brightness
    if contrast is not None:
        mean = x.mean(dim=(2, 3), keepdim=True)
        x = (x - mean) * contrast + mean
    if noise is not None:
        x = x + noise
    return x.clamp(0.0, 1.0).mul_(255.0).floor_().div_(255.0)


def _factors(n: int, amount: float, generator: torch.Generator, device) -> torch.Tensor:
    """Per-sample factors uniform in [1 - amount, 1 + amount], as the dataset draws them."""
    u = torch.rand((n, 1, 1, 1), generator=generator, device=device)
    return 1.0 + (u * 2.0 - 1.0) * amount


def finish_batch(
    images: torch.Tensor,
    pending: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    brightness: float,
    contrast: float,
    noise_std: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """uint8 NHWC *images* -> the normalised float NCHW batch the dataset would have returned.

    *pending* (N,) marks the samples whose photometric step is still to run;
    the others had it in the dataset, or had none. An amount of 0 skips that
    part, as it does in the dataset. *mean* and *std* are (1, 3, 1, 1).
    """
    x = images.permute(0, 3, 1, 2).to(dtype=torch.float32, memory_format=torch.contiguous_format)
    x = x.div_(255.0)
    if brightness > 0.0 or contrast > 0.0 or noise_std > 0.0:
        n = x.shape[0]
        done = apply_photometric(
            x,
            _factors(n, brightness, generator, x.device) if brightness > 0.0 else None,
            _factors(n, contrast, generator, x.device) if contrast > 0.0 else None,
            (torch.randn(x.shape, generator=generator, device=x.device) * noise_std
             if noise_std > 0.0 else None),
        )
        x = torch.where(pending.view(-1, 1, 1, 1), done, x)
    return x.sub_(mean).div_(std)


class DeviceFinisher:
    """Finishes the training batches of one epoch.

    The amounts are read from *dataset* on every batch: train_tuning sets
    them after the dataset is built, and they are the ones the dataset
    checked when it left a sample's step pending.
    """

    def __init__(self, dataset, device: torch.device, epoch: int) -> None:
        self.dataset = dataset
        self.mean = dataset._norm_mean.to(device).view(1, 3, 1, 1)
        self.std = dataset._norm_std.to(device).view(1, 3, 1, 1)
        self.generator = torch.Generator(device=device)
        self.generator.manual_seed(_SEED_BASE + int(epoch))

    def __call__(self, images: torch.Tensor, pending: torch.Tensor) -> torch.Tensor:
        ds = self.dataset
        return finish_batch(
            images, pending, self.mean, self.std,
            float(ds.augment_brightness), float(ds.augment_contrast), float(ds.augment_noise_std),
            self.generator,
        )
