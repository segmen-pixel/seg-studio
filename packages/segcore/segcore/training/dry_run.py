# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""A few training steps on made-up patches, run by the trainer's own epoch function.

The trainer app checks before a run that the batch fits the GPU. It used to
do so with a step of its own -- the model, a cross-entropy, a forward pass of
the teacher -- and that step was lighter than the real one: the distillation
loss on the student's features was not in it. A U-Net with a teacher passed
the check at a batch its training then could not hold (measured 2026-12: the
check saw 71 to 83 % of what the training step allocates).

Here nothing is imitated. ``run_dry_steps`` builds the model, the distillation
state and the optimizer with the functions ``train()`` calls, and hands
``run_train_epoch`` -- the function that runs every training epoch -- a loader
of noise in the dataset's batch format. What the training step allocates, the
dry run allocates, and a term added to the step later is in both.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from .checkpoint_adapter import _resolve_active_class_ids
from .dataset_builder import resolve_distill_flags
from .distill_setup import setup_distillation
from .model import build_model
from .train_config import TrainConfig, TuningPolicy
from .train_optimization import build_optimization
from .train_phase_train import run_train_epoch


def build_student(config: TrainConfig, num_classes: int):
    """The network a run of *config* trains. On the CPU; the caller moves it."""
    return build_model(
        config.arch,
        num_classes=num_classes,
        output_stride=config.output_stride,
        base_channels=config.base_channels,
        use_se=config.use_se,
        deep_supervision=getattr(config, "deep_supervision", False),
    )


def finishes_on_device(config: TrainConfig, is_cuda: bool) -> bool:
    """True when a run of *config* finishes its training batches on the GPU
    (the photometric step and the normalisation, device_finish.py)."""
    return bool(config.gpu_augment and is_cuda)


class SyntheticPatches:
    """Batches of noise in the format ``SegDataset`` and the default collate
    hand ``run_train_epoch``.

    The object is its own ``dataset``: ``run_train_epoch`` reads
    ``finish_on_device`` from there, and with it set ``DeviceFinisher`` reads
    the normalisation and the photometric amounts.
    """

    def __init__(
        self,
        config: TrainConfig,
        num_classes: int,
        batch_size: int,
        steps: int,
        *,
        return_meta: bool,
        finish_on_device: bool,
        in_channels: int = 3,
    ) -> None:
        self.dataset = self
        self.return_meta = bool(return_meta)
        self._in_channels = int(in_channels)
        # The device finish is for the three-channel picture the dataset loads.
        self.finish_on_device = bool(finish_on_device) and self._in_channels == 3
        self.augment_brightness = float(config.augment_brightness)
        self.augment_contrast = float(config.augment_contrast)
        self.augment_noise_std = float(config.augment_noise_std)
        self._norm_mean = torch.tensor(config.normalize["mean"], dtype=torch.float32).view(3, 1, 1)
        self._norm_std = torch.tensor(config.normalize["std"], dtype=torch.float32).view(3, 1, 1)
        self._num_classes = int(num_classes)
        self._batch_size = int(batch_size)
        self._steps = int(steps)
        self._w, self._h = int(config.input_size[0]), int(config.input_size[1])
        self._stride = int(config.output_stride)

    def __len__(self) -> int:
        return self._steps

    def __iter__(self):
        gen = torch.Generator().manual_seed(0)
        for _ in range(self._steps):
            yield self._batch(gen)

    def _batch(self, gen: torch.Generator):
        b, h, w = self._batch_size, self._h, self._w
        if self.finish_on_device:
            # As the dataset leaves a picture for the device finish: uint8, height x width x 3.
            images = torch.randint(0, 256, (b, h, w, 3), dtype=torch.uint8, generator=gen)
        else:
            images = torch.randn(b, self._in_channels, h, w, generator=gen)
        masks = torch.randint(
            0, self._num_classes, (b, h // self._stride, w // self._stride),
            dtype=torch.int64, generator=gen,
        )
        if self.return_meta:
            zeros = torch.zeros(b, dtype=torch.int64)
            third = {
                "stem_idx": torch.arange(b),
                "hflip": zeros,
                "vflip": zeros,
                "rot90_k": zeros,
                "sample_weight": torch.ones(b, dtype=torch.float64),
            }
        else:
            third = torch.ones(b, dtype=torch.float32)
        if self.finish_on_device:
            # Every patch still has its photometric step to do: the most a batch asks of the finish.
            return images, masks, third, torch.ones(b, dtype=torch.bool)
        return images, masks, third


def run_dry_steps(
    config: TrainConfig,
    num_classes: int,
    batch_size: int,
    device: torch.device | str,
    *,
    steps: int = 3,
    log_fn: Callable[[str], None] | None = None,
) -> None:
    """Run *steps* training steps of *config* at *batch_size* on synthetic patches.

    The model, the distillation state (teacher and projector) and the
    optimizer are built by the functions ``train()`` calls, and the steps are
    one call of ``run_train_epoch``. A CUDA out-of-memory error is not caught:
    it is the answer the caller asks for.

    What auto-tune settles from the data is not known before the data is read.
    Where *config* leaves the loss to it, the dry run takes its choice for
    sparse (defect) data.
    """
    log = log_fn if log_fn is not None else (lambda _msg: None)
    device = torch.device(device)
    is_cuda = device.type == "cuda"
    is_mps = device.type == "mps"
    benchmark_before = torch.backends.cudnn.benchmark
    if is_cuda:
        # As a training run sets it (train_phase_setup): the algorithms cuDNN
        # picks, and their workspaces, are part of what a step holds.
        torch.backends.cudnn.benchmark = True
    try:
        model = build_student(config, num_classes).to(device)
        distill_on, distill_spatial, distill_online = resolve_distill_flags(config, log)
        state = setup_distillation(
            config, model, device, [], log,
            distill_on, distill_spatial, distill_online,
        )
        opt = build_optimization(
            model, state, float(config.lr), 1, config,
            is_cuda, is_mps, device, log,
        )
        resolved_active_ids = _resolve_active_class_ids(num_classes, config.active_class_ids)
        inactive_ids = [i for i in range(num_classes) if i not in resolved_active_ids]
        loss_type = config.loss_type or TuningPolicy.LOSS_TYPE_VERY_SPARSE
        dice_weight = (config.dice_weight if config.dice_weight is not None
                       else TuningPolicy.DICE_WEIGHT_VERY_SPARSE)
        class_weights_t = (torch.ones(num_classes, dtype=torch.float32, device=device)
                           if config.use_class_weights else None)
        loader = SyntheticPatches(
            config, num_classes, batch_size, steps,
            return_meta=state.distill_on,
            finish_on_device=finishes_on_device(config, is_cuda),
            in_channels=getattr(model, "in_channels", 3),
        )
        run_train_epoch(
            model, 1, loader, opt.optimizer, opt.scaler,
            device, is_cuda, is_mps, opt.use_amp,
            config, num_classes, [],
            inactive_ids, resolved_active_ids,
            class_weights_t, loss_type, float(config.ohem_ratio), float(dice_weight),
            1, TuningPolicy.GRAD_CLIP_DEFAULT,
            state, log, None,
        )
    finally:
        torch.backends.cudnn.benchmark = benchmark_before
