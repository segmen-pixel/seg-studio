# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Training-run utilities: CUDA prefetch/cleanup, pretrained loading,
sliding-window stride optimization.

Extracted from train.py during the pre-OSS refactor; train.py re-exports
these names for backward compatibility. _dataloader_worker_init must stay
a module-level function so Windows spawn can pickle it by reference.
"""
from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Callable
from pathlib import Path

import torch
from torch import nn

from ..dataset_layout import ImageSource
from .checkpoint_adapter import _build_stdc_to_unet_init, _strip_common_prefix
from .metrics import evaluate_sliding_window
from .train_config import TrainConfig

logger = logging.getLogger(__name__)


class _CudaPrefetcher:
    """Overlap the next batch with the current training step: its loading on
    the CPU, and its CPU->GPU copy on a secondary CUDA stream.

    Standard DataLoader with pin_memory=True transfers data on the default
    stream, serialising H2D with forward/backward — the GPU stalls waiting
    for the next batch to arrive between training steps. This wrapper
    pre-stages the next batch on a background stream so the GPU never
    idles.

    Empirically observed (RTX 3080 Ti, stdc bc32): training-phase GPU
    utilisation jumps from "oscillating 0%↔96%" to "steady 95-100%".

    The next batch is loaded when the training loop calls stage_next(),
    which run_train_epoch does once the step's backward pass is queued: the
    CPU then crops and augments the next batch while the GPU works through
    this one. __next__ used to load it at once, before the step was queued.
    With the loader in the main process -- no workers, which the planner
    picks whenever the decoded cache fits in RAM and a batch is no larger
    than the number of physical cores -- the GPU then sat idle while every
    batch was prepared. A loop that never calls stage_next()
    still gets every batch, loaded in __next__, without that overlap.
    Either way the batches, and the order the dataset makes them in, are
    the same. On an RTX 3090 over 20 epochs (stdc, batch 8, no workers) an
    epoch took 5.2 s instead of 6.1 s with GPU augmentation, 8.6 s instead
    of 10.4 s without it, and 4.0 s instead of 4.3 s with an online
    distillation teacher.

    On a CPU device there is no stream and the copy is a plain .to(); the
    tests run it that way.

    Ported from the failed feature/large-dataset branch (commit d76ba29) —
    one of the genuinely good algorithmic ideas from that experiment that
    got reverted along with the broken parts.
    """

    def __init__(self, loader, device: torch.device):
        self._loader = loader
        self._device = device
        self._stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None

    def __iter__(self):
        self._iter = iter(self._loader)
        self._next_batch: tuple | None = None
        self._staged = False
        self.stage_next()
        return self

    def stage_next(self) -> None:
        """Load the next batch and start its copy to the device. Once per
        step: a second call before __next__ does nothing."""
        if self._staged:
            return
        self._staged = True
        try:
            batch = next(self._iter)
        except StopIteration:
            self._next_batch = None
            return
        stream = torch.cuda.stream(self._stream) if self._stream is not None else contextlib.nullcontext()
        with stream:
            self._next_batch = tuple(
                x.to(self._device, non_blocking=True)
                if isinstance(x, torch.Tensor) else x
                for x in batch
            )

    def __next__(self):
        self.stage_next()
        if self._stream is not None:
            torch.cuda.current_stream(self._device).wait_stream(self._stream)
        batch = self._next_batch
        if batch is None:
            raise StopIteration
        if self._stream is not None:
            for x in batch:
                if isinstance(x, torch.Tensor) and x.is_cuda:
                    x.record_stream(torch.cuda.current_stream(self._device))
        self._staged = False
        return batch

    def __len__(self):
        return len(self._loader)


def _dataloader_worker_init(worker_id: int) -> None:  # noqa: ARG001
    """Hide CUDA devices from DataLoader workers.

    Workers only do CPU-side decode + augmentation, then pass tensors back
    to the main process which manages all CUDA state. On Windows spawn,
    every worker that imports torch normally creates its own CUDA context,
    consuming ~500-700 MB VRAM per worker and adding seconds to spawn.

    Setting CUDA_VISIBLE_DEVICES='' before any CUDA call hides the GPUs
    from the worker's torch import. Must be a module-level function so it
    can be pickled across the spawn boundary on Windows.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


def _release_cuda_memory(device: torch.device | None = None) -> None:
    try:
        if device is not None and device.type != "cuda":
            return
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception as e:
                logger.debug("torch.cuda.ipc_collect() failed: %s", e)
    except Exception:
        pass


# ---------------------------------------------------------------------------


def _load_pretrained(
    model: nn.Module,
    config: TrainConfig,
    device: torch.device,
    num_classes: int,
    log_fn: Callable[[str], None],
) -> None:
    """Load pretrained checkpoint into *model* (in-place) with adapter logic."""
    if not config.pretrained_checkpoint:
        return
    ckpt_path = Path(config.pretrained_checkpoint)
    if not ckpt_path.exists():
        log_fn(f"Pretrained init skipped: checkpoint not found ({config.pretrained_checkpoint})\n")
        return
    log_fn("Pretrained loader: adapter=v3\n")
    # weights_only=True: only tensor objects are unpickled; external pretrained
    # checkpoints (e.g. STDC) must keep their state_dict tensor-only.
    raw_state = torch.load(ckpt_path, map_location=device, weights_only=True)
    if isinstance(raw_state, dict) and isinstance(raw_state.get("state_dict"), dict):
        raw_state = raw_state["state_dict"]
    elif isinstance(raw_state, dict) and isinstance(raw_state.get("model_state_dict"), dict):
        raw_state = raw_state["model_state_dict"]
    if isinstance(raw_state, dict):
        raw_state = _strip_common_prefix(raw_state)
        model_state = model.state_dict()
        compatible = {
            key: tensor
            for key, tensor in raw_state.items()
            if key in model_state and hasattr(tensor, "shape") and model_state[key].shape == tensor.shape
        }
        if compatible:
            missing, unexpected = model.load_state_dict(compatible, strict=False)
            log_fn(
                "Pretrained init: loaded "
                f"{len(compatible)} tensors from {ckpt_path.name} "
                f"(missing={len(missing)}, unexpected={len(unexpected)})\n"
            )
        elif config.arch == "stdc":
            # Only attempt STDC adapter when actually training an STDC model.
            converted = _build_stdc_to_unet_init(raw_state, model_state, num_classes=num_classes)
            if converted:
                missing, unexpected = model.load_state_dict(converted, strict=False)
                log_fn(
                    "Pretrained init (converted STDC->UNet): loaded "
                    f"{len(converted)} tensors from {ckpt_path.name} "
                    f"(missing={len(missing)}, unexpected={len(unexpected)})\n"
                )
            else:
                log_fn(f"Pretrained init skipped: no compatible tensors in {ckpt_path.name}\n")
        else:
            log_fn(f"Pretrained init skipped: no compatible tensors in {ckpt_path.name}\n")
    else:
        log_fn(f"Pretrained init skipped: unsupported checkpoint format ({ckpt_path.name})\n")


#: How much better a finer stride has to score before it is worth shipping.
#:
#: Patches scale with the inverse square of the stride, so each step down the
#: candidate list multiplies the work: from patch 128 the list ends at stride 32,
#: sixteen times the patches of stride 128. Inference then runs at whatever is
#: chosen here, so that multiple is paid on every prediction for the life of the
#: run -- on a 1280x720 image a comparable step measured 1.2s to 7.6s on a
#: GTX 1650.
#:
#: Scored on PRECISION, not F1. What a coarse stride actually costs is false
#: positives: fewer overlapping windows are averaged, the seams go unblended
#: and speckle survives the threshold. With one set of weights, going from a
#: coarse stride to a fine one has left recall where it was, raised precision
#: clearly and removed every false-positive region.
#:
#: Every pixel the coarse stride loses is a false positive, and F1 halves the
#: signal by averaging it against a recall that did not move. Judged on F1 a
#: coarse stride can ship with false-positive regions that no reported number
#: shows; judged on precision the same comparison clears the margin easily.
_STRIDE_PRECISION_MARGIN = 0.005

#: Recall a finer stride is allowed to give up in exchange. Precision alone is
#: maximised by predicting almost nothing -- a threshold high enough reaches
#: perfect precision at a small share of the recall -- so
#: a candidate that trades recall away is not an improvement whatever its
#: precision. Small rather than zero because the two strides do not evaluate
#: bit-identically.
_STRIDE_RECALL_GIVE = 0.002


def _optimize_sw_stride(
    model: nn.Module,
    images_dir: ImageSource,
    masks_dir: Path,
    val_ids: list[str],
    sw_patch_sz: int,
    base_stride: int,
    num_classes: int,
    output_stride: int,
    ignore_index: int,
    normalize: dict,
    active_class_ids: list[int] | None,
    relabel_ignore_as_bg: bool,
    log_fn: Callable[[str], None],
    stop_flag: Callable[[], bool] | None = None,
) -> int:
    """Try multiple SW strides on val set and return the one with best F1."""
    # The incumbent is a candidate. best_f1 starts at -1, so the first stride
    # measured always overwrites best_stride -- without this, a base_stride that
    # is not one of the three ratios was never scored and was guaranteed to be
    # replaced by whatever came first, measured or not. Every UI-driven run has
    # base_stride == patch * 3 // 4 and is unaffected; a stride set through
    # TrainConfig or carried over in train_config.json need not be.
    candidates = {max(output_stride, int(base_stride) - int(base_stride) % output_stride)}
    for ratio in (3 / 4, 1 / 2, 1 / 4):
        s = int(sw_patch_sz * ratio)
        s = max(output_stride, s - s % output_stride)
        candidates.add(s)
    candidates_sorted = sorted(candidates, reverse=True)

    log_fn(f"Stride optimization: candidates={candidates_sorted} (patch={sw_patch_sz})\n")

    best_stride = base_stride
    best_prec = -1.0
    best_rec = -1.0
    # The highest score regardless of the margin, so the log can say what was
    # turned down and what it would have cost.
    top_stride, top_prec = base_stride, -1.0

    def _macro(per_class: dict) -> float:
        vals = [float(v) for v in (per_class or {}).values()]
        return sum(vals) / len(vals) if vals else 0.0
    coarsest = candidates_sorted[0] if candidates_sorted else base_stride

    for stride in candidates_sorted:
        if stop_flag and stop_flag():
            break
        _, f1, _, prec_by_class, rec_by_class, _, _, _ = evaluate_sliding_window(
            model, images_dir, masks_dir, val_ids,
            sw_patch_sz, stride, num_classes, output_stride,
            ignore_index, normalize,
            include_background=False, active_class_ids=active_class_ids,
            compute_confusion=False, stop_flag=stop_flag,
            relabel_ignore_as_bg=relabel_ignore_as_bg,
            threshold_search=False,
        )
        prec = _macro(prec_by_class)
        rec = _macro(rec_by_class)
        log_fn(
            f"  stride={stride}: val P={prec:.4f} R={rec:.4f} F1={f1:.4f}"
            f" ({(coarsest / stride) ** 2:.0f}x the patches of stride {coarsest})\n"
        )
        if prec > top_prec:
            top_prec = prec
            top_stride = stride
        # Candidates are scored coarsest first, so the incumbent is always the
        # cheaper one and a finer stride has to earn the change: more precision
        # than the margin, and not at the cost of recall.
        if prec > best_prec + _STRIDE_PRECISION_MARGIN and rec >= best_rec - _STRIDE_RECALL_GIVE:
            best_prec = prec
            best_rec = rec
            best_stride = stride
        elif best_prec < 0.0:
            # The coarsest candidate is the incumbent every finer one is
            # measured against, even when it scores badly.
            best_prec, best_rec, best_stride = prec, rec, stride

    if top_stride != best_stride:
        log_fn(
            f"Stride optimization: stride {top_stride} scored P={top_prec:.4f}"
            f" ({top_prec - best_prec:+.4f}), inside the {_STRIDE_PRECISION_MARGIN}"
            f" margin for {(best_stride / top_stride) ** 2:.0f}x the patches"
            f" -- not taken\n"
        )
    log_fn(f"Stride optimization: best={best_stride}"
           f" (P={best_prec:.4f} R={best_rec:.4f})\n")
    return best_stride
