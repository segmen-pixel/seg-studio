# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""One training epoch: batch loop, loss combination, distillation, AMP step.

Extracted verbatim from train() during the pre-OSS refactor. Distillation
state arrives packed as the DistillState built by setup_distillation and
is unpacked locally so the loop body reads exactly as it did inline.
"""
from __future__ import annotations

import gc
from collections.abc import Callable

import numpy as np
import torch
from torch import nn

from .checkpoint_adapter import _suppress_inactive_logits
from .device_finish import DeviceFinisher
from .losses import (
    _ohem_topk,
    _valid_mean,
    compute_boundary_weights,
    deep_supervision_loss,
    dice_loss,
    focal_loss,
    lovasz_softmax_loss,
    tversky_loss,
)
from .train_config import TrainConfig
from .train_phase_utils import _CudaPrefetcher


def _accum_div_for(step_idx: int, n_batches: int, accum_steps: int) -> int:
    """Number of batches in the accumulation group containing ``step_idx``.

    Full groups return ``accum_steps``; the epoch's trailing group returns however
    many batches it actually holds, so its update is the mean of those batches
    rather than a fraction of them.
    """
    if accum_steps <= 1 or n_batches <= 0:
        return max(1, accum_steps)
    tail = n_batches % accum_steps
    if tail and step_idx >= n_batches - tail:
        return tail
    return accum_steps


def _is_cuda_oom(exc: BaseException) -> bool:
    """True for CUDA's out-of-memory error (the dry run's test, torch_device)."""
    oom_type = getattr(torch.cuda, "OutOfMemoryError", None)
    return (oom_type is not None and isinstance(exc, oom_type)) or "out of memory" in str(exc).lower()


def _rows(x, start: int, stop: int, n: int):
    """Rows *start*:*stop* of a per-sample value of a batch of *n*; anything else as it is."""
    if isinstance(x, torch.Tensor):
        return x[start:stop] if x.ndim > 0 and x.shape[0] == n else x
    if isinstance(x, (list, tuple)) and len(x) == n:
        return x[start:stop]
    return x


class OomSplit:
    """The number of pieces a training batch runs in; doubled at a CUDA out-of-memory error.

    The VRAM dry run before the launch sizes the batch on the memory free at that
    moment (trainer_api cap_batch_for_vram). Memory taken later -- inference or
    SAM on the same card, the desktop of a card that also drives the screen --
    can still run a step out of memory, and the run used to end there: the job
    started it over from the first epoch with half the batch and three quarters
    of the patch, once, and a second error ended it. run_train_epoch now runs
    that step again on the same batch in twice as many pieces, each piece's loss
    divided by their number and its gradients added to the others' before the
    one update, as gradient accumulation does across batches; the batch, the
    patch size and the learning rate stay. The count holds for the rest of the
    run, until the memory comes back (try_fewer). A piece is never smaller than
    MIN_PIECE samples (normalisation over one sample's pooled features fails in
    training mode); past that the error goes to the caller, and the job's
    restart is what is left.
    """

    MIN_PIECE = 2
    #: The share of memory kept spare when going back to fewer pieces.
    MARGIN = 1.05
    #: How far the limit has to rise past a return that ran out before the next try.
    RETRY_STEP_MB = 256.0

    def __init__(self) -> None:
        self.pieces = 1
        self._tried_at_mb: float | None = None
        self._blocked_below_mb = 0.0

    def bounds(self, n: int) -> list[tuple[int, int]]:
        """[start, stop) of each piece of a batch of *n*: as even as they go."""
        k = max(1, min(self.pieces, n // self.MIN_PIECE))
        size, extra = divmod(n, k)
        out = []
        start = 0
        for i in range(k):
            stop = start + size + (1 if i < extra else 0)
            out.append((start, stop))
            start = stop
        return out

    def can_split(self, n: int) -> bool:
        """True if a batch of *n* can run in twice as many pieces."""
        return 2 * self.pieces <= n // self.MIN_PIECE

    def try_fewer(self, limit_mb: float, reserved_mb: float, allocated_mb: float) -> bool:
        """Halve the pieces when the step would fit in *limit_mb* with half as many.

        Called between epochs with the run's memory limit (vram_budget), what the
        caching allocator holds -- the step's working set at the present pieces --
        and what stays alive between steps (weights, optimiser state, teacher).
        Half as many pieces double the part that grows with the piece:
        allocated + 2 x (reserved - allocated), with MARGIN to spare. A step that
        still runs out is split again (ran_out), and no new try is made until the
        limit has risen RETRY_STEP_MB past the one tried at.
        """
        if self.pieces <= 1 or limit_mb < self._blocked_below_mb:
            return False
        need_mb = allocated_mb + 2.0 * max(0.0, reserved_mb - allocated_mb)
        if need_mb * self.MARGIN > limit_mb:
            return False
        self.pieces //= 2
        self._tried_at_mb = limit_mb
        return True

    def ran_out(self) -> None:
        """A step ran out of memory: after a return to fewer pieces, hold off the next."""
        if self._tried_at_mb is not None:
            self._blocked_below_mb = self._tried_at_mb + self.RETRY_STEP_MB
            self._tried_at_mb = None

    def settle(self) -> None:
        """An epoch ran through: a return to fewer pieces before it held."""
        self._tried_at_mb = None


def run_train_epoch(
    model,
    epoch: int,
    train_loader,
    optimizer,
    scaler,
    device: torch.device,
    is_cuda: bool,
    is_mps: bool,
    use_amp: bool,
    config: TrainConfig,
    num_classes: int,
    train_ids: list[str],
    inactive_ids: list[int],
    resolved_active_ids: list[int],
    class_weights_t,
    loss_type: str,
    ohem_ratio: float,
    dice_weight: float,
    accum_steps: int,
    max_grad_norm: float,
    distill_state,
    log_fn: Callable[[str], None],
    stop_flag: Callable[[], bool] | None,
    oom_split: OomSplit | None = None,
) -> tuple[float, float]:
    """Run one epoch over *train_loader*; returns (avg_loss, avg_distill_loss).

    With *oom_split* a step that runs out of CUDA memory runs again in smaller
    pieces (OomSplit); without it -- the VRAM dry run -- the error goes to the
    caller, as it is the answer the dry run asks for."""
    _is_cuda = is_cuda
    _is_mps = is_mps
    distill_projector = distill_state.distill_projector
    teacher_model_online = distill_state.teacher_model_online
    distill_on = distill_state.distill_on
    distill_spatial = distill_state.distill_spatial
    distill_online = distill_state.distill_online
    teacher_model_online2 = distill_state.teacher_model_online2
    distill_projector2 = distill_state.distill_projector2

    # Distillation helpers (cached in sys.modules after the first epoch)
    if distill_spatial:
        from .distill import feature_distillation_loss

    model.train()
    if distill_projector is not None:
        distill_projector.train()
    losses = []
    distill_losses: list[float] = []
    optimizer.zero_grad()
    _n_batches = len(train_loader)
    # Wrap the DataLoader with a CUDA prefetcher when on GPU. The
    # prefetcher overlaps the next batch's H2D transfer with the
    # current step's compute on a secondary stream, eliminating the
    # per-step idle window where the GPU would otherwise wait for
    # pin_memory transfer to finish on the default stream. It loads that
    # batch when the step is queued (_stage_next, after the backward pass
    # below), so the CPU prepares it while the GPU computes.
    _epoch_loader = _CudaPrefetcher(train_loader, device) if _is_cuda else train_loader
    _stage_next = getattr(_epoch_loader, "stage_next", None)
    # A dataset with finish_on_device (train() sets it for a CUDA run) hands
    # over uint8 patches and a fourth element saying which of them still
    # need their photometric step; the batch is finished below, on the device.
    _finisher = (DeviceFinisher(train_loader.dataset, device, epoch)
                 if getattr(train_loader.dataset, "finish_on_device", False) else None)
    deep_sup_on = getattr(config, "deep_supervision", False)

    def _step(images, masks, sample_weights, div):
        """Forward pass, losses and backward pass of *images* -- the batch, or a
        piece of it -- with the loss divided by *div*. Returns that loss and the
        distillation loss, detached and not read back (a read waits for the GPU)."""
        _feat_loss = None
        with torch.amp.autocast(device.type if _is_cuda else "cpu", enabled=use_amp):
            aux_logits: list[torch.Tensor] = []
            need_extras = distill_on or deep_sup_on
            if need_extras:
                result = model(images, return_features=True)
                if isinstance(result, tuple):
                    logits, extras = result
                    features = extras if distill_on else None
                    aux_logits = extras.get("aux_logits", []) if isinstance(extras, dict) else []
                else:
                    logits = result
                    features = None
                logits = _suppress_inactive_logits(logits, resolved_active_ids)
            else:
                logits = _suppress_inactive_logits(model(images), resolved_active_ids)
            bw = compute_boundary_weights(masks, ignore_index=config.ignore_index, boundary_weight=config.boundary_weight)
            _sample_w = None
            # Per-sample weighting (pseudo-labels down, hard samples up).
            #
            # This used to be applied as `loss * sample_weights.mean()` after the
            # batch had already been reduced to a scalar, which is a single
            # batch-wide multiplier, not per-sample weighting: a batch holding a
            # hard sample at 3.0 and a pseudo-label at 0.5 scaled *every* sample
            # by their mean, so the two cancelled and neither was treated
            # differently from a normal one. Folding the weight into the
            # per-pixel tensor gives each sample its own factor, and reaches the
            # focal path too (which takes the same tensor as pixel_weights).
            # Dice, Tversky and the deep-supervision auxiliaries take the
            # same weight explicitly (see _weighted_sample_mean); only
            # distillation is exempt, being supervised by a teacher rather
            # than by the label this weight describes.
            if sample_weights is not None:
                _sw = sample_weights
                if _is_mps:
                    _sw = _sw.float()  # MPS has no float64
                _sw = _sw.to(device, non_blocking=True)
                if _sw.ndim == 0:
                    _sw = _sw.unsqueeze(0)
                if _sw.shape[0] == bw.shape[0]:
                    bw = bw * _sw.view(-1, *([1] * (bw.ndim - 1))).to(bw.dtype)
                    _sample_w = _sw
            if loss_type == "lovasz":
                # Lovasz takes no pixel-weight tensor, so folding the sample
                # weight into `bw` misses this branch entirely. Weight it by
                # evaluating each sample separately -- batches here are small,
                # and a per-sample Lovasz is closer to the loss's own meaning
                # (it optimises IoU, which is per-image) than a pooled one.
                # No batch-size condition: torch.stack over range(1) is
                # exactly the pooled value, so the old `and logits.shape[0] > 1`
                # bought nothing and its else branch silently dropped the
                # weight. The same sample trained at weight 3.0 in a batch of 2
                # and at weight 1.0 in a batch of 1 -- and the VRAM planner can
                # drop the batch to 1 on a small GPU.
                if _sample_w is not None:
                    _per = torch.stack([
                        lovasz_softmax_loss(
                            logits[i:i + 1], masks[i:i + 1], num_classes, config.ignore_index,
                        )
                        for i in range(logits.shape[0])
                    ])
                    loss_main = (_per * _sample_w.to(_per.dtype)).mean()
                else:
                    loss_main = lovasz_softmax_loss(
                        logits, masks, num_classes, config.ignore_index,
                    )
            elif loss_type == "focal":
                loss_main = focal_loss(
                    logits, masks,
                    weight=class_weights_t,
                    gamma=2.0,
                    ignore_index=config.ignore_index,
                    pixel_weights=bw,
                    ohem_ratio=ohem_ratio,
                )
            else:
                ce_per_pixel = nn.functional.cross_entropy(
                    logits, masks,
                    weight=class_weights_t,
                    ignore_index=config.ignore_index,
                    reduction="none",
                )
                ce_weighted = ce_per_pixel * bw
                valid = masks != config.ignore_index
                if ohem_ratio > 0.0:
                    loss_main = _ohem_topk(ce_weighted, valid, ohem_ratio)
                else:
                    loss_main = _valid_mean(ce_weighted, valid)
            loss_dice = dice_loss(logits, masks, num_classes, config.ignore_index, _sample_w)
            loss = (loss_main + dice_weight * loss_dice) / div
            # Optional Tversky loss for FN-biased learning (micro-defect focus)
            if config.tversky_weight > 0:
                loss_tv = tversky_loss(
                    logits, masks, num_classes, config.ignore_index,
                    alpha=config.tversky_alpha, beta=config.tversky_beta,
                    gamma=config.tversky_gamma, sample_weights=_sample_w,
                )
                loss = loss + config.tversky_weight * loss_tv / div
            # Deep supervision: auxiliary loss from intermediate decoder stages
            if aux_logits:
                loss_ds = deep_supervision_loss(
                    aux_logits, masks, num_classes, config.ignore_index,
                    sample_weights=_sample_w,
                )
                loss = loss + loss_ds / div
            # Feature distillation loss (spatial mode)
            if distill_spatial and distill_online and teacher_model_online is not None:
                # Online mode: run teacher on same input patches
                from .distill import online_teacher_features
                teacher_feat = online_teacher_features(
                    teacher_model_online, images, config.distill_feature_tap,
                )
                feat_loss = feature_distillation_loss(
                    features["e3"], teacher_feat,
                    distill_projector, config.distill_feature_loss,
                )
                loss = loss + config.distill_feature_weight * feat_loss / div
                # Read back with the step's loss, below: .item() here waited
                # for the student and the teacher to finish before the
                # backward pass could be queued.
                _feat_loss = feat_loss.detach()
                # Dual-teacher: 2nd online teacher feature loss
                if teacher_model_online2 is not None and distill_projector2 is not None:
                    teacher_feat2 = online_teacher_features(
                        teacher_model_online2, images, config.distill_feature_tap,
                    )
                    feat_loss2 = feature_distillation_loss(
                        features["e3"], teacher_feat2,
                        distill_projector2, config.distill_feature_loss,
                    )
                    loss = loss + config.distill_teacher2_weight * feat_loss2 / div
        scaler.scale(loss).backward()
        return loss.detach(), _feat_loss

    for step_idx, batch in enumerate(_epoch_loader):
        if stop_flag and stop_flag():
            break
        if _finisher is not None:
            *batch, pending = batch
        if distill_on:
            images, masks, meta = batch
            sample_weights = meta.get("sample_weight") if isinstance(meta, dict) else None
        else:
            images, masks, third = batch
            if isinstance(third, dict):
                # return_meta=True but distill fell back to off
                meta = third
                sw_val = meta.get("sample_weight")
                sample_weights = torch.tensor(sw_val, dtype=torch.float32) if sw_val is not None else None
            else:
                sample_weights = third
                meta = None
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        if _finisher is not None:
            # Before anything reads the images: the student, and an online
            # teacher, get the batch the dataset would have made.
            images = _finisher(images, pending.to(device, non_blocking=True))
        # Safety: clamp out-of-range mask values to ignore_index. Not under
        # `if bad.any():` -- that waited for the GPU at every step; where
        # nothing is out of range, torch.where gives the same values. Only the
        # warning, on the first step, asks the GPU.
        bad = (masks >= num_classes) & (masks != config.ignore_index)
        if step_idx == 0 and epoch == 1 and bad.any():
            bad_vals = masks[bad].unique().tolist()
            log_fn(
                f"WARNING: mask has values {bad_vals} >= num_classes={num_classes}, "
                f"clamping to ignore_index={config.ignore_index}\n"
            )
        masks = torch.where(bad, config.ignore_index, masks)
        if inactive_ids:
            for cls_id in inactive_ids:
                masks = torch.where(masks == cls_id, torch.zeros_like(masks), masks)
        # Gradient accumulation divisor.
        #
        # Every step used to divide by accum_steps, but the epoch's last group
        # is short whenever the batch count is not a multiple of it -- an epoch
        # of 10 steps at accum_steps=4 ends with a group of 2, whose gradients
        # were still halved. That made the final update of every epoch weaker
        # than the rest, by an amount that depended on the dataset size, so the
        # effective learning rate moved when the data or the batch size changed.
        # Dividing by the real group size keeps every update the mean of the
        # batches it covers.
        _group_div = _accum_div_for(step_idx, _n_batches, accum_steps)
        # The step: the batch in one piece or, after a CUDA out-of-memory error
        # in this run, in the pieces of *oom_split* -- each piece's loss divided
        # by their number and its gradients added to the others' before the one
        # update below.
        _n = images.shape[0]
        while True:
            _oom = False
            try:
                _bounds = oom_split.bounds(_n) if oom_split is not None else [(0, _n)]
                _div = _group_div * len(_bounds)
                _piece_losses = []
                _piece_feats = []
                for _a, _b in _bounds:
                    if len(_bounds) == 1:
                        _out = _step(images, masks, sample_weights, _div)
                    else:
                        _out = _step(images[_a:_b], masks[_a:_b],
                                     _rows(sample_weights, _a, _b, _n), _div)
                    _piece_losses.append(_out[0])
                    if _out[1] is not None:
                        _piece_feats.append(_out[1])
            except RuntimeError as exc:
                if oom_split is None or not _is_cuda_oom(exc) or not oom_split.can_split(_n):
                    raise
                _oom = True
            if not _oom:
                break
            # Out of the except block: until here the exception held the step's
            # tensors. The pieces that ran before the error left gradients, and
            # the step starts again from none; in a group of several accumulated
            # batches that drops the earlier ones too, so that one update is made
            # from fewer batches.
            _out = _piece_losses = _piece_feats = None
            optimizer.zero_grad(set_to_none=True)
            for _module in (model, distill_projector, distill_projector2):
                if _module is not None:
                    _module.zero_grad(set_to_none=True)
            gc.collect()
            if _is_cuda:
                torch.cuda.empty_cache()
            oom_split.ran_out()
            oom_split.pieces *= 2
            _sizes = sorted({_b - _a for _a, _b in oom_split.bounds(_n)})
            log_fn(
                f"[bs] CUDA out of memory at epoch {epoch}, step {step_idx + 1}: the batch of {_n} "
                f"now runs in {len(oom_split.bounds(_n))} pieces of {'/'.join(map(str, _sizes))}, "
                f"their gradients added before the update (batch, patch size and learning rate "
                f"unchanged, until there is memory to spare again)\n"
            )
        if _stage_next is not None:
            # The step is queued on the GPU: load the next batch while it
            # runs, before loss.item() below waits for it.
            _stage_next()
        losses.append(sum(_l.item() for _l in _piece_losses) * _group_div)
        if _piece_feats:
            distill_losses.append(sum(_f.item() for _f in _piece_feats) / len(_piece_feats))
        if (step_idx + 1) % accum_steps == 0 or (step_idx + 1) == len(train_loader):
            clip_params = list(model.parameters())
            if distill_projector is not None:
                clip_params += list(distill_projector.parameters())
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(clip_params, max_norm=max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
    if oom_split is not None:
        oom_split.settle()
    avg_loss = float(np.mean(losses)) if losses else 0.0
    avg_distill_loss = float(np.mean(distill_losses)) if distill_losses else 0.0
    return avg_loss, avg_distill_loss
