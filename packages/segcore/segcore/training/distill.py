# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Knowledge distillation support for segcore training.

Supported online teachers:
  - DINOv2 (segcore.dinov2_loader: vendored model definition, published weights)
  - SAM2 image encoder (from the bundled SAM2 package)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class FeatureProjector(nn.Module):
    """Project student features to teacher feature space via 1x1 conv.

    Student e3 has 128 channels; teacher s1 has 64 channels.
    A single 1x1 convolution (no bias) aligns the channel dimensions
    while keeping spatial dimensions unchanged.
    """

    def __init__(self, student_ch: int = 128, teacher_ch: int = 64):
        super().__init__()
        self.proj = nn.Conv2d(student_ch, teacher_ch, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


def feature_distillation_loss(
    student_feat: torch.Tensor,
    teacher_feat: torch.Tensor,
    projector: FeatureProjector,
    loss_type: str = "smooth_l1",
) -> torch.Tensor:
    """Compute feature distillation loss between student and teacher.

    Args:
        student_feat: Student feature map [B, Cs, H, W].
        teacher_feat: Teacher feature map [B, Ct, H, W].
        projector: 1x1 conv projecting Cs -> Ct.
        loss_type: "smooth_l1", "mse", or "cosine".

    Returns:
        Scalar loss value.
    """
    projected = projector(student_feat)  # [B, Ct, H, W]
    teacher_feat = teacher_feat.to(projected.dtype)

    # Spatial alignment safety: interpolate if sizes differ
    if projected.shape[2:] != teacher_feat.shape[2:]:
        teacher_feat = F.interpolate(
            teacher_feat,
            size=projected.shape[2:],
            mode="bilinear",
            align_corners=False,
        )

    if loss_type == "mse":
        return F.mse_loss(projected, teacher_feat)
    elif loss_type == "cosine":
        return 1.0 - F.cosine_similarity(projected, teacher_feat, dim=1).mean()
    else:  # default: smooth_l1
        return F.smooth_l1_loss(projected, teacher_feat)


# ---------------------------------------------------------------------------
# Online teacher: shared constants
# ---------------------------------------------------------------------------

_TAP_TO_INDEX = {"s1": 0, "s2": 1, "s3": 2, "s4": 3}


# ---------------------------------------------------------------------------
# DINOv2 teacher (class-agnostic feature distillation, no training needed)
# ---------------------------------------------------------------------------


class _DINOv2Wrapper(nn.Module):
    """Wraps DINOv2 to expose a ``.hidden_states`` interface.

    ``online_teacher_features()`` calls ``model(images.half())`` and reads
    ``outputs.hidden_states[tap_idx]``.  This wrapper stores the DINOv2 model
    and returns a namespace with ``.hidden_states`` so the existing call-site
    works unchanged.

    ``hidden_states`` holds what ``get_intermediate_layers(n=4, reshape=True)``
    gives, from its first layer up to the tap the wrapper was built for
    (*tap_idx*); the blocks after that tap are not run. They used to be, at
    every training step, whatever the tap: a ViT-B teacher at ``s1`` ran its
    last three blocks for nothing. The position embedding interpolated to the
    input size is kept for the next call at that size instead of being
    interpolated again. The values are the ones ``get_intermediate_layers``
    gives, to the bit.
    """

    def __init__(self, dino_model: nn.Module, tap_idx: int = 0):
        super().__init__()
        self.dino = dino_model
        self.tap_idx = tap_idx
        # DINOv2 patch_size (needed for input padding)
        self.patch_size = getattr(dino_model, "patch_size", 14)
        # Interpolated position embeddings, by input size (_pos_embed).
        self._pos_cache: dict = {}

    def forward(self, pixel_values: torch.Tensor, **kwargs):
        B, C, H, W = pixel_values.shape
        ps = self.patch_size
        # Pad to nearest multiple of patch_size
        pad_h = (ps - H % ps) % ps
        pad_w = (ps - W % ps) % ps
        if pad_h > 0 or pad_w > 0:
            pixel_values = F.pad(pixel_values, (0, pad_w, 0, pad_h), mode="reflect")

        x = pixel_values.float()
        dino = self.dino
        if (
            getattr(dino, "chunked_blocks", False)
            or getattr(dino, "bag_of_channels", False)
            or len(dino.blocks) < len(_TAP_TO_INDEX)
        ):
            # Not a model segcore builds (block_chunks=0, a ViT of 12 blocks
            # or more): the model's own path, every block.
            feats = dino.get_intermediate_layers(x, n=4, reshape=True)
            return _HiddenStatesResult(list(feats))
        # Return namespace with .hidden_states = list of [B, C, H, W]
        return _HiddenStatesResult(self._layers_up_to_tap(x))

    def _layers_up_to_tap(self, x: torch.Tensor) -> list:
        """``dino.get_intermediate_layers(x, n=4, reshape=True)[: tap_idx + 1]``.

        The steps of the vendored model's prepare_tokens_with_masks,
        _get_intermediate_layers_not_chunked and get_intermediate_layers, in
        their order, stopping after the tapped block.
        """
        dino = self.dino
        _, _, w, h = x.shape
        t = dino.patch_embed(x)
        t = torch.cat((dino.cls_token.expand(t.shape[0], -1, -1), t), dim=1)
        t = t + self._pos_embed(t, w, h)
        if dino.register_tokens is not None:
            t = torch.cat(
                (t[:, :1], dino.register_tokens.expand(t.shape[0], -1, -1), t[:, 1:]),
                dim=1,
            )
        first = len(dino.blocks) - len(_TAP_TO_INDEX)
        gw, gh = w // dino.patch_size, h // dino.patch_size
        out = []
        for i, blk in enumerate(dino.blocks[: first + self.tap_idx + 1]):
            t = blk(t)
            if i >= first:
                o = dino.norm(t)[:, 1 + dino.num_register_tokens:]
                out.append(o.reshape(o.shape[0], gw, gh, -1).permute(0, 3, 1, 2).contiguous())
        return out

    def _pos_embed(self, tokens: torch.Tensor, w: int, h: int) -> torch.Tensor:
        """``dino.interpolate_pos_encoding(tokens, w, h)``, kept between calls.

        It depends on the input size, the tokens' dtype and the position
        embedding alone, and interpolating it took about a sixth of a ViT-B
        teacher's time at 256 pixels. It is kept while the embedding is frozen
        and unchanged: writing its values in place (``load_state_dict``) moves
        its version counter, and moving or replacing it its device, dtype or
        storage, each of which is part of the key.
        """
        dino = self.dino
        pe = dino.pos_embed
        if pe.requires_grad or torch.is_inference_mode_enabled():
            return dino.interpolate_pos_encoding(tokens, w, h)
        key = (w, h, tokens.shape[1], tokens.dtype, pe.device, pe.dtype, pe.data_ptr(), pe._version)
        kept = self._pos_cache.get(key)
        if kept is None:
            if len(self._pos_cache) >= 8:
                self._pos_cache.clear()
            kept = self._pos_cache[key] = dino.interpolate_pos_encoding(tokens, w, h)
        return kept


class _HiddenStatesResult:
    __slots__ = ("hidden_states",)

    def __init__(self, hidden_states: list):
        self.hidden_states = hidden_states


# ---------------------------------------------------------------------------
# SAM2 teacher (class-agnostic feature distillation, no training needed)
# ---------------------------------------------------------------------------


class _SAM2Wrapper(nn.Module):
    """Wraps SAM2 image encoder to expose a ``.hidden_states`` interface.

    SAM2's image encoder returns ``backbone_fpn``: feature maps of 256
    channels at three scales, finest first (1/4, 1/8 and 1/16 of the input).
    The distillation taps are four, so the list handed back has four entries:
    ``s1``, ``s2`` and ``s3`` are the three scales in that order, and ``s4``
    is the coarsest again.
    """

    def __init__(self, image_encoder: nn.Module):
        super().__init__()
        self.image_encoder = image_encoder

    def forward(self, pixel_values: torch.Tensor, **kwargs):
        out = self.image_encoder(pixel_values.float())
        fpn_feats = list(out["backbone_fpn"])
        while len(fpn_feats) < len(_TAP_TO_INDEX):
            fpn_feats.append(fpn_feats[-1])
        return _HiddenStatesResult(fpn_feats)


def sam2_checkpoint_dirs() -> list:
    """Where a SAM2 checkpoint is looked for, in order.

    ``$SEG_MODELS_DIR/sam_checkpoints`` when that variable is set, which is
    where the app keeps the checkpoints it downloads; then the two places
    relative to this file (``<root>/packages/segcore/segcore/training/``):
    ``<root>/models/sam_checkpoints`` and ``<root>/packages/models/sam_checkpoints``.
    """
    import os
    from pathlib import Path

    here = Path(__file__).resolve()
    dirs = []
    configured = os.environ.get("SEG_MODELS_DIR", "").strip()
    if configured:
        dirs.append(Path(configured) / "sam_checkpoints")
    dirs.append(here.parents[4] / "models" / "sam_checkpoints")
    dirs.append(here.parents[3] / "models" / "sam_checkpoints")
    return dirs


def load_sam2_teacher(
    variant: str = "sam2.1_hiera_small",
    device: str = "cuda:0",
    tap: str = "s1",
) -> tuple[nn.Module, int]:
    """Load SAM2 as online teacher for feature distillation.

    Args:
        variant: SAM2 model variant.
            "sam2.1_hiera_tiny", "sam2.1_hiera_small", "sam2.1_hiera_b+", "sam2.1_hiera_l"
        device: CUDA device string.
        tap: Feature tap point, read by ``online_teacher_features``:
            "s1" = 1/4 of the input, "s2" = 1/8, "s3" and "s4" = 1/16.
            Every scale has 256 channels, so the tap does not change what
            this returns.

    Returns:
        (wrapped_model, teacher_channels)  — channels is always 256 for SAM2 FPN.
    """
    # Map variant to config + checkpoint
    config_map = {
        "sam2.1_hiera_tiny": ("configs/sam2.1/sam2.1_hiera_t.yaml", "sam2.1_hiera_tiny.pt"),
        "sam2.1_hiera_small": ("configs/sam2.1/sam2.1_hiera_s.yaml", "sam2.1_hiera_small.pt"),
        "sam2.1_hiera_b+": ("configs/sam2.1/sam2.1_hiera_b+.yaml", "sam2.1_hiera_base_plus.pt"),
        "sam2.1_hiera_l": ("configs/sam2.1/sam2.1_hiera_l.yaml", "sam2.1_hiera_large.pt"),
    }
    if variant not in config_map:
        raise ValueError(f"Unknown SAM2 variant: {variant}. Choose from {list(config_map.keys())}")
    if tap not in _TAP_TO_INDEX:
        raise ValueError(f"Unknown feature tap: {tap}. Choose from {list(_TAP_TO_INDEX)}")

    config_file, ckpt_name = config_map[variant]
    looked_in = sam2_checkpoint_dirs()
    ckpt_path = next((d / ckpt_name for d in looked_in if (d / ckpt_name).is_file()), None)
    if ckpt_path is None:
        raise FileNotFoundError(
            f"SAM2 checkpoint {ckpt_name} not found. Looked in: "
            + ", ".join(str(d) for d in looked_in)
            + "\nDownload from https://github.com/facebookresearch/sam2#download-checkpoints"
        )

    from sam2.build_sam import build_sam2

    model = build_sam2(config_file, str(ckpt_path), device=device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    wrapper = _SAM2Wrapper(model.image_encoder).to(device)
    teacher_ch = 256  # SAM2 FPN always outputs 256ch
    return wrapper, teacher_ch


def load_dinov2_teacher(
    variant: str = "dinov2_vitb14",
    device: str = "cuda:0",
    tap: str = "s1",
) -> tuple[nn.Module, int]:
    """Load DINOv2 as online teacher for feature distillation.

    No training data or class_map needed - uses frozen pretrained features.

    Args:
        variant: DINOv2 model variant.
            "dinov2_vitb14" (86M, 768ch) or "dinov2_vitl14" (300M, 1024ch).
        device: CUDA device string.
        tap: Feature tap point ("s1"=early, "s4"=deepest).
            All DINOv2 layers have the same channel dim. The teacher runs
            only as far as this tap, so ``online_teacher_features`` reads
            this tap or an earlier one from it.

    Returns:
        (wrapped_model, teacher_channels)

    Notes:
        The backbone is built from the Apache-2.0 model definition vendored
        in segcore, never through ``torch.hub.load`` (:mod:`segcore.dinov2_loader`
        says why). The weight comes from a packaged build's
        ``models/dinov2/``, else torch's checkpoint cache, else it is
        downloaded into that cache.
    """
    from ..dinov2_loader import bundled_weight_dirs
    from ..dinov2_loader import load as _load_dinov2

    model = _load_dinov2(variant, search_dirs=bundled_weight_dirs(), device=device)
    for p in model.parameters():
        p.requires_grad_(False)

    tap_idx = _TAP_TO_INDEX[tap]
    # DINOv2 ViT-B: 768, ViT-L: 1024, ViT-S: 384
    embed_dim = model.embed_dim
    wrapper = _DINOv2Wrapper(model, tap_idx).to(device)
    return wrapper, embed_dim


def _tapped(outputs, tap_idx: int, tap: str) -> torch.Tensor:
    """``outputs.hidden_states[tap_idx]``; a clear error if the teacher stops before that tap."""
    hidden = outputs.hidden_states
    if tap_idx >= len(hidden):
        raise ValueError(
            f"the teacher was loaded for an earlier tap and does not run as far as {tap!r}; "
            f"load it with tap={tap!r}"
        )
    return hidden[tap_idx]


def online_teacher_features(
    teacher_model: nn.Module,
    images: torch.Tensor,
    tap: str = "s1",
) -> torch.Tensor:
    """Run teacher on a batch of images and extract features at the given tap.

    On CUDA OOM, automatically splits the batch into smaller chunks and
    retries (halving chunk size each time, minimum 1).

    Args:
        teacher_model: Frozen teacher model in eval mode.
        images: [B, 3, H, W] already ImageNet-normalized.
        tap: Which encoder stage to extract ("s1", "s2", "s3", "s4").

    Returns:
        Teacher features [B, C, Ht, Wt] in fp16.
    """
    tap_idx = _TAP_TO_INDEX[tap]
    B = images.shape[0]

    # Try full batch first
    try:
        with torch.no_grad():
            outputs = teacher_model(images.half())
        return _tapped(outputs, tap_idx, tap)
    except RuntimeError as e:
        if "out of memory" not in str(e).lower() or B <= 1:
            raise
        torch.cuda.empty_cache()

    # OOM: split into chunks, halving until it fits
    chunk_size = max(1, B // 2)
    while chunk_size >= 1:
        try:
            parts = []
            for i in range(0, B, chunk_size):
                with torch.no_grad():
                    out = teacher_model(images[i:i + chunk_size].half())
                parts.append(_tapped(out, tap_idx, tap))
            return torch.cat(parts, dim=0)
        except RuntimeError as e:
            if "out of memory" not in str(e).lower() or chunk_size <= 1:
                raise
            torch.cuda.empty_cache()
            chunk_size = max(1, chunk_size // 2)
    # Should not reach here, but just in case
    raise RuntimeError("Teacher forward OOM even with batch_size=1")
