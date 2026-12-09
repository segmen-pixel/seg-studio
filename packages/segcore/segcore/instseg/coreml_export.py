# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
#
# Portions adapted from RF-DETR (https://github.com/roboflow/rf-detr, rfdetr 1.8.3), Apache-2.0:
#   Copyright (c) 2025 Roboflow. All Rights Reserved.
#   Copied and modified from LW-DETR, Copyright (c) 2024 Baidu. All Rights Reserved.
#   Modified from Deformable DETR, Copyright (c) 2020 SenseTime. All Rights Reserved.
# _deform_attn_rank5 restates MSDeformAttn.forward and ms_deform_attn_core_pytorch
# (rfdetr/models/ops) with no tensor above five axes, and grid_sample_gather samples
# with gathers as rfdetr's TFLite export does: changed for Core ML's neural network
# format, computing what the originals compute.
"""The counting model (RF-DETR-Seg) as a Core ML model a runtime package carries.

coremltools converts a traced network. The neural network format is the one it
writes on every system, Windows included (an ML program needs its macOS and
Linux storage library), and RF-DETR-Seg does not convert to it as it stands.
Four parts of the network are written another way while it is traced, each
computing what the original computes:

* **Position embeddings.** DINOv2 interpolates its position embeddings to the
  input size inside the forward pass, with shape arithmetic coremltools cannot
  follow. The input size is fixed, so the interpolated embeddings are computed
  once and held as a constant.
* **Proposal grid.** The encoder's proposals are a grid over each feature map,
  built from the feature maps' sizes. They are fixed too, and are passed as
  integers so the grid is a constant.
* **Depthwise convolution in the mask head.** rfdetr wraps it in a custom
  autograd function so cuDNN stays off in training's backward pass; tracing
  sees an opaque Python op. In inference it is the plain convolution.
* **Deformable attention.** rfdetr shapes its sampling offsets as a six-axis
  tensor; Core ML takes at most five. The levels and points share an axis
  here, and the sum over them runs in the same order. Its bilinear sampling
  is ``grid_sample`` on a CPU, which the neural network format does not have
  (Core ML's resample needs iOS 15); here it is four gathers from the
  zero-padded feature map with the bilinear weights, as rfdetr's own TFLite
  export rewrites it.

``int`` is also converted for a one-element tensor, which the traced shape
arithmetic produces and coremltools' own converter refuses.

All of it is undone when conversion ends. Before tracing, the network with the
four changes is run beside the original on one input; conversion stops if the
two differ by more than float rounding.
"""
from __future__ import annotations

import contextlib
import copy
from collections.abc import Iterator
from pathlib import Path
from typing import Any

#: What the converted model's three outputs are named, in the network's order.
OUTPUT_NAMES = ("dets", "labels", "masks")
#: The most the network with the four changes may differ from the original on
#: the check input: box coordinates and class logits, then mask logits. Float
#: rounding measured 1e-5 and 4e-4 on RF-DETR-Seg small.
CHECK_TOLERANCE = (1e-3, 1e-2)


class ConversionMismatch(RuntimeError):
    """The network rewritten for conversion does not compute what the original does."""


def _outputs(out: Any) -> tuple:
    if isinstance(out, (tuple, list)):
        return tuple(out)
    return out["pred_boxes"], out["pred_logits"], out["pred_masks"]


def grid_sample_gather(image, grid):
    """``F.grid_sample(image, grid, mode="bilinear", padding_mode="zeros", align_corners=False)``
    as four gathers: the image padded with one row and column of zeros on every
    side, sample positions outside it clamped onto that border."""
    import torch
    import torch.nn.functional as F

    n, c, h, w = image.shape
    out_h, out_w = grid.shape[1], grid.shape[2]
    gx = ((grid[..., 0] + 1) * w - 1) / 2
    gy = ((grid[..., 1] + 1) * h - 1) / 2
    x0 = torch.floor(gx)
    y0 = torch.floor(gy)
    x1 = x0 + 1
    y1 = y0 + 1
    padded = F.pad(image, (1, 1, 1, 1)).reshape(n, c, (h + 2) * (w + 2))

    def tap(ix, iy):
        ix = (ix + 1).clamp(0, w + 1)
        iy = (iy + 1).clamp(0, h + 1)
        index = (iy * (w + 2) + ix).to(torch.int64).reshape(n, 1, out_h * out_w).expand(n, c, out_h * out_w)
        return padded.gather(2, index).reshape(n, c, out_h, out_w)

    wa = ((x1 - gx) * (y1 - gy)).unsqueeze(1)
    wb = ((x1 - gx) * (gy - y0)).unsqueeze(1)
    wc = ((gx - x0) * (y1 - gy)).unsqueeze(1)
    wd = ((gx - x0) * (gy - y0)).unsqueeze(1)
    return tap(x0, y0) * wa + tap(x0, y1) * wb + tap(x1, y0) * wc + tap(x1, y1) * wd


def _deform_attn_rank5(self, query, reference_points, input_flatten, input_spatial_shapes,
                       input_level_start_index, input_padding_mask=None, input_spatial_shapes_hw=None):
    """rfdetr's MSDeformAttn.forward with no tensor above five axes."""
    import torch
    import torch.nn.functional as F

    batch, len_q, _ = query.shape
    _, len_in, _ = input_flatten.shape
    n_heads, n_levels, n_points = self.n_heads, self.n_levels, self.n_points
    head_dim = self.d_model // n_heads
    shapes = getattr(self, "_seg_fixed_shapes", None)
    if shapes is None:
        shapes = (input_spatial_shapes_hw if input_spatial_shapes_hw is not None
                  else [tuple(int(v) for v in row) for row in input_spatial_shapes.tolist()])
        if not torch.jit.is_tracing():
            self._seg_fixed_shapes = [(int(h), int(w)) for h, w in shapes]
    value = self.value_proj(input_flatten)
    if input_padding_mask is not None:
        value = value.masked_fill(input_padding_mask[..., None], float(0))
    value = value.transpose(1, 2).reshape(batch * n_heads, head_dim, len_in)
    offsets = self.sampling_offsets(query).view(batch, len_q, n_heads, n_levels * n_points, 2)
    weights = F.softmax(self.attention_weights(query).view(batch, len_q, n_heads, n_levels * n_points), -1)
    sampled = []
    start = 0
    for level, (h, w) in enumerate(shapes):
        off = offsets[:, :, :, level * n_points:(level + 1) * n_points, :]
        ref = reference_points[:, :, level, :]
        if reference_points.shape[-1] == 2:
            loc = ref[:, :, None, None, :] + off / torch.tensor([float(w), float(h)], dtype=off.dtype)
        else:
            loc = ref[:, :, None, None, :2] + off / n_points * ref[:, :, None, None, 2:] * 0.5
        grid = (2 * loc - 1).transpose(1, 2).reshape(batch * n_heads, len_q, n_points, 2)
        value_l = value[:, :, start:start + h * w].reshape(batch * n_heads, head_dim, h, w)
        sampled.append(grid_sample_gather(value_l, grid))
        start += h * w
    sampled = torch.cat(sampled, dim=-1)
    weights = weights.transpose(1, 2).reshape(batch * n_heads, 1, len_q, n_levels * n_points)
    out = (sampled * weights).sum(-1).view(batch, n_heads * head_dim, len_q).transpose(1, 2)
    return self.output_proj(out)


def _plain_depthwise(self, x):
    return self.dwconv(x)


def _int_any_rank(original):
    """coremltools' ``int`` converter, taking a one-element tensor as well as a scalar."""
    import numpy as np
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.frontend.torch.ops import _get_inputs

    def convert(context, node):
        x = _get_inputs(context, node, expected=1)[0]
        if x.val is not None and np.size(x.val) == 1:
            context.add(mb.const(val=np.int32(np.asarray(x.val).reshape(-1)[0]), name=node.name))
        elif x.rank > 0:
            context.add(mb.cast(x=mb.reshape(x=x, shape=[]), dtype="int32", name=node.name))
        else:
            original(context, node)
    return convert


@contextlib.contextmanager
def rewritten_for_coreml(net: Any, resolution: int) -> Iterator[None]:
    """``net`` (an rfdetr model in export mode) with the four changes in the module docstring.

    The position embeddings are changed on ``net``'s own modules; the other
    three on rfdetr's classes and module, and the ``int`` converter in
    coremltools' registry, until the block ends.
    """
    import rfdetr.models.heads.segmentation as seg_head
    import rfdetr.models.ops.modules.ms_deform_attn as msda
    import rfdetr.models.transformer as transformer
    import torch
    from coremltools.converters.mil.frontend.torch.torch_op_registry import _TORCH_OPS_REGISTRY

    for module in net.modules():
        if hasattr(module, "interpolate_pos_encoding") and hasattr(module, "position_embeddings"):
            patch = int(module.config.patch_size)
            with torch.no_grad():
                dummy = torch.zeros(1, (resolution // patch) ** 2 + 1, module.position_embeddings.shape[-1])
                fixed = module.interpolate_pos_encoding(dummy, resolution, resolution).detach().clone()
            module.interpolate_pos_encoding = (lambda c: (lambda embeddings, height, width: c))(fixed)

    proposals = transformer.gen_encoder_output_proposals

    def proposals_fixed(memory, memory_padding_mask=None, spatial_shapes=None, unsigmoid=True):
        if isinstance(spatial_shapes, torch.Tensor):
            spatial_shapes = [tuple(int(v) for v in row) for row in spatial_shapes.tolist()]
        else:
            spatial_shapes = [(int(h), int(w)) for h, w in spatial_shapes]
        return proposals(memory, memory_padding_mask, spatial_shapes, unsigmoid)

    depthwise = seg_head.DepthwiseConvBlock._depthwise_conv
    forward = msda.MSDeformAttn.forward
    int_op = _TORCH_OPS_REGISTRY.name_to_func_mapping["int"]
    transformer.gen_encoder_output_proposals = proposals_fixed
    seg_head.DepthwiseConvBlock._depthwise_conv = _plain_depthwise
    msda.MSDeformAttn.forward = _deform_attn_rank5
    _TORCH_OPS_REGISTRY.set_func_by_name(_int_any_rank(int_op), "int")
    try:
        yield
    finally:
        transformer.gen_encoder_output_proposals = proposals
        seg_head.DepthwiseConvBlock._depthwise_conv = depthwise
        msda.MSDeformAttn.forward = forward
        _TORCH_OPS_REGISTRY.set_func_by_name(int_op, "int")
        for module in net.modules():
            if hasattr(module, "_seg_fixed_shapes"):
                del module._seg_fixed_shapes


def convert_rfdetr_to_coreml(rf: Any, output_path: Path, *, precision: str = "fp32",
                             metadata: dict[str, str] | None = None) -> dict[str, Any]:
    """Convert an rfdetr model object (``build_model``'s) and save it at ``output_path``.

    Returns what the network looks like: ``input_size``, ``num_queries``,
    ``num_label_columns``, ``mask_size`` and the check's largest differences.
    """
    if precision not in ("fp32", "fp16"):
        raise ValueError(f"Core ML is exported at fp32 or fp16, not {precision}")
    import coremltools as ct
    import torch

    resolution = int(rf.model.resolution)
    net = copy.deepcopy(rf.model.model).cpu().eval()
    if hasattr(net, "export"):
        net.export()
    generator = torch.Generator().manual_seed(0)
    x = torch.rand(1, 3, resolution, resolution, generator=generator) * 2 - 1
    with torch.no_grad():
        reference = _outputs(net(x))
    with rewritten_for_coreml(net, resolution):
        with torch.no_grad():
            rewritten = _outputs(net(x))
        diffs = [float((a - b).abs().max()) for a, b in zip(reference, rewritten)]
        limits = (CHECK_TOLERANCE[0], CHECK_TOLERANCE[0], CHECK_TOLERANCE[1])
        if any(d > lim for d, lim in zip(diffs, limits)):
            raise ConversionMismatch(
                f"the network rewritten for Core ML differs from rfdetr's by {diffs} "
                f"(boxes, logits, masks); limits {limits}")
        with torch.no_grad():
            traced = torch.jit.trace(net, x, check_trace=False, strict=False)
        mlmodel = ct.convert(traced, convert_to="neuralnetwork",
                             inputs=[ct.TensorType(name="input", shape=(1, 3, resolution, resolution))])
    spec = mlmodel.get_spec()
    outputs = list(spec.description.output)
    if len(outputs) != len(OUTPUT_NAMES):
        raise ConversionMismatch(f"the converted model has {len(outputs)} outputs, not {len(OUTPUT_NAMES)}")
    for out, name in zip(outputs, OUTPUT_NAMES):
        ct.utils.rename_feature(spec, out.name, name)
    mlmodel = ct.models.MLModel(spec)
    if precision == "fp16":
        from coremltools.models.neural_network import quantization_utils
        mlmodel = quantization_utils.quantize_weights(mlmodel, nbits=16)
    for key, value in (metadata or {}).items():
        mlmodel.user_defined_metadata[key] = str(value)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(output_path))
    boxes, logits, masks = reference
    return {
        "input_size": resolution,
        "num_queries": int(logits.shape[1]),
        "num_label_columns": int(logits.shape[2]),
        "mask_size": int(masks.shape[-1]),
        "check_max_diff": diffs,
    }
