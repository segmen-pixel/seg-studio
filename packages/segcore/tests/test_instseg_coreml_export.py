# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The parts of RF-DETR-Seg written another way for Core ML compute what rfdetr's do, and are put back."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from segcore.instseg.coreml_export import _deform_attn_rank5, grid_sample_gather  # noqa: E402


@pytest.mark.parametrize("shape,grid_hw", [((2, 4, 9, 13), (5, 7)), ((8, 16, 24, 24), (300, 4)), ((1, 3, 1, 1), (2, 2))])
def test_the_gathers_sample_as_grid_sample_does(shape, grid_hw):
    gen = torch.Generator().manual_seed(0)
    image = torch.randn(*shape, generator=gen)
    # Inside, on the edges and well outside the image, where zero padding counts.
    grid = torch.rand(shape[0], *grid_hw, 2, generator=gen) * 2.6 - 1.3
    grid[0, 0, 0] = torch.tensor([-1.0, -1.0])
    grid[0, 0, 1] = torch.tensor([1.0, 1.0])
    ours = grid_sample_gather(image, grid)
    theirs = F.grid_sample(image, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    assert torch.allclose(ours, theirs, atol=1e-5)


@pytest.mark.parametrize("ref_dim", [2, 4])
def test_the_five_axis_deformable_attention_is_rfdetrs(ref_dim):
    msda = pytest.importorskip("rfdetr.models.ops.modules.ms_deform_attn")
    torch.manual_seed(0)
    attn = msda.MSDeformAttn(d_model=32, n_levels=2, n_heads=4, n_points=3).eval()
    with torch.no_grad():
        attn.sampling_offsets.weight.normal_(0, 0.5)
        attn.sampling_offsets.bias.normal_(0, 1.0)
    shapes = torch.tensor([[6, 8], [3, 4]])
    starts = torch.tensor([0, 48])
    n, lq = 2, 11
    query = torch.randn(n, lq, 32)
    flat = torch.randn(n, 6 * 8 + 3 * 4, 32)
    ref = torch.rand(n, lq, 2, ref_dim)
    with torch.no_grad():
        theirs = attn(query, ref, flat, shapes, starts)
        ours = _deform_attn_rank5(attn, query, ref, flat, shapes, starts)
    assert torch.allclose(ours, theirs, atol=1e-5)


def test_the_rewrites_are_put_back():
    pytest.importorskip("coremltools")
    seg_head = pytest.importorskip("rfdetr.models.heads.segmentation")
    import rfdetr.models.ops.modules.ms_deform_attn as msda
    import rfdetr.models.transformer as transformer
    from coremltools.converters.mil.frontend.torch.torch_op_registry import _TORCH_OPS_REGISTRY

    from segcore.instseg.coreml_export import rewritten_for_coreml

    before = (transformer.gen_encoder_output_proposals, seg_head.DepthwiseConvBlock._depthwise_conv,
              msda.MSDeformAttn.forward, _TORCH_OPS_REGISTRY.name_to_func_mapping["int"])
    net = torch.nn.Sequential(torch.nn.Linear(2, 2))
    with pytest.raises(RuntimeError, match="inside"):
        with rewritten_for_coreml(net, 32):
            assert msda.MSDeformAttn.forward is not before[2]
            raise RuntimeError("inside")
    after = (transformer.gen_encoder_output_proposals, seg_head.DepthwiseConvBlock._depthwise_conv,
             msda.MSDeformAttn.forward, _TORCH_OPS_REGISTRY.name_to_func_mapping["int"])
    assert after == before
