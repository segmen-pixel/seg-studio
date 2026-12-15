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


def _spec_bytes(version: int, kind: str) -> bytes:
    from coremltools.proto import Model_pb2

    spec = Model_pb2.Model()
    spec.specificationVersion = version
    getattr(spec, kind).SetInParent()
    return spec.SerializeToString()


def test_a_neural_networks_facts_are_read_from_its_file(tmp_path):
    pytest.importorskip("coremltools")
    import hashlib

    from segcore.instseg.coreml_export import model_facts

    path = tmp_path / "model.mlmodel"
    path.write_bytes(_spec_bytes(5, "neuralNetwork"))
    assert model_facts(path) == {
        "kind": "neuralnetwork", "minimum_os": {"ios": "14.0", "macos": "11.0"},
        "weights_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}, "the file holds the weights"


def test_an_ml_programs_facts_are_its_folders_and_the_hash_is_its_weights(tmp_path):
    pytest.importorskip("coremltools")
    import hashlib

    from segcore.instseg.coreml_export import model_facts

    data = tmp_path / "model.mlpackage" / "Data" / "com.apple.CoreML"
    (data / "weights").mkdir(parents=True)
    (data / "model.mlmodel").write_bytes(_spec_bytes(9, "mlProgram"))
    (data / "weights" / "weight.bin").write_bytes(b"the weights" * 1000)
    facts = model_facts(tmp_path / "model.mlpackage")
    assert facts == {"kind": "mlprogram", "minimum_os": {"ios": "18.0", "macos": "15.0"},
                     "weights_sha256": hashlib.sha256(b"the weights" * 1000).hexdigest()}
    assert list(facts) == ["kind", "minimum_os", "weights_sha256"]


def test_a_specification_version_with_no_known_system_names_none(tmp_path):
    pytest.importorskip("coremltools")
    from segcore.instseg.coreml_export import model_facts

    path = tmp_path / "model.mlmodel"
    path.write_bytes(_spec_bytes(99, "neuralNetwork"))
    assert "minimum_os" not in model_facts(path)


def test_every_kind_and_precision_names_its_compute_units():
    from segcore.instseg.coreml_export import COMPUTE_UNITS, MODEL_FILES

    assert set(COMPUTE_UNITS) == {(kind, precision) for kind in MODEL_FILES for precision in ("fp32", "fp16")}
    assert COMPUTE_UNITS["neuralnetwork", "fp32"] == "cpu_only", "half precision off the CPU, whatever the weights"
    assert COMPUTE_UNITS["mlprogram", "fp32"] == "cpu_and_gpu"


def test_an_ml_program_is_refused_where_it_cannot_be_written(tmp_path, monkeypatch):
    pytest.importorskip("coremltools")
    import segcore.instseg.coreml_export as ce

    monkeypatch.setattr(ce, "mlprogram_available", lambda: False)
    # Before the model is touched: nothing is traced for a conversion that cannot be saved.
    with pytest.raises(ce.MLProgramUnavailable, match="macOS and Linux"):
        ce.convert_rfdetr_to_coreml(None, tmp_path / "model.mlpackage", kind="mlprogram")
    with pytest.raises(ValueError, match="not 'flatbuffer'"):
        ce.convert_rfdetr_to_coreml(None, tmp_path / "model.mlmodel", kind="flatbuffer")
