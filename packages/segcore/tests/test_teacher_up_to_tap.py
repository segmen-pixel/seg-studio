# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The online DINOv2 teacher runs only as far as its tap, and gives the values it gave.

_DINOv2Wrapper ran get_intermediate_layers(n=4) at every training step: every
block whatever the tap, and the position embedding interpolated again. It now
stops after the tapped block and keeps the interpolated embedding between
calls at one input size. Here a small DINOv2 with random weights is held to
the old forward, to the bit; the CUDA test, skipped without a GPU, runs it in
half precision under autocast as training does.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from segcore._vendor.dinov2 import vision_transformer as vits
from segcore.training.distill import _TAP_TO_INDEX, _DINOv2Wrapper, online_teacher_features

_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
_DEPTH = 6


def _dino(registers=0, offset=0.1, antialias=False, chunks=0, frozen=True):
    torch.manual_seed(0)
    model = vits.DinoVisionTransformer(
        img_size=56, patch_size=14, embed_dim=32, depth=_DEPTH, num_heads=2,
        init_values=1.0, block_chunks=chunks, num_register_tokens=registers,
        interpolate_offset=offset, interpolate_antialias=antialias,
    ).eval()
    if frozen:  # as load_dinov2_teacher leaves it
        for p in model.parameters():
            p.requires_grad_(False)
    return model


def _old(dino, pixel_values):
    """_DINOv2Wrapper.forward as it was: every block, four outputs."""
    _, _, H, W = pixel_values.shape
    ps = dino.patch_size
    pad_h, pad_w = (ps - H % ps) % ps, (ps - W % ps) % ps
    if pad_h > 0 or pad_w > 0:
        pixel_values = F.pad(pixel_values, (0, pad_w, 0, pad_h), mode="reflect")
    return list(dino.get_intermediate_layers(pixel_values.float(), n=4, reshape=True))


def _images(h, w, n=2, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 3, h, w, generator=g)


def _count_interpolations(monkeypatch, dino):
    calls = []
    real = dino.interpolate_pos_encoding

    def counted(x, w, h):
        calls.append((w, h))
        return real(x, w, h)

    monkeypatch.setattr(dino, "interpolate_pos_encoding", counted)
    return calls


@pytest.mark.parametrize("registers", [0, 2])
@pytest.mark.parametrize("offset, antialias", [(0.1, False), (0.0, True)])
@pytest.mark.parametrize("size", [(56, 56), (64, 64), (60, 88)])
def test_each_tap_gives_the_old_layers_up_to_it(registers, offset, antialias, size):
    dino = _dino(registers, offset, antialias)
    x = _images(*size)
    with torch.no_grad():
        old = _old(dino, x)
        for tap, idx in _TAP_TO_INDEX.items():
            new = _DINOv2Wrapper(dino, idx)(x).hidden_states
            assert len(new) == idx + 1, tap
            for j in range(idx + 1):
                assert new[j].shape == old[j].shape and torch.equal(new[j], old[j]), (tap, j)


@pytest.mark.parametrize("tap, blocks", [("s1", _DEPTH - 3), ("s2", _DEPTH - 2), ("s4", _DEPTH)])
def test_the_blocks_after_the_tap_are_not_run(tap, blocks):
    dino = _dino()
    ran = []
    for i, blk in enumerate(dino.blocks):
        blk.register_forward_hook(lambda m, a, o, i=i: ran.append(i))
    with torch.no_grad():
        _DINOv2Wrapper(dino, _TAP_TO_INDEX[tap])(_images(64, 64))
    assert ran == list(range(blocks))


def test_the_position_embedding_is_interpolated_once_per_size(monkeypatch):
    dino = _dino()
    calls = _count_interpolations(monkeypatch, dino)
    wrapper = _DINOv2Wrapper(dino, 1)
    with torch.no_grad():
        for _ in range(3):
            got = wrapper(_images(64, 64)).hidden_states[1]
        assert torch.equal(got, _old(dino, _images(64, 64))[1])
        assert len(calls) == 1 + 1  # once kept, once by _old
        wrapper(_images(60, 88))
        wrapper(_images(64, 64))
    assert len(calls) == 3


def test_a_position_embedding_written_in_place_is_interpolated_again():
    dino = _dino()
    wrapper = _DINOv2Wrapper(dino, 0)
    x = _images(64, 64)
    with torch.no_grad():
        wrapper(x)
        dino.pos_embed.mul_(2.0)
        assert torch.equal(wrapper(x).hidden_states[0], _old(dino, x)[0])
        state = {k: v.clone() for k, v in dino.state_dict().items()}
        state["pos_embed"] = state["pos_embed"] * 0.5
        dino.load_state_dict(state)
        assert torch.equal(wrapper(x).hidden_states[0], _old(dino, x)[0])


def test_a_trainable_position_embedding_is_not_kept(monkeypatch):
    dino = _dino(frozen=False)
    calls = _count_interpolations(monkeypatch, dino)
    wrapper = _DINOv2Wrapper(dino, 0)
    for _ in range(3):
        wrapper(_images(64, 64))
    assert len(calls) == 3


def test_chunked_blocks_take_the_models_own_path():
    dino = _dino(chunks=2)
    x = _images(64, 64)
    with torch.no_grad():
        new = _DINOv2Wrapper(dino, 0)(x).hidden_states
        old = _old(dino, x)
    assert len(new) == 4
    assert all(torch.equal(a, b) for a, b in zip(new, old))


def test_online_teacher_features_reads_the_tap():
    dino = _dino()
    x = _images(56, 70)  # whole patches: no reflect padding of half tensors on the CPU
    got = online_teacher_features(_DINOv2Wrapper(dino, 2), x, "s3")
    with torch.no_grad():
        assert torch.equal(got, _old(dino, x.half())[2])
        assert torch.equal(online_teacher_features(_DINOv2Wrapper(dino, 2), x, "s1"), _old(dino, x.half())[0])


def test_a_tap_past_the_one_the_teacher_was_loaded_for_is_refused():
    with pytest.raises(ValueError, match="tap='s3'"):
        online_teacher_features(_DINOv2Wrapper(_dino(), 0), _images(56, 56), "s3")


@_CUDA
@pytest.mark.parametrize("tap", list(_TAP_TO_INDEX))
def test_on_cuda_in_half_precision_under_autocast(tap):
    dino = _dino(registers=0).cuda()
    wrapper = _DINOv2Wrapper(dino, _TAP_TO_INDEX[tap])
    x = _images(64, 64, n=4).cuda()
    with torch.no_grad():
        wrapper(x.half())  # keeps the position embedding outside autocast
    for k in range(3):
        xk = _images(64, 64, n=4, seed=10 + k).cuda()
        with torch.amp.autocast("cuda"):
            got = online_teacher_features(wrapper, xk, tap)
            with torch.no_grad():
                want = _old(dino, xk.half())[_TAP_TO_INDEX[tap]]
        assert got.dtype == want.dtype and torch.equal(got, want), (tap, k)
