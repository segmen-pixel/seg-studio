# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The embedding split's cache is read without pickle.

``prepared/embeddings.npz`` sits in the project's folder, where a restored
backup or a folder copied in from elsewhere can put one. It kept the ids as an
object array and was read with ``allow_pickle=True``, so a cache file there ran
what it carried when a run started with the embedding-stratified split.
"""
from __future__ import annotations

import os

import numpy as np
import pytest
from PIL import Image

from app.core import dataset_prep

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

DIM = 768


class _FakeDino(torch.nn.Module):
    """Stands in for DINOv2: one vector per image, from its mean pixel value."""

    def forward_features(self, x):
        return {"x_norm_clstoken": x.mean().reshape(1, 1).repeat(1, DIM)}


class _RunsWhenUnpickled:
    """Makes a directory when it is unpickled: proof that loading ran code."""

    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (os.mkdir, (str(self.marker),))


@pytest.fixture
def images(tmp_path):
    paths = {}
    for n, value in enumerate((10, 200)):
        p = tmp_path / f"img{n}.png"
        Image.new("RGB", (32, 32), (value, value, value)).save(p)
        paths[f"img{n}"] = p
    return paths


@pytest.fixture
def model_loads(monkeypatch):
    """The DINOv2 loader, replaced; the list says how often it was asked."""
    import segcore.training.distill as distill

    loads = []

    def load(variant="dinov2_vitb14", device="cpu"):
        loads.append(variant)
        return _FakeDino(), DIM

    monkeypatch.setattr(distill, "load_dinov2_teacher", load)
    return loads


def _plant(cache, marker, ids):
    planted = np.array([_RunsWhenUnpickled(marker), *ids], dtype=object)
    np.savez(cache, ids=planted, embeddings=np.zeros((len(planted), DIM), np.float32))


def _ids_dtype(cache):
    with np.load(cache, allow_pickle=False) as data:
        return data["ids"].dtype


def test_the_planted_cache_runs_when_read_with_pickle(tmp_path, images):
    # The fixture is live: read the way the cache used to be, it runs.
    cache, marker = tmp_path / "embeddings.npz", tmp_path / "it-ran"
    _plant(cache, marker, images)
    with np.load(cache, allow_pickle=True) as data:
        assert len(data["ids"]) == len(images) + 1
    assert marker.is_dir()


def test_a_planted_cache_does_not_run(tmp_path, images, model_loads):
    cache, marker = tmp_path / "embeddings.npz", tmp_path / "it-ran"
    _plant(cache, marker, images)

    got = dataset_prep._compute_dinov2_embeddings(images, device="cpu", cache_path=cache)

    assert not marker.exists()
    assert model_loads == ["dinov2_vitb14"]  # computed, not taken from the file
    assert set(got) == set(images)
    assert _ids_dtype(cache).kind == "U"  # and written again without pickle


def test_the_cache_it_writes_is_read_back(tmp_path, images, model_loads):
    cache = tmp_path / "embeddings.npz"
    first = dataset_prep._compute_dinov2_embeddings(images, device="cpu", cache_path=cache)
    assert _ids_dtype(cache).kind == "U"

    again = dataset_prep._compute_dinov2_embeddings(images, device="cpu", cache_path=cache)

    assert model_loads == ["dinov2_vitb14"]  # the second came from the cache
    assert set(again) == set(first)
    for i in first:
        np.testing.assert_array_equal(again[i], first[i])


def test_a_cache_from_before_is_computed_again_once(tmp_path, images, model_loads):
    cache = tmp_path / "embeddings.npz"
    np.savez(cache, ids=np.array(list(images), dtype=object),
             embeddings=np.ones((len(images), DIM), np.float32))

    dataset_prep._compute_dinov2_embeddings(images, device="cpu", cache_path=cache)
    dataset_prep._compute_dinov2_embeddings(images, device="cpu", cache_path=cache)

    assert model_loads == ["dinov2_vitb14"]
