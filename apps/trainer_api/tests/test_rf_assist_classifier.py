# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The pixel classifier behind the label tab's assist: linear layers on standardised features."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from app.core import rf_assist  # noqa: E402


@pytest.mark.parametrize("build", [lambda: rf_assist._DualBranchMLP.build(26, 384, 3, "cpu"),
                                   lambda: rf_assist._handcraft_mlp(26, 3, "cpu")])
def test_the_classifier_has_no_normalisation_layer(build):
    norms = (torch.nn.modules.batchnorm._BatchNorm, torch.nn.LayerNorm, torch.nn.GroupNorm)
    assert not [m for m in build().modules() if isinstance(m, norms)]


def test_the_features_are_standardised_once_with_the_training_statistics():
    rng = np.random.default_rng(0)
    X = rng.normal(5.0, 3.0, size=(1000, 4)).astype(np.float32)
    X[:, 2] = 7.0                                    # a feature that never varies
    mean, std = rf_assist._feature_stats(X, rows=128)
    Z = X.copy()
    rf_assist._standardize_inplace(Z, mean, std, rows=128)
    varying = Z[:, [0, 1, 3]]
    assert np.abs(varying.mean(axis=0)).max() < 1e-4
    assert np.abs(varying.std(axis=0) - 1.0).max() < 1e-4
    assert np.all(Z[:, 2] == 0.0)
    # Prediction applies the same two vectors to new pixels.
    assert np.allclose(rf_assist._standardized(X[:7], {"standardize": (mean, std)}), Z[:7], atol=1e-6)
    assert np.array_equal(rf_assist._standardized(X[:7], {}), X[:7]), "no statistics, no change"
