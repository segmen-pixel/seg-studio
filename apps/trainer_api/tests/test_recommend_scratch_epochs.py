# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Unit tests for _recommend_scratch_epochs (training-volume rule).

Spec (2026-11 epoch study, docs/auto-config-rationale.md):
    want   = 4 x 80 x (8 / patches_per_image) epochs        (320 at the default 8)
    cap    = 640,000 / (num_train x patches_per_image)
    result = min(want, cap), rounded down to a multiple of 10, clamped to [80, 500]
    invalid / None / <= 0 num_train -> _DEFAULT_SCRATCH_EPOCHS (80)
"""
from __future__ import annotations

import pytest

from app.core.auto_select_utils import (
    _DEFAULT_PATCHES_PER_IMAGE,
    _DEFAULT_SCRATCH_EPOCHS,
    _recommend_scratch_epochs,
)
from app.schemas import TrainRequest


class TestVolumeBudget:
    @pytest.mark.parametrize("num_train", [1, 30, 58, 100, 244, 250])
    def test_small_projects_get_four_times_the_default(self, num_train):
        assert _recommend_scratch_epochs(num_train) == 320

    def test_the_cap_shortens_larger_projects(self):
        assert _recommend_scratch_epochs(300) == 260
        assert _recommend_scratch_epochs(400) == 200
        assert _recommend_scratch_epochs(500) == 160
        assert _recommend_scratch_epochs(800) == 100

    def test_never_below_the_default(self):
        assert _recommend_scratch_epochs(1000) == 80
        assert _recommend_scratch_epochs(5000) == 80

    def test_float_inputs(self):
        # num_train arrives as a float from dataset_stats.json
        assert _recommend_scratch_epochs(244.0) == 320
        assert _recommend_scratch_epochs(300.0) == 260


class TestPatchesPerImage:
    def test_more_patches_per_image_means_fewer_epochs(self):
        assert _recommend_scratch_epochs(50, 16) == 160

    def test_the_cap_counts_patches_too(self):
        # want 160, cap 640,000 / (300 x 16) = 133 -> 130
        assert _recommend_scratch_epochs(300, 16) == 130

    def test_few_patches_per_image_stop_at_500(self):
        # want 640 epochs at 4 patches per image
        assert _recommend_scratch_epochs(50, 4) == 500

    def test_many_patches_per_image_keep_the_default(self):
        # want 40 epochs at 64 patches per image; never below 80
        assert _recommend_scratch_epochs(50, 64) == 80

    @pytest.mark.parametrize("bad", [None, 0, -3, "x", float("nan")])
    def test_invalid_patches_fall_back_to_the_default(self, bad):
        assert _recommend_scratch_epochs(100, bad) == 320


class TestFallbacks:
    @pytest.mark.parametrize("bad", [None, 0, -100, "not a number", float("nan"), float("inf")])
    def test_unknown_count_returns_the_default(self, bad):
        assert _recommend_scratch_epochs(bad) == _DEFAULT_SCRATCH_EPOCHS


class TestDefaultsMatchTheSchema:
    def test_epochs_default_is_the_request_default(self):
        # The rule keys on "epochs still at the request default"; a schema
        # change must move both together.
        assert _DEFAULT_SCRATCH_EPOCHS == TrainRequest().epochs == 80

    def test_patches_default_is_the_request_default(self):
        assert _DEFAULT_PATCHES_PER_IMAGE == TrainRequest().patches_per_image == 8
