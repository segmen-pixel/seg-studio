# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""An instance run writes its whole-plate images no larger than one tile."""
from __future__ import annotations

from app.core.instance_training import resolve_patch_setting, whole_image_side
from segcore.instseg.train_rfdetr import model_resolution


def test_it_is_twice_the_model_input():
    for size in ("nano", "small", "medium", "large"):
        assert whole_image_side({"instance_model_size": size}) == 2 * model_resolution(size)
    assert whole_image_side({}) == 2 * model_resolution("small")


def test_it_is_the_patch_an_auto_run_starts_from():
    """So a whole image costs the fine-tune what one tile of the same run would."""
    for size in ("nano", "small", "medium", "large"):
        config = {"instance_model_size": size}
        patch, auto = resolve_patch_setting(config)
        assert auto and patch == whole_image_side(config)
