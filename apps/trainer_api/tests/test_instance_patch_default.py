# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The patch is planned by default, from a floor of 768.

Counted against their annotation, large photos of many small objects came out
exact at patch 768 and short at 384, which also took more tiles and more time.
768 is twice the 384 model input, so a patch halves to reach the model on a
clean 2:1.

768 was the fixed default until a frame filled by one large part showed its
limit: every part was cut by a seam. "auto" keeps 768 wherever the tile
overlap holds the largest object (segcore.instseg.compose.plan_patch_size), so
those projects are unchanged, and goes larger -- or to whole-plate mode --
only where it does not, or where the photos are no larger than the patch and
there is nothing to tile.
"""
from __future__ import annotations

import pytest

from app.core.instance_training import AUTO_PATCH, DEFAULT_PATCH_SIZE, resolve_patch_setting


def test_the_floor_is_twice_the_model_input():
    from segcore.instseg.train_rfdetr import model_resolution

    assert DEFAULT_PATCH_SIZE == 768
    assert DEFAULT_PATCH_SIZE == model_resolution("small") * 2


def test_a_run_that_says_nothing_is_planned_from_the_floor():
    assert resolve_patch_setting({}) == (DEFAULT_PATCH_SIZE, True)
    assert resolve_patch_setting({"instance_model_size": "small"}) == (DEFAULT_PATCH_SIZE, True)
    assert resolve_patch_setting({"instance_patch_size": None}) == (DEFAULT_PATCH_SIZE, True)


@pytest.mark.parametrize("off", ["", "0", 0])
def test_tiling_can_be_turned_off_explicitly(off):
    # Whole-plate composition and one resized pass, for a project that wants
    # the pre-tiling behaviour.
    assert resolve_patch_setting({"instance_patch_size": off}) == (None, False)


def test_auto_floors_at_the_model_size():
    assert resolve_patch_setting({"instance_patch_size": "auto",
                                  "instance_model_size": "small"}) == (768, True)
    assert resolve_patch_setting({"instance_patch_size": "auto",
                                  "instance_model_size": "medium"}) == (864, True)


def test_an_explicit_size_is_honoured_and_not_planned():
    assert resolve_patch_setting({"instance_patch_size": 512}) == (512, False)
    assert resolve_patch_setting({"instance_patch_size": "1024"}) == (1024, False)


def test_the_floor_leaves_room_for_a_typical_object_without_tuning():
    # The overlap has to clear the object or clipped detections get dropped.
    # At 768 the plain 3/4 rule already leaves 192px, so a 110px object needs
    # no special stride -- one reason 768 is the floor.
    from segcore.instseg.tiled import default_stride

    overlap = DEFAULT_PATCH_SIZE - default_stride(DEFAULT_PATCH_SIZE)
    assert overlap >= 110, f"overlap {overlap} does not clear a typical object"


# -- the default lives in three places, so pin them to each other -----------
# core.instance_training owns it, the request schema repeats it so the API's
# documented default is not a lie, and the form repeats it again so an
# untouched form sends what the backend would have chosen anyway.

def test_the_request_schema_default_is_auto():
    from app.schemas import TrainRequest

    assert TrainRequest.model_fields["instance_patch_size"].default == AUTO_PATCH
    assert TrainRequest().instance_patch_size == AUTO_PATCH


def test_the_schema_still_takes_a_size_or_off():
    from app.schemas import TrainRequest

    assert TrainRequest(instance_patch_size=0).instance_patch_size == 0
    assert TrainRequest(instance_patch_size=512).instance_patch_size == 512


@pytest.mark.parametrize("bad", [5000, -1, "big"])
def test_the_schema_rejects_what_the_engine_cannot_use(bad):
    from pydantic import ValidationError

    from app.schemas import TrainRequest

    with pytest.raises(ValidationError):
        TrainRequest(instance_patch_size=bad)


def test_the_form_default_is_auto_with_the_floor_behind_it():
    import re
    from pathlib import Path

    # tests/ -> trainer_api/ -> apps/
    src = (Path(__file__).resolve().parents[2] / "trainer_ui" / "src" / "training"
           / "hooks" / "useTrainForm.ts").read_text(encoding="utf-8")
    m = re.search(r"trainInstancePatchAuto,\s*setTrainInstancePatchAuto\]\s*=\s*"
                  r"useState\((true|false)\)", src)
    assert m, "the form no longer declares trainInstancePatchAuto"
    assert m.group(1) == "true"
    # The number behind a switch to a manual size starts at the floor.
    m = re.search(r"trainInstancePatchSize,\s*setTrainInstancePatchSize\]\s*=\s*"
                  r"useState\((\d+)\)", src)
    assert m, "the form no longer declares trainInstancePatchSize"
    assert int(m.group(1)) == DEFAULT_PATCH_SIZE
