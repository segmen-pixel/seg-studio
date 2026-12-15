# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The schema-v7 combo predictor bundle: the extra columns at the end of
each row, the learning rate they carry, and what load() refuses."""
import json
import math
import shutil

import pytest

pytest.importorskip("xgboost")

from segcore.auto_select.combo_predictor import _DEFAULT_MODEL_DIR, ComboPredictor  # noqa: E402
from segcore.auto_select.lr_rule import recommend_lr  # noqa: E402

_FILES = ("metadata.json", "regressor.json", "ranker.json", "dino_pca.pkl")


@pytest.fixture(scope="module")
def shipped():
    return ComboPredictor.load()


def _stdc(predictor):
    return [predictor.parse_combo(k) for k in predictor.all_combos if k.startswith("stdc_")]


def _bundle_copy(tmp_path, change):
    for name in _FILES:
        shutil.copy(_DEFAULT_MODEL_DIR / name, tmp_path / name)
    meta = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
    change(meta)
    (tmp_path / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    return tmp_path


def test_the_shipped_bundle_is_v7(shipped):
    assert shipped.metadata["schema_version"] == "v7.0"
    assert shipped.extra_columns == ["log10_lr", "sweep_protocol"]
    assert shipped.feature_columns[-2:] == ["log10_lr", "sweep_protocol"]
    assert shipped.inference_protocol == 2


def test_candidates_are_scored_at_the_rule_rate(shipped):
    combos = _stdc(shipped)
    assert combos
    for combo in combos:
        lr = recommend_lr(combo["arch"], combo["base_channels"]) or 5e-4
        assert shipped._extra_values(combo) == [pytest.approx(math.log10(lr)), 2.0]


def test_a_fixed_rate_overrides_the_rule(shipped):
    combo = _stdc(shipped)[0]
    assert shipped._extra_values(combo, 1e-4)[0] == pytest.approx(-4.0)
    row = shipped._build_row({}, shipped._project_dino_vec(None), combo, 1e-4)
    assert len(row) == len(shipped.feature_columns)
    assert row[-2] == pytest.approx(-4.0)


def test_load_refuses_an_unknown_extra_column(tmp_path):
    def change(meta):
        meta["extra_columns"].append("mystery")
        meta["feature_columns"].append("mystery")

    with pytest.raises(ValueError, match="unknown extra columns"):
        ComboPredictor.load(_bundle_copy(tmp_path, change))


def test_load_refuses_extra_columns_out_of_place(tmp_path):
    def change(meta):
        cols = meta["feature_columns"]
        cols[-1], cols[-2] = cols[-2], cols[-1]

    with pytest.raises(ValueError, match="must end with its extra columns"):
        ComboPredictor.load(_bundle_copy(tmp_path, change))


def test_a_v6_layout_has_no_extra_values(tmp_path):
    def change(meta):
        extras = meta.pop("extra_columns")
        meta["feature_columns"] = [c for c in meta["feature_columns"] if c not in extras]

    predictor = ComboPredictor.load(_bundle_copy(tmp_path, change))
    combo = _stdc(predictor)[0]
    assert predictor.extra_columns == []
    assert predictor._extra_values(combo, 1e-4) == []
    row = predictor._build_row({}, predictor._project_dino_vec(None), combo)
    assert len(row) == len(predictor.feature_columns)
