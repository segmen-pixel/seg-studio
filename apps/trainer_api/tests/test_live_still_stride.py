"""Live Inspect: a loaded image at the run's own stride, the camera at the coarse one.

The Results tab runs the sliding window at the stride the run was tuned at,
and the run's threshold is calibrated there. A still image has no frame rate
to keep, so /v2/infer takes that stride too; the stream and the camera stay on
the coarse realtime stride (3/4 of a patch), with the threshold training
calibrated at it.
"""
from __future__ import annotations

import json

import pytest

from app.core import prediction_engine
from app.core.inference_runtime import InferenceRuntime
from app.routers import infer_v2
from segcore.tiling_geometry import realtime_patch_stride


@pytest.fixture
def run(tmp_path, monkeypatch):
    (tmp_path / "train_config.json").write_text(json.dumps({
        "patch_size": 256, "output_stride": 2, "sw_stride": 128, "num_classes": 2,
        "inference_threshold": 0.88, "inference_threshold_realtime": 0.7,
    }), encoding="utf-8")
    monkeypatch.setattr(prediction_engine, "resolve_predict_context",
                        lambda project_id, run_id, backend: (tmp_path, tmp_path / "best.pt", backend))
    monkeypatch.setattr(prediction_engine, "_ensure_onnx_model", lambda *a, **k: tmp_path / "model.onnx")
    return tmp_path


def test_a_still_image_takes_the_runs_stride_and_the_stream_the_coarse_one(run):
    info = infer_v2._resolve_model_info("p", "r")
    assert info["sw_stride_still"] == 128
    assert info["sw_stride"] == 192


def test_a_run_without_a_tuned_stride_is_the_same_for_both(run):
    config = json.loads((run / "train_config.json").read_text(encoding="utf-8"))
    del config["sw_stride"]
    (run / "train_config.json").write_text(json.dumps(config), encoding="utf-8")
    info = infer_v2._resolve_model_info("p", "r")
    assert info["sw_stride_still"] == info["sw_stride"] == 192


def test_v2_infer_runs_at_the_still_stride(client, monkeypatch):
    seen = {}

    class _Result:
        def to_dict(self):
            return {"frame_id": "f"}

    def predict_one(self, **kwargs):
        seen.update(kwargs)
        return _Result()

    monkeypatch.setattr(infer_v2, "_resolve_model_info", lambda *a: {
        "onnx_path": "m.onnx", "device_id": "cpu", "num_classes": 2, "normalize": None,
        "patch_size": 256, "output_stride": 2, "sw_stride": 192, "sw_stride_still": 128,
        "inference_threshold": 0.7, "inference_threshold_still": 0.88,
    })
    monkeypatch.setattr(InferenceRuntime, "predict_one", predict_one)
    res = client.post("/v2/infer", data={"project_id": "p", "run_id": "r"},
                      files={"file": ("a.png", b"\x89PNG", "image/png")})
    assert res.status_code == 200, res.text
    assert seen["sw_stride"] == 128
    assert seen["inference_threshold"] == 0.88


def test_the_stream_takes_the_threshold_calibrated_at_its_stride(run):
    info = infer_v2._resolve_model_info("p", "r")
    assert info["inference_threshold"] == 0.7
    assert info["inference_threshold_still"] == 0.88


def test_a_run_trained_before_the_realtime_threshold_uses_its_own_for_both(run):
    config = json.loads((run / "train_config.json").read_text(encoding="utf-8"))
    del config["inference_threshold_realtime"]
    (run / "train_config.json").write_text(json.dumps(config), encoding="utf-8")
    info = infer_v2._resolve_model_info("p", "r")
    assert info["inference_threshold"] == info["inference_threshold_still"] == 0.88


@pytest.mark.parametrize("patch, output_stride", [(256, 2), (384, 4), (250, 4), (100, 1)])
def test_the_live_stride_is_the_one_training_calibrates_at(tmp_path, patch, output_stride):
    # Training sweeps the camera's threshold at realtime_patch_stride; the live
    # path must step by exactly that, or the threshold belongs to another stride.
    from app.core.run_config import _load_run_sw_stride

    (tmp_path / "train_config.json").write_text(json.dumps({
        "patch_size": patch, "output_stride": output_stride, "sw_stride": output_stride * 4,
    }), encoding="utf-8")
    assert _load_run_sw_stride(tmp_path, realtime=True) == realtime_patch_stride(patch, output_stride)


def test_the_camera_threshold_says_whether_it_is_its_own(run):
    assert infer_v2._resolve_model_info("p", "r")["realtime_threshold_own"] is True
    config = json.loads((run / "train_config.json").read_text(encoding="utf-8"))
    del config["inference_threshold_realtime"]
    (run / "train_config.json").write_text(json.dumps(config), encoding="utf-8")
    assert infer_v2._resolve_model_info("p", "r")["realtime_threshold_own"] is False
    # Tuned to the camera's own stride: the run's threshold is the camera's.
    config["sw_stride"] = 192
    (run / "train_config.json").write_text(json.dumps(config), encoding="utf-8")
    assert infer_v2._resolve_model_info("p", "r")["realtime_threshold_own"] is True


def test_the_session_hands_the_screen_the_loaded_config(client, monkeypatch):
    monkeypatch.setattr(infer_v2, "_active_session", None)
    monkeypatch.setattr(infer_v2, "_resolve_model_info", lambda *a: {
        "onnx_path": "m.onnx", "device_id": "cpu", "num_classes": 2, "normalize": None, "arch": "stdc",
        "patch_size": 256, "output_stride": 2, "sw_stride": 192, "sw_stride_still": 128,
        "inference_threshold": 0.7, "inference_threshold_still": 0.88, "realtime_threshold_own": True,
        "threshold_rule": "fg_prob",
    })
    monkeypatch.setattr(InferenceRuntime, "warm_up_session", lambda self, *a, **k: {"warmup_ms": 1.0})
    res = client.post("/v2/session/start", json={"project_id": "p", "run_id": "r"})
    assert res.status_code == 200, res.text
    # The rule goes to the screen with the thresholds: 0.7 is a different
    # decision under each rule, and the screen shows what the session applies.
    assert res.json()["config"] == {
        "arch": "stdc", "patch_size": 256, "output_stride": 2, "sw_stride": 192, "sw_stride_still": 128,
        "inference_threshold": 0.7, "inference_threshold_still": 0.88, "realtime_threshold_own": True,
        "threshold_rule": "fg_prob",
    }


def test_file_inspect_reads_the_config_without_a_session(client, monkeypatch):
    # File Inspect shows the still-picture settings and must not take Live Inspect's session.
    monkeypatch.setattr(infer_v2, "_active_session", None)
    monkeypatch.setattr(infer_v2, "_resolve_model_info", lambda *a: {
        "onnx_path": "m.onnx", "arch": "stdc", "patch_size": 256, "output_stride": 2,
        "sw_stride": 192, "sw_stride_still": 128, "inference_threshold": 0.7,
        "inference_threshold_still": 0.88, "realtime_threshold_own": True,
    })
    res = client.get("/v2/model/config", params={"project_id": "p", "run_id": "r"})
    assert res.status_code == 200, res.text
    assert res.json()["sw_stride_still"] == 128
    assert res.json()["inference_threshold_still"] == 0.88
    assert infer_v2._active_session is None
