# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""v2 Inference API — single-frame REST + WebSocket streaming.

Endpoints:
  POST /v2/infer                  — single image inference (sync)
  POST /v2/session/start          — warm up model + GPU
  POST /v2/session/stop           — release session
  GET  /v2/session/status         — runtime status
  WS   /ws/v2/infer               — streaming inference (latest_wins)
"""
from __future__ import annotations

import asyncio
import json
import logging
import uuid

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import BaseModel

_logger = logging.getLogger(__name__)

router = APIRouter(tags=["inference-v2"])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _resolve_model_info(project_id: str, run_id: str, backend: str = "onnx"):
    """Resolve ONNX path and model config from project/run IDs."""
    from ..core.config import NORMALIZE
    from ..core.prediction_engine import (
        _ensure_onnx_model,
        _resolve_ort_device,
        _should_use_sliding_window,
        resolve_predict_context,
    )
    from ..core.run_config import (
        _load_run_arch,
        _load_run_base_channels,
        _load_run_num_classes,
        _load_run_output_stride,
        _load_run_patch_size,
        _load_run_sw_stride,
    )
    from ..core.torch_device import current_configured_torch_device, resolve_torch_device_or_cpu

    run_path, model_path, backend_resolved = resolve_predict_context(project_id, run_id, backend)
    num_classes = _load_run_num_classes(run_path)
    patch_size = _load_run_patch_size(run_path)
    output_stride = _load_run_output_stride(run_path)
    base_channels = _load_run_base_channels(run_path)
    run_arch = _load_run_arch(run_path)

    onnx_path = _ensure_onnx_model(
        run_path, model_path,
        num_classes=num_classes,
        run_output_stride=output_stride,
        run_base_channels=base_channels,
        run_arch=run_arch,
    )

    raw_device = current_configured_torch_device()
    device_id = resolve_torch_device_or_cpu(raw_device)
    device_id = _resolve_ort_device(device_id)

    # Load classes for region labeling
    classes = None
    classes_file = run_path / "classes.json"
    if classes_file.exists():
        try:
            classes = json.loads(classes_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    # The stream and the camera keep the coarse stride so the frame rate holds.
    sw_stride = _load_run_sw_stride(run_path, realtime=True)
    use_sw = _should_use_sliding_window(patch_size, sw_stride, output_stride)
    # A still image (/v2/infer) has no frame rate to keep: it takes the stride
    # the run was tuned and its threshold calibrated at, as the Results tab does.
    still_stride = _load_run_sw_stride(run_path)
    use_sw_still = _should_use_sliding_window(patch_size, still_stride, output_stride)

    # The live path must predict the same mask the Results tab does, and the
    # Results tab applies the run's calibrated threshold and suppresses
    # deactivated classes (prediction_engine.py). Live inference used to do
    # neither: it took a bare argmax, i.e. an effective threshold of ~0.5 on a
    # binary head, so it predicted strictly MORE foreground than the calibrated
    # operating point -- more false NG, larger regions -- and could report a
    # class the user had switched off.
    from ..core.run_config import _load_run_inference_threshold, _load_run_threshold_key, _load_run_threshold_rule
    # Each stride has the threshold calibrated at it: the stream and the
    # camera take the realtime one, a still image the run's own.
    inference_threshold = _load_run_inference_threshold(run_path, realtime=True)
    still_threshold = _load_run_inference_threshold(run_path)
    # One rule for both: training searches the camera's threshold under the
    # rule it searches the run's.
    threshold_rule = _load_run_threshold_rule(run_path)
    # The camera's threshold is its own when training swept one at its
    # stride, or when its stride is the run's (the run's is then for it).
    realtime_threshold_own = (
        sw_stride == still_stride
        or _load_run_threshold_key(run_path, "inference_threshold_realtime") is not None
    )
    active_class_ids = None
    if classes:
        _items = classes.get("classes") if isinstance(classes, dict) else classes
        if isinstance(_items, list):
            active_class_ids = [
                int(c["id"]) for c in _items
                if isinstance(c, dict) and c.get("id") is not None and c.get("active", True)
            ] or None

    return {
        "onnx_path": onnx_path.as_posix(),
        "num_classes": num_classes,
        "patch_size": patch_size,
        "output_stride": output_stride,
        "sw_stride": sw_stride if use_sw else 0,
        "sw_stride_still": still_stride if use_sw_still else 0,
        "device_id": device_id,
        "normalize": NORMALIZE,
        "classes": classes,
        "inference_threshold": inference_threshold,
        "inference_threshold_still": still_threshold,
        "realtime_threshold_own": realtime_threshold_own,
        "threshold_rule": threshold_rule,
        "arch": run_arch,
        "active_class_ids": active_class_ids,
        "project_id": project_id,
        "run_id": run_id,
    }


# ---------------------------------------------------------------------------
# Session management
# ---------------------------------------------------------------------------
class SessionStartRequest(BaseModel):
    project_id: str
    run_id: str
    backend: str = "onnx"


# In-memory session config (set by /session/start)
_active_session: dict | None = None

# The run's settings the session runs with, handed to the screen: Live
# Inspect shows them under the camera info.
_SESSION_CONFIG_KEYS = (
    "arch", "patch_size", "output_stride", "sw_stride", "sw_stride_still",
    "inference_threshold", "inference_threshold_still", "realtime_threshold_own", "threshold_rule",
)


@router.post("/v2/session/start")
def session_start(req: SessionStartRequest):
    """Load model and warm up GPU for streaming inference."""
    global _active_session
    from ..core.inference_runtime import get_inference_runtime

    info = _resolve_model_info(req.project_id, req.run_id, req.backend)
    runtime = get_inference_runtime()
    warmup = runtime.warm_up_session(info["onnx_path"], info["device_id"], info["num_classes"])

    _active_session = info
    return {
        "status": "ready",
        "session_id": f"s-{uuid.uuid4().hex[:8]}",
        "model_id": f"{req.project_id}/{req.run_id}",
        "device": info["device_id"],
        "warmup_ms": warmup["warmup_ms"],
        "capabilities": ["judgement", "regions"],
        "config": {k: info.get(k) for k in _SESSION_CONFIG_KEYS},
    }


@router.get("/v2/model/config")
def model_config(project_id: str, run_id: str, backend: str = "onnx"):
    """The settings a run is inspected with, the session's config, without a session.

    File Inspect names its run on every /v2/infer instead of taking Live
    Inspect's session, and shows these beside the picture.
    """
    info = _resolve_model_info(project_id, run_id, backend)
    return {k: info.get(k) for k in _SESSION_CONFIG_KEYS}


@router.post("/v2/session/stop")
def session_stop():
    """Release the streaming inference session."""
    global _active_session
    from ..core.inference_runtime import get_inference_runtime

    runtime = get_inference_runtime()
    runtime.release_stream_session()
    _active_session = None
    return {"status": "stopped"}


@router.get("/v2/session/status")
def session_status():
    """Check streaming session status."""
    from ..core.inference_runtime import get_inference_runtime

    runtime = get_inference_runtime()
    ss = runtime.stream_session_status()
    return {
        "loaded": ss["loaded"],
        "session_key": ss["session_key"],
        "active_session": _active_session is not None,
    }


# ---------------------------------------------------------------------------
# REST single-frame inference
# ---------------------------------------------------------------------------
@router.post("/v2/infer")
async def infer_single(
    file: UploadFile = File(...),
    project_id: str = Form(""),
    run_id: str = Form(""),
    frame_id: str = Form(""),
    backend: str = Form("onnx"),
):
    """Single-frame inference via REST. Returns JSON result immediately.

    If a session is active (via /v2/session/start), project_id/run_id can be
    omitted and the active session's model will be used.
    """
    global _active_session
    from ..core.inference_runtime import get_inference_runtime

    loop = asyncio.get_running_loop()
    # Determine model info. Off the event loop: a model's first use exports
    # it to ONNX, seconds of work, and every other request waited for it.
    if project_id and run_id:
        info = await loop.run_in_executor(None, _resolve_model_info, project_id, run_id, backend)
    elif _active_session:
        info = _active_session
    else:
        raise HTTPException(
            status_code=400,
            detail="No active session. Call POST /v2/session/start or provide project_id + run_id.",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty file")

    if not frame_id:
        frame_id = f"f-{uuid.uuid4().hex[:8]}"

    runtime = get_inference_runtime()

    # Run in executor to avoid blocking event loop
    result = await loop.run_in_executor(
        None,
        lambda: runtime.predict_one(
            image_bytes=image_bytes,
            onnx_path=info["onnx_path"],
            device_id=info["device_id"],
            num_classes=info["num_classes"],
            normalize=info["normalize"],
            patch_size=info["patch_size"],
            frame_id=frame_id,
            classes=info.get("classes"),
            sw_stride=info.get("sw_stride_still", info.get("sw_stride", 0)),
            output_stride=info.get("output_stride", 2),
            inference_threshold=info.get("inference_threshold_still", info.get("inference_threshold")),
            threshold_rule=info.get("threshold_rule"),
            active_class_ids=info.get("active_class_ids"),
        ),
    )

    return JSONResponse(content=result.to_dict())


# ---------------------------------------------------------------------------
# WebSocket streaming inference
# ---------------------------------------------------------------------------
@router.websocket("/ws/v2/infer")
async def ws_infer_stream(ws: WebSocket):
    """Bidirectional WebSocket for streaming frame inference.

    Protocol:
      1. Server sends hello.ok after connect
      2. Client sends frame.meta (JSON) then frame.data (binary)
      3. Server sends frame.accept or frame.drop, then result
      4. latest_wins: if a new frame arrives while inference is running,
         the old queued frame is dropped.
    """
    await ws.accept()

    global _active_session
    if not _active_session:
        await ws.send_json({"type": "error", "detail": "No active session. Call POST /v2/session/start first."})
        await ws.close(code=1008)
        return

    info = _active_session
    session_id = f"s-{uuid.uuid4().hex[:8]}"

    # Send hello
    await ws.send_json({
        "type": "hello.ok",
        "session_id": session_id,
        "credits": 1,
        "policy": "latest_wins",
        "model_id": f"{info['project_id']}/{info['run_id']}",
        "capabilities": ["judgement", "regions"],
    })

    from ..core.inference_runtime import get_inference_runtime
    runtime = get_inference_runtime()
    loop = asyncio.get_running_loop()

    # Latest-wins frame queue (depth=1)
    frame_queue: asyncio.Queue = asyncio.Queue(maxsize=1)

    async def _inference_worker():
        """Background task: consume frames from queue, run inference, send results."""
        while True:
            frame_id, image_bytes = await frame_queue.get()
            try:
                result = await loop.run_in_executor(
                    None,
                    lambda fid=frame_id, ib=image_bytes: runtime.predict_one(
                        image_bytes=ib,
                        onnx_path=info["onnx_path"],
                        device_id=info["device_id"],
                        num_classes=info["num_classes"],
                        normalize=info["normalize"],
                        patch_size=info["patch_size"],
                        frame_id=fid,
                        classes=info.get("classes"),
                        sw_stride=info.get("sw_stride", 0),
                        output_stride=info.get("output_stride", 2),
                        inference_threshold=info.get("inference_threshold"),
                        threshold_rule=info.get("threshold_rule"),
                        active_class_ids=info.get("active_class_ids"),
                    ),
                )
                await ws.send_json(result.to_dict())
            except asyncio.CancelledError:
                return
            except Exception as e:
                _logger.exception("WS inference error for frame %s", frame_id)
                try:
                    await ws.send_json({"type": "error", "frame_id": frame_id, "detail": str(e)})
                except Exception:
                    return

    worker_task = asyncio.create_task(_inference_worker())

    try:
        pending_meta: dict | None = None

        while True:
            msg = await ws.receive()

            if msg["type"] == "websocket.disconnect":
                break

            # Text message = frame.meta
            if "text" in msg:
                try:
                    data = json.loads(msg["text"])
                except json.JSONDecodeError:
                    await ws.send_json({"type": "error", "detail": "Invalid JSON"})
                    continue

                msg_type = data.get("type", "")
                if msg_type == "frame.meta":
                    pending_meta = data
                elif msg_type == "ping":
                    await ws.send_json({"type": "pong"})
                else:
                    await ws.send_json({"type": "error", "detail": f"Unknown message type: {msg_type}"})

            # Binary message = frame.data (image bytes)
            elif "bytes" in msg:
                image_bytes = msg["bytes"]
                if pending_meta is None:
                    await ws.send_json({"type": "error", "detail": "frame.data without preceding frame.meta"})
                    continue

                frame_id = pending_meta.get("frame_id", f"f-{uuid.uuid4().hex[:8]}")
                pending_meta = None

                # Latest-wins: drop old frame if queue is full
                if frame_queue.full():
                    try:
                        old_fid, _ = frame_queue.get_nowait()
                        await ws.send_json({"type": "frame.drop", "frame_id": old_fid, "reason": "backpressure"})
                    except asyncio.QueueEmpty:
                        pass

                await frame_queue.put((frame_id, image_bytes))
                await ws.send_json({"type": "frame.accept", "frame_id": frame_id})

    except WebSocketDisconnect:
        pass
    except asyncio.CancelledError:
        pass
    except Exception:
        _logger.exception("WebSocket error")
    finally:
        worker_task.cancel()
        try:
            await worker_task
        except asyncio.CancelledError:
            pass
