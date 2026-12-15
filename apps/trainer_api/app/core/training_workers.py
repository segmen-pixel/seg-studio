# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Training subprocess worker.

Extracted verbatim from training_runner.py during the pre-OSS refactor.
_train_subprocess_worker runs in a child process (multiprocessing spawn
pickles it by module+name, so it must stay importable at this path).
"""
from __future__ import annotations

_TRAIN_EXIT_OK = 0
_TRAIN_EXIT_ERROR = 1
_TRAIN_EXIT_OOM = 2


def _cuda_visible_devices_for(device: str) -> str | None:
    """CUDA_VISIBLE_DEVICES value pinning a child process to ``device``.

    "cuda:N" -> "N", bare "cuda" -> "0", "cpu" -> "" (hide every GPU so
    libraries fall back to CPU), unknown/empty -> None (leave env untouched).
    Must be applied before the child's first CUDA initialisation.

    "cuda:N" is the server's name for the card: when the server itself was
    started with CUDA_VISIBLE_DEVICES, its card N is the N-th one listed
    there, and the child -- which inherits that variable -- is given that
    entry, not N, so it trains on the card the server claimed.
    """
    import os as _os

    device = (device or "").strip()
    if device.startswith("cuda"):
        index = device.split(":", 1)[1] if ":" in device else "0"
        listed = [part.strip() for part in _os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
                  if part.strip()]
        if listed and index.isdigit() and int(index) < len(listed):
            return listed[int(index)]
        return index
    if device == "cpu":
        return ""
    return None


def _device_in_pinned_child(device: str) -> str:
    """What ``device`` is called inside the child pinned to it.

    CUDA_VISIBLE_DEVICES leaves the child one card, and CUDA numbers what it
    can see from zero: the card the parent calls "cuda:1" is "cuda:0" there,
    and "cuda:1" names a card the child does not have. A device that is not a
    CUDA card keeps its name.
    """
    return "cuda:0" if (device or "").strip().startswith("cuda") else device


def _train_subprocess_worker(
    prepared_dir_str: str,
    run_dir_str: str,
    num_classes: int,
    config_kwargs: dict,
    logs_path_str: str,
    stop_file_str: str,
) -> None:
    """Training worker running in a child process.
    CUDA crashes here do NOT kill the API process.
    Exit codes: 0=success, 1=error, 2=OOM (retryable)."""
    import os as _os
    import signal as _signal
    import sys as _sys
    from pathlib import Path as _Path

    # Ignore Ctrl+C in training subprocess — parent manages lifecycle via stop_file.
    # Windows: prevents console event propagation; macOS/Linux: prevents terminal SIGINT.
    _signal.signal(_signal.SIGINT, _signal.SIG_IGN)

    # Ensure packages/ is on sys.path for embedded Python (multiprocessing.spawn
    # doesn't inherit ._pth entries). Find project root from this file's location.
    _this_file = _Path(__file__).resolve()
    _project_root = _this_file.parent.parent.parent.parent.parent  # core -> app -> trainer_api -> apps -> root
    _packages_dir = _project_root / "packages" / "segcore"
    for _p in [str(_project_root), str(_packages_dir)]:
        if _p not in _sys.path:
            _sys.path.insert(0, _p)

    # Debug: dump sys.path and env to stderr for diagnostics
    _sys.stderr.write(f"[train-subprocess] __file__={__file__}\n")
    _sys.stderr.write(f"[train-subprocess] _project_root={_project_root}\n")
    _sys.stderr.write(f"[train-subprocess] sys.path={_sys.path[:5]}\n")
    _sys.stderr.write(f"[train-subprocess] PYTHONPATH={_os.environ.get('PYTHONPATH', '(unset)')}\n")
    _sys.stderr.flush()

    def log_fn(line: str) -> None:
        with open(logs_path_str, "a", encoding="utf-8") as fh:
            fh.write(line)
        # Also echo to stderr for debugging
        _sys.stderr.write(f"[train-log] {line}")
        _sys.stderr.flush()

    def is_stopped() -> bool:
        return _Path(stop_file_str).exists()

    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as _e:
        _sys.stderr.write(f"[train-subprocess] torch init warning: {_e}\n")
        _sys.stderr.flush()

    try:
        _sys.stderr.write("[train-subprocess] Importing segcore.training.train...\n")
        _sys.stderr.flush()
        from segcore.training.train import train as train_pipeline
        from segcore.training.train_config import train_config_from_kwargs
        # The construction the VRAM dry run used before this launch
        # (training_job_phases.cap_batch_for_vram): one config for both.
        tc = train_config_from_kwargs(config_kwargs)
        train_pipeline(
            prepared_dir=_Path(prepared_dir_str),
            run_dir=_Path(run_dir_str),
            num_classes=num_classes,
            config=tc,
            log_fn=log_fn,
            stop_flag=is_stopped,
        )
    except RuntimeError as exc:
        import traceback as _tb
        msg = str(exc).lower()
        is_oom = "out of memory" in msg or ("cuda" in msg and "alloc" in msg)
        tb_str = _tb.format_exc()
        # Write error + traceback in single call to avoid partial output
        log_fn(
            f"Training {'OOM' if is_oom else 'error'}: {exc}\n"
            f"--- Traceback ---\n{tb_str}\n--- End Traceback ---\n"
        )
        _sys.exit(_TRAIN_EXIT_OOM if is_oom else _TRAIN_EXIT_ERROR)
    except BaseException as exc:
        # Catch ALL exceptions including SystemExit, KeyboardInterrupt,
        # and any other BaseException that would otherwise kill the
        # subprocess silently without writing to the log.
        import traceback as _tb
        try:
            log_fn(f"Training failed (subprocess): {type(exc).__name__}: {exc}\n")
            log_fn(_tb.format_exc() + "\n")
        except Exception:
            # Last resort: write to stderr so it's not completely silent
            _sys.stderr.write(f"Training failed (log_fn also failed): {exc}\n")
            _tb.print_exc(file=_sys.stderr)
        _sys.exit(_TRAIN_EXIT_ERROR)

    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    _sys.exit(_TRAIN_EXIT_OK)


def _dry_run_subprocess_worker(
    profile_kwargs: dict,
    config_kwargs: dict | None,
    result_path_str: str,
) -> None:
    """VRAM dry run in a child process (training_job_phases._profile_batch_in_child).

    Runs torch_device._profile_max_batch_size -- the run's training step at its
    batch, halved until it fits -- with the TrainConfig built from
    *config_kwargs* the way the training subprocess builds it, under the memory
    limit the training will have (segcore vram_budget), and writes
    ``{"batch": N}`` and that limit to *result_path_str*. Same contract as
    _train_subprocess_worker: importable at this path for multiprocessing
    spawn. Exit codes: 0 = batch written, 1 = error (nothing written; the
    parent keeps its heuristic batch)."""
    import json as _json
    import signal as _signal
    import sys as _sys
    from pathlib import Path as _Path

    _signal.signal(_signal.SIGINT, _signal.SIG_IGN)

    _this_file = _Path(__file__).resolve()
    _project_root = _this_file.parent.parent.parent.parent.parent
    _packages_dir = _project_root / "packages" / "segcore"
    for _p in [str(_project_root), str(_packages_dir)]:
        if _p not in _sys.path:
            _sys.path.insert(0, _p)

    try:
        from segcore.training.vram_budget import VramBudget

        from .torch_device import _profile_max_batch_size

        # Held to what the card has free now, every process counted, as the
        # training will be (segcore train()): the batch found is the one that
        # fits beside what the others hold.
        budget = VramBudget.apply(profile_kwargs.get("device", "cpu"))
        train_config = None
        if config_kwargs is not None:
            from segcore.training.train_config import train_config_from_kwargs
            train_config = train_config_from_kwargs(config_kwargs)
        batch = _profile_max_batch_size(train_config=train_config, **profile_kwargs)
        result = {"batch": int(batch)}
        if budget is not None:
            result.update(total_mb=round(budget.total_mb), in_use_mb=round(budget.in_use_mb),
                          limit_mb=round(budget.limit_mb), source=budget.source)
        _Path(result_path_str).write_text(_json.dumps(result), encoding="utf-8")
    except BaseException as exc:
        import traceback as _tb
        _sys.stderr.write(f"[dry-run-subprocess] {type(exc).__name__}: {exc}\n{_tb.format_exc()}\n")
        _sys.stderr.flush()
        _sys.exit(_TRAIN_EXIT_ERROR)
    _sys.exit(_TRAIN_EXIT_OK)


def _instance_train_subprocess_worker(
    dataset_dir_str: str,
    run_dir_str: str,
    params: dict,
    logs_path_str: str,
    stop_file_str: str,
) -> None:
    """Instance-mode (RF-DETR-Seg) training worker running in a child process.
    Same contract as _train_subprocess_worker: importable at this path for
    multiprocessing spawn; exit codes 0=success, 1=error, 2=OOM."""
    import os as _os
    import signal as _signal
    import sys as _sys
    from pathlib import Path as _Path

    _signal.signal(_signal.SIGINT, _signal.SIG_IGN)

    # Pin the GPU the scheduler claimed BEFORE any CUDA initialisation —
    # the training does not hand rfdetr a device, and rfdetr would otherwise
    # pick its own (cuda:0), diverging from the device lock on multi-GPU boxes.
    _visible = _cuda_visible_devices_for(str(params.get("device", "")))
    if _visible is not None:
        _os.environ["CUDA_VISIBLE_DEVICES"] = _visible
        _sys.stderr.write(f"[train-subprocess] CUDA_VISIBLE_DEVICES={_visible!r}\n")
        _sys.stderr.flush()
        # Everything below runs with that one card in sight, so it is handed
        # the name the card has here. The parent's "cuda:1" stopped a run on a
        # second GPU at its first CUDA call ("Invalid device id").
        params = {**params, "device": _device_in_pinned_child(str(params.get("device", "")))}
    # albumentations update check would phone PyPI on import (R2).
    _os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    # rfdetr's rich summary tables print em-dashes; on Japanese Windows the
    # inherited cp932 stdout raises UnicodeEncodeError and kills the run
    # AFTER training succeeded. Force UTF-8 (replace on failure) up front.
    for _stream in (_sys.stdout, _sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    _os.environ.setdefault("PYTHONIOENCODING", "utf-8")

    _this_file = _Path(__file__).resolve()
    _project_root = _this_file.parent.parent.parent.parent.parent
    _packages_dir = _project_root / "packages" / "segcore"
    for _p in [str(_project_root), str(_packages_dir)]:
        if _p not in _sys.path:
            _sys.path.insert(0, _p)

    def log_fn(line: str) -> None:
        with open(logs_path_str, "a", encoding="utf-8") as fh:
            fh.write(line)
        _sys.stderr.write(f"[train-log] {line}")
        _sys.stderr.flush()

    def is_stopped() -> bool:
        return _Path(stop_file_str).exists()

    try:
        from segcore.instseg.train_rfdetr import train_instance
        train_instance(
            dataset_dir=_Path(dataset_dir_str),
            run_dir=_Path(run_dir_str),
            params=params,
            log_fn=log_fn,
            stop_flag=is_stopped,
        )
    except RuntimeError as exc:
        import traceback as _tb
        msg = str(exc).lower()
        is_oom = "out of memory" in msg or ("cuda" in msg and "alloc" in msg)
        log_fn(
            f"Instance training {'OOM' if is_oom else 'error'}: {exc}\n"
            f"--- Traceback ---\n{_tb.format_exc()}\n--- End Traceback ---\n"
        )
        _sys.exit(_TRAIN_EXIT_OOM if is_oom else _TRAIN_EXIT_ERROR)
    except BaseException as exc:
        import traceback as _tb
        try:
            log_fn(f"Instance training failed (subprocess): {type(exc).__name__}: {exc}\n")
            log_fn(_tb.format_exc() + "\n")
        except Exception:
            _sys.stderr.write(f"Instance training failed (log_fn also failed): {exc}\n")
            _tb.print_exc(file=_sys.stderr)
        _sys.exit(_TRAIN_EXIT_ERROR)

    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    _sys.exit(_TRAIN_EXIT_OK)


