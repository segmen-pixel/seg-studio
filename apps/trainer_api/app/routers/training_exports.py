# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Model export endpoints (CoreML / OpenVINO / the ONNX Runtime package).

Split out of routers/training.py during the pre-OSS refactor;
training.py aggregates this router, so all paths are unchanged.
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from sqlmodel import Session

from ..core.paths import resolve_run_path, run_dir
from ..db import get_engine

_logger = logging.getLogger(__name__)


router = APIRouter()


@router.post("/projects/{project_id}/train/runs/{run_id}/export/coreml")
def export_coreml(project_id: str, run_id: str):
    rdir = resolve_run_path(project_id, run_id) or run_dir(project_id, run_id)
    if not rdir.exists():
        raise HTTPException(status_code=404, detail="run not found")
    model_path = rdir / "model.pt"
    if not model_path.exists():
        raise HTTPException(status_code=404, detail="model checkpoint not found")
    from ..core.coreml_backend import export_coreml_model
    from ..core.export_utils import sanitize_model_name
    from ..models import Project as ProjectModel
    output_path = export_coreml_model(rdir, model_path)
    # Use project name as download filename
    engine = get_engine()
    with Session(engine) as session:
        proj = session.get(ProjectModel, project_id)
    proj_name = sanitize_model_name(proj.name, project_id[:8]) if proj else "model"
    fname = f"{proj_name}{output_path.suffix}"
    return FileResponse(
        str(output_path),
        media_type="application/octet-stream",
        filename=fname,
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@router.post("/projects/{project_id}/train/runs/{run_id}/export/coreml-updatable")
def export_coreml_updatable(project_id: str, run_id: str):
    """Export an updatable CoreML model for on-device fine-tuning on iOS."""
    rdir = resolve_run_path(project_id, run_id) or run_dir(project_id, run_id)
    if not rdir.exists():
        raise HTTPException(status_code=404, detail="run not found")
    model_path = rdir / "model.pt"
    if not model_path.exists():
        raise HTTPException(status_code=404, detail="model checkpoint not found")
    # Always regenerate to pick up code changes
    from ..core.coreml_backend import export_coreml_model
    export_coreml_model(rdir, model_path)
    updatable_path = rdir / "model_updatable.mlmodel"
    if not updatable_path.exists():
        raise HTTPException(
            status_code=500,
            detail="Failed to generate updatable CoreML model. "
                   "The model may not be compatible (neuralnetwork format required).",
        )
    from ..core.export_utils import sanitize_model_name
    from ..models import Project as ProjectModel
    engine = get_engine()
    with Session(engine) as session:
        proj = session.get(ProjectModel, project_id)
    proj_name = sanitize_model_name(proj.name, project_id[:8]) if proj else "model"
    fname = f"{proj_name}_updatable.mlmodel"
    return FileResponse(
        str(updatable_path),
        media_type="application/octet-stream",
        filename=fname,
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@router.post("/projects/{project_id}/train/runs/{run_id}/export/openvino")
def export_openvino(
    project_id: str,
    run_id: str,
    precision: str = Query("fp32", regex="^(fp32|fp16|int8)$"),
):
    """Export the run as OpenVINO IR for Intel edge deployment.

    Returns a zip containing ``model.xml`` and ``model.bin`` (IR is a
    two-file format, unlike CoreML's single ``.mlmodel``).
    """
    rdir = resolve_run_path(project_id, run_id) or run_dir(project_id, run_id)
    if not rdir.exists():
        raise HTTPException(status_code=404, detail="run not found")
    model_path = rdir / "model.pt"
    if not model_path.exists():
        raise HTTPException(status_code=404, detail="model checkpoint not found")
    import io
    import zipfile

    from ..core.export_utils import sanitize_model_name
    from ..core.openvino_backend import export_openvino_model
    from ..models import Project as ProjectModel

    xml_path = export_openvino_model(rdir, model_path, precision=precision)  # type: ignore[arg-type]
    bin_path = xml_path.with_suffix(".bin")
    if not bin_path.exists():
        raise HTTPException(
            status_code=500,
            detail=f"OpenVINO export produced {xml_path.name} without a .bin payload",
        )

    engine = get_engine()
    with Session(engine) as session:
        proj = session.get(ProjectModel, project_id)
    proj_name = sanitize_model_name(proj.name, project_id[:8]) if proj else "model"
    fname = f"{proj_name}_openvino_{precision}.zip"

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(xml_path, arcname="model.xml")
        zf.write(bin_path, arcname="model.bin")
    buffer.seek(0)
    # RFC 6266 / RFC 5987: a plain ASCII fallback for the filename plus
    # filename*=UTF-8''... so non-ASCII project names (sanitize_model_name
    # permits CJK via re.UNICODE) survive Starlette's latin-1 header codec.
    from urllib.parse import quote
    ascii_fname = fname.encode("ascii", "replace").decode("ascii").replace("?", "_")
    encoded_fname = quote(fname, safe="")
    return StreamingResponse(
        buffer,
        media_type="application/zip",
        headers={
            "Content-Disposition": (
                f'attachment; filename="{ascii_fname}"; '
                f"filename*=UTF-8''{encoded_fname}"
            ),
        },
    )


@router.post("/projects/{project_id}/train/runs/{run_id}/export/runtime")
def export_runtime_package(
    project_id: str,
    run_id: str,
    threshold: float | None = Query(None, gt=0.0, lt=1.0),
    min_area: int | None = Query(None, ge=0),
    max_area: int = Query(0, ge=0),
    model_format: str = Query("onnx", alias="format", pattern="^(onnx|openvino|coreml)$"),
    precision: str = Query("fp32", pattern="^(fp32|fp16|int8)$"),
):
    """The run's network and its inference recipe, as one zip for an outside runtime.

    The network is the ONNX graph the results tab runs
    (ort_infra._ensure_onnx_model), OpenVINO IR converted from it, or a Core
    ML model of one patch (coreml_backend.export_coreml_patch_model), at
    ``precision``. The recipe holds the results tab's threshold and size
    filter; left out, the run's own. A runtime that follows the recipe --
    seg_sdk.runtime, the C# and Swift ones in packages/, or one written from
    docs/onnx_runtime.md -- draws the results tab's mask.

    A counting run (instance segmentation) gets its own kind of package: the
    RF-DETR-Seg network and an instance recipe (core/instance_runtime_export).
    ``min_area`` and ``max_area`` do not apply to it.
    """
    rdir = resolve_run_path(project_id, run_id) or run_dir(project_id, run_id)
    if not rdir.exists():
        raise HTTPException(status_code=404, detail="run not found")
    from ..core.instance_predict import instance_contract
    contract = instance_contract(rdir)
    if contract is not None:
        return _instance_runtime_package(project_id, run_id, rdir, contract, threshold, model_format, precision)
    model_path = rdir / "model.pt"
    if not model_path.exists():
        raise HTTPException(status_code=404, detail="model checkpoint not found")
    from ..core.inference_recipe import PRECISIONS, RecipeUnsupported, build_inference_recipe
    from ..core.ort_infra import _ensure_onnx_model
    from ..core.run_config import (
        _load_run_arch,
        _load_run_base_channels,
        _load_run_num_classes,
        _load_run_output_stride,
    )

    if precision not in PRECISIONS[model_format]:
        raise HTTPException(status_code=400, detail=f"{model_format} is exported at {', '.join(PRECISIONS[model_format])}, not {precision}")
    try:
        recipe = build_inference_recipe(project_id, rdir, threshold=threshold, min_area=min_area, max_area=max_area,
                                        model_format=model_format, precision=precision)
    except RecipeUnsupported as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    # The ONNX graph first in every case: OpenVINO is converted from it, so it
    # must be the graph the results tab runs, not an older model.onnx.
    onnx_path = _ensure_onnx_model(
        rdir, model_path,
        num_classes=_load_run_num_classes(rdir),
        run_output_stride=_load_run_output_stride(rdir),
        run_base_channels=_load_run_base_channels(rdir),
        run_arch=_load_run_arch(rdir),
    )
    if model_format == "openvino":
        from ..core.openvino_backend import export_openvino_model
        xml_path = export_openvino_model(rdir, model_path, precision=precision)  # type: ignore[arg-type]
        network = [(xml_path, "model.xml"), (xml_path.with_suffix(".bin"), "model.bin")]
    elif model_format == "coreml":
        from ..core.coreml_backend import export_coreml_patch_model
        network = [(export_coreml_patch_model(rdir, model_path, precision), "model.mlmodel")]
    else:
        network = [(onnx_path, "model.onnx")]
    return _package_response(project_id, run_id, model_format, precision, network, recipe,
                             RUNTIME_README[model_format].format(precision=precision.upper()))


def _package_response(project_id: str, run_id: str, model_format: str, precision: str,
                      network: list, recipe: dict, readme: str) -> StreamingResponse:
    """The package as a zip: one folder with the network's files, the recipe and a README."""
    import io
    import json
    import zipfile
    from urllib.parse import quote

    from ..core.export_utils import sanitize_model_name
    from ..models import Project as ProjectModel

    engine = get_engine()
    with Session(engine) as session:
        proj = session.get(ProjectModel, project_id)
    proj_name = sanitize_model_name(proj.name, project_id[:8]) if proj else "model"
    folder = f"{proj_name}_{run_id}"
    fname = f"{folder}_onnxruntime.zip" if model_format == "onnx" else f"{folder}_{model_format}_{precision}.zip"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path, name in network:
            zf.write(path, arcname=f"{folder}/{name}")
        zf.writestr(f"{folder}/inference_recipe.json", json.dumps(recipe, ensure_ascii=False, indent=2))
        zf.writestr(f"{folder}/README.txt", readme)
    buffer.seek(0)
    # The ASCII fallback and RFC 5987's UTF-8 name, as the OpenVINO export sends them.
    ascii_fname = fname.encode("ascii", "replace").decode("ascii").replace("?", "_")
    disposition = f'attachment; filename="{ascii_fname}"; ' + "filename*=UTF-8''" + quote(fname, safe="")
    return StreamingResponse(buffer, media_type="application/zip", headers={"Content-Disposition": disposition})


def _instance_runtime_package(project_id: str, run_id: str, rdir, contract: dict, threshold: float | None,
                              model_format: str, precision: str) -> StreamingResponse:
    """A counting run's package: the network and its instance recipe (core/instance_runtime_export)."""
    from ..core.instance_runtime_export import (
        INSTANCE_PRECISIONS,
        INSTANCE_README,
        build_instance_recipe,
        instance_network_files,
        network_info,
    )

    if precision not in INSTANCE_PRECISIONS[model_format]:
        raise HTTPException(status_code=400, detail=(
            f"a counting model's {model_format} package is exported at "
            f"{', '.join(INSTANCE_PRECISIONS[model_format])}, not {precision}"))
    info = network_info(rdir, contract)
    network = instance_network_files(rdir, contract, model_format, precision)
    recipe = build_instance_recipe(project_id, rdir, contract, info, threshold=threshold,
                                   model_format=model_format, precision=precision)
    return _package_response(project_id, run_id, model_format, precision, network, recipe,
                             INSTANCE_README[model_format].format(precision=precision.upper()))


_RECIPE_LINES = """inference_recipe.json  everything applied around it: the patch grid, the blend,
                       the threshold and the size filter set in the results tab"""

RUNTIME_README = {
    "onnx": f"""Seg-Studio model for ONNX Runtime

model.onnx             the network: NCHW float32 patches in, logits out
{_RECIPE_LINES}

Python:  pip install "./packages/seg-sdk[runtime]"   (in a Seg-Studio checkout)
         from seg_sdk.runtime import Segmenter
         mask = Segmenter("<this folder>").predict("image.png").mask
C#:      packages/seg-runtime-dotnet

The steps, for writing a runtime of your own: docs/onnx_runtime.md
""",
    "openvino": f"""Seg-Studio model for OpenVINO ({{precision}} weights)

model.xml, model.bin   the network, OpenVINO IR: NCHW float32 patches in, logits out
{_RECIPE_LINES}

Python:  pip install "./packages/seg-sdk[openvino]"   (in a Seg-Studio checkout)
         from seg_sdk.runtime import Segmenter
         mask = Segmenter("<this folder>").predict("image.png").mask
C#:      packages/seg-runtime-dotnet (SegStudio.Runtime.OpenVino)

The steps, for writing a runtime of your own: docs/onnx_runtime.md
""",
    "coreml": f"""Seg-Studio model for Core ML ({{precision}} weights)

model.mlmodel          the network: one NCHW float32 patch in, its logits out
{_RECIPE_LINES}

Swift:   packages/seg-runtime-swift (iOS, iPadOS, macOS)
Python:  pip install "./packages/seg-sdk[coreml]"   (macOS)   (in a Seg-Studio checkout)
         from seg_sdk.runtime import Segmenter
         mask = Segmenter("<this folder>").predict("image.png").mask

The steps, for writing a runtime of your own: docs/onnx_runtime.md
""",
}
