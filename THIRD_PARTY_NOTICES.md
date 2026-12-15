# Third-Party Notices

Seg-Studio is licensed under Apache License 2.0 (see `LICENSE`). It bundles or
depends on the following third-party components. Each component is governed by
its own license; the terms below are summaries — refer to each project's source
for the authoritative text.

**Scope:** This file lists components that are *redistributed* with Seg-Studio,
either bundled in the Windows installer or fetched at install time on macOS.
Build- and development-only tools (pytest, ruff, mypy, eslint, type stub
packages, etc.) that are never shipped to end users are not listed here.

For the upstream NOTICE attributions required by Apache License 2.0 §4(d),
see `NOTICE` at the repository root.

Last updated: 2026-12-15 for **v0.11.0** — the lockfile moves rfdetr to 1.13.2 and
pyDeprecate to 0.16.0 (both Apache-2.0); `apps/trainer_api/overrides.txt`
takes pyDeprecate past the range supervision declares. The PML-1.0 classes
rfdetr added (Atto, Femto, Pico) are named with the other excluded plus
components, and the RF-DETR attribution covers the ML program the same
conversion writes.
This file describes the release it ships with; the dependency set it records is
the one pinned in this tag's lockfiles.

---

## Bundled at runtime (included in installer)

### Embedded Python runtime
- **python-build-standalone** — MPL-2.0 (build scripts); the produced
  Python distribution aggregates multiple licenses — CPython (PSF-2.0)
  plus the licenses of bundled libraries (OpenSSL, libffi, etc.) as
  recorded in the distribution's own `PYTHON.json` / license metadata,
  which ships alongside the runtime in the installer.
  - https://github.com/astral-sh/python-build-standalone

### Python: core server
| Package | License | Source |
|---|---|---|
| fastapi | MIT | https://github.com/fastapi/fastapi |
| starlette | BSD-3-Clause | https://github.com/encode/starlette |
| uvicorn | BSD-3-Clause | https://github.com/encode/uvicorn |
| pydantic | MIT | https://github.com/pydantic/pydantic |
| sqlmodel | MIT | https://github.com/fastapi/sqlmodel |
| sqlalchemy | MIT | https://github.com/sqlalchemy/sqlalchemy |
| python-multipart | Apache-2.0 | https://github.com/Kludex/python-multipart |
| httpx | BSD-3-Clause | https://github.com/encode/httpx |
| jinja2 | BSD-3-Clause | https://github.com/pallets/jinja |
| python-dotenv | BSD-3-Clause | https://github.com/theskumar/python-dotenv |

### Python: ML / inference
| Package | License | Source |
|---|---|---|
| torch (PyTorch) | BSD-3-Clause | https://github.com/pytorch/pytorch |
| torchvision | BSD-3-Clause | https://github.com/pytorch/vision |
| numpy | BSD-3-Clause | https://github.com/numpy/numpy |
| scipy | BSD-3-Clause | https://github.com/scipy/scipy |
| scikit-learn | BSD-3-Clause | https://github.com/scikit-learn/scikit-learn |
| scikit-image | BSD-3-Clause | https://github.com/scikit-image/scikit-image |
| pillow | MIT-CMU (HPND) | https://github.com/python-pillow/Pillow |
| opencv-python-headless | Apache-2.0 | https://github.com/opencv/opencv-python |
| onnx | Apache-2.0 | https://github.com/onnx/onnx |
| onnxruntime / onnxruntime-gpu | MIT | https://github.com/microsoft/onnxruntime |
| xgboost | Apache-2.0 | https://github.com/dmlc/xgboost |
| transformers | Apache-2.0 | https://github.com/huggingface/transformers |
| huggingface_hub | Apache-2.0 | https://github.com/huggingface/huggingface_hub |
| timm | Apache-2.0 (code; Seg-Studio loads no timm pretrained weights, some of which carry other licences) | https://github.com/huggingface/pytorch-image-models |
| coremltools | BSD-3-Clause | https://github.com/apple/coremltools |
| matplotlib | PSF-based / Matplotlib License | https://github.com/matplotlib/matplotlib |
| openpyxl | MIT | https://foss.heptapod.net/openpyxl/openpyxl |
| weasyprint | BSD-3-Clause | https://github.com/Kozea/WeasyPrint |
| onnxscript | MIT | https://github.com/microsoft/onnxscript |
| certifi | MPL-2.0 | https://github.com/certifi/python-certifi |
| tqdm | MPL-2.0 AND MIT | https://github.com/tqdm/tqdm |
| openvino (optional, `--with-openvino`) | Apache-2.0 | https://github.com/openvinotoolkit/openvino |
| nncf (optional, `--with-openvino`) | Apache-2.0 | https://github.com/openvinotoolkit/nncf |
| pywinpty (Windows installer) | MIT | https://github.com/andfoy/pywinpty |
| label-studio (optional, installer opt-in) | Apache-2.0 | https://github.com/HumanSignal/label-studio |

### Python: instance segmentation (RF-DETR-Seg, v0.9.8)
Only the Apache-2.0 rfdetr package and its Apache-2.0 **Seg** model weights
are used. The PML-1.0 "plus" components (the plus extra / extension module,
the detection XL/2XL classes, and the small detection classes rfdetr 1.12
added: Atto, Femto and Pico) are excluded and blocked by CI. The GUI
cv2 build that supervision requests is replaced by our existing
opencv-python-headless via a lockfile override (`apps/trainer_api/overrides.txt`).

**torchmetrics — one module excluded.** The package is Apache-2.0, but
`torchmetrics/functional/text/eed.py` (and the Metric-class wrapper
`torchmetrics/text/eed.py` derived from it) carries the RWTH Extended Edit
Distance license, which derives from the Qt Non-Commercial License v1.0 and
grants rights for non-commercial use only. It is a machine-translation text
metric; Seg-Studio depends on torchmetrics only for detection mAP. Because
`import torchmetrics` loads the text package eagerly, the two files cannot
simply be deleted — every install route (`install-windows.bat`,
`scripts/macos/install_macos.sh`, `scripts/install.py`, the trainer Docker
image, the offline pack and the packaged build) replaces them with Apache-2.0
stubs right after installing the lockfile. The stubs keep the import graph
intact and raise if the metric is ever called; the table is
`scripts/_nc_stubs.py`, and a route fails if upstream moves the code. The
trainer API checks again at startup, since a later `pip install` restores
the upstream files. No non-commercially licensed code is redistributed.

| Package | License | Source |
|---|---|---|
| rfdetr | Apache-2.0 | https://github.com/roboflow/rf-detr |
| supervision | MIT | https://github.com/roboflow/supervision |
| pytorch-lightning | Apache-2.0 | https://github.com/Lightning-AI/pytorch-lightning |
| lightning-utilities | Apache-2.0 | https://github.com/Lightning-AI/utilities |
| torchmetrics | Apache-2.0 (EED module excluded — see note above) | https://github.com/Lightning-AI/torchmetrics |
| peft | Apache-2.0 | https://github.com/huggingface/peft |
| accelerate | Apache-2.0 | https://github.com/huggingface/accelerate |
| albumentations | MIT | https://github.com/albumentations-team/albumentations |
| albucore | MIT | https://github.com/albumentations-team/albucore |
| pycocotools | BSD-2-Clause (FreeBSD) | https://github.com/ppwwyyxx/cocoapi |
| faster-coco-eval | Apache-2.0 | https://github.com/MiXaiLL76/faster_coco_eval |
| pyDeprecate | Apache-2.0 | https://github.com/Borda/pyDeprecate |
| requests | Apache-2.0 | https://github.com/psf/requests |
| urllib3 | MIT | https://github.com/urllib3/urllib3 |
| charset-normalizer | MIT | https://github.com/jawah/charset_normalizer |
| defusedxml | PSF-2.0 | https://github.com/tiran/defusedxml |
| aiohttp (+ aiosignal / frozenlist / multidict / yarl / propcache / aiohappyeyeballs) | Apache-2.0 (aiohttp: Apache-2.0 AND MIT; aiohappyeyeballs: PSF-2.0) | https://github.com/aio-libs/aiohttp |
| simsimd | Apache-2.0 OR BSD-3-Clause | https://github.com/ashvardanian/SimSIMD |
| stringzilla | Apache-2.0 OR BSD-3-Clause | https://github.com/ashvardanian/StringZilla |
| psutil | BSD-3-Clause | https://github.com/giampaolo/psutil |

### Python: data / storage
| Package | License | Source |
|---|---|---|
| pyvips | MIT | https://github.com/libvips/pyvips |
| zarr | MIT | https://github.com/zarr-developers/zarr-python |

### Python: AI support and the MCP bridge
fastmcp runs the MCP bridge (`scripts/mcp_server.py`) and is the client the AI
support panel starts it with; the rest of this table is the packages fastmcp
adds to the install. All of it is pinned in the trainer lockfile and covered by
the same licence and vulnerability checks as every other dependency.

| Package | License | Source |
|---|---|---|
| fastmcp | Apache-2.0 | https://github.com/PrefectHQ/fastmcp |
| fastmcp-slim | Apache-2.0 | https://github.com/PrefectHQ/fastmcp |
| mcp | MIT | https://github.com/modelcontextprotocol/python-sdk |
| mcp-types | MIT | https://github.com/modelcontextprotocol/python-sdk |
| aiofile | Apache-2.0 | https://github.com/mosquito/aiofile |
| Authlib | BSD-3-Clause | https://github.com/authlib/authlib |
| backports.tarfile (Python < 3.12) | MIT | https://github.com/jaraco/backports.tarfile |
| beartype | MIT | https://github.com/beartype/beartype |
| cachetools | MIT | https://github.com/tkem/cachetools |
| caio | Apache-2.0 | https://github.com/mosquito/caio |
| cryptography | Apache-2.0 OR BSD-3-Clause | https://github.com/pyca/cryptography |
| cyclopts | Apache-2.0 | https://github.com/BrianPugh/cyclopts |
| dnspython | ISC | https://github.com/rthalley/dnspython |
| docstring-parser | MIT | https://github.com/rr-/docstring_parser |
| email-validator | Unlicense | https://github.com/JoshData/python-email-validator |
| exceptiongroup | MIT (portions PSF-2.0) | https://github.com/agronholm/exceptiongroup |
| griffelib | ISC | https://pypi.org/project/griffelib/ |
| httpcore2 | BSD-3-Clause | https://github.com/pydantic/httpx2 |
| httpx2 | BSD-3-Clause | https://github.com/pydantic/httpx2 |
| httpx2-jsfetch (browser (Pyodide) builds only; not installed on Windows, macOS or Linux) | BSD-3-Clause | https://pypi.org/project/httpx2-jsfetch/ |
| importlib-metadata (Python < 3.12) | Apache-2.0 | https://github.com/python/importlib_metadata |
| jaraco.classes | MIT | https://github.com/jaraco/jaraco.classes |
| jaraco.context | MIT | https://github.com/jaraco/jaraco.context |
| jaraco.functools | MIT | https://github.com/jaraco/jaraco.functools |
| jeepney (Linux only) | MIT | https://gitlab.com/takluyver/jeepney |
| joserfc | BSD-3-Clause | https://github.com/authlib/joserfc |
| jsonref | MIT | https://github.com/gazpachoking/jsonref |
| jsonschema | MIT | https://github.com/python-jsonschema/jsonschema |
| jsonschema-path | Apache-2.0 | https://github.com/p1c2u/jsonschema-path |
| jsonschema-specifications | MIT | https://github.com/python-jsonschema/jsonschema-specifications |
| keyring | MIT | https://github.com/jaraco/keyring |
| more-itertools | MIT | https://github.com/more-itertools/more-itertools |
| openapi-pydantic | MIT | https://github.com/mike-oakley/openapi-pydantic |
| opentelemetry-api | Apache-2.0 | https://github.com/open-telemetry/opentelemetry-python |
| pathable | Apache-2.0 | https://github.com/p1c2u/pathable |
| platformdirs | MIT | https://github.com/tox-dev/platformdirs |
| py-key-value-aio | Apache-2.0 | https://pypi.org/project/py-key-value-aio/ |
| pydantic-settings | MIT | https://github.com/pydantic/pydantic-settings |
| PyJWT | MIT | https://github.com/jpadilla/pyjwt |
| pyperclip | BSD-3-Clause | https://github.com/asweigart/pyperclip |
| pywin32-ctypes (Windows only) | BSD-3-Clause | https://github.com/enthought/pywin32-ctypes |
| referencing | MIT | https://github.com/python-jsonschema/referencing |
| rich-rst | MIT | https://github.com/wasi-master/rich-rst |
| rpds-py | MIT | https://github.com/crate-py/rpds |
| SecretStorage (Linux only) | BSD-3-Clause | https://github.com/mitya57/secretstorage |
| sse-starlette | BSD-3-Clause | https://github.com/sysid/sse-starlette |
| truststore | MIT | https://github.com/sethmlarson/truststore |
| uncalled-for | MIT | https://github.com/chrisguidry/uncalled-for |
| zipp (Python < 3.12) | MIT | https://github.com/jaraco/zipp |

rich-rst carries a subset of Docutils 0.22.4 inside its wheel
(`rich_rst/_vendor/docutils`). Its `rich_rst/_vendor/LICENSES.txt` records
those files as dedicated to the public domain, with two under BSD-2-Clause.
The cryptography wheels include a statically linked OpenSSL (Apache-2.0).

### Python: the Seg-Studio app's Dock icon and menu bar item (macOS only)
`install-macos.sh` installs these from `apps/trainer_api/requirements-macos-app.txt`
for the Dock icon, its menu and the menu bar item of Seg-Studio.app
(`scripts/desktop_app/_menubar_macos.py`).
| Package | License | Source |
|---|---|---|
| pyobjc-core | MIT | https://github.com/ronaldoussoren/pyobjc |
| pyobjc-framework-cocoa | MIT | https://github.com/ronaldoussoren/pyobjc |

The Windows tray icon calls the Win32 API through ctypes and uses no
third-party package.

### Python: `seg-inference-sdk` (client-side)
| Package | License | Source |
|---|---|---|
| requests | Apache-2.0 | https://github.com/psf/requests |
| websocket-client | Apache-2.0 | https://github.com/websocket-client/websocket-client |
| websockets | BSD-3-Clause | https://github.com/python-websockets/websockets |
| httpx | BSD-3-Clause | https://github.com/encode/httpx |
| numpy | BSD-3-Clause | https://github.com/numpy/numpy |
| onnxruntime | MIT | https://github.com/microsoft/onnxruntime |
| scipy | BSD-3-Clause | https://github.com/scipy/scipy |
| pillow | MIT-CMU | https://github.com/python-pillow/Pillow |
| openvino | Apache-2.0 | https://github.com/openvinotoolkit/openvino |
| coremltools | BSD-3-Clause | https://github.com/apple/coremltools |

The rows after websockets come with the extras: `async` (httpx, websockets),
`runtime` (numpy, onnxruntime, scipy, pillow), `openvino` and `coreml` (the
engine in place of onnxruntime).

### .NET: `packages/seg-runtime-dotnet` (built in your own project; not installed by Seg-Studio)
| Package | License | Source |
|---|---|---|
| Microsoft.ML.OnnxRuntime, Microsoft.ML.OnnxRuntime.Managed | MIT | https://github.com/microsoft/onnxruntime |
| SkiaSharp | MIT | https://github.com/mono/SkiaSharp |
| xunit, xunit.runner.visualstudio (tests only) | Apache-2.0 | https://github.com/xunit/xunit |
| Microsoft.NET.Test.Sdk (tests only) | MIT | https://github.com/microsoft/vstest |

The OpenVINO projects call the OpenVINO runtime's C library (Apache-2.0) that
you install. The Swift package (`packages/seg-runtime-swift`) uses the
system's frameworks only.

### Python: what the packages above depend on
Not chosen directly: these come in with the packages above. They are pinned
in the same lockfiles and covered by the same licence and vulnerability checks.

| Package | License | Source |
|---|---|---|
| aiohappyeyeballs | PSF-2.0 | https://github.com/aio-libs/aiohappyeyeballs |
| aiosignal | Apache-2.0 | https://github.com/aio-libs/aiosignal |
| annotated-doc | MIT | https://github.com/fastapi/annotated-doc |
| annotated-types | MIT | https://github.com/annotated-types/annotated-types |
| antlr4-python3-runtime | BSD-3-Clause | https://github.com/antlr/antlr4 |
| anyio | MIT | https://github.com/agronholm/anyio |
| asciitree | MIT | https://github.com/mbr/asciitree |
| attrs | MIT | https://github.com/python-attrs/attrs |
| brotli | MIT | https://github.com/google/brotli |
| brotlicffi (PyPy only) | MIT | https://github.com/python-hyper/brotlicffi |
| cattrs | MIT | https://github.com/python-attrs/cattrs |
| cffi | MIT | https://github.com/python-cffi/cffi |
| click | BSD-3-Clause | https://github.com/pallets/click |
| colorama (Windows only) | BSD-3-Clause | https://github.com/tartley/colorama |
| contourpy | BSD-3-Clause | https://github.com/contourpy/contourpy |
| cssselect2 | BSD-3-Clause | https://github.com/Kozea/cssselect2 |
| cycler | BSD-3-Clause | https://github.com/matplotlib/cycler |
| deprecated | MIT | https://github.com/laurent-laporte-pro/deprecated |
| et-xmlfile | MIT | https://foss.heptapod.net/openpyxl/et_xmlfile |
| fasteners | Apache-2.0 | https://github.com/harlowja/fasteners |
| filelock | MIT | https://github.com/tox-dev/py-filelock |
| flatbuffers | Apache-2.0 | https://github.com/google/flatbuffers |
| fonttools | MIT | https://github.com/fonttools/fonttools |
| frozenlist | Apache-2.0 | https://github.com/aio-libs/frozenlist |
| fsspec | BSD-3-Clause | https://github.com/fsspec/filesystem_spec |
| greenlet | MIT AND PSF-2.0 | https://github.com/python-greenlet/greenlet |
| h11 | MIT | https://github.com/python-hyper/h11 |
| hf-xet | Apache-2.0 | https://github.com/huggingface/xet-core |
| httpcore | BSD-3-Clause | https://github.com/encode/httpcore |
| httptools | MIT | https://github.com/MagicStack/httptools |
| hydra-core | MIT | https://github.com/hydra-ecosystem/hydra |
| idna | BSD-3-Clause | https://github.com/kjd/idna |
| imageio | BSD-2-Clause | https://github.com/imageio/imageio |
| iopath | MIT | https://github.com/facebookresearch/iopath |
| joblib | BSD-3-Clause | https://github.com/joblib/joblib |
| kiwisolver | BSD-3-Clause | https://github.com/nucleic/kiwi |
| lazy-loader | BSD-3-Clause | https://github.com/scientific-python/lazy-loader |
| markdown-it-py | MIT | https://github.com/executablebooks/markdown-it-py |
| markupsafe | BSD-3-Clause | https://github.com/pallets/markupsafe |
| mdurl | MIT | https://github.com/executablebooks/mdurl |
| ml-dtypes | Apache-2.0 | https://github.com/jax-ml/ml_dtypes |
| mpmath | BSD-3-Clause | https://github.com/mpmath/mpmath |
| multidict | Apache-2.0 | https://github.com/aio-libs/multidict |
| networkx | BSD-3-Clause | https://github.com/networkx/networkx |
| ninja (optional, `--with-openvino`) | Apache-2.0 OR BSD-3-Clause | https://github.com/scikit-build/ninja-python-distributions |
| numcodecs | MIT | https://github.com/zarr-developers/numcodecs |
| omegaconf | BSD-3-Clause | https://github.com/omry/omegaconf |
| onnx-ir | Apache-2.0 | https://github.com/onnx/ir-py |
| openvino-telemetry (optional, `--with-openvino`) | Apache-2.0 | https://github.com/openvinotoolkit/telemetry |
| packaging | Apache-2.0 OR BSD-2-Clause | https://github.com/pypa/packaging |
| portalocker | BSD-3-Clause | https://github.com/wolph/portalocker |
| propcache | Apache-2.0 | https://github.com/aio-libs/propcache |
| protobuf | BSD-3-Clause | https://github.com/protocolbuffers/protobuf |
| pyaml | WTFPL | https://github.com/mk-fg/pretty-yaml |
| pycparser | BSD-3-Clause | https://github.com/eliben/pycparser |
| pydantic-core | MIT | https://github.com/pydantic/pydantic-core |
| pydot (optional, `--with-openvino`) | MIT | https://github.com/pydot/pydot |
| pydyf | BSD-3-Clause | https://github.com/CourtBouillon/pydyf |
| pygments | BSD-2-Clause | https://github.com/pygments/pygments |
| pyparsing | MIT | https://github.com/pyparsing/pyparsing |
| python-dateutil | Apache-2.0 AND BSD-3-Clause | https://github.com/dateutil/dateutil |
| pywin32 (Windows only) | PSF-2.0 | https://github.com/mhammond/pywin32 |
| pyyaml | MIT | https://github.com/yaml/pyyaml |
| regex | Apache-2.0 AND CNRI-Python | https://github.com/mrabarnett/mrab-regex |
| rich | MIT | https://github.com/Textualize/rich |
| safetensors | Apache-2.0 | https://github.com/huggingface/safetensors |
| setuptools | MIT | https://github.com/pypa/setuptools |
| shellingham | ISC | https://github.com/sarugaku/shellingham |
| six | MIT | https://github.com/benjaminp/six |
| sympy | BSD-3-Clause | https://github.com/sympy/sympy |
| tabulate (optional, `--with-openvino`) | MIT | https://github.com/astanin/python-tabulate |
| threadpoolctl | BSD-3-Clause | https://github.com/joblib/threadpoolctl |
| tifffile | BSD-3-Clause | https://github.com/cgohlke/tifffile |
| tinycss2 | BSD-3-Clause | https://github.com/Kozea/tinycss2 |
| tinyhtml5 | MIT | https://github.com/CourtBouillon/tinyhtml5 |
| tokenizers | Apache-2.0 | https://github.com/huggingface/tokenizers |
| triton (Linux only) | MIT | https://github.com/triton-lang/triton |
| typer | MIT | https://github.com/fastapi/typer |
| typing-extensions | PSF-2.0 | https://github.com/python/typing_extensions |
| typing-inspection | MIT | https://github.com/pydantic/typing-inspection |
| uvloop (macOS and Linux) | MIT OR Apache-2.0 | https://github.com/MagicStack/uvloop |
| watchfiles | MIT | https://github.com/samuelcolvin/watchfiles |
| webencodings | BSD-3-Clause | https://github.com/SimonSapin/python-webencodings |
| wrapt | BSD-2-Clause | https://github.com/GrahamDumpleton/wrapt |
| yarl | Apache-2.0 | https://github.com/aio-libs/yarl |
| zopfli | Apache-2.0 | https://github.com/fonttools/py-zopfli |

### Segment Anything family
| Component | License | Source | Notes |
|---|---|---|---|
| Segment Anything Model (SAM) | Apache-2.0 | https://github.com/facebookresearch/segment-anything | Meta / FAIR |
| SAM 2 | Apache-2.0 + BSD-3-Clause (cc_torch component)¹ | https://github.com/facebookresearch/sam2 | Meta / FAIR |
| MobileSAM | Apache-2.0 | https://github.com/ChaoningZhang/MobileSAM | ChaoningZhang et al. |
| TinySAM | Apache-2.0 | https://github.com/xinghaochen/TinySAM | Huawei Noah's Ark Lab |
| EfficientSAM | Apache-2.0 | https://github.com/yformer/EfficientSAM | Yunyang Xiong et al. |

SAM/SAM2/MobileSAM/TinySAM/EfficientSAM **model weights (checkpoints)** are
redistributed from HuggingFace (`segmen-pixel/seg-studio`) under the same
licenses as their upstream repositories.

MobileSAM and TinySAM import **timm** (Apache-2.0) when their modules load,
without declaring it themselves; it is listed under *Python: ML / inference*
above and is pinned in `apps/trainer_api/requirements.in`.

¹ The pinned SAM 2 revision (`2b90b9f5`) contains a CUDA connected-components
kernel (`sam2/csrc/connected_components.cu`) derived from **cc_torch**,
licensed BSD-3-Clause (upstream `LICENSE_cctorch`). When SAM 2 is
redistributed in binary form with that extension compiled in, the
BSD-3-Clause copyright notice, conditions, and disclaimer must accompany
the distribution; the full text is shipped at
`licenses/third_party/LICENSE_cctorch_BSD-3-Clause.txt`.

### DINOv2 (feature distillation teacher)
- **DINOv2** — Apache-2.0 — Meta / FAIR
  - https://github.com/facebookresearch/dinov2
  - Pretrained weights (`dinov2_vitb14_pretrain.pth`) are redistributed under
    the Apache-2.0 license.
  - The model definition (`dinov2/models/vision_transformer.py` and
    `dinov2/layers/`, Apache-2.0, Copyright (c) Meta Platforms, Inc. and
    affiliates) is vendored in `packages/segcore/segcore/_vendor/dinov2/` at
    revision `7764ea0f`, with the upstream `LICENSE`. One import line in
    `vision_transformer.py` was made relative; the file says so.

---

## Frontend (`apps/trainer_ui`)

Only the packages whose code is compiled into the shipped UI bundle are
listed; the build toolchain (vite, typescript, eslint, playwright, type
stubs) is development-only and out of scope per the note above.

| Package | License | Source |
|---|---|---|
| react | MIT | https://github.com/facebook/react |
| react-dom | MIT | https://github.com/facebook/react |
| zustand | MIT | https://github.com/pmndrs/zustand |
| immer | MIT | https://github.com/immerjs/immer |
| openseadragon | BSD-3-Clause | https://github.com/openseadragon/openseadragon |
| scheduler (compiled in with react-dom) | MIT | https://github.com/facebook/react |
| use-sync-external-store (compiled in with zustand) | MIT | https://github.com/facebook/react |

---

## Fonts, icons, and media

- Seg-Studio icon (`scripts/installer_assets/seg-studio.ico`,
  `scripts/installer_assets/seg-studio-menubar.png`,
  `apps/trainer_ui/public/favicon.ico`),
  drawn from shapes by `scripts/installer_assets/make_icon.py`: © Seg-Studio
  contributors, distributed under Apache-2.0 (part of this project).
- Any web fonts loaded at runtime are served by the user's browser from
  their standard sources; no fonts are redistributed by this project.

---

## Attribution notes

External components are either:
- installed at runtime from public package registries (PyPI, npm),
- redistributed in binary form (model checkpoints) from upstream repositories
  under their original licenses, or
- fetched at run time by a third-party library from that vendor's own
  servers, in which case the vendor distributes to the user directly and this
  project only names the dependency (the RF-DETR-Seg checkpoints work this
  way — see `licenses/third_party/MODEL_WEIGHTS.md`), or
- adapted in source form with attribution preserved in the file header
  (e.g. `apps/trainer_api/app/core/colormap.py` adapts the Turbo colormap
  LUT from Anton Mikhailov / Google LLC, Apache-2.0).

### Lovász-Softmax loss
`packages/segcore/segcore/training/losses.py` implements the Lovász-Softmax
loss following the authors' reference implementation.

- **Source:** https://github.com/bermanmaxim/LovaszSoftmax — MIT License,
  Copyright (c) 2018 Maxim Berman
- **Licence text:** `licenses/third_party/LICENSE_LovaszSoftmax_MIT.txt`
  (MIT asks for the notice itself, not a reference to it, so it ships)
- **Paper:** Berman, Triki, Blaschko, "The Lovász-Softmax loss: A tractable
  surrogate for the optimization of the intersection-over-union measure in
  neural networks", CVPR 2018
- **Modifications:** rewritten for this project's [B, C, H, W] logits +
  ignore-index convention; background class skipped; per-class losses
  averaged rather than summed.

### Pillow's Lanczos resize
`packages/seg-runtime-dotnet/src/SegStudio.Runtime/PillowLanczos.cs` and
`packages/seg-runtime-swift/Sources/SegStudioRuntime/PillowLanczos.swift`
port the Lanczos resize of Pillow's `src/libImaging/Resample.c`, so that the
C# and Swift runtimes resize a picture to the pixels Pillow gives.

- **Source:** https://github.com/python-pillow/Pillow — MIT-CMU License,
  Copyright © 1997-2011 by Secret Labs AB, Copyright © 1995-2011 by
  Fredrik Lundh and contributors, Copyright © 2010 by Jeffrey 'Alex' Clark
  and contributors
- **Licence text:** `licenses/third_party/LICENSE_Pillow_MIT-CMU.txt` (the
  licence asks for the notice in every copy and the notice and permission
  in the documentation: both files carry the notice, and the text ships)
- **Modifications:** translated to C# and Swift; 8-bit RGB pictures and the
  Lanczos filter only.

### RF-DETR's deformable attention, for Core ML
`packages/segcore/segcore/instseg/coreml_export.py` restates parts of RF-DETR
for coremltools' neural network format, and the same conversion writes the ML
program (in the export, and in `scripts/counting_mlprogram.py`): the multi-scale deformable attention
(`MSDeformAttn.forward` and `ms_deform_attn_core_pytorch`) with no tensor
above five axes, and its bilinear sampling with gathers, as rfdetr's own TFLite
export samples.

- **Source:** https://github.com/roboflow/rf-detr (rfdetr 1.8.3) — Apache-2.0,
  Copyright (c) 2025 Roboflow; copied and modified there from LW-DETR,
  Copyright (c) 2024 Baidu, and from Deformable DETR, Copyright (c) 2020
  SenseTime
- **Modifications:** rewritten to compute the same with tensors of at most five
  axes and gathers in place of `grid_sample`; the file header carries the
  notices

To the best of the maintainers' knowledge, based on the dependency and source
review documented for this release, no proprietary or non-redistributable
third-party source code is intentionally included in this project.

That wording is deliberate. Package-level metadata is what most tooling checks,
and it can be wrong: `torchmetrics` declares Apache-2.0 while carrying one
module under a licence that permits non-commercial use only. We found that by
scanning files rather than metadata, and every install route replaces the
module (see the instance-segmentation section above). Anyone redistributing a build of this
project should run a file-level licence scan of the artifact rather than
relying on this file alone.

## NVIDIA libraries via PyTorch CUDA wheel (Windows installer)

The Windows installer ships the PyTorch CUDA wheel
(`torch==2.x.x+cuXXX`), which transitively bundles NVIDIA libraries
(cuDNN, cuBLAS, cuFFT, cuRAND, cuSPARSE, NCCL, NVRTC, etc.) under their
respective redistributable licenses. Seg-Studio does not download or
package these libraries from NVIDIA directly; it inherits them from the
PyTorch wheel that PyTorch's maintainers redistribute under the
permissions granted by NVIDIA.

The aggregated obligations text is reproduced verbatim from each wheel's
own `LICENSE` / `NOTICE` / `ThirdPartyNotices.txt` files, copied into
`licenses/third_party/wheels/` at installer build time.

On Linux (the Docker image, a Linux offline pack), `pip` installs the same
libraries from PyPI as separate wheels (`nvidia-*`, NVIDIA's redistributable
licences, listed after review in `scripts/ci/dep-license-allowlist.txt`) and
`cuda-bindings`, which is Apache-2.0 from 13.4 (the lockfile pins 13.4.3), with
`cuda-pathfinder` (Apache-2.0), which it uses to find the libraries, and the
`cuda-toolkit` meta-package, which pulls in the `nvidia-*` wheels.

CUDA, cuDNN, cuBLAS, NCCL, NVRTC, NVTX, NVIDIA, the NVIDIA logo, and
related marks are trademarks of NVIDIA Corporation. PyTorch is a
trademark of The Linux Foundation.

## Transitive LGPL components (Windows installer)

The Windows installer ships pre-built binaries that include the following
LGPL-licensed components as dynamically-linked libraries. These can be
replaced by the user with compatible builds, as required by the LGPL.
Full license texts are bundled under `licenses/third_party/lgpl/` (see
the README in that directory for the obligation→file mapping and the
upstream-source URL for each component).

| Component | License | Upstream source |
|---|---|---|
| libvips | LGPL-2.1+ | https://github.com/libvips/libvips (used by `pyvips`) |
| Cairo | LGPL-2.1 / MPL-1.1 | https://gitlab.freedesktop.org/cairo/cairo (used by `WeasyPrint`) |
| Pango | LGPL-2.0+ | https://gitlab.gnome.org/GNOME/pango (used by `WeasyPrint`) |
| HarfBuzz | MIT | https://github.com/harfbuzz/harfbuzz (no LGPL obligation; co-shipped) |
| FFmpeg (cv2-bundled) | LGPL-2.1+ | LGPL build shipped inside `opencv-python-headless` as `opencv_videoio_ffmpegXXXX_64.dll`; upstream https://github.com/FFmpeg/FFmpeg |
| pyphen | LGPL-2.1+ / MPL-1.1 / GPL-2.0+ tri-license; we elect **LGPL** for its code. Its hyphenation dictionaries carry their own licences: the GPL-only, unclear and unstated ones are deleted on install (`scripts/_nc_stubs.py`), and no report reads any dictionary | https://github.com/Kozea/Pyphen (used by `WeasyPrint`) |

## Trademarks

All trademarks, service marks, trade names, product names, and logos appearing
in this software are the property of their respective owners:

- Apple, CoreML, macOS, Apple Silicon — trademarks of Apple Inc.
- PyTorch — trademark of The Linux Foundation.
- NVIDIA, CUDA, cuDNN — trademarks of NVIDIA Corporation.
- ONNX — trademark of the LF AI Foundation.
- HuggingFace — trademark of Hugging Face, Inc.
- Microsoft, Windows, Playwright, ONNX Runtime — trademarks of Microsoft Corporation.
- SAM, SAM 2, DINOv2 — research models from Meta Platforms, Inc.

The use of these names is for identification and informational purposes only
and does not imply endorsement by their respective owners.

Corrections or omissions: please open an issue at
https://github.com/segmen-pixel/seg-studio/issues.
