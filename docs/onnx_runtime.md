# Running a model in your own program

To run a trained model in your own program, export it as a **runtime
package**: the network for one engine and an **inference recipe**. The recipe
is a JSON file holding every number the results tab applies around the
network: the patch grid, the blend, the threshold, the size filter and so on.
It is the same for every engine.

| Package | Network | Runs on | Runtimes in this repository |
|---|---|---|---|
| **ONNX Runtime** | `model.onnx` | CPUs; NVIDIA GPUs (CUDA), DirectML | Python, C# |
| **OpenVINO** | `model.xml` + `model.bin`, FP32, FP16 or INT8 weights | Intel CPUs, GPUs and NPUs | Python, C# |
| **CoreML (Runtime)** | `model.mlmodel`, one patch per prediction, FP32 or FP16 weights | iPhone, iPad, Mac | Swift, Python (macOS) |

A counting run (instance segmentation) exports the same three packages,
without INT8; its recipe and runtime are in [Counting models](#counting-models).

A program that follows the recipe gets the mask the results tab shows for the
same image and the same settings. The Python runtime in the SDK
(`seg_sdk.runtime`), the C# one in `packages/seg-runtime-dotnet` and the Swift
one in `packages/seg-runtime-swift` follow it; to write one in another
language, follow [What the runtime does](#what-the-runtime-does) step by step.

## Exporting the package

**From the results tab**: **Export model** > **ONNX Runtime**, **OpenVINO** or
**CoreML (Runtime)**; for OpenVINO and Core ML, pick the precision of the
weights. The confidence threshold and the size filter set in the tab go into
the recipe. (**CoreML** without "Runtime" is the model sized to the run's whole
input, for an app that cuts the image up itself; it has no recipe.)

**From the API**:

```bash
curl -X POST -o model.zip \
  "http://127.0.0.1:8002/api/v1/projects/<project_id>/train/runs/<run_id>/export/runtime?threshold=0.84&min_area=320&format=openvino&precision=fp16"
```

| Parameter | Meaning | Left out |
|---|---|---|
| `threshold` | Confidence threshold, between 0 and 1 | The run's own, chosen at training time |
| `min_area` | Size filter: smallest area kept, in pixels | The size training chose for the run |
| `max_area` | Size filter: largest area kept, in pixels | No upper limit |
| `format` | `onnx`, `openvino` or `coreml` | `onnx` |
| `precision` | The weights: `fp32`; `fp16` for OpenVINO and Core ML; `int8` for OpenVINO | `fp32` |

What a threshold below the run's own does depends on the rule the run decides
under (`decision.threshold_rule`, below). Under `argmax_cut` -- every run
trained before the second rule existed -- it is not used: the results tab
cannot show one either, so the run's own goes into the recipe instead. Under
`fg_prob` it is another mask, which the results tab shows, and it goes into
the recipe as asked.

| Precision | What it does |
|---|---|
| **FP32** | The results tab's result |
| **FP16** | Half the size. A few pixels right at the threshold can differ |
| **INT8** (OpenVINO) | Quantized with NNCF on 100 patches of the run's validation images, for the integer instructions of Intel CPUs: about a quarter of the size, but the mask changes. Check it on your own images |

The zip holds one folder:

| File | Contents |
|---|---|
| `model.onnx`, `model.xml` + `model.bin` or `model.mlmodel` | The network: NCHW float32 patches in, logits out. The ONNX graph is the one the results tab runs; OpenVINO's is converted from it, Core ML's from the same checkpoint |
| `inference_recipe.json` | Everything applied around it (below) |
| `README.txt` | A pointer to this page |

Only runs trained on patches have a recipe, which is how Seg-Studio trains by
default. A run that predicts by resizing the whole image gets an error, because
that resize is one no other library reproduces to the pixel.

## Python

```bash
pip install "./packages/seg-sdk[runtime]"     # ONNX Runtime: numpy, onnxruntime, scipy, pillow
pip install "./packages/seg-sdk[openvino]"    # OpenVINO
pip install "./packages/seg-sdk[coreml]"      # Core ML (macOS)
```

```python
from seg_sdk.runtime import Segmenter

seg = Segmenter("my_model")                  # the unzipped folder; the recipe names the engine
result = seg.predict("part_001.png")         # a path, a PIL image, or an HxWx3 RGB array
mask = result.mask                           # (H, W) uint8 class ids, the image's size
```

- **An image in memory**: pass an `HxWx3` `uint8` array in **RGB** order. An
  image read with OpenCV is BGR: pass `img[..., ::-1]`.
- **The class names and colours**: `seg.recipe["classes"]`.
- **The probabilities**: `result.probs`, `(C, H/2, W/2)` at output stride 2.
  `result.confidence` is the summed foreground probability.
- **The engine's options**, which only the package's own engine takes:

  | Package | Option | Left out |
  |---|---|---|
  | ONNX Runtime | `providers=["CUDAExecutionProvider", "CPUExecutionProvider"]` with `onnxruntime-gpu` installed; `session_options` | ONNX Runtime's default (the CPU) |
  | OpenVINO | `device="GPU"`, `"NPU"`, `"AUTO"`...; `config={...}`, compile properties | The CPU, asked for single-precision arithmetic |
  | Core ML | `compute_units="all"` (or `"cpu_and_gpu"`, `"cpu_and_ne"`) | `"cpu_only"` |

  The defaults are the ones that match the results tab. OpenVINO's own
  default on some processors, and Core ML's GPU and Neural Engine, compute in
  half precision: faster, and pixels near the threshold move.
- **Speed**: the results tab's stride is usually 64, so a 2304 x 1536 image is
  about 1,100 patches. On a CPU that took about 50 s with ONNX Runtime; use a
  GPU for a production line. `batch_size` changes speed and memory only, not
  the mask.

## C#

`packages/seg-runtime-dotnet`, for .NET 8 or later: `SegStudio.Runtime`, and
`SegStudio.Runtime.Imaging` for image files. Its
[README](https://github.com/segmen-pixel/seg-studio/blob/main/packages/seg-runtime-dotnet/README.md) has the project references
and how to use a GPU.

```csharp
using SegStudio.Runtime;
using SegStudio.Runtime.Imaging;
using SegStudio.Runtime.OpenVino;

using var seg = new Segmenter("my_model");                  // an ONNX Runtime package
using var ov = OpenVinoSegmenter.Open("my_model_openvino"); // an OpenVINO package, on the CPU
var result = seg.Predict(ImageFile.Load("part_001.png"));   // or RgbImage.FromPixels(...) from memory
byte[] mask = result.Mask;                                  // class id per pixel, the image's size
```

The OpenVINO project calls OpenVINO's own C library, which comes with the
OpenVINO runtime; the README says where to get it and how to point to it.

## Swift (Core ML)

`packages/seg-runtime-swift`, a Swift package for iOS and iPadOS 15 and
macOS 12 or later, with no dependency beyond the system. Its
[README](https://github.com/segmen-pixel/seg-studio/blob/main/packages/seg-runtime-swift/README.md) covers bundling the model in
an app and camera frames.

```swift
import SegStudioRuntime

let seg = try Segmenter(package: URL(fileURLWithPath: "my_model"))  // the unzipped folder
let result = try seg.predict(RGBImage(contentsOf: imageURL))       // or RGBImage(pixelBuffer:) for a camera frame
let mask = result.mask                                             // class id per pixel, the image's size
```

## The recipe

An example, exported from a two-class run:

```json
{
  "schema": "seg-studio/inference-recipe",
  "version": 1,
  "model": {"file": "model.onnx", "format": "onnx", "precision": "fp32", "input": "input",
            "output": "logits", "layout": "NCHW", "channels": 3, "num_classes": 2, "output_stride": 2},
  "preprocess": {"color_order": "RGB", "scale": 0.00392156862745098,
                 "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225], "resize": null},
  "sliding_window": {"patch_size": 256, "stride": 64, "margin": 128, "pad": "reflect",
                     "blend": "gaussian", "blend_sigma": 32.0},
  "decision": {"inactive_classes": [], "inactive_logit": -1000000000.0,
               "background_class": 0, "threshold": 0.84},
  "upsample": "nearest",
  "postprocess": {"min_area": 320, "max_area": 0, "connectivity": 4},
  "classes": [{"id": 0, "name": "background", "color": [0, 0, 0]},
              {"id": 1, "name": "scratch", "color": [213, 94, 0]}]
}
```

| Key | Meaning |
|---|---|
| `model.format`, `model.file` | The engine and the network's file: `onnx` (`model.onnx`), `openvino` (`model.xml`, with `model.bin` beside it) or `coreml` (`model.mlmodel`) |
| `model.precision` | The weights: `fp32`, `fp16` or `int8` |
| `model.output_stride` | The model's output is this many times smaller than its input |
| `preprocess.resize` | For a resized copy of a project: the size the model was trained at. `null` otherwise |
| `sliding_window.margin` | Mirrored border added on every side before tiling (half a patch) |
| `sliding_window.blend_sigma` | Spread of the Gaussian weight that blends overlapping patches, in output pixels |
| `decision.inactive_classes` | Classes the run does not predict; their logits are set to `inactive_logit` |
| `decision.threshold` | Confidence threshold; `null` means take the most likely class only |
| `decision.threshold_rule` | How the threshold decides (step 9). Version 2 only: `fg_prob`. Absent in version 1, which decides under `argmax_cut` |
| `postprocess.min_area`, `max_area` | Size filter in pixels of the image; 0 turns that bound off |

A runtime should refuse a `schema` it does not know, a `version` newer than
the one it was written for, a `model.format` it cannot run and a
`decision.threshold_rule` it does not know.

### Versions

- **1** -- the threshold decides under `argmax_cut`. There is no
  `decision.threshold_rule`.
- **2** -- `decision.threshold_rule` names the rule: `fg_prob`.

The app writes a recipe at the lowest version that describes its run. A run
that decides under `argmax_cut` still exports the version 1 recipe it always
did, so a runtime written for version 1 reads every recipe it could read
before. A run that decides under `fg_prob` exports version 2, and a version 1
runtime refuses it by the rule above -- as it should, because the same
threshold is a different mask under the other rule. `seg_sdk.runtime` and the
C# and Swift runtimes in this repository follow both versions.

## What the runtime does

For an image of `W` x `H` pixels, with `p` = `patch_size`, `s` = `stride`,
`m` = `margin`, `o` = `output_stride` and `C` = `num_classes`. Divisions marked
"integer" round down. All arithmetic on pixel values and probabilities is in
single precision (float32).

1. **Read the image** as 8-bit RGB. If `preprocess.resize` is set, resize it
   to that width and height with a Lanczos filter (Pillow's `Image.LANCZOS`).
   Keep the original `W` x `H` for step 10.
2. **Mirror-pad** `m` pixels on every side. The mirror does not repeat the edge
   pixel (`d c b | a b c d | c b a`, numpy's `mode="reflect"`).
3. **Pad to the grid**, mirrored, at the bottom and the right. Each side `d`
   becomes `p` if `d <= p`, otherwise `ceil((d - p) / s) * s + p`.
4. **Cut patches** of `p` x `p` with their top-left corners at
   `y = 0, s, 2s, ...` up to the padded height minus `p`, and the same for `x`,
   row by row.
5. **Normalise** each patch: `x = (v * scale - mean[c]) / std[c]` per channel,
   in NCHW order. If the model's input is float16, cast to float16.
6. **Run the model**. The output is `(batch, C, p/o, p/o)` logits. A Core ML
   model takes one patch, `(1, 3, p, p)`: predict the patches one by one, or
   as a batch of single predictions. Set the
   logits of `inactive_classes` to `inactive_logit`. Take the softmax over the
   classes: subtract the largest logit, take `exp`, divide by the sum.
7. **Blend**. The weight of output pixel `(i, j)` in a patch is
   `w = exp(-(a_i^2 + a_j^2) / (2 * sigma^2))`, with
   `a_k = k - (p/o) / 2 + 0.5` and `sigma = blend_sigma`. For a patch at
   `(y, x)`, add `prob * w` to a sum and `w` to a weight total, at output
   position `(y/o, x/o)` (integer). The probability is
   `sum / max(weight total, 1e-6)`.
8. **Crop** the mirrored margin: rows from `m/o` to `m/o + H/o` and columns
   from `m/o` to `m/o + W/o` (all integer).
9. **Decide**, at this resolution. The class is the most likely one (on a tie,
   the lowest id). If `threshold` is not null, the foreground probability is
   the sum of all `C` probabilities, added in class order, minus the
   background's; where it is below the threshold, the class is the background.
   Compare in single precision. Under `argmax_cut` (no `threshold_rule`) that
   is all: where the background is not the most likely class the foreground
   already outweighs it, so the threshold can only take detections away. Under
   `fg_prob` there is one more case: a pixel whose most likely class is the
   background, and whose foreground probability is not below the threshold,
   takes the most likely class other than the background (on a tie, the lowest
   id). The threshold then moves the decision both ways.
10. **Upsample** the class map to `W` x `H` by nearest neighbour, with
    OpenCV's `INTER_NEAREST` rule: destination column `x` takes source column
    `floor(x * (1 / (W / w)))`, computed in double precision and held to the
    last column, where `w` is the class map's width. Rows the same way.
11. **Size filter**. For each class other than the background, find its
    4-connected regions (pixels joined up, down, left or right). Clear a region
    to the background if its area is below `min_area` (when `min_area` > 0) or
    above `max_area` (when `max_area` > 0).

The result is a class id per pixel, at the size the image came in at.

## Matching the results tab

- The **threshold** is applied once, at the model's output resolution (step
  9), in the results tab too.
- With the **same execution provider**, the results tab and `seg_sdk.runtime`
  produce the same mask to the pixel. This is checked by a test on every
  change.
- **A GPU and a CPU** differ in the last bits of the convolutions, so a few
  pixels exactly at the threshold can flip. On three 2304 x 1536 images,
  results tab on a GPU and `seg_sdk.runtime` on a CPU, 8 of 10.6 million
  pixels differed.
- **C# and Python** give the same mask to the pixel on the same execution
  provider: on two 2304 x 1536 images (CPU, macOS) no pixel differed.
- **OpenVINO and Core ML** run the same network converted, which their
  engines compute to about 1e-6 of ONNX Runtime on a CPU; a pixel can flip
  only where the foreground probability is that close to the threshold. On
  two 2304 x 1536 images, against the Python runtime's ONNX Runtime mask
  (3.5 million pixels each):

  | Package | Engine and device | Pixels differing, image 1 / image 2 | Seconds per image |
  |---|---|---|---|
  | ONNX Runtime | CPU (the reference) | - | 140 |
  | OpenVINO FP32 | CPU (the default) | 0 / 0 | 40 |
  | OpenVINO FP16 | CPU | 24 / 8 | 40 |
  | OpenVINO INT8 | CPU | 2,908 / 564 | 39 |
  | Core ML FP32 | CPU only (the default) | 0 / 0 | 101 |
  | Core ML FP16 | CPU only | 24 / 8 | 108 |
  | Core ML FP32 | all: CPU, GPU, Neural Engine | 828 / 980 | 7 |

  The times are a MacBook Pro's (Apple M1 Max). Its ARM CPU gains nothing
  from INT8, which is made for the integer instructions of Intel CPUs; INT8
  was not timed on one here. The C# runtime (OpenVINO FP32) and
  the Swift runtime (Core ML FP32) drew the Python runtime's masks for the
  same packages to the pixel.

- **A threshold other than the run's own** (above it; under `fg_prob` also
  below it): the results tab applies it to
  probabilities saved at half precision (float16), so a few more pixels can
  differ: 44 of 3.5 million on one image.
- **TTA** (test-time augmentation in the results tab) is not part of the
  recipe. Turn it off in the results tab when comparing.

## Counting models

A counting run (instance segmentation, RF-DETR-Seg) exports the same three
packages: **ONNX Runtime**, **OpenVINO** (FP32 or FP16 weights) and **CoreML
(Runtime)** (FP32 or FP16). Its runtime returns the objects the results tab
finds: each one's class, score and mask.

### Exporting a counting model

From a counting run's results tab, **Export model** > **ONNX Runtime**,
**OpenVINO** or **CoreML (Runtime)**; from the API, the same route:

```bash
curl -X POST -o model.zip \
  "http://127.0.0.1:8002/api/v1/projects/<project_id>/train/runs/<run_id>/export/runtime?threshold=0.5&format=coreml&precision=fp16"
```

- `threshold` is the results tab's confidence, between 0 and 1: once the
  objects are made, any whose score, rounded to four decimals, is below it is
  left out, as the tab leaves it out. Detection uses the run's own threshold,
  calibrated at training time, whatever is given.
- `min_area` and `max_area` do not apply: a counting model has no size filter.
- There is no INT8: RF-DETR-Seg's transformer does not keep its accuracy
  through 8-bit post-training quantization.
- The network is built once per checkpoint and kept with the run. The first
  Core ML export of a run converts it on the CPU, in 10 to 20 seconds, on any
  system.
- `coreml_kind=mlprogram`, with `format=coreml`, writes the Core ML model as
  an ML program (`model.mlpackage`) where coremltools can write one: on macOS
  and Linux. On Windows the request is answered with 501 and the name of the
  script that makes the same package from an exported one (below).
- `selfcheck=N`, 1 to 8, puts `N` of the run's validation pictures in the
  package with the results tab's answers for them, for a device to run once
  (below). They are the project's own pictures and they travel with the
  model, so none is put in unless asked for: in the results tab's dialog,
  **Include self-check pictures** asks for four. The ML program format is
  asked for from the API only.

The zip holds one folder:

| File | Contents |
|---|---|
| `model.onnx`, `model.xml` + `model.bin`, `model.mlmodel` or `model.mlpackage` | The network: one `(1, 3, S, S)` float32 view in; boxes (`dets`), class logits (`labels`) and mask logits (`masks`) out. The ONNX graph is rfdetr's own export; OpenVINO's is converted from it, Core ML's from the same checkpoint |
| `inference_recipe.json` | Everything applied around it (below) |
| `selfcheck.json`, `selfcheck/` | With `selfcheck=N`: the pictures and the results tab's answers for them (below) |
| `README.txt` | A pointer to this page |

A few parts of RF-DETR-Seg are written another way for Core ML (the deformable
attention samples with gathers, for one); the network rewritten that way is
checked against rfdetr's own before it is converted.

The Core ML model comes in one of two formats. The neural network format
(`model.mlmodel`) is the one coremltools writes on every system; on an iPhone
or a Mac it computes in full precision on the CPU only, and in half precision
on the GPU and the Neural Engine. An ML program (`model.mlpackage`, iOS 18 and
macOS 15 on) computes in the precision it was exported at wherever it runs:
at FP32 that is full precision on the GPU as well, and at FP16 half precision
everywhere, which is what the Neural Engine computes in. coremltools writes an
ML program on macOS and Linux only. For a run trained on Windows, export its
Core ML package there, then convert the run's checkpoint on a Mac or under
Linux (WSL counts), in a Seg-Studio environment:

```bash
python scripts/counting_mlprogram.py my_counting_model \
    --checkpoint <run folder>/rfdetr/checkpoint_best_total.pth --precision fp16
```

The checkpoint is the one the run's `instance_inference.json` names. The
script writes `my_counting_model_mlprogram_fp16` beside the package: the same
recipe and self-check pictures around `model.mlpackage`, with the recipe's
`model` and `compute` sections saying so. It is the conversion the export
itself uses. It refuses a checkpoint whose network has another shape than the
recipe's (input size, queries, label columns, mask size). It cannot tell two
checkpoints of the same shape apart -- another run's, or another epoch's -- so
the threshold and the self-check answers stay right only with the checkpoint
the run's contract names; run the self-check on the converted package.

### Running it

**Python**:

```python
from seg_sdk.runtime import InstanceSegmenter

seg = InstanceSegmenter("my_counting_model")     # the unzipped folder; the recipe names the engine
result = seg.predict("tray_001.png")             # a path, a PIL image, or an HxWx3 RGB array
print(result.count, result.counts_by_class())
for obj in result.instances:                     # most confident first
    print(obj.class_name, round(obj.confidence, 3), obj.area, obj.bbox, obj.centroid)
```

- `obj.mask` is `(H, W)` bool, the image's size. `bbox` is `(x, y, width,
  height)`; `centroid` is the mean of the mask's pixels, not the box centre.
- `seg.min_confidence` is the tab's confidence from the recipe; set it, or
  pass `InstanceSegmenter(..., min_confidence=0.6)`, to keep fewer objects.
  `seg.predict(image, threshold=0.6)` detects at another score for one call,
  which can also change how views cut by a seam are stitched.
- The engine options are `Segmenter`'s: `providers` and `session_options`
  (ONNX Runtime), `device` and `config` (OpenVINO), `compute_units` (Core ML,
  `"cpu_only"` when left out).
- `Segmenter` refuses a counting recipe and `InstanceSegmenter` a
  segmentation one, each saying which to use.

**C#** (`packages/seg-runtime-dotnet`):

```csharp
using var seg = new InstanceSegmenter("my_counting_model");                    // an ONNX Runtime package
using var ov = OpenVinoInstanceSegmenter.Open("my_counting_model_openvino");   // an OpenVINO package, on the CPU
var result = seg.Predict(ImageFile.Load("tray_001.png"));
foreach (var obj in result.Instances)                                          // most confident first
    Console.WriteLine($"{obj.ClassName} {obj.Confidence:F3} {obj.Area} px");
```

**Swift** (`packages/seg-runtime-swift`, Core ML on the CPU only by default):

```swift
let seg = try InstanceSegmenter(package: URL(fileURLWithPath: "my_counting_model"))
let result = try seg.predict(RGBImage(contentsOf: imageURL))
print(result.count)
```

### The counting recipe

An example, exported from a run trained on 768-pixel tiles:

```json
{
  "schema": "seg-studio/inference-recipe",
  "version": 4,
  "task": "instance_segmentation",
  "model": {"file": "model.onnx", "format": "onnx", "precision": "fp32", "input": "input",
            "outputs": {"boxes": "dets", "logits": "labels", "masks": "masks"}, "layout": "NCHW",
            "channels": 3, "input_size": 384, "num_queries": 100, "num_label_columns": 3,
            "mask_size": 96, "architecture": "rf-detr-seg-small"},
  "preprocess": {"color_order": "RGB", "divisor": 255.0, "resize": "bilinear_antialias",
                 "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
  "tiling": {"patch_size": 768, "stride": 576, "pad": "mirror", "seam_margin": 1.0, "seam_test": "mask",
             "object_span_px": 766, "fragment_share": 0.1, "merge_iou": 0.7},
  "decision": {"threshold": 0.3, "min_confidence": 0.5, "num_select": 100, "mask_logit_threshold": 0.0},
  "dedup": {"iou": 0.7},
  "category_to_class": {"1": 1, "2": 2},
  "default_class": 1,
  "classes": [{"id": 1, "name": "screw", "color": [0, 114, 178]},
              {"id": 2, "name": "nut", "color": [213, 94, 0]}],
  "capture": {"width": 4608, "height": 3456, "object_span_px": 766, "object_area_px": 212000},
  "quality": {"threshold_calibrated": true, "count_exact": 9, "count_photos": 12}
}
```

| Key | Meaning |
|---|---|
| `task`, `version` | `instance_segmentation`, version 3 or 4. A runtime written for segmentation recipes (versions 1 and 2) refuses both as newer. Version 4 is a tiled recipe whose `tiling.seam_test` is `mask`: a runtime that does not know the key would measure the box instead and count differently, so the recipe carries a version that runtime refuses |
| `model.input_size` | `S`: the network's square input |
| `model.num_queries`, `num_label_columns`, `mask_size` | `Q`, `C` and `m`: the outputs are `(Q, 4)` boxes, `(Q, C)` class logits and `(Q, m, m)` mask logits |
| `model.outputs` | The three outputs' names |
| `model.kind`, `minimum_os`, `weights_sha256` | A Core ML model's own: `neuralnetwork` or `mlprogram`; the oldest iOS and macOS that load it; and the SHA-256 of its weights (`weight.bin` inside an ML program, the model file of a neural network), which says which model this is |
| `preprocess.divisor`, `mean`, `std` | Each 8-bit value is divided by the divisor, then normalised per channel |
| `preprocess.resize` | `bilinear_antialias`, the resize to `S` x `S` (step 3) |
| `tiling.patch_size`, `stride` | The tiles. A `patch_size` of 0 is a run that sees the whole image at once |
| `tiling.seam_margin` | How close to a tile's inner edge a view may come before it counts as cut, in pixels |
| `tiling.seam_test` | What of the view is measured against the tile's edges (step 7): `box`, its box, or `mask`, the bounds of its mask's pixels. It is the one the run's threshold was calibrated with. A recipe without the key means `box` |
| `tiling.object_span_px` | The longest object the run was trained on. When it is longer than the tile overlap (`patch_size - stride`), views cut by a seam are stitched rather than dropped. `null` when the run did not record it |
| `tiling.fragment_share` | Stitching: the share of the smaller view's pixels two views must share to be one object |
| `tiling.merge_iou` | Merging views from overlapping tiles: the box IoU above which two views of one label are one object |
| `decision.threshold` | The score a query/label pair needs to be detected: the run's own |
| `decision.min_confidence` | The results tab's confidence: an object whose score, rounded to four decimals, is below it is left out (step 12). 0 keeps every object |
| `decision.num_select` | How many query/label pairs are ranked before the threshold |
| `decision.mask_logit_threshold` | 0: a mask pixel is one whose interpolated mask logit is above it |
| `dedup.iou` | The mask IoU above which two objects of one class are one |
| `category_to_class`, `default_class` | Label column `k` is category `k + 1`, which this maps to the project's class id; a category it does not list goes to `default_class` |
| `compute.units` | Core ML: the widest set of compute units that computes the model in the precision it was exported at. `cpu_only` for a neural network, `cpu_and_gpu` for an ML program at FP32, `all` (the Neural Engine too) for an ML program at FP16. An application goes no wider |
| `compute.half_precision` | Not written by the exporter, and not read by the runtimes. Room for an application that measures on its own devices what half precision does to the counts and keeps it with the package: `photos`, `photos_changed`, `objects`, `lost`, `gained`, and `measured_with`, a label for the measurement (not a device's or a person's name). The Swift runtime decodes it as `compute.halfPrecision` |
| `capture.width`, `height` | The size of the pictures the run was trained on, when they were all one size. A run that sees the whole image stretches it to the network's square, so a frame of another shape is stretched another way |
| `capture.object_span_px`, `object_area_px` | The longest object and the median object's area in those pictures, in their pixels: the size at which the model learned its objects |
| `quality.threshold_calibrated` | Whether the run's threshold was set on its validation pictures |
| `quality.count_exact`, `count_photos` | On how many of its validation pictures the run counted the number labelled, and how many there were |
| `selfcheck.file` | `selfcheck.json`, in a package that carries self-check pictures |

A runtime should refuse a `task` it does not know, a `version` newer than the
one it was written for, a `model.format` it cannot run, and a `resize`, `pad`
or `mask_logit_threshold` other than the ones above.

`compute`, `capture`, `quality` and `selfcheck` are for the application
around the runtime (which compute units to offer, how to frame the camera,
what to show beside a count); none of the steps below reads them. Each is
there only when the run recorded what it says.

### The self-check pictures

A package exported with `selfcheck=N` carries `N` of the run's validation
pictures, spread evenly over them, as PNG files in `selfcheck/` numbered
`01.png` on (not named after the photos, whose names stay in the project), and
`selfcheck.json` with what the results tab finds in each at the recipe's
`decision.min_confidence`:

```json
{
  "what": "The results tab's answer for these pictures (PyTorch, float32 weights; ...), at the recipe's confidence. ...",
  "images": [
    {"file": "selfcheck/01.png", "width": 4608, "height": 3456, "count": 3,
     "counts_by_class": {"1": 2, "2": 1},
     "instances": [{"class_id": 1, "class_name": "screw", "conf": 0.9731, "bbox": [412, 96, 88, 91], "area": 5210}]}
  ]
}
```

The answers come from PyTorch in full precision. Another engine, half
precision, a GPU or a Neural Engine computes a little differently, and a
count is right or wrong by whole objects: running these pictures once where
the model is deployed shows whether it still counts what the tab counted.
`count` and `counts_by_class` are what to compare; `instances` are there to
see which object moved, and their scores and boxes differ in the last digits
between engines. The PNG files hold the pixels the results tab's detector
read, so a picture the project keeps as JPEG does not depend on the device's
decoder.

In Swift, `try seg.selfcheck(package: packageURL)` runs them through the
segmenter as it is configured and returns the pictures run and those that
differ; `nil` for a package that carries none.

### What the counting runtime does

For an image of `W` x `H` pixels, with `S` = `input_size`, `p` =
`patch_size`, `s` = `stride`, `Q` queries, `C` label columns and `m` =
`mask_size`:

1. **Read the image** as 8-bit RGB.
2. **Cut views.** With `p` = 0 the whole image is one view. Otherwise the
   tiles' top-left corners are at `y = 0, s, 2s, ...` and the last at
   `H - p` (one tile at 0 when `H <= p`), the same for `x`, row by row. A tile
   is the `p` x `p` square at its corner; where the image ends first, the part
   inside it is mirrored out to `p` x `p`, the edge pixel repeated
   (`a b c | c b a | a b c`).
3. **Build the network's input.** Each value is divided by `divisor` in double
   precision and the view resized to `S` x `S`, the width first, then the
   height. Each pass is an antialiased bilinear (triangle) filter whose
   positions and weights are computed in single precision, as PyTorch
   computes them: `scale = in / out`; `support = scale` and `inv = 1 / scale`
   when `scale >= 1`, otherwise 1 and 1; output `i` has the centre
   `c = scale * (i + 0.5)`, the taps `j` from `max(int(c - support + 0.5), 0)`
   up to, not including, `min(int(c + support + 0.5), in)`, and the weights
   `max(0, 1 - |(j - c + 0.5) * inv|)` divided by their sum. The taps are added
   in order in double precision and each pass's result is held in single
   precision. Then `(v - mean[ch]) / std[ch]` in double precision, cast to
   float32, NCHW.
4. **Run the network**, one view per call: the detector's scores move with
   the batch size, so the results tab runs one at a time too. The boxes are
   `(cx, cy, w, h)` of the view, from 0 to 1.
5. **Rank.** The score of query `q` and label `k` is
   `1 / (1 + exp(-logit))` in double precision. All `Q` x `C` pairs are ranked
   by score, largest first (a tie keeps the order `q * C + k`); the first
   `num_select` are kept, and of those the pairs whose score is above the
   threshold.
6. **Box and mask** of each pair. The box in the view's pixels is
   `((cx - w/2) * w_v, (cy - h/2) * h_v, (cx + w/2) * w_v, (cy + h/2) * h_v)`,
   held to the view. The mask is query `q`'s mask logits interpolated
   bilinearly to the view's size, above zero. The interpolation is single
   precision, in PyTorch's order: for each axis `scale = m / out`,
   `src = scale * (o + 0.5) - 0.5` (0 when below 0),
   `i0 = min(floor(src), m - 1)`, `i1 = i0 + 1` except on the last row or
   column, and `l = src - i0` held to [0, 1]; the value is
   `h0 * (w0 * a + w1 * b) + h1 * (w0 * c + w1 * d)` with `w1 = l_x`,
   `w0 = 1 - l_x`, `h1 = l_y`, `h0 = 1 - l_y`.
7. **Place the views** (tiles only). Each box moves to the image. A view is
   **cut by a seam** when its extent comes within `seam_margin` of an edge of
   its tile that is not the image's edge. The extent is the view's box, or,
   when `seam_test` is `mask`, the bounds of its mask's pixels inside the
   image, the right and bottom bounds one past the last pixel; a view with no
   pixel there is dropped. A cut view is dropped unless the recipe stitches
   (`object_span_px` longer than `p - s`). Each mask is pasted into the
   image, only the part inside it, and an empty one is dropped.
8. **Stitch** (when the recipe stitches). Two views of one label are one
   object when at least one of them is cut, the boxes of their masks overlap
   and they share at least `fragment_share` of the smaller one's pixels; the
   pairing is transitive. An object's mask is the union of its views, and its
   score and label are its most confident view's (the first on a tie).
9. **Merge across tiles** (tiles only). Each mask's box is the bounds of its
   pixels. Most confident first (a tie keeps the order), a view whose box IoU
   with a kept view of the same label is above `merge_iou` is dropped.
10. **Classes.** Label `k` is category `k + 1`, mapped by `category_to_class`,
    or to `default_class` when it is not listed.
11. **Duplicates.** For each class, most confident first, an object whose mask
    IoU (in pixels) with a kept object of its class is above `dedup.iou` is
    dropped.
12. **The objects**, most confident first (a tie keeps the order), leaving out
    any with an empty mask and, when `min_confidence` is above 0, any whose
    score rounded to four decimals is below it.

A run on whole images takes steps 1, 3 to 6 and 10 to 12.

### Counting: matching the results tab

- The results tab counts with rfdetr's own prediction in PyTorch. The runtime
  follows its arithmetic, except that it adds the resize's taps and computes
  the scores in double precision, so a score differs in its last digits and
  a mask pixel only where its interpolated logit is within rounding of zero.
  That is against the tab on a CPU: on an NVIDIA GPU of the Ampere generation
  or later the tab computes the network's convolutions in TF32 (ten bits of
  mantissa), and there an object scored right at a threshold, and the pixels
  at a mask's edge, can differ more.
- On a project of computer-drawn mug images, six validation images on each of two
  runs, the Python runtime with ONNX Runtime against the results tab's own
  code (rfdetr's prediction, on a CPU): every image had the same objects and
  classes, the scores agreed to 3.5e-4, and 1 mask pixel in 1.77 million (a
  run on whole images) and 1 in 1.60 million (a run on 768-pixel tiles,
  seams stitched) differed.
- The other packages against that ONNX Runtime one found the same objects on
  every image:

  | Package | Engine and device | Mask pixels differing, whole images / tiles | Seconds per image |
  |---|---|---|---|
  | ONNX Runtime | CPU (the reference) | - | 0.3 / 0.8 |
  | OpenVINO FP32 | CPU (the default) | 0 / 1 | 0.26 / 0.73 |
  | OpenVINO FP16 | CPU | 149 / 785 | 0.28 / 0.73 |
  | Core ML FP32 | CPU only (the default) | 0 / 1 | 0.5 / 1.9 |
  | Core ML FP16 | CPU only | 203 / 794 | 0.5 / 2.1 |
  | Core ML FP32 | all: CPU, GPU, Neural Engine | 3 to 4.5 % of them | 0.13 / 0.39 |

  ONNX Runtime and OpenVINO ran on a Windows workstation's CPU, Core ML on a
  MacBook Pro (Apple M1 Max). The scores agreed to 2.5e-4 at FP32 and to 0.011
  at FP16; with all of Core ML's units, which compute a neural network in half
  precision, to 0.018. The Core ML rows are the neural network form
  (`model.mlmodel`); an ML program at FP32 computes in single precision on the
  GPU too (above).
- The C# and Swift runtimes build the network's input and cut the masks to
  the Python runtime's bit; their tests hold them to it. Their objects differ
  from it only as one engine on another processor computes the network
  differently in its last bits.

## Limitations

- **Segmentation runs trained on patches only.** A segmentation run that
  predicts by resizing the whole image cannot be exported this way. (A
  counting run on whole images can.)
- **3-channel (RGB) models only.**
- **Core ML runs on Apple systems only**: the Python runtime's Core ML engine
  needs macOS. The app writes the neural network form of a Core ML package on
  every system, and an ML program on macOS and Linux only (on Windows, convert
  with `scripts/counting_mlprogram.py`, above).
- **Counting models**: FP32 and FP16 weights only, and no size filter.
- **Resizing** (`preprocess.resize`, resized copies of a project only) is
  Pillow's Lanczos filter. Another library's Lanczos filter gives slightly
  different pixels.
