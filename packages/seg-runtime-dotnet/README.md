# Seg-Studio Runtime for .NET

Run a model exported from Seg-Studio (**Export model** > **ONNX Runtime** or
**OpenVINO**) in a C# program, and get the mask the results tab shows for the
same image and settings. The package's `inference_recipe.json` holds every
number the results tab applies around the network; this library follows it
step by step, as the Python runtime (`seg_sdk.runtime`) does.
[Running a model in your own program](../../docs/onnx_runtime.md) describes
the recipe and each step. Counting models run with `InstanceSegmenter`
([Counting models](#counting-models)).

| Project | What it is | Depends on |
|---|---|---|
| `src/SegStudio.Runtime` | The runtime: the recipes, `Segmenter`, `InstanceSegmenter`, pixel buffers | `Microsoft.ML.OnnxRuntime.Managed` (MIT) |
| `src/SegStudio.Runtime.Imaging` | Reading image files and saving masks | `SkiaSharp` (MIT) |
| `src/SegStudio.Runtime.OpenVino` | OpenVINO packages (`OpenVinoSegmenter`, `OpenVinoInstanceSegmenter`), through OpenVINO's C library | the OpenVINO runtime (Apache-2.0), no package |
| `samples/SegStudio.Runtime.Cli` | `segrun`: a package over image files, one mask PNG each | both, `Microsoft.ML.OnnxRuntime` |
| `tests/SegStudio.Runtime.Tests` | The runtime against the Python runtime's results | xUnit |

.NET 8 or later. Reference the projects from your solution:

```xml
<ProjectReference Include="path/to/seg-runtime-dotnet/src/SegStudio.Runtime/SegStudio.Runtime.csproj" />
<ProjectReference Include="path/to/seg-runtime-dotnet/src/SegStudio.Runtime.Imaging/SegStudio.Runtime.Imaging.csproj" />
<!-- the native ONNX Runtime: Microsoft.ML.OnnxRuntime (CPU) or Microsoft.ML.OnnxRuntime.Gpu (CUDA) -->
<PackageReference Include="Microsoft.ML.OnnxRuntime" Version="1.31.1" />
```

## From a file

```csharp
using SegStudio.Runtime;
using SegStudio.Runtime.Imaging;

using var seg = new Segmenter("my_model");              // the unzipped package folder
var result = seg.Predict(ImageFile.Load("part_001.png"));
byte[] mask = result.Mask;                               // class id per pixel, row by row
foreach (var r in result.Regions())                      // connected regions, with area and box
    Console.WriteLine($"{r.ClassName}: {r.Area} px at ({r.X}, {r.Y}) {r.Width}x{r.Height}");
```

## From memory

A camera frame or a bitmap another library decoded: pass the pixels, their
layout and the row stride. `SegStudio.Runtime` alone is enough for this.

```csharp
// BGRA, as most camera SDKs and Windows bitmaps hold it; stride is bytes per row (0 = packed)
var image = RgbImage.FromPixels(frameBytes, width, height, PixelFormat.Bgra32, stride);
var result = seg.Predict(image);
```

`PixelFormat` is `Rgb24`, `Bgr24`, `Rgba32`, `Bgra32` or `Gray8`. Alpha is
dropped, not composited.

## A GPU

Reference `Microsoft.ML.OnnxRuntime.Gpu` instead of `Microsoft.ML.OnnxRuntime`
and pass session options with the execution provider:

```csharp
var options = new Microsoft.ML.OnnxRuntime.SessionOptions();
options.AppendExecutionProvider_CUDA(0);
using var seg = new Segmenter("my_model", options) { BatchSize = 32 };
```

The results tab's stride is usually 64, so a 2304 x 1536 image is about 1,100
patches: over two minutes on a laptop CPU. `BatchSize` changes speed and
memory, not the mask.

## OpenVINO

For Intel CPUs, GPUs and NPUs: export **OpenVINO** from the results tab and
reference `SegStudio.Runtime.OpenVino` as well. It calls OpenVINO's own C
library, `openvino_c`, which comes with the OpenVINO runtime: the archive
from Intel (`runtime/bin/intel64/Release` on Windows) or the `openvino`
Python wheel (`openvino/libs`). Put that folder on `PATH`
(`LD_LIBRARY_PATH` on Linux), copy its libraries beside your program, or
name it:

```csharp
using SegStudio.Runtime.OpenVino;

OpenVinoLibrary.Path = @"C:\openvino\runtime\bin\intel64\Release";   // only when it is not found otherwise
using var seg = OpenVinoSegmenter.Open("my_model", device: "CPU");     // "GPU", "NPU", "AUTO"...
var result = seg.Predict(ImageFile.Load("part_001.png"));
```

- The CPU and GPU are asked for single-precision arithmetic
  (`INFERENCE_PRECISION_HINT=f32`), the results tab's. Pass `properties`
  (at most four) to choose otherwise; an empty one keeps the device's
  default, which on some processors is half precision and moves pixels at
  the threshold.
- The model is compiled for a fixed batch (`batch`, 8 by default), which an
  NPU requires. A short last batch is padded; it changes nothing.
- One `Segmenter` holds one inference request: use one per thread.
- OpenVINO 2024.0 or later. `OpenVinoLibrary.Version` names the one loaded.

## Counting models

A counting run (instance segmentation) exports **ONNX Runtime** and
**OpenVINO** packages too, with a recipe that says
`"task": "instance_segmentation"`. Open one with `InstanceSegmenter`;
`Segmenter` refuses a counting recipe, and `InstanceSegmenter` a segmentation
one.

```csharp
using var seg = new InstanceSegmenter("my_counting_model");     // the unzipped package folder
var result = seg.Predict(ImageFile.Load("tray_001.png"));
Console.WriteLine(result.Count);                                // number of objects
foreach (var (classId, n) in result.CountsByClass())            // class id -> count
    Console.WriteLine($"{classId}: {n}");
foreach (var o in result.Instances)                             // most confident first
    Console.WriteLine($"{o.ClassName} {o.Confidence:F3}: {o.Area} px, box {o.BoundingBox}, centre {o.Centroid}");
```

- `o.Mask` is a `bool[]` of `o.Width * o.Height`, the image's size, row by row.
- `seg.Threshold` starts at the recipe's score; `seg.Predict(image, threshold: 0.6)`
  detects at another for one call and leaves it alone. `seg.MinConfidence` is the
  results tab's confidence from the recipe: an object whose score, rounded to four
  decimals, is below it is left out at the end.
- The network sees one tile at a time. For a GPU, pass session options as for
  `Segmenter`: `new InstanceSegmenter("my_counting_model", options)`.
- An OpenVINO package opens with
  `OpenVinoInstanceSegmenter.Open("my_counting_model_openvino", device: "CPU")`,
  with the same single-precision default and `properties` as
  `OpenVinoSegmenter`. It holds one inference request: use one per thread.

The network's input and the mask cuts are the Python runtime's to the bit, and
the tests hold the objects found to the Python runtime's.
[Counting models](../../docs/onnx_runtime.md#counting-models) describes the
recipe, each step, and how close each engine and precision comes to the
results tab.

## Matching the results tab

- On the same execution provider, this runtime and the Python one give the
  same mask to the pixel: on two 2304 x 1536 images (CPU, macOS) no pixel
  differed, with ONNX Runtime and with OpenVINO. The tests hold the
  arithmetic to the Python runtime's.
- A PNG decodes to the bytes the results tab reads: no colour management, no
  EXIF rotation. A JPEG decoder can differ from Pillow's by a level in a few
  pixels; for an exact match, decode it the way the app does and pass the
  pixels with `RgbImage.FromPixels`.
- A resized copy of a project (the recipe's `preprocess.resize`) is resized
  with Pillow's Lanczos filter, which `PillowLanczos` reproduces.
- On Linux, add `SkiaSharp.NativeAssets.Linux` for the image files.

## The sample and the tests

```bash
dotnet run -c Release --project samples/SegStudio.Runtime.Cli -- my_model a.png b.png --out masks
dotnet run -c Release --project samples/SegStudio.Runtime.Cli -- my_model_openvino a.png --device GPU
dotnet test tests/SegStudio.Runtime.Tests
```

The tests read `tests/SegStudio.Runtime.Tests/fixtures`, which
`fixtures/make_fixtures.py` writes from the Python runtime. Run it from the
seg-studio folder with the app's environment, with `openvino` installed,
after changing either runtime. The OpenVINO tests run when the OpenVINO
runtime loads: set `OPENVINO_LIB` to its folder (or the C library), or they
are skipped.

The counting tests read `fixtures/instance`, which
`fixtures/make_instance_fixtures.py` writes from the Python counting runtime,
with the Swift runtime's `Fixtures/instance`. It needs `torch`, `onnx`,
`openvino` and `coremltools` in the app's environment.
