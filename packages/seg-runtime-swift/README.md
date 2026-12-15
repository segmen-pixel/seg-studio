# Seg-Studio Runtime for Swift (Core ML)

Run a model exported from Seg-Studio (**Export model** > **CoreML (Runtime)**)
in an iPhone, iPad or Mac app, and get the mask the results tab shows for the
same image and settings. The package's `inference_recipe.json` holds every
number the results tab applies around the network; this library follows it
step by step, as the Python runtime (`seg_sdk.runtime`) does, and Core ML runs
the network. [Running a model in your own program](../../docs/onnx_runtime.md)
describes the recipe and each step. Counting models run with
`InstanceSegmenter` ([Counting models](#counting-models)).

macOS 12 or later, iOS and iPadOS 15 or later. No dependencies beyond the
system's frameworks. Add the package to your project (**File** > **Add Package
Dependencies...** > **Add Local...**, or in `Package.swift`):

```swift
.package(path: "path/to/seg-runtime-swift"),
// and in your target: .product(name: "SegStudioRuntime", package: "seg-runtime-swift")
```

## From a file

```swift
import SegStudioRuntime

let seg = try Segmenter(package: URL(fileURLWithPath: "my_model"))   // the unzipped package folder
let result = try seg.predict(RGBImage(contentsOf: imageURL))
let mask = result.mask                                              // class id per pixel, row by row
for r in result.regions() {                                          // connected regions, with area and box
    print("\(r.className): \(r.area) px at (\(r.x), \(r.y)) \(r.width)x\(r.height)")
}
```

`Segmenter(package:)` compiles the model when it loads it. In an app, add
`model.mlmodel` to the target instead, so that Xcode compiles it, and pass the
model and the recipe:

```swift
let recipe = try InferenceRecipe.load(contentsOf: Bundle.main.url(forResource: "inference_recipe", withExtension: "json")!)
let model = try MLModel(contentsOf: Bundle.main.url(forResource: "model", withExtension: "mlmodelc")!,
                        configuration: Segmenter.cpuOnly())
let seg = try Segmenter(recipe: recipe, model: model)
```

## From memory

A camera frame (`CVPixelBuffer` in `kCVPixelFormatType_32BGRA`, as
`AVCaptureVideoDataOutput` delivers it on request), a `CGImage`, or bytes:

```swift
let result = try seg.predict(RGBImage(pixelBuffer: frame))
let fromBytes = try bytes.withUnsafeBytes {
    try RGBImage(pixels: $0, width: w, height: h, format: .bgra32, bytesPerRow: stride)
}
```

`PixelFormat` is `.rgb24`, `.bgr24`, `.rgba32`, `.bgra32`, `.argb32` or
`.gray8`. Alpha is dropped, not composited.

## Speed and the compute units

The results tab's stride is usually 64, so a 2304 x 1536 image is about 1,100
patches, each one Core ML prediction. `Segmenter.cpuOnly()`, the default, is
the configuration that matches the results tab. The GPU and the Neural Engine
are faster but compute in half precision, which moves pixels near the
threshold:

```swift
let configuration = MLModelConfiguration()
configuration.computeUnits = .all
let seg = try Segmenter(package: packageURL, configuration: configuration)
```

`batchSize` (16) is the number of patches handed to Core ML at once; it
changes speed and memory, not the mask.

## Matching the results tab

- On the CPU, Core ML computes the network to about 1e-6 of ONNX Runtime, and
  the masks agree: on two 2304 x 1536 images, no pixel differed from the
  Python runtime's ONNX Runtime mask. The tests hold the steps around the
  network to the Python runtime's.
- An image file is read as stored when it is 8-bit RGB, RGBA or grey: no
  colour management and no EXIF rotation, as the results tab reads it. Other
  images (16-bit, premultiplied alpha, indexed) are drawn into an sRGB bitmap
  and can differ; decode them yourself and pass the pixels for an exact
  match.
- A resized copy of a project (the recipe's `preprocess.resize`) is resized
  with Pillow's Lanczos filter, which `PillowLanczos` reproduces.
- A segmentation package's Core ML model takes one patch,
  `(1, 3, patch, patch)`, and returns its logits as `logits`.

## Counting models

A counting run (instance segmentation) exports a **CoreML (Runtime)** package
too, with a recipe that says `"task": "instance_segmentation"`. Open it with
`InstanceSegmenter`; `Segmenter` refuses a counting recipe, and
`InstanceSegmenter` a segmentation one.

```swift
let seg = try InstanceSegmenter(package: URL(fileURLWithPath: "my_counting_model"))
let result = try seg.predict(RGBImage(contentsOf: imageURL))
print(result.count)                                  // number of objects
print(result.countsByClass())                        // class id: count
for o in result.instances {                          // most confident first
    print("\(o.className) \(o.confidence): \(o.area) px, box \(o.boundingBox), centre \(o.centroid)")
}
```

- `o.mask` is a row-major `[Bool]` of the image's size.
- `seg.predictCropped(image)` returns the same objects, in the same order,
  with each mask kept at its object's own size: `o.mask` is then a `MaskCrop`,
  the box of the pixels set (`x`, `y`, `width`, `height`) and the `bits` inside
  it. A photo-sized mask for every object costs the photo's size each time,
  whatever the object's; on a camera frame with many objects, take this one.
  `predict` is `predictCropped` with each mask written out.
- `seg.threshold` starts at the recipe's score; `predict(image, threshold: 0.6)`
  detects at another for one call and leaves it alone. `seg.minConfidence` is the
  results tab's confidence from the recipe: an object whose score, rounded to four
  decimals, is below it is left out at the end.
- In an app, add `model.mlmodel` (or `model.mlpackage`) to the target and
  pass the compiled model with `InstanceRecipe.load(contentsOf:)` to
  `InstanceSegmenter(recipe:model:)`.
- A package may hold an ML program, `model.mlpackage`, which computes in the
  precision it was exported at wherever it runs. The recipe's
  `compute.units` names the widest compute units that keep that precision:
  `cpu_and_gpu` for one exported at FP32, `all` for one at FP16. An ML
  program loads on iOS 18 and macOS 15 or later (the recipe's
  `model.minimum_os`), later than this library needs for a neural network.
- `try seg.selfcheck(package: packageURL)` runs the package's self-check
  pictures, if it carries them, through the segmenter as it is configured,
  and returns the pictures whose count or classes are not the results
  tab's. Run it once on a device before trusting a faster compute unit there.
- The network sees one tile at a time. The CPU only (`Segmenter.cpuOnly()`) is
  the default and matches the results tab. With `.all` the GPU and the Neural
  Engine run it about four times as fast on an M1 Max, in half precision: 3 to
  4.5 % of the mask pixels then differ.

The network's input and the mask cuts are the Python runtime's to the bit, and
the tests hold the objects found to the Python runtime's.
[Counting models](../../docs/onnx_runtime.md#counting-models) describes the
recipe, each step, and how close each engine and precision comes to the
results tab.

## The sample and the tests

```bash
swift run -c release segrun my_model a.png b.png --out masks     # --all for the GPU and Neural Engine
swift test
```

The tests read `Tests/SegStudioRuntimeTests/Fixtures`, which
`Tests/SegStudioRuntimeTests/make_fixtures.py` writes from the app and the
Python runtime. Run it from the seg-studio folder with the app's environment
after changing either runtime; it runs on any system, since coremltools writes
the model everywhere.

The counting tests read `Tests/SegStudioRuntimeTests/Fixtures/instance`,
which the C# runtime's `fixtures/make_instance_fixtures.py` writes from the
Python counting runtime, together with its own.
