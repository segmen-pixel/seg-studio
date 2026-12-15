// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
//
// segrun: an exported Seg-Studio package over image files, one class-id mask PNG per image.
//
//   segrun <package folder> <image>... [--out <folder>] [--batch <patches per call>]
//          [--device <OpenVINO device>] [--openvino <OpenVINO library or its folder>]
//
// The masks are the results tab's for the same images and the settings exported with the package. An ONNX
// Runtime package runs on the CPU; an OpenVINO package on --device, the CPU when left out.
using System.Diagnostics;
using SegStudio.Runtime;
using SegStudio.Runtime.Imaging;
using SegStudio.Runtime.OpenVino;

var images = new List<string>();
string? package = null, outDir = null, device = null;
int batch = 16;
for (int i = 0; i < args.Length; i++)
{
    switch (args[i])
    {
        case "--out": outDir = args[++i]; break;
        case "--batch": batch = int.Parse(args[++i]); break;
        case "--device": device = args[++i]; break;
        case "--openvino": OpenVinoLibrary.Path = args[++i]; break;
        default:
            if (package is null) package = args[i]; else images.Add(args[i]);
            break;
    }
}
if (package is null || images.Count == 0)
{
    Console.Error.WriteLine("usage: segrun <package folder> <image>... [--out <folder>] [--batch <patches per call>] "
                            + "[--device <OpenVINO device>] [--openvino <OpenVINO library>]");
    return 2;
}
outDir ??= Directory.GetCurrentDirectory();
Directory.CreateDirectory(outDir);

string recipePath = Directory.Exists(package) ? Path.Combine(package, "inference_recipe.json") : package;
using var seg = InferenceRecipe.Load(recipePath).Model.Format == "openvino"
    ? OpenVinoSegmenter.Open(package, device ?? "CPU", batch: batch)
    : new Segmenter(package);
seg.BatchSize = batch;
foreach (var path in images)
{
    var clock = Stopwatch.StartNew();
    var result = seg.Predict(ImageFile.Load(path));
    var regions = result.Regions();
    string target = Path.Combine(outDir, Path.GetFileNameWithoutExtension(path) + ".mask.png");
    ImageFile.SaveMask(result, target);
    var perClass = regions.GroupBy(r => r.ClassName == "" ? r.ClassId.ToString() : r.ClassName)
                          .Select(g => $"{g.Key} {g.Count()}");
    Console.WriteLine($"{Path.GetFileName(path)}: {regions.Count} regions ({string.Join(", ", perClass)}), "
                      + $"{clock.ElapsedMilliseconds} ms -> {target}");
}
return 0;
