// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors

using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace SegStudio.Runtime;

/// <summary>
/// A counting model's network (RF-DETR-Seg), run by one engine: one view in, its boxes, class logits and mask
/// logits out. Everything around it is the recipe's, which <see cref="InstanceSegmenter"/> follows.
/// </summary>
public interface IInstanceNetwork : IDisposable
{
    /// <summary>Run one (1, 3, S, S) view.</summary>
    /// <returns>
    /// Boxes (queries x 4: cx, cy, w, h of the view, 0 to 1), class logits (queries x label columns) and mask
    /// logits (queries x mask size x mask size), each laid out row by row.
    /// </returns>
    (float[] Boxes, float[] Logits, float[] Masks) Run(float[] input);
}

/// <summary>A counting package's ONNX network (model.onnx), on the execution provider the session options name.</summary>
public sealed class OnnxInstanceNetwork : IInstanceNetwork
{
    private readonly InferenceSession _session;
    private readonly string _input;
    private readonly string[] _outputs;
    private readonly long[] _shape;

    public OnnxInstanceNetwork(string modelPath, InstanceRecipe recipe, SessionOptions? options = null)
    {
        _session = options is null ? new InferenceSession(modelPath) : new InferenceSession(modelPath, options);
        _input = _session.InputMetadata.ContainsKey(recipe.Model.Input) ? recipe.Model.Input : _session.InputMetadata.Keys.First();
        var o = recipe.Model.Outputs;
        _outputs = new[] { o.Boxes, o.Logits, o.Masks };
        foreach (var name in _outputs)
            if (!_session.OutputMetadata.ContainsKey(name))
                throw new RecipeException($"the model has no output {name}");
        int s = recipe.Model.InputSize;
        _shape = new long[] { 1, 3, s, s };
    }

    public (float[] Boxes, float[] Logits, float[] Masks) Run(float[] input)
    {
        using var value = OrtValue.CreateTensorValueFromMemory(input, _shape);
        using var runOptions = new RunOptions();
        using var outputs = _session.Run(runOptions, new[] { _input }, new[] { value }, _outputs);
        float[] Read(int i) => outputs[i].GetTensorTypeAndShape().ElementDataType == TensorElementType.Float16
            ? outputs[i].GetTensorDataAsSpan<Float16>().ToArray().Select(v => (float)v).ToArray()
            : outputs[i].GetTensorDataAsSpan<float>().ToArray();
        return (Read(0), Read(1), Read(2));
    }

    public void Dispose() => _session.Dispose();
}

/// <summary>One object found in an image.</summary>
public sealed class Instance
{
    internal Instance(int classId, string className, double confidence, bool[] mask, int width, int height)
    {
        ClassId = classId;
        ClassName = className;
        Confidence = confidence;
        Mask = mask;
        Width = width;
        Height = height;
    }

    /// <summary>The project's class id.</summary>
    public int ClassId { get; }
    public string ClassName { get; }
    /// <summary>The detector's score for this object, between 0 and 1.</summary>
    public double Confidence { get; }
    /// <summary>Row-major, <see cref="Width"/> x <see cref="Height"/>: the image's size.</summary>
    public bool[] Mask { get; }
    public int Width { get; }
    public int Height { get; }

    public int Area => Mask.Count(v => v);

    /// <summary>(x, y, width, height) of the mask's pixels.</summary>
    public (int X, int Y, int Width, int Height) BoundingBox
    {
        get
        {
            var b = InstanceSteps.MaskBox(Mask, Width, Height)!;
            return (b[0], b[1], b[2] - b[0], b[3] - b[1]);
        }
    }

    /// <summary>The mean of the mask's pixels: the area centroid, not the box centre.</summary>
    public (double X, double Y) Centroid
    {
        get
        {
            double sx = 0, sy = 0;
            long n = 0;
            for (int r = 0; r < Height; r++)
                for (int c = 0; c < Width; c++)
                    if (Mask[r * Width + c])
                    {
                        sx += c;
                        sy += r;
                        n++;
                    }
            return (sx / n, sy / n);
        }
    }
}

/// <summary>One image's objects, most confident first.</summary>
public sealed class InstancePrediction
{
    internal InstancePrediction(List<Instance> instances) => Instances = instances;

    public IReadOnlyList<Instance> Instances { get; }
    public int Count => Instances.Count;

    public IReadOnlyDictionary<int, int> CountsByClass() =>
        Instances.GroupBy(i => i.ClassId).ToDictionary(g => g.Key, g => g.Count());
}

/// <summary>
/// An exported counting model and its recipe, ready to predict: the results tab's objects for an image.
/// Follows docs/onnx_runtime.md step for step, as the Python runtime (seg_sdk.runtime.InstanceSegmenter) does.
/// </summary>
/// <example>
/// <code>
/// using var seg = new InstanceSegmenter("my_counting_model");   // the unzipped package folder
/// var result = seg.Predict(image);                              // an RgbImage
/// Console.WriteLine(result.Count);
/// </code>
/// </example>
public sealed class InstanceSegmenter : IDisposable
{
    private readonly IInstanceNetwork _network;
    private readonly int _size, _queries, _columns, _maskSize, _patch, _stride;
    private readonly bool _stitch;
    private readonly Dictionary<int, int> _classOf;
    private readonly Dictionary<int, string> _names;

    /// <summary>The recipe this model was exported with.</summary>
    public InstanceRecipe Recipe { get; }

    /// <summary>The score a detection needs, between 0 and 1: the recipe's (the run's own) unless set.</summary>
    public double Threshold { get; set; }

    /// <summary>The results tab's confidence: once the objects are made, any whose score, rounded to four decimals,
    /// is below it is left out, as the tab leaves it out. The recipe's unless set; 0 keeps every object.</summary>
    public double MinConfidence { get; set; }

    /// <summary>An ONNX Runtime package.</summary>
    /// <param name="package">The package folder, or the path of its inference_recipe.json.</param>
    /// <param name="options">Session options, for example with a CUDA or DirectML execution provider.</param>
    public InstanceSegmenter(string package, SessionOptions? options = null)
        : this(package, (modelPath, recipe) => recipe.Model.Format switch
        {
            "onnx" => new OnnxInstanceNetwork(modelPath, recipe, options),
            "openvino" => throw new RecipeException(
                "this is an OpenVINO package: open it with OpenVinoInstanceSegmenter.Open (SegStudio.Runtime.OpenVino)"),
            "coreml" => throw new RecipeException(
                "this is a Core ML package: run it with the Swift runtime (packages/seg-runtime-swift)"),
            var other => throw new RecipeException($"model format {other} is not one this runtime knows"),
        })
    {
    }

    /// <summary>A package whose network another engine runs.</summary>
    /// <param name="package">The package folder, or the path of its inference_recipe.json.</param>
    /// <param name="openNetwork">Opens the network: the model file's path and the recipe in, the engine out.</param>
    public InstanceSegmenter(string package, Func<string, InstanceRecipe, IInstanceNetwork> openNetwork)
    {
        string recipePath = Directory.Exists(package) ? Path.Combine(package, "inference_recipe.json") : package;
        Recipe = InstanceRecipe.Load(recipePath);
        string modelPath = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(recipePath))!, Recipe.Model.File);
        _size = Recipe.Model.InputSize;
        _queries = Recipe.Model.NumQueries;
        _columns = Recipe.Model.NumLabelColumns;
        _maskSize = Recipe.Model.MaskSize;
        _patch = Recipe.Tiling.PatchSize;
        _stride = Recipe.Tiling.Stride;
        _stitch = _patch > 0 && Recipe.Tiling.ObjectSpanPx is { } span && span > _patch - _stride;
        _classOf = Recipe.CategoryToClass.ToDictionary(kv => int.Parse(kv.Key), kv => kv.Value);
        _names = Recipe.Classes.ToDictionary(c => c.Id, c => c.Name);
        Threshold = Recipe.Decision.Threshold;
        MinConfidence = Recipe.Decision.MinConfidence;
        _network = openNetwork(modelPath, Recipe);
    }

    /// <summary>One view through the network: masks at the view's size, scores, label columns and boxes, most confident pair first.</summary>
    public (List<bool[]> Masks, List<double> Scores, List<int> Labels, List<double[]> Boxes) Detect(RgbImage view, double threshold)
    {
        int h = view.Height, w = view.Width;
        var input = InstanceSteps.NetworkInput(view, _size, Recipe.Preprocess.Divisor, Recipe.Preprocess.Mean, Recipe.Preprocess.Std);
        var (boxes, logits, maskLogits) = _network.Run(input);
        int pairs = _queries * _columns, planeSize = _maskSize * _maskSize;
        if (logits.Length != pairs || boxes.Length != _queries * 4 || maskLogits.Length != _queries * planeSize)
            throw new RecipeException("the model's outputs are not the sizes its recipe gives");
        var scores = new double[pairs];
        for (int i = 0; i < pairs; i++) scores[i] = InstanceSteps.Sigmoid(logits[i]);
        var order = InstanceSteps.StableDescending(scores);
        int take = Math.Min(Recipe.Decision.NumSelect, pairs);
        var masks = new List<bool[]>();
        var confs = new List<double>();
        var labels = new List<int>();
        var rects = new List<double[]>();
        for (int n = 0; n < take; n++)
        {
            int flat = order[n];
            double score = scores[flat];
            if (!(score > threshold)) continue;
            int query = flat / _columns, label = flat % _columns;
            double cx = boxes[query * 4], cy = boxes[query * 4 + 1], bw = boxes[query * 4 + 2], bh = boxes[query * 4 + 3];
            var rect = new[] { (cx - 0.5 * bw) * w, (cy - 0.5 * bh) * h, (cx + 0.5 * bw) * w, (cy + 0.5 * bh) * h };
            rect[0] = Math.Min(Math.Max(rect[0], 0.0), w);
            rect[1] = Math.Min(Math.Max(rect[1], 0.0), h);
            rect[2] = Math.Min(Math.Max(rect[2], 0.0), w);
            rect[3] = Math.Min(Math.Max(rect[3], 0.0), h);
            masks.Add(InstanceSteps.UpsampleMask(maskLogits, query * planeSize, _maskSize, h, w));
            confs.Add(score);
            labels.Add(label);
            rects.Add(rect);
        }
        return (masks, confs, labels, rects);
    }

    private (List<bool[]> Masks, List<double> Scores, List<int> Labels) Tiled(RgbImage image, double threshold)
    {
        int H = image.Height, W = image.Width, p = _patch;
        double seam = Recipe.Tiling.SeamMargin;
        bool byMask = Recipe.Tiling.SeamTest == "mask";
        var masks = new List<bool[]>();
        var confs = new List<double>();
        var labels = new List<int>();
        var clipped = new List<bool>();
        foreach (int y in InstanceSteps.TileStarts(H, p, _stride))
            foreach (int x in InstanceSteps.TileStarts(W, p, _stride))
            {
                var view = InstanceSteps.View(image, x, y, p);
                var (tileMasks, tileConfs, tileLabels, rects) = Detect(view, threshold);
                for (int i = 0; i < tileMasks.Count; i++)
                {
                    double[] rect = rects[i];
                    if (byMask)
                    {
                        // The extent of the mask's own pixels, of which only the image's count.
                        var own = InstanceSteps.MaskBox(tileMasks[i], p, Math.Min(p, W - x), Math.Min(p, H - y));
                        if (own is null) continue;
                        rect = new double[] { own[0], own[1], own[2], own[3] };
                    }
                    double x0 = rect[0] + x, y0 = rect[1] + y, x1 = rect[2] + x, y1 = rect[3] + y;
                    bool cut = (x > 0 && x0 <= x + seam) || (y > 0 && y0 <= y + seam)
                               || (x + p < W && x1 >= x + p - seam) || (y + p < H && y1 >= y + p - seam);
                    if (cut && !_stitch) continue;
                    var full = new bool[H * W];
                    bool any = false;
                    int rows = Math.Min(p, H - y), cols = Math.Min(p, W - x);
                    for (int r = 0; r < rows; r++)
                        for (int c = 0; c < cols; c++)
                            if (tileMasks[i][r * p + c])
                            {
                                full[(y + r) * W + x + c] = true;
                                any = true;
                            }
                    if (!any) continue;
                    masks.Add(full);
                    confs.Add(tileConfs[i]);
                    labels.Add(tileLabels[i]);
                    clipped.Add(cut);
                }
            }
        if (_stitch && masks.Count > 0)
        {
            var mergedMasks = new List<bool[]>();
            var mergedConfs = new List<double>();
            var mergedLabels = new List<int>();
            foreach (var group in InstanceSteps.MergeFragments(masks, labels, clipped, Recipe.Tiling.FragmentShare, W, H))
            {
                var union = (bool[])masks[group[0]].Clone();
                foreach (int i in group.Skip(1))
                    for (int k = 0; k < union.Length; k++) union[k] |= masks[i][k];
                int best = group[0];
                foreach (int i in group.Skip(1))
                    if (confs[i] > confs[best]) best = i;
                mergedMasks.Add(union);
                mergedConfs.Add(confs[best]);
                mergedLabels.Add(labels[best]);
            }
            (masks, confs, labels) = (mergedMasks, mergedConfs, mergedLabels);
        }
        var boxes = masks.Select(m => InstanceSteps.MaskBox(m, W, H)!.Select(v => (double)v).ToArray()).ToList();
        var keep = InstanceSteps.MergeByBox(boxes, confs, labels, Recipe.Tiling.MergeIou);
        return (keep.Select(i => masks[i]).ToList(), keep.Select(i => confs[i]).ToList(), keep.Select(i => labels[i]).ToList());
    }

    /// <summary>The results tab's objects for one image, most confident first.</summary>
    /// <param name="image">The image.</param>
    /// <param name="threshold">The score an object needs for this call; <see cref="Threshold"/> when left out.</param>
    public InstancePrediction Predict(RgbImage image, double? threshold = null)
    {
        double thr = threshold ?? Threshold;
        if (!(thr > 0.0 && thr < 1.0)) throw new ArgumentOutOfRangeException(nameof(threshold), "a threshold is between 0 and 1");
        List<bool[]> masks;
        List<double> confs;
        List<int> labels;
        if (_patch > 0)
            (masks, confs, labels) = Tiled(image, thr);
        else
        {
            var d = Detect(image, thr);
            (masks, confs, labels) = (d.Masks, d.Scores, d.Labels);
        }
        var classes = labels.Select(l => _classOf.TryGetValue(l + 1, out int c) && c != 0 ? c : Recipe.DefaultClass).ToList();
        var kept = InstanceSteps.DedupByMask(masks, confs, classes, Recipe.Dedup.Iou);
        var ordered = InstanceSteps.StableDescending(kept.Select(i => confs[i]).ToArray()).Select(k => kept[k]);
        var instances = new List<Instance>();
        foreach (int i in ordered)
        {
            if (!masks[i].Any(v => v)) continue;
            if (MinConfidence > 0 && Math.Round(confs[i], 4, MidpointRounding.ToEven) < MinConfidence) continue;
            int cid = classes[i];
            instances.Add(new Instance(cid, _names.TryGetValue(cid, out var name) ? name : $"class{cid}", confs[i], masks[i],
                                       image.Width, image.Height));
        }
        return new InstancePrediction(instances);
    }

    public void Dispose() => _network.Dispose();
}
