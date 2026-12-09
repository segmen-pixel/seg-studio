// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
using Microsoft.ML.OnnxRuntime;

namespace SegStudio.Runtime;

/// <summary>
/// An exported Seg-Studio model and its recipe, ready to predict: the results tab's mask for an image.
/// Follows docs/onnx_runtime.md step for step, as the Python runtime (seg_sdk.runtime) does; the engine
/// that runs the network is an <see cref="IPatchNetwork"/>.
/// </summary>
/// <example>
/// <code>
/// using var seg = new Segmenter("my_model");          // the unzipped package folder
/// var result = seg.Predict(image);                     // an RgbImage
/// byte[] mask = result.Mask;                           // class id per pixel, the image's size
/// </code>
/// </example>
public sealed class Segmenter : IDisposable
{
    private readonly IPatchNetwork _network;
    private readonly bool[] _suppress;
    private readonly float[] _weight;
    private readonly int _classes, _os, _patch, _stride, _margin, _patchOut;

    /// <summary>The recipe this model was exported with.</summary>
    public InferenceRecipe Recipe { get; }

    /// <summary>Patches per call to the engine. It changes speed and memory, not the mask.</summary>
    public int BatchSize { get; set; } = 16;

    /// <summary>An ONNX Runtime package.</summary>
    /// <param name="package">The package folder, or the path of its inference_recipe.json.</param>
    /// <param name="options">Session options, for example with a CUDA or DirectML execution provider.</param>
    public Segmenter(string package, SessionOptions? options = null)
        : this(package, (modelPath, recipe) => recipe.Model.Format switch
        {
            "onnx" => new OnnxNetwork(modelPath, recipe.Model.Output, options),
            "openvino" => throw new RecipeException(
                "this is an OpenVINO package: open it with OpenVinoSegmenter.Open (SegStudio.Runtime.OpenVino)"),
            "coreml" => throw new RecipeException(
                "this is a Core ML package: run it with the Swift runtime (packages/seg-runtime-swift)"),
            var other => throw new RecipeException($"model format {other} is not one this runtime knows"),
        })
    {
    }

    /// <summary>A package whose network another engine runs.</summary>
    /// <param name="package">The package folder, or the path of its inference_recipe.json.</param>
    /// <param name="openNetwork">Opens the network: the model file's path and the recipe in, the engine out.</param>
    public Segmenter(string package, Func<string, InferenceRecipe, IPatchNetwork> openNetwork)
    {
        string recipePath = Directory.Exists(package) ? Path.Combine(package, "inference_recipe.json") : package;
        Recipe = InferenceRecipe.Load(recipePath);
        string modelPath = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(recipePath))!, Recipe.Model.File);
        _network = openNetwork(modelPath, Recipe);

        _classes = Recipe.Model.NumClasses;
        _os = Recipe.Model.OutputStride;
        _patch = Recipe.SlidingWindow.PatchSize;
        _stride = Recipe.SlidingWindow.Stride;
        _margin = Recipe.SlidingWindow.Margin;
        _patchOut = _patch / _os;
        _weight = Steps.GaussianWeight(_patchOut, Recipe.SlidingWindow.BlendSigma);
        _suppress = new bool[_classes];
        foreach (int c in Recipe.Decision.InactiveClasses)
            if (c >= 0 && c < _classes) _suppress[c] = true;
    }

    /// <summary>The results tab's mask for one image, at the size it came in at.</summary>
    public Prediction Predict(RgbImage image)
    {
        var rgb = Recipe.Preprocess.Resize is { } r ? PillowLanczos.Resize(image, r.Width, r.Height) : image;
        float[] probs = Probabilities(rgb, out int ph, out int pw);
        byte[] small = Steps.Decide(probs, _classes, ph, pw, Recipe.Decision.Threshold, Recipe.Decision.BackgroundClass,
                                    Recipe.Decision.ThresholdRule);
        byte[] mask = Steps.NearestResize(small, pw, ph, image.Width, image.Height);
        Steps.SizeFilter(mask, image.Width, image.Height, Recipe.Postprocess.MinArea, Recipe.Postprocess.MaxArea,
                         Recipe.Decision.BackgroundClass);
        return new Prediction(mask, image.Width, image.Height, probs, _classes, pw, ph, Recipe.Classes);
    }

    /// <summary>
    /// Steps 2 to 8: blended probabilities, (classes, height / output_stride, width / output_stride),
    /// class planes one after another.
    /// </summary>
    public float[] Probabilities(RgbImage rgb, out int height, out int width)
    {
        int H = rgb.Height, W = rgb.Width, p = _patch, s = _stride, m = _margin, os = _os, po = _patchOut;
        int hEff = H + 2 * m, wEff = W + 2 * m;
        int hPad = Steps.PaddedSize(hEff, p, s), wPad = Steps.PaddedSize(wEff, p, s);
        // A padded row or column back to the image's: the margin first, then the grid's own padding,
        // each mirrored about the edge of what it was added to.
        var rows = new int[hPad];
        for (int r = 0; r < hPad; r++) rows[r] = Steps.Reflect((r < hEff ? r : Steps.Reflect(r, hEff)) - m, H);
        var cols = new int[wPad];
        for (int c = 0; c < wPad; c++) cols[c] = Steps.Reflect((c < wEff ? c : Steps.Reflect(c, wEff)) - m, W);

        var positions = new List<(int y, int x)>();
        for (int y = 0; y <= hPad - p; y += s)
            for (int x = 0; x <= wPad - p; x += s)
                positions.Add((y, x));

        int outH = hPad / os, outW = wPad / os, plane = outH * outW;
        var accum = new float[_classes * plane];
        var count = new float[plane];
        float scale = (float)Recipe.Preprocess.Scale;
        float[] mean = Recipe.Preprocess.Mean.Select(v => (float)v).ToArray();
        float[] std = Recipe.Preprocess.Std.Select(v => (float)v).ToArray();
        float inactive = (float)Recipe.Decision.InactiveLogit;
        int batchMax = Math.Max(1, BatchSize), patchPixels = p * p, outPixels = po * po;
        var exp = new float[_classes];

        for (int start = 0; start < positions.Count; start += batchMax)
        {
            int b = Math.Min(batchMax, positions.Count - start);
            var batch = new float[b * 3 * patchPixels];
            for (int j = 0; j < b; j++)
            {
                var (y0, x0) = positions[start + j];
                for (int ch = 0; ch < 3; ch++)
                {
                    int o = (j * 3 + ch) * patchPixels;
                    for (int py = 0; py < p; py++)
                    {
                        int rowBase = rows[y0 + py] * W;
                        for (int px = 0; px < p; px++)
                        {
                            float v = rgb.Data[(rowBase + cols[x0 + px]) * 3 + ch];
                            v *= scale;
                            v -= mean[ch];
                            v /= std[ch];
                            batch[o + py * p + px] = v;
                        }
                    }
                }
            }
            float[] logits = _network.Run(batch, b, p);
            if (logits.Length != b * _classes * outPixels)
                throw new RecipeException($"the model returned {logits.Length} values for {b} patches, "
                                          + $"not {b} x {_classes} x {po} x {po}");
            for (int j = 0; j < b; j++)
            {
                var (y0, x0) = positions[start + j];
                int oy = y0 / os, ox = x0 / os, lo = j * _classes * outPixels;
                for (int k = 0; k < outPixels; k++)
                {
                    float max = float.NegativeInfinity;
                    for (int c = 0; c < _classes; c++)
                    {
                        int li = lo + c * outPixels + k;
                        if (_suppress[c]) logits[li] = inactive;
                        if (logits[li] > max) max = logits[li];
                    }
                    float denom = 0f;
                    for (int c = 0; c < _classes; c++)
                    {
                        exp[c] = MathF.Exp(logits[lo + c * outPixels + k] - max);
                        denom += exp[c];
                    }
                    if (denom == 0f) denom = 1f;
                    float w = _weight[k];
                    int ai = (oy + k / po) * outW + ox + k % po;
                    for (int c = 0; c < _classes; c++)
                        accum[c * plane + ai] += exp[c] / denom * w;
                    count[ai] += w;
                }
            }
        }

        int mo = m / os;
        height = H / os;
        width = W / os;
        var probs = new float[_classes * height * width];
        for (int c = 0; c < _classes; c++)
            for (int y = 0; y < height; y++)
                for (int x = 0; x < width; x++)
                {
                    int ai = (mo + y) * outW + mo + x;
                    probs[(c * height + y) * width + x] = accum[c * plane + ai] / Math.Max(count[ai], 1e-6f);
                }
        return probs;
    }

    public void Dispose() => _network.Dispose();
}
