// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors

using System.Text.Json;
using System.Text.Json.Serialization;

namespace SegStudio.Runtime;

/// <summary>
/// A counting model's recipe (instance segmentation, <c>"task": "instance_segmentation"</c>): everything the
/// results tab does around the RF-DETR-Seg network. docs/onnx_runtime.md is its reference.
/// </summary>
public sealed class InstanceRecipe
{
    /// <summary>The task a counting recipe names.</summary>
    public const string TaskName = "instance_segmentation";

    /// <summary>The newest counting recipe version this runtime follows.</summary>
    public const int SupportedVersion = 4;

    [JsonPropertyName("schema")] public string Schema { get; set; } = "";
    [JsonPropertyName("version")] public int Version { get; set; }
    [JsonPropertyName("task")] public string? Task { get; set; }
    [JsonPropertyName("model")] public InstanceModelSection Model { get; set; } = new();
    [JsonPropertyName("preprocess")] public InstancePreprocessSection Preprocess { get; set; } = new();
    [JsonPropertyName("tiling")] public TilingSection Tiling { get; set; } = new();
    [JsonPropertyName("decision")] public InstanceDecisionSection Decision { get; set; } = new();
    [JsonPropertyName("dedup")] public DedupSection Dedup { get; set; } = new();
    [JsonPropertyName("category_to_class")] public Dictionary<string, int> CategoryToClass { get; set; } = new();
    [JsonPropertyName("default_class")] public int DefaultClass { get; set; }
    [JsonPropertyName("classes")] public List<ClassEntry> Classes { get; set; } = new();

    /// <summary>Read and check a counting recipe file.</summary>
    public static InstanceRecipe Load(string path)
    {
        string text = File.ReadAllText(path);
        // Which kind of recipe first: a segmentation recipe's sections do not read as a counting one's.
        using (var doc = JsonDocument.Parse(text))
        {
            var root = doc.RootElement;
            if (!root.TryGetProperty("schema", out var schema) || schema.GetString() != InferenceRecipe.SchemaName)
                throw new RecipeException($"{path} is not a Seg-Studio inference recipe");
            if (!root.TryGetProperty("task", out var task) || task.GetString() != TaskName)
                throw new RecipeException($"{path} is a segmentation recipe: use Segmenter");
        }
        var recipe = JsonSerializer.Deserialize<InstanceRecipe>(text) ?? throw new RecipeException($"{path} is empty");
        recipe.Validate(path);
        return recipe;
    }

    /// <summary>Refuse a recipe this runtime cannot follow exactly.</summary>
    public void Validate(string source = "the recipe")
    {
        if (Schema != InferenceRecipe.SchemaName)
            throw new RecipeException($"{source} is not a Seg-Studio inference recipe");
        if (Task != TaskName)
            throw new RecipeException($"{source} is a segmentation recipe: use Segmenter");
        if (Version > SupportedVersion)
            throw new RecipeException($"recipe version {Version} is newer than this runtime ({SupportedVersion})");
        if (Model.Format is not ("onnx" or "openvino" or "coreml"))
            throw new RecipeException($"model format {Model.Format} is not one this runtime knows");
        if (Model.Channels != 3)
            throw new RecipeException("only 3-channel (RGB) models are supported");
        if (Model.InputSize < 1 || Model.NumQueries < 1 || Model.NumLabelColumns < 1 || Model.MaskSize < 1)
            throw new RecipeException("the recipe's model section is incomplete");
        if (Preprocess.Resize != "bilinear_antialias" || Tiling.Pad != "mirror" || Decision.MaskLogitThreshold != 0.0)
            throw new RecipeException("the recipe asks for a resize, padding or mask cut this runtime does not know");
        if (Preprocess.Mean.Length != 3 || Preprocess.Std.Length != 3)
            throw new RecipeException("the recipe's preprocess section needs three means and three deviations");
        if (Tiling.PatchSize > 0 && Tiling.Stride < 1)
            throw new RecipeException("a tiled recipe needs a stride");
        if (Tiling.SeamTest is not (null or "box" or "mask"))
            throw new RecipeException($"seam test {Tiling.SeamTest} is not one this runtime knows");
        if (!(Decision.MinConfidence >= 0.0 && Decision.MinConfidence < 1.0))
            throw new RecipeException("the recipe's min_confidence is not between 0 and 1");
    }
}

public sealed class InstanceModelSection
{
    [JsonPropertyName("file")] public string File { get; set; } = "model.onnx";
    [JsonPropertyName("format")] public string Format { get; set; } = "onnx";
    [JsonPropertyName("precision")] public string Precision { get; set; } = "fp32";
    [JsonPropertyName("input")] public string Input { get; set; } = "input";
    [JsonPropertyName("outputs")] public InstanceOutputs Outputs { get; set; } = new();
    [JsonPropertyName("channels")] public int Channels { get; set; } = 3;
    [JsonPropertyName("input_size")] public int InputSize { get; set; }
    [JsonPropertyName("num_queries")] public int NumQueries { get; set; }
    [JsonPropertyName("num_label_columns")] public int NumLabelColumns { get; set; }
    [JsonPropertyName("mask_size")] public int MaskSize { get; set; }
}

public sealed class InstanceOutputs
{
    [JsonPropertyName("boxes")] public string Boxes { get; set; } = "dets";
    [JsonPropertyName("logits")] public string Logits { get; set; } = "labels";
    [JsonPropertyName("masks")] public string Masks { get; set; } = "masks";
}

public sealed class InstancePreprocessSection
{
    [JsonPropertyName("color_order")] public string ColorOrder { get; set; } = "RGB";
    [JsonPropertyName("divisor")] public double Divisor { get; set; } = 255.0;
    [JsonPropertyName("resize")] public string Resize { get; set; } = "bilinear_antialias";
    [JsonPropertyName("mean")] public double[] Mean { get; set; } = Array.Empty<double>();
    [JsonPropertyName("std")] public double[] Std { get; set; } = Array.Empty<double>();
}

public sealed class TilingSection
{
    /// <summary>The tile's side in pixels; 0 for a run that sees the whole frame at once.</summary>
    [JsonPropertyName("patch_size")] public int PatchSize { get; set; }
    [JsonPropertyName("stride")] public int Stride { get; set; }
    [JsonPropertyName("pad")] public string Pad { get; set; } = "mirror";
    [JsonPropertyName("seam_margin")] public double SeamMargin { get; set; } = 1.0;
    /// <summary>What a view is asked with, when the question is whether a seam of its tile cut it: <c>box</c>, the
    /// network's box, or <c>mask</c>, the extent of its own mask. A recipe that names neither asks the box.</summary>
    [JsonPropertyName("seam_test")] public string? SeamTest { get; set; }
    /// <summary>The longest object the run was trained on; past the tile overlap, views cut by a seam are stitched.</summary>
    [JsonPropertyName("object_span_px")] public int? ObjectSpanPx { get; set; }
    [JsonPropertyName("fragment_share")] public double FragmentShare { get; set; } = 0.1;
    [JsonPropertyName("merge_iou")] public double MergeIou { get; set; } = 0.7;
}

public sealed class InstanceDecisionSection
{
    [JsonPropertyName("threshold")] public double Threshold { get; set; }
    /// <summary>The results tab's confidence, applied to the objects at the end; 0 keeps every object.</summary>
    [JsonPropertyName("min_confidence")] public double MinConfidence { get; set; }
    [JsonPropertyName("num_select")] public int NumSelect { get; set; } = 300;
    [JsonPropertyName("mask_logit_threshold")] public double MaskLogitThreshold { get; set; }
}

public sealed class DedupSection
{
    [JsonPropertyName("iou")] public double Iou { get; set; } = 0.7;
}
