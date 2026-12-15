// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
using System.Text.Json;
using System.Text.Json.Serialization;

namespace SegStudio.Runtime;

/// <summary>
/// The inference recipe Seg-Studio exports beside the network (inference_recipe.json): every number the
/// results tab applies around it. docs/onnx_runtime.md is its reference.
/// </summary>
public sealed class InferenceRecipe
{
    /// <summary>The schema name every recipe carries.</summary>
    public const string SchemaName = "seg-studio/inference-recipe";

    /// <summary>
    /// The newest recipe version this runtime follows. Version 2 added <c>decision.threshold_rule</c>; a
    /// version 1 recipe names no rule and is decided under <c>argmax_cut</c>, as it always was.
    /// </summary>
    public const int SupportedVersion = 2;

    [JsonPropertyName("schema")] public string Schema { get; set; } = "";
    [JsonPropertyName("version")] public int Version { get; set; }
    /// <summary>Absent for a segmentation recipe; <c>instance_segmentation</c> for a counting model's (<see cref="InstanceRecipe"/>).</summary>
    [JsonPropertyName("task")] public string? Task { get; set; }
    [JsonPropertyName("model")] public ModelSection Model { get; set; } = new();
    [JsonPropertyName("preprocess")] public PreprocessSection Preprocess { get; set; } = new();
    [JsonPropertyName("sliding_window")] public SlidingWindowSection SlidingWindow { get; set; } = new();
    [JsonPropertyName("decision")] public DecisionSection Decision { get; set; } = new();
    [JsonPropertyName("upsample")] public string Upsample { get; set; } = "nearest";
    [JsonPropertyName("postprocess")] public PostprocessSection Postprocess { get; set; } = new();
    [JsonPropertyName("classes")] public List<ClassEntry> Classes { get; set; } = new();

    /// <summary>Read and check a recipe file.</summary>
    public static InferenceRecipe Load(string path)
    {
        string text = File.ReadAllText(path);
        // A counting model's recipe has sections of another shape: say what it is before reading it as this one.
        using (var doc = JsonDocument.Parse(text))
            if (doc.RootElement.TryGetProperty("task", out var task) && task.GetString() == InstanceRecipe.TaskName)
                throw new RecipeException($"{path} is a counting model's recipe: use InstanceSegmenter");
        var recipe = JsonSerializer.Deserialize<InferenceRecipe>(text) ?? throw new RecipeException($"{path} is empty");
        recipe.Validate(path);
        return recipe;
    }

    /// <summary>Refuse a recipe this runtime cannot follow exactly.</summary>
    public void Validate(string source = "the recipe")
    {
        if (Schema != SchemaName)
            throw new RecipeException($"{source} is not a Seg-Studio inference recipe");
        if (Task == InstanceRecipe.TaskName)
            throw new RecipeException($"{source} is a counting model's recipe: use InstanceSegmenter");
        if (Version > SupportedVersion)
            throw new RecipeException($"recipe version {Version} is newer than this runtime ({SupportedVersion})");
        if (Model.Format is not ("onnx" or "openvino" or "coreml"))
            throw new RecipeException($"model format {Model.Format} is not one this runtime knows");
        if (Model.Channels != 3)
            throw new RecipeException("only 3-channel (RGB) models are supported");
        if (Model.NumClasses < 1 || Model.OutputStride < 1)
            throw new RecipeException("the recipe's model section is incomplete");
        if (Preprocess.Mean.Length != 3 || Preprocess.Std.Length != 3)
            throw new RecipeException("the recipe's preprocess section needs three means and three deviations");
        if (SlidingWindow.Pad != "reflect" || SlidingWindow.Blend != "gaussian" || Upsample != "nearest")
            throw new RecipeException("the recipe asks for a padding, blend or upsample this runtime does not know");
        if (SlidingWindow.PatchSize % Model.OutputStride != 0 || SlidingWindow.Stride % Model.OutputStride != 0)
            throw new RecipeException("the patch size and stride must be multiples of the output stride");
        if (Preprocess.Resize is { } r && r.Filter != "lanczos")
            throw new RecipeException($"resize filter {r.Filter} is not supported");
        if (Decision.ThresholdRule is not (null or "argmax_cut" or "fg_prob"))
            throw new RecipeException($"threshold rule {Decision.ThresholdRule} is not one this runtime knows");
    }
}

public sealed class ModelSection
{
    [JsonPropertyName("file")] public string File { get; set; } = "model.onnx";
    [JsonPropertyName("format")] public string Format { get; set; } = "onnx";
    [JsonPropertyName("precision")] public string Precision { get; set; } = "fp32";
    [JsonPropertyName("input")] public string Input { get; set; } = "input";
    [JsonPropertyName("output")] public string Output { get; set; } = "logits";
    [JsonPropertyName("layout")] public string Layout { get; set; } = "NCHW";
    [JsonPropertyName("channels")] public int Channels { get; set; } = 3;
    [JsonPropertyName("num_classes")] public int NumClasses { get; set; }
    [JsonPropertyName("output_stride")] public int OutputStride { get; set; }
}

public sealed class PreprocessSection
{
    [JsonPropertyName("color_order")] public string ColorOrder { get; set; } = "RGB";
    [JsonPropertyName("scale")] public double Scale { get; set; } = 1.0 / 255.0;
    // Read as double and narrowed where used, as the Python runtime narrows a JSON number.
    [JsonPropertyName("mean")] public double[] Mean { get; set; } = Array.Empty<double>();
    [JsonPropertyName("std")] public double[] Std { get; set; } = Array.Empty<double>();
    [JsonPropertyName("resize")] public ResizeSection? Resize { get; set; }
}

public sealed class ResizeSection
{
    [JsonPropertyName("width")] public int Width { get; set; }
    [JsonPropertyName("height")] public int Height { get; set; }
    [JsonPropertyName("filter")] public string Filter { get; set; } = "lanczos";
}

public sealed class SlidingWindowSection
{
    [JsonPropertyName("patch_size")] public int PatchSize { get; set; }
    [JsonPropertyName("stride")] public int Stride { get; set; }
    [JsonPropertyName("margin")] public int Margin { get; set; }
    [JsonPropertyName("pad")] public string Pad { get; set; } = "reflect";
    [JsonPropertyName("blend")] public string Blend { get; set; } = "gaussian";
    [JsonPropertyName("blend_sigma")] public double BlendSigma { get; set; }
}

public sealed class DecisionSection
{
    [JsonPropertyName("inactive_classes")] public int[] InactiveClasses { get; set; } = Array.Empty<int>();
    [JsonPropertyName("inactive_logit")] public double InactiveLogit { get; set; } = -1e9;
    [JsonPropertyName("background_class")] public int BackgroundClass { get; set; }
    [JsonPropertyName("threshold")] public double? Threshold { get; set; }

    /// <summary>
    /// How the threshold decides (<see cref="Steps.Decide"/>): <c>argmax_cut</c>, or <c>fg_prob</c>. A recipe
    /// that names none -- every version 1 recipe -- is decided under <c>argmax_cut</c>.
    /// </summary>
    [JsonPropertyName("threshold_rule")] public string? ThresholdRule { get; set; }
}

public sealed class PostprocessSection
{
    [JsonPropertyName("min_area")] public int MinArea { get; set; }
    [JsonPropertyName("max_area")] public int MaxArea { get; set; }
    [JsonPropertyName("connectivity")] public int Connectivity { get; set; } = 4;
}

public sealed class ClassEntry
{
    [JsonPropertyName("id")] public int Id { get; set; }
    [JsonPropertyName("name")] public string Name { get; set; } = "";
    [JsonPropertyName("color")] public int[] Color { get; set; } = new[] { 0, 0, 0 };
}

/// <summary>The recipe cannot be followed by this runtime.</summary>
public sealed class RecipeException : Exception
{
    public RecipeException(string message) : base(message) { }
}
