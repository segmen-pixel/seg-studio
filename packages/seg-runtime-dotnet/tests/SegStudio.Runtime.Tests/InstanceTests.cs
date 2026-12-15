// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
//
// The C# counting runtime against the Python one (seg_sdk.runtime.InstanceSegmenter), which
// test_instance_runtime_steps holds to the app. fixtures/instance comes from fixtures/make_instance_fixtures.py:
// a small fixed detector with RF-DETR-Seg's inputs and outputs as ONNX and OpenVINO IR, recipes for the whole
// frame, tiles and seam stitching (asking the network's box whether a seam cut a view, and asking the view's own
// mask), two images (one larger than a tile, one smaller) as Pillow reads them, and the Python runtime's objects,
// network inputs and mask cuts.
using System.Text.Json;
using SegStudio.Runtime;
using SegStudio.Runtime.OpenVino;
using Xunit;

namespace SegStudio.Runtime.Tests;

public class InstanceTests
{
    private static string Fixture(string name) => Path.Combine(AppContext.BaseDirectory, "fixtures", "instance", name);

    private static readonly JsonElement Expected =
        JsonDocument.Parse(File.ReadAllText(Fixture("expected.json"))).RootElement;

    private static RgbImage Image(string name)
    {
        var size = Expected.GetProperty("size").GetProperty(name).EnumerateArray().Select(v => v.GetInt32()).ToArray();
        return new RgbImage(size[1], size[0], File.ReadAllBytes(Fixture($"{name}_rgb.bin")));
    }

    private static float[] Floats(string file)
    {
        var bytes = File.ReadAllBytes(Fixture(file));
        var values = new float[bytes.Length / 4];
        Buffer.BlockCopy(bytes, 0, values, 0, bytes.Length);
        return values;
    }

    private static readonly double[] Mean = { 0.485, 0.456, 0.406 };
    private static readonly double[] Std = { 0.229, 0.224, 0.225 };

    [Theory]
    [InlineData("scene")]
    [InlineData("small")]
    public void TheNetworkInputIsThePythonRuntimes(string image)
    {
        var ours = InstanceSteps.NetworkInput(Image(image), 64, 255.0, Mean, Std);
        Assert.Equal(Floats($"{image}_input.bin"), ours);
    }

    [Fact]
    public void TheMaskCutsAreThePythonRuntimes()
    {
        var logits = Floats("mask_logits.bin");
        foreach (var cut in Expected.GetProperty("mask_cuts").EnumerateObject())
        {
            var hw = cut.Name.Split('x').Select(int.Parse).ToArray();
            var mask = InstanceSteps.UpsampleMask(logits, 0, 16, hw[0], hw[1]);
            Assert.Equal(cut.Value.EnumerateArray().Select(v => v.GetInt32()).ToList(),
                         InstanceSteps.EncodeRle(mask, hw[1], hw[0]));
        }
    }

    private static int PixelsDiffering(List<int> rle, bool[] mask, int width, int height)
    {
        var expected = new bool[width * height];
        int p = 0;
        bool v = false;
        foreach (int run in rle)
        {
            for (int k = 0; k < run; k++, p++)
                expected[(p % height) * width + p / height] = v;
            v = !v;
        }
        return expected.Zip(mask).Count(t => t.First != t.Second);
    }

    private static void AssertSameObjects(InstancePrediction result, string key, int maxPixels, double maxScore)
    {
        var expected = Expected.GetProperty("objects").GetProperty(key).GetProperty("instances").EnumerateArray().ToList();
        Assert.Equal(expected.Count, result.Count);
        for (int i = 0; i < expected.Count; i++)
        {
            var e = expected[i];
            var got = result.Instances[i];
            Assert.Equal(e.GetProperty("class_id").GetInt32(), got.ClassId);
            Assert.Equal(e.GetProperty("class_name").GetString(), got.ClassName);
            double score = e.GetProperty("confidence").GetDouble();
            Assert.True(Math.Abs(score - got.Confidence) <= maxScore, $"{key} #{i}: score {got.Confidence} for {score}");
            var rle = e.GetProperty("rle").EnumerateArray().Select(v => v.GetInt32()).ToList();
            int differing = PixelsDiffering(rle, got.Mask, got.Width, got.Height);
            Assert.True(differing <= maxPixels, $"{key} #{i}: {differing} pixels differ");
        }
    }

    [Theory]
    [InlineData("whole", "scene")]
    [InlineData("whole", "small")]
    [InlineData("tiled", "scene")]
    [InlineData("tiled", "small")]
    [InlineData("stitched", "scene")]
    [InlineData("stitched", "small")]
    [InlineData("tiled_mask", "scene")]
    [InlineData("tiled_mask", "small")]
    [InlineData("stitched_mask", "scene")]
    [InlineData("stitched_mask", "small")]
    public void TheRuntimeFindsThePythonRuntimesObjects(string recipe, string image)
    {
        using var seg = new InstanceSegmenter(Fixture($"recipe_{recipe}.json"));
        // Everything around the network is the Python runtime's to the bit (the two tests above); the network
        // itself, run by ONNX Runtime on another processor or build, differs in its last bits.
        AssertSameObjects(seg.Predict(Image(image)), $"{recipe}/{image}", maxPixels: 2, maxScore: 1e-6);
    }

    [Fact]
    public void ARecipeNamesWhatAViewOnATilesEdgeIsAskedWith()
    {
        // A recipe made before the key names nothing, and asks the network's box.
        Assert.Null(InstanceRecipe.Load(Fixture("recipe_tiled.json")).Tiling.SeamTest);
        var byMask = InstanceRecipe.Load(Fixture("recipe_tiled_mask.json"));
        Assert.Equal("mask", byMask.Tiling.SeamTest);
        Assert.Equal(InstanceRecipe.SupportedVersion, byMask.Version);
        byMask.Tiling.SeamTest = "centre";
        Assert.Contains("seam test", Assert.Throws<RecipeException>(() => byMask.Validate()).Message);
        byMask.Tiling.SeamTest = "mask";
        byMask.Version = InstanceRecipe.SupportedVersion + 1;
        Assert.Contains("newer", Assert.Throws<RecipeException>(() => byMask.Validate()).Message);
    }

    [Fact]
    public void TheTwoSeamTestsFindDifferentObjectsInTheScene()
    {
        // Else the mask recipes above would pass with the box asked in their place.
        foreach (var recipe in new[] { "tiled", "stitched" })
        {
            var a = Expected.GetProperty("objects").GetProperty($"{recipe}/scene").GetProperty("instances").GetRawText();
            var b = Expected.GetProperty("objects").GetProperty($"{recipe}_mask/scene").GetProperty("instances").GetRawText();
            Assert.NotEqual(a, b);
        }
    }

    [Fact]
    public void AMasksBoxCanBeAskedOfTheImagesPartOfATile()
    {
        // 6 wide, 4 high: pixels at (1, 1), (4, 2) and (5, 3).
        var mask = new bool[24];
        mask[1 * 6 + 1] = mask[2 * 6 + 4] = mask[3 * 6 + 5] = true;
        Assert.Equal(new[] { 1, 1, 6, 4 }, InstanceSteps.MaskBox(mask, 6, 4));
        Assert.Equal(new[] { 1, 1, 5, 3 }, InstanceSteps.MaskBox(mask, 6, 5, 3));
        Assert.Equal(new[] { 1, 1, 2, 2 }, InstanceSteps.MaskBox(mask, 6, 4, 2));
        Assert.Null(InstanceSteps.MaskBox(mask, 6, 1, 4));
    }

    [Fact]
    public void AThresholdForOneCallLeavesTheRecipesAlone()
    {
        using var seg = new InstanceSegmenter(Fixture("recipe_whole.json"));
        var image = Image("scene");
        int all = seg.Predict(image).Count;
        int fewer = seg.Predict(image, threshold: 0.8).Count;
        Assert.True(fewer < all);
        Assert.Equal(all, seg.Predict(image).Count);
        Assert.Equal(0.4, seg.Threshold);
    }

    [Fact]
    public void TheTabsConfidenceLeavesOutObjectsOnceTheyAreMade()
    {
        // Applied as the results tab applies it: to the objects the views were stitched and merged into, at four
        // decimals. What is left is the same objects, masks and all.
        using var seg = new InstanceSegmenter(Fixture("recipe_stitched.json"));
        var image = Image("scene");
        var all = seg.Predict(image).Instances;
        Assert.True(all.Count > 1);
        double cut = Math.Round(all.Select(o => o.Confidence).OrderBy(c => c).ElementAt(all.Count / 2), 4);
        seg.MinConfidence = cut;
        var kept = seg.Predict(image).Instances;
        var want = all.Where(o => Math.Round(o.Confidence, 4, MidpointRounding.ToEven) >= cut).ToList();
        Assert.Equal(want.Count, kept.Count);
        Assert.True(kept.Count > 0 && kept.Count < all.Count);
        for (int k = 0; k < kept.Count; k++)
        {
            Assert.Equal(want[k].Confidence, kept[k].Confidence);
            Assert.Equal(want[k].Mask, kept[k].Mask);
        }
    }

    [Fact]
    public void TheRecipesAreNotMixedUp()
    {
        var semantic = Path.Combine(AppContext.BaseDirectory, "fixtures", "inference_recipe.json");
        Assert.Contains("Segmenter", Assert.Throws<RecipeException>(() => new InstanceSegmenter(semantic)).Message);
        Assert.Contains("InstanceSegmenter", Assert.Throws<RecipeException>(() => new Segmenter(Fixture("recipe_whole.json"))).Message);
    }

    [OpenVinoFact]
    public void OpenVinoFindsTheOnnxRuntimeObjects()
    {
        foreach (var recipe in new[] { "whole", "tiled", "stitched", "tiled_mask", "stitched_mask" })
            foreach (var image in new[] { "scene", "small" })
            {
                using var seg = OpenVinoInstanceSegmenter.Open(Fixture($"recipe_{recipe}_openvino.json"));
                // Another engine computes the network to about 1e-6: the same objects, a pixel may move.
                AssertSameObjects(seg.Predict(Image(image)), $"{recipe}/{image}", maxPixels: 3, maxScore: 1e-5);
            }
    }
}
