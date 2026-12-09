// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
//
// The C# runtime against the Python one, which test_runtime_parity holds to the app. The fixtures come from
// fixtures/make_fixtures.py: a small random network and its recipe (a suppressed class, a threshold that bites,
// a size filter that removes something), an odd-sized image and the Python runtime's result for it, OpenCV's
// nearest resize and Pillow's Lanczos resize on a few sizes. OpenVinoTests runs the same network as OpenVINO IR.
using System.Text.Json;
using SegStudio.Runtime;
using SegStudio.Runtime.Imaging;
using Xunit;

namespace SegStudio.Runtime.Tests;

public class RuntimeTests
{
    private static string Fixture(string name) => Path.Combine(AppContext.BaseDirectory, "fixtures", name);

    private static byte[] MaskOf(string name)
    {
        var img = ImageFile.Load(Fixture(name));
        var mask = new byte[img.Width * img.Height];
        for (int i = 0; i < mask.Length; i++) mask[i] = img.Data[i * 3];
        return mask;
    }

    [Fact]
    public void TheRuntimeDrawsThePythonRuntimesMask()
    {
        using var seg = new Segmenter(Fixture(""));
        var result = seg.Predict(ImageFile.Load(Fixture("image.png")));
        var expectedMask = MaskOf("expected_mask.png");
        var expectedProbs = new float[result.Probabilities.Length];
        Buffer.BlockCopy(File.ReadAllBytes(Fixture("expected_probs.bin")), 0, expectedProbs, 0, expectedProbs.Length * 4);

        float worst = 0f;
        for (int i = 0; i < expectedProbs.Length; i++)
            worst = Math.Max(worst, Math.Abs(expectedProbs[i] - result.Probabilities[i]));
        Assert.True(worst <= 1e-5f, $"probabilities differ by up to {worst}");
        Assert.Equal(expectedMask, result.Mask);
    }

    [Fact]
    public void ThePixelsCanComeFromMemoryInAnyLayout()
    {
        var rgb = ImageFile.Load(Fixture("image.png"));
        int w = rgb.Width, h = rgb.Height, stride = w * 4 + 12;
        var bgra = new byte[stride * h];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                int s = (y * w + x) * 3, d = y * stride + x * 4;
                bgra[d] = rgb.Data[s + 2]; bgra[d + 1] = rgb.Data[s + 1]; bgra[d + 2] = rgb.Data[s]; bgra[d + 3] = 255;
            }
        var back = RgbImage.FromPixels(bgra, w, h, PixelFormat.Bgra32, stride);
        Assert.Equal(rgb.Data, back.Data);
        using var seg = new Segmenter(Fixture(""));
        Assert.Equal(MaskOf("expected_mask.png"), seg.Predict(back).Mask);
    }

    [Fact]
    public void TheBatchSizeChangesNothing()
    {
        var image = ImageFile.Load(Fixture("image.png"));
        using var one = new Segmenter(Fixture("")) { BatchSize = 1 };
        using var many = new Segmenter(Fixture("")) { BatchSize = 64 };
        Assert.Equal(one.Predict(image).Mask, many.Predict(image).Mask);
    }

    [Fact]
    public void NearestIsOpenCvs()
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(Fixture("nearest.json")));
        foreach (var c in doc.RootElement.EnumerateArray())
        {
            var src = c.GetProperty("src").EnumerateArray().Select(r => r.EnumerateArray().Select(v => (byte)v.GetInt32()).ToArray()).ToArray();
            var dst = c.GetProperty("dst").EnumerateArray().Select(r => r.EnumerateArray().Select(v => (byte)v.GetInt32()).ToArray()).ToArray();
            var got = Steps.NearestResize(src.SelectMany(r => r).ToArray(), src[0].Length, src.Length, dst[0].Length, dst.Length);
            Assert.Equal(dst.SelectMany(r => r).ToArray(), got);
        }
    }

    [Fact]
    public void LanczosIsPillows()
    {
        var image = ImageFile.Load(Fixture("image.png"));
        using var doc = JsonDocument.Parse(File.ReadAllText(Fixture("lanczos.json")));
        foreach (var c in doc.RootElement.EnumerateArray())
        {
            var expected = ImageFile.Load(Fixture(c.GetProperty("file").GetString()!));
            var got = PillowLanczos.Resize(image, c.GetProperty("width").GetInt32(), c.GetProperty("height").GetInt32());
            Assert.Equal(expected.Data, got.Data);
        }
    }

    [Fact]
    public void ReflectIsNumpys()
    {
        // np.pad([a b c d], 3, mode="reflect") == [d c b | a b c d | c b a]
        int[] expected = { 3, 2, 1, 0, 1, 2, 3, 2, 1, 0 };
        for (int i = -3; i <= 6; i++) Assert.Equal(expected[i + 3], Steps.Reflect(i, 4));
    }

    [Fact]
    public void TheSizeFilterClearsByArea()
    {
        // two regions of class 1 (4 and 1 pixels; the diagonal one is apart under 4-connectivity), one of class 2
        byte[] mask =
        {
            1, 1, 0, 0,
            1, 1, 0, 2,
            0, 0, 1, 2,
        };
        var m = (byte[])mask.Clone();
        Steps.SizeFilter(m, 4, 3, 2, 0);
        Assert.Equal(new byte[] { 1, 1, 0, 0, 1, 1, 0, 2, 0, 0, 0, 2 }, m);
        m = (byte[])mask.Clone();
        Steps.SizeFilter(m, 4, 3, 0, 3);
        Assert.Equal(new byte[] { 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 1, 2 }, m);
    }

    [Fact]
    public void TheDecisionFollowsTheThresholdRule()
    {
        // decide_rules.json: three-class probabilities and segcore's decision at four thresholds under each rule.
        using var doc = JsonDocument.Parse(File.ReadAllText(Fixture("decide_rules.json")));
        var root = doc.RootElement;
        int classes = root.GetProperty("classes").GetInt32();
        int h = root.GetProperty("height").GetInt32(), w = root.GetProperty("width").GetInt32();
        int background = root.GetProperty("background").GetInt32();
        var probs = root.GetProperty("probs").EnumerateArray().Select(v => (float)v.GetDouble()).ToArray();
        int moved = 0;
        foreach (var c in root.GetProperty("cases").EnumerateArray())
        {
            double threshold = c.GetProperty("threshold").GetDouble();
            string rule = c.GetProperty("rule").GetString()!;
            var expected = c.GetProperty("expected").EnumerateArray().Select(v => (byte)v.GetInt32()).ToArray();
            Assert.Equal(expected, Steps.Decide(probs, classes, h, w, threshold, background, rule));
            var unnamed = Steps.Decide(probs, classes, h, w, threshold, background);
            if (rule == "argmax_cut") Assert.Equal(expected, unnamed);   // a recipe that names no rule
            else if (!expected.SequenceEqual(unnamed)) moved++;
        }
        Assert.True(moved > 0, "no case moves a pixel the other rule leaves alone");
    }

    [Fact]
    public void AVersion2RecipeNamesItsThresholdRule()
    {
        var recipe = JsonSerializer.Deserialize<InferenceRecipe>(File.ReadAllText(Fixture("inference_recipe.json")))!;
        Assert.Null(recipe.Decision.ThresholdRule);   // version 1 names none
        recipe.Version = 2;
        recipe.Decision.ThresholdRule = "fg_prob";
        recipe.Validate();
        recipe.Decision.ThresholdRule = "margin";
        Assert.Throws<RecipeException>(() => recipe.Validate());
    }

    [Fact]
    public void ANewerRecipeIsRefused()
    {
        var recipe = JsonSerializer.Deserialize<InferenceRecipe>(File.ReadAllText(Fixture("inference_recipe.json")))!;
        recipe.Version = InferenceRecipe.SupportedVersion + 1;
        Assert.Throws<RecipeException>(() => recipe.Validate());
    }
}
