// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
//
// The OpenVINO package against the ONNX Runtime one. fixtures/openvino holds the same network as OpenVINO IR,
// with the same threshold and size filter; another engine computes it to about 1e-6, and make_fixtures.py puts
// the threshold where no pixel is that close to it, so the masks agree to the pixel. These need the OpenVINO
// runtime: set OPENVINO_LIB to its C library or the folder holding it (the openvino Python wheel's
// openvino/libs will do), or put it on the system's search path. Without it they are skipped.
using SegStudio.Runtime;
using SegStudio.Runtime.Imaging;
using SegStudio.Runtime.OpenVino;
using Xunit;

namespace SegStudio.Runtime.Tests;

/// <summary>A fact that is skipped when the OpenVINO runtime cannot be loaded.</summary>
public sealed class OpenVinoFactAttribute : FactAttribute
{
    public OpenVinoFactAttribute()
    {
        if (Environment.GetEnvironmentVariable("OPENVINO_LIB") is { Length: > 0 } lib) OpenVinoLibrary.Path = lib;
        if (!OpenVinoLibrary.IsAvailable(out var reason)) Skip = $"no OpenVINO runtime ({reason}); set OPENVINO_LIB";
    }
}

public class OpenVinoTests
{
    private static string Fixture(string name) => Path.Combine(AppContext.BaseDirectory, "fixtures", name);

    private static byte[] MaskOf(string name)
    {
        var img = ImageFile.Load(Fixture(name));
        var mask = new byte[img.Width * img.Height];
        for (int i = 0; i < mask.Length; i++) mask[i] = img.Data[i * 3];
        return mask;
    }

    [OpenVinoFact]
    public void OpenVinoDrawsTheOnnxRuntimeMask()
    {
        var image = ImageFile.Load(Fixture("image.png"));
        var expectedProbs = new float[new FileInfo(Fixture("expected_probs.bin")).Length / 4];
        Buffer.BlockCopy(File.ReadAllBytes(Fixture("expected_probs.bin")), 0, expectedProbs, 0, expectedProbs.Length * 4);
        // A compiled batch of 5 leaves the last one short, which the network pads.
        foreach (int batch in new[] { 5, 16 })
        {
            using var seg = OpenVinoSegmenter.Open(Fixture("openvino"), "CPU", batch: batch);
            var result = seg.Predict(image);
            float worst = 0f;
            for (int i = 0; i < expectedProbs.Length; i++)
                worst = Math.Max(worst, Math.Abs(expectedProbs[i] - result.Probabilities[i]));
            Assert.True(worst <= 1e-5f, $"probabilities differ by up to {worst} at batch {batch}");
            Assert.Equal(MaskOf("expected_mask.png"), result.Mask);
        }
    }

    [OpenVinoFact]
    public void AnOnnxPackageIsNotOpenedAsOpenVino()
        => Assert.Throws<RecipeException>(() => OpenVinoSegmenter.Open(Fixture("")));

    [Fact]
    public void AnOpenVinoPackageIsNotOpenedWithOnnxRuntime()
        => Assert.Throws<RecipeException>(() => new Segmenter(Fixture("openvino")));
}
