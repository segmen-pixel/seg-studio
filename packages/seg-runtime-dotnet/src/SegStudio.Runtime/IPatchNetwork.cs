// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
namespace SegStudio.Runtime;

/// <summary>
/// The network of a runtime package, run by one engine: float32 NCHW patches in, float32 logits out.
/// Everything around it is the recipe's, which <see cref="Segmenter"/> follows the same way for every engine.
/// </summary>
public interface IPatchNetwork : IDisposable
{
    /// <summary>
    /// Run <paramref name="count"/> patches of 3 x <paramref name="size"/> x <paramref name="size"/>, laid out
    /// one after another in <paramref name="patches"/>.
    /// </summary>
    /// <returns>
    /// Their logits, (count, classes, size / output_stride, size / output_stride), one patch after another.
    /// </returns>
    float[] Run(float[] patches, int count, int size);
}
