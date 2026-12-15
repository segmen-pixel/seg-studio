// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
namespace SegStudio.Runtime;

/// <summary>One connected region of one class in a mask.</summary>
/// <param name="ClassId">The class id.</param>
/// <param name="ClassName">The class's name from the recipe, or "" if the recipe does not list it.</param>
/// <param name="Area">Pixels in the region.</param>
/// <param name="X">Left edge of the bounding box.</param>
/// <param name="Y">Top edge of the bounding box.</param>
/// <param name="Width">Width of the bounding box.</param>
/// <param name="Height">Height of the bounding box.</param>
public sealed record Region(int ClassId, string ClassName, int Area, int X, int Y, int Width, int Height);

/// <summary>One image's result.</summary>
public sealed class Prediction
{
    private readonly IReadOnlyList<ClassEntry> _classes;

    internal Prediction(byte[] mask, int width, int height, float[] probabilities, int classes,
                        int probabilityWidth, int probabilityHeight, IReadOnlyList<ClassEntry> classList)
    {
        Mask = mask;
        Width = width;
        Height = height;
        Probabilities = probabilities;
        Classes = classes;
        ProbabilityWidth = probabilityWidth;
        ProbabilityHeight = probabilityHeight;
        _classes = classList;
    }

    /// <summary>Class id per pixel, row by row, at the size of the image passed in.</summary>
    public byte[] Mask { get; }
    public int Width { get; }
    public int Height { get; }

    /// <summary>
    /// Blended probabilities at the model's output resolution: class planes of
    /// ProbabilityHeight x ProbabilityWidth, one after another.
    /// </summary>
    public float[] Probabilities { get; }
    public int Classes { get; }
    public int ProbabilityWidth { get; }
    public int ProbabilityHeight { get; }

    /// <summary>Every 4-connected region of every class other than the background.</summary>
    public IReadOnlyList<Region> Regions(int background = 0)
    {
        var names = _classes.ToDictionary(c => c.Id, c => c.Name);
        return Steps.Regions(Mask, Width, Height, background)
            .Select(r => new Region(r.ClassId, names.GetValueOrDefault(r.ClassId, ""), r.Area,
                                    r.X0, r.Y0, r.X1 - r.X0 + 1, r.Y1 - r.Y0 + 1))
            .ToList();
    }
}
