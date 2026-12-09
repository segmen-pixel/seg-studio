// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
namespace SegStudio.Runtime;

/// <summary>
/// The parts of the recipe that are plain arithmetic, one method per step of docs/onnx_runtime.md, kept
/// apart from ONNX Runtime so they can be checked on their own. Every probability is single precision and
/// every sum runs in the order the Python runtime's does, so the two agree to the bit.
/// </summary>
public static class Steps
{
    /// <summary>numpy's mode="reflect": mirror without repeating the edge, for any distance outside.</summary>
    public static int Reflect(int i, int n)
    {
        if (n == 1) return 0;
        int period = 2 * (n - 1);
        i %= period;
        if (i < 0) i += period;
        return i < n ? i : period - i;
    }

    /// <summary>Step 3: the side a patch grid of this stride covers exactly.</summary>
    public static int PaddedSize(int dim, int patch, int stride)
        => dim <= patch ? patch : (int)Math.Ceiling((dim - patch) / (double)stride) * stride + patch;

    /// <summary>Step 7: the blend weight of one output patch.</summary>
    public static float[] GaussianWeight(int patchOut, double sigma)
    {
        var w = new float[patchOut * patchOut];
        // 2 * sigma^2 in double, then single, as numpy divides a float32 array by a Python float.
        float denom = (float)(2 * sigma * sigma);
        float half = (float)(patchOut / 2.0);
        for (int i = 0; i < patchOut; i++)
        {
            float ay = (float)i - half + 0.5f;
            for (int j = 0; j < patchOut; j++)
            {
                float ax = (float)j - half + 0.5f;
                w[i * patchOut + j] = MathF.Exp(-(ax * ax + ay * ay) / denom);
            }
        }
        return w;
    }

    /// <summary>
    /// Step 9: class ids at the model's output resolution. Argmax (the lowest id on a tie), then the
    /// background where the foreground probability -- every class summed in order, less the background's --
    /// is below the threshold, compared in single precision. That is the rule <c>argmax_cut</c>, and the
    /// rule of a recipe that names none: where the background is not the most probable class the foreground
    /// already outweighs it, so the threshold can only take detections away. Under <c>fg_prob</c> a pixel
    /// the argmax gave to the background whose foreground probability reaches the threshold takes its most
    /// probable foreground class (the lowest id on a tie), so the threshold moves the decision both ways.
    /// </summary>
    public static byte[] Decide(float[] probs, int classes, int height, int width, double? threshold, int background = 0,
                                string? rule = null)
    {
        int plane = height * width;
        var pred = new byte[plane];
        bool cut = threshold is > 0.0 && classes > 1;
        bool lift = cut && rule == "fg_prob";
        float t = cut ? (float)Math.Min(threshold!.Value, 1.0) : 0f;
        for (int i = 0; i < plane; i++)
        {
            int best = 0;
            float bestP = probs[i];
            float total = probs[i];
            for (int c = 1; c < classes; c++)
            {
                float p = probs[c * plane + i];
                total += p;
                if (p > bestP) { bestP = p; best = c; }
            }
            if (cut && total - probs[background * plane + i] < t) best = background;
            else if (lift && best == background)
            {
                int bestFg = -1;
                float bestFgP = float.NegativeInfinity;
                for (int c = 0; c < classes; c++)
                {
                    if (c == background) continue;
                    float p = probs[c * plane + i];
                    if (p > bestFgP) { bestFgP = p; bestFg = c; }
                }
                if (bestFg >= 0) best = bestFg;
            }
            pred[i] = (byte)best;
        }
        return pred;
    }

    /// <summary>
    /// Step 10: OpenCV's INTER_NEAREST. Destination column x takes source column floor(x * (1 / (width /
    /// srcWidth))), in double precision, held to the last column; rows the same way.
    /// </summary>
    public static byte[] NearestResize(byte[] src, int srcWidth, int srcHeight, int width, int height)
    {
        var xs = new int[width];
        double fx = 1.0 / ((double)width / srcWidth);
        for (int x = 0; x < width; x++) xs[x] = Math.Min((int)Math.Floor(x * fx), srcWidth - 1);
        double fy = 1.0 / ((double)height / srcHeight);
        var dst = new byte[width * height];
        for (int y = 0; y < height; y++)
        {
            int sy = Math.Min((int)Math.Floor(y * fy), srcHeight - 1);
            int so = sy * srcWidth, o = y * width;
            for (int x = 0; x < width; x++) dst[o + x] = src[so + xs[x]];
        }
        return dst;
    }

    /// <summary>
    /// Step 11: clear each class's 4-connected regions smaller than <paramref name="minArea"/> or larger
    /// than <paramref name="maxArea"/> (0 turns a bound off). Works in place.
    /// </summary>
    public static void SizeFilter(byte[] mask, int width, int height, int minArea, int maxArea, int background = 0)
    {
        if (minArea <= 0 && maxArea <= 0) return;
        foreach (var region in Regions(mask, width, height, background))
        {
            bool small = minArea > 0 && region.Area < minArea;
            bool large = maxArea > 0 && region.Area > maxArea;
            if (!small && !large) continue;
            foreach (int p in region.Pixels) mask[p] = (byte)background;
        }
    }

    internal sealed record RawRegion(int ClassId, int Area, List<int> Pixels, int X0, int Y0, int X1, int Y1);

    internal static List<RawRegion> Regions(byte[] mask, int width, int height, int background)
    {
        var seen = new bool[mask.Length];
        var stack = new Stack<int>();
        var regions = new List<RawRegion>();
        for (int start = 0; start < mask.Length; start++)
        {
            byte cls = mask[start];
            if (cls == background || seen[start]) continue;
            var pixels = new List<int>();
            int x0 = int.MaxValue, y0 = int.MaxValue, x1 = -1, y1 = -1;
            seen[start] = true;
            stack.Push(start);
            while (stack.Count > 0)
            {
                int p = stack.Pop();
                pixels.Add(p);
                int x = p % width, y = p / width;
                if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
                if (x > 0 && !seen[p - 1] && mask[p - 1] == cls) { seen[p - 1] = true; stack.Push(p - 1); }
                if (x < width - 1 && !seen[p + 1] && mask[p + 1] == cls) { seen[p + 1] = true; stack.Push(p + 1); }
                if (y > 0 && !seen[p - width] && mask[p - width] == cls) { seen[p - width] = true; stack.Push(p - width); }
                if (y < height - 1 && !seen[p + width] && mask[p + width] == cls) { seen[p + width] = true; stack.Push(p + width); }
            }
            regions.Add(new RawRegion(cls, pixels.Count, pixels, x0, y0, x1, y1));
        }
        return regions;
    }
}
