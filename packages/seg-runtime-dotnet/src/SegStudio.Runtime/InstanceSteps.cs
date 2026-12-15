// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors

namespace SegStudio.Runtime;

/// <summary>
/// The steps of a counting recipe, each as seg_sdk.runtime.InstanceSegmenter takes it: the same arithmetic in
/// the same order and precision, so the two runtimes find the same objects with the same pixels. Masks are
/// row-major <c>bool[height * width]</c>.
/// </summary>
public static class InstanceSteps
{
    /// <summary>Tile origins along one axis: every <paramref name="stride"/>, the last pulled back to the edge.</summary>
    public static List<int> TileStarts(int extent, int patch, int stride)
    {
        var pos = new List<int>();
        if (extent <= patch)
        {
            pos.Add(0);
            return pos;
        }
        for (int p = 0; p <= extent - patch; p += stride) pos.Add(p);
        if (pos[^1] != extent - patch) pos.Add(extent - patch);
        return pos;
    }

    private static int Fold(int i, int n)
    {
        int k = i % (2 * n);
        return k < n ? k : 2 * n - 1 - k;
    }

    /// <summary>
    /// The <paramref name="size"/>-square view at (<paramref name="x"/>, <paramref name="y"/>). Where the image
    /// ends first, the view is the image's part mirrored out to the square, edge pixel included
    /// (<c>a b c | c b a | a b c</c>).
    /// </summary>
    public static RgbImage View(RgbImage image, int x, int y, int size)
    {
        int w = Math.Min(size, image.Width - x), h = Math.Min(size, image.Height - y);
        var data = new byte[size * size * 3];
        for (int py = 0; py < size; py++)
        {
            int sy = y + (h >= size ? py : Fold(py, h));
            for (int px = 0; px < size; px++)
            {
                int sx = x + (w >= size ? px : Fold(px, w));
                int s = (sy * image.Width + sx) * 3, d = (py * size + px) * 3;
                data[d] = image.Data[s];
                data[d + 1] = image.Data[s + 1];
                data[d + 2] = image.Data[s + 2];
            }
        }
        return new RgbImage(size, size, data);
    }

    /// <summary>
    /// Antialiased bilinear (triangle) filter taps of a resize from <paramref name="inSize"/> to
    /// <paramref name="outSize"/>: each output position's first source index and its normalised weights,
    /// computed in single precision step for step as PyTorch computes them.
    /// </summary>
    public static (int[] Starts, float[][] Weights) AaTaps(int inSize, int outSize)
    {
        float scale = (float)inSize / (float)outSize;
        float support = scale >= 1f ? scale : 1f;
        float inv = scale >= 1f ? (float)(1.0 / scale) : 1f;
        var starts = new int[outSize];
        var weights = new float[outSize][];
        for (int i = 0; i < outSize; i++)
        {
            float center = (float)(scale * (i + 0.5));
            int lo = Math.Max((int)((double)(center - support) + 0.5), 0);
            int hi = Math.Min((int)((double)(center + support) + 0.5), inSize);
            var ws = new float[Math.Max(0, hi - lo)];
            float total = 0f;
            for (int j = lo; j < hi; j++)
            {
                float x = (float)(((double)((float)j - center) + 0.5) * inv);
                x = Math.Abs(x);
                float w = x < 1f ? 1f - x : 0f;
                ws[j - lo] = w;
                total += w;
            }
            if (total != 0f)
                for (int k = 0; k < ws.Length; k++) ws[k] /= total;
            starts[i] = lo;
            weights[i] = ws;
        }
        return (starts, weights);
    }

    /// <summary>
    /// The network's input for a view: (1, 3, size, size) float32. Each value divided by the divisor, resized
    /// with the antialiased bilinear filter (the width first; taps added in order in double precision, each pass
    /// held in single precision), then normalised in double precision.
    /// </summary>
    public static float[] NetworkInput(RgbImage view, int size, double divisor, double[] mean, double[] std)
    {
        int w = view.Width, h = view.Height;
        var (xs, xw) = AaTaps(w, size);
        var (ys, yw) = AaTaps(h, size);
        var tmp = new float[3 * h * size];
        for (int c = 0; c < 3; c++)
            for (int r = 0; r < h; r++)
            {
                int rowBase = r * w;
                for (int o = 0; o < size; o++)
                {
                    double acc = 0.0;
                    float[] wt = xw[o];
                    for (int k = 0; k < wt.Length; k++)
                        acc += (double)wt[k] * (view.Data[(rowBase + xs[o] + k) * 3 + c] / divisor);
                    tmp[(c * h + r) * size + o] = (float)acc;
                }
            }
        var input = new float[3 * size * size];
        for (int c = 0; c < 3; c++)
            for (int o = 0; o < size; o++)
            {
                float[] wt = yw[o];
                for (int col = 0; col < size; col++)
                {
                    double acc = 0.0;
                    for (int k = 0; k < wt.Length; k++)
                        acc += (double)wt[k] * tmp[(c * h + ys[o] + k) * size + col];
                    float resized = (float)acc;
                    input[(c * size + o) * size + col] = (float)(((double)resized - mean[c]) / std[c]);
                }
            }
        return input;
    }

    /// <summary>Source indices and weight of bilinear interpolation (align_corners false), single precision as PyTorch.</summary>
    public static (int[] I0, int[] I1, float[] Lambda) LinearIndex(int inSize, int outSize)
    {
        float scale = (float)inSize / (float)outSize;
        var i0 = new int[outSize];
        var i1 = new int[outSize];
        var lam = new float[outSize];
        for (int o = 0; o < outSize; o++)
        {
            float src = scale * ((float)o + 0.5f) - 0.5f;
            if (src < 0f) src = 0f;
            int a = Math.Min((int)MathF.Floor(src), inSize - 1);
            lam[o] = Math.Min(Math.Max(src - (float)a, 0f), 1f);
            i0[o] = a;
            i1[o] = a < inSize - 1 ? a + 1 : a;
        }
        return (i0, i1, lam);
    }

    /// <summary>
    /// One query's mask logits, <paramref name="maskSize"/> square at <paramref name="offset"/> in
    /// <paramref name="logits"/>, cut at <paramref name="height"/> x <paramref name="width"/>: bilinear, single
    /// precision in PyTorch's order (<c>h0 * (w0 * a + w1 * b) + h1 * (w0 * c + w1 * d)</c>), above zero.
    /// </summary>
    public static bool[] UpsampleMask(float[] logits, int offset, int maskSize, int height, int width)
    {
        var (y0, y1, ly) = LinearIndex(maskSize, height);
        var (x0, x1, lx) = LinearIndex(maskSize, width);
        var mask = new bool[height * width];
        for (int r = 0; r < height; r++)
        {
            float h1 = ly[r], h0 = 1f - h1;
            int ra = offset + y0[r] * maskSize, rb = offset + y1[r] * maskSize;
            for (int c = 0; c < width; c++)
            {
                float w1 = lx[c], w0 = 1f - w1;
                float top = w0 * logits[ra + x0[c]] + w1 * logits[ra + x1[c]];
                float bottom = w0 * logits[rb + x0[c]] + w1 * logits[rb + x1[c]];
                mask[r * width + c] = h0 * top + h1 * bottom > 0f;
            }
        }
        return mask;
    }

    public static double Sigmoid(float logit) => 1.0 / (1.0 + Math.Exp(-(double)logit));

    /// <summary>Indices by value, largest first; equal values keep their order.</summary>
    public static int[] StableDescending(IReadOnlyList<double> values) =>
        Enumerable.Range(0, values.Count).OrderByDescending(i => values[i]).ToArray();

    public static double BoxIou(double[] a, double[] b)
    {
        double ix = Math.Max(0.0, Math.Min(a[2], b[2]) - Math.Max(a[0], b[0]));
        double iy = Math.Max(0.0, Math.Min(a[3], b[3]) - Math.Max(a[1], b[1]));
        double inter = ix * iy;
        if (inter <= 0.0) return 0.0;
        double union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
        return union > 0 ? inter / union : 0.0;
    }

    /// <summary>(x0, y0, x1, y1), half-open, of a mask's pixels; null when it has none.</summary>
    public static int[]? MaskBox(bool[] mask, int width, int height) => MaskBox(mask, width, width, height);

    /// <summary>(x0, y0, x1, y1), half-open, of the pixels in the first <paramref name="columns"/> columns and
    /// <paramref name="rows"/> rows of a row-major mask <paramref name="width"/> wide; null when there are none.
    /// A tile that reaches past its image is asked for the image's part this way.</summary>
    public static int[]? MaskBox(bool[] mask, int width, int columns, int rows)
    {
        int x0 = columns, y0 = rows, x1 = -1, y1 = -1;
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < columns; c++)
                if (mask[r * width + c])
                {
                    if (c < x0) x0 = c;
                    if (c > x1) x1 = c;
                    if (r < y0) y0 = r;
                    if (r > y1) y1 = r;
                }
        return x1 < 0 ? null : new[] { x0, y0, x1 + 1, y1 + 1 };
    }

    private static int CountIn(bool[] a, bool[]? b, int width, int x0, int y0, int x1, int y1)
    {
        int n = 0;
        for (int r = y0; r < y1; r++)
            for (int c = x0; c < x1; c++)
            {
                int i = r * width + c;
                if (a[i] && (b is null || b[i])) n++;
            }
        return n;
    }

    /// <summary>Groups of views that are one object cut by tile seams: union-find on shared pixels.</summary>
    public static List<List<int>> MergeFragments(IReadOnlyList<bool[]> masks, IReadOnlyList<int> labels,
                                                 IReadOnlyList<bool> clipped, double minShare, int width, int height)
    {
        int n = masks.Count;
        var parent = Enumerable.Range(0, n).ToArray();
        int Find(int i)
        {
            while (parent[i] != i)
            {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            return i;
        }
        var boxes = masks.Select(m => MaskBox(m, width, height)).ToArray();
        var areas = new int[n];
        for (int i = 0; i < n; i++)
            areas[i] = boxes[i] is { } b ? CountIn(masks[i], null, width, b[0], b[1], b[2], b[3]) : 0;
        for (int i = 0; i < n; i++)
            for (int j = i + 1; j < n; j++)
            {
                if (labels[i] != labels[j] || !(clipped[i] || clipped[j])) continue;
                int smaller = Math.Min(areas[i], areas[j]);
                if (smaller <= 0) continue;
                int[] bi = boxes[i]!, bj = boxes[j]!;
                int x0 = Math.Max(bi[0], bj[0]), y0 = Math.Max(bi[1], bj[1]);
                int x1 = Math.Min(bi[2], bj[2]), y1 = Math.Min(bi[3], bj[3]);
                if (x0 >= x1 || y0 >= y1) continue;
                int shared = CountIn(masks[i], masks[j], width, x0, y0, x1, y1);
                if ((double)shared / smaller >= minShare)
                {
                    int ri = Find(i), rj = Find(j);
                    if (ri != rj) parent[ri] = rj;
                }
            }
        var groups = new SortedDictionary<int, List<int>>();
        for (int i = 0; i < n; i++)
        {
            int root = Find(i);
            if (!groups.TryGetValue(root, out var g)) groups[root] = g = new List<int>();
            g.Add(i);
        }
        return groups.Values.ToList();
    }

    /// <summary>Indices kept, ascending: most confident first, a box overlapping a kept box of the same label by more than <paramref name="iou"/> is dropped.</summary>
    public static List<int> MergeByBox(IReadOnlyList<double[]> boxes, IReadOnlyList<double> confidences,
                                       IReadOnlyList<int> labels, double iou)
    {
        var keep = new List<int>();
        foreach (int i in StableDescending(confidences))
        {
            if (keep.Any(k => labels[i] == labels[k] && BoxIou(boxes[i], boxes[k]) > iou)) continue;
            keep.Add(i);
        }
        keep.Sort();
        return keep;
    }

    /// <summary>
    /// Indices kept, ascending: per class, most confident first, a mask overlapping a kept mask of its class by
    /// more than <paramref name="iou"/> (intersection over union of pixels) is dropped.
    /// </summary>
    public static List<int> DedupByMask(IReadOnlyList<bool[]> masks, IReadOnlyList<double> confidences,
                                        IReadOnlyList<int> classes, double iou)
    {
        var kept = new List<int>();
        foreach (int cid in classes.Distinct().OrderBy(c => c))
        {
            var idx = Enumerable.Range(0, masks.Count).Where(i => classes[i] == cid).ToArray();
            var mine = new List<int>();
            foreach (int local in StableDescending(idx.Select(i => confidences[i]).ToArray()))
            {
                int i = idx[local];
                bool dup = false;
                foreach (int k in mine)
                {
                    int inter = 0, union = 0;
                    bool[] a = masks[i], b = masks[k];
                    for (int p = 0; p < a.Length; p++)
                    {
                        if (a[p] && b[p]) inter++;
                        if (a[p] || b[p]) union++;
                    }
                    if (inter == 0) continue;
                    if (union > 0 && (double)inter / union > iou)
                    {
                        dup = true;
                        break;
                    }
                }
                if (!dup) mine.Add(i);
            }
            kept.AddRange(mine);
        }
        kept.Sort();
        return kept;
    }

    /// <summary>COCO uncompressed RLE counts of a mask: column-major runs, starting with a zero run.</summary>
    public static List<int> EncodeRle(bool[] mask, int width, int height)
    {
        var counts = new List<int>();
        bool current = false;
        int run = 0;
        for (int c = 0; c < width; c++)
            for (int r = 0; r < height; r++)
            {
                bool v = mask[r * width + c];
                if (v != current)
                {
                    counts.Add(run);
                    run = 0;
                    current = v;
                }
                run++;
            }
        counts.Add(run);
        return counts;
    }
}
