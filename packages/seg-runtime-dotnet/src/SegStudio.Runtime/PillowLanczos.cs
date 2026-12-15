// SPDX-License-Identifier: Apache-2.0 AND MIT-CMU
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
//
// Derived from Pillow's src/libImaging/Resample.c (the Lanczos filter, its fixed-point coefficients
// and the two 8-bit passes), under the MIT-CMU License:
//   Copyright © 1997-2011 by Secret Labs AB
//   Copyright © 1995-2011 by Fredrik Lundh and contributors
//   Copyright © 2010 by Jeffrey 'Alex' Clark and contributors
// The licence's text: licenses/third_party/LICENSE_Pillow_MIT-CMU.txt.
namespace SegStudio.Runtime;

/// <summary>
/// Pillow's Lanczos resize (Image.LANCZOS), which the results tab uses for a resized copy of a project:
/// a horizontal pass then a vertical one, each with normalised coefficients in 22-bit fixed point and
/// the intermediate rounded to 8 bits, as Pillow's Resample.c does. Another library's Lanczos filter
/// gives slightly different pixels, and a different mask at the threshold.
/// </summary>
public static class PillowLanczos
{
    private const int PrecisionBits = 32 - 8 - 2;
    private const double Support = 3.0;

    private static double Sinc(double x)
    {
        if (x == 0.0) return 1.0;
        x *= Math.PI;
        return Math.Sin(x) / x;
    }

    private static double Filter(double x) => -3.0 <= x && x < 3.0 ? Sinc(x) * Sinc(x / 3) : 0.0;

    private static (int ksize, int[] bounds, int[] kk) Coefficients(int inSize, int outSize)
    {
        double scale = (double)inSize / outSize;
        double filterscale = scale < 1.0 ? 1.0 : scale;
        double support = Support * filterscale;
        int ksize = (int)Math.Ceiling(support) * 2 + 1;
        var bounds = new int[outSize * 2];
        var kk = new int[outSize * ksize];
        var k = new double[ksize];
        for (int xx = 0; xx < outSize; xx++)
        {
            double center = (xx + 0.5) * scale;
            double ww = 0.0;
            double ss = 1.0 / filterscale;
            int xmin = (int)(center - support + 0.5);
            if (xmin < 0) xmin = 0;
            int xmax = (int)(center + support + 0.5);
            if (xmax > inSize) xmax = inSize;
            xmax -= xmin;
            for (int x = 0; x < xmax; x++)
            {
                double w = Filter((x + xmin - center + 0.5) * ss);
                k[x] = w;
                ww += w;
            }
            for (int x = 0; x < ksize; x++)
            {
                double v = x < xmax ? (ww != 0.0 ? k[x] / ww : k[x]) : 0.0;
                kk[xx * ksize + x] = v < 0
                    ? (int)(-0.5 + v * (1 << PrecisionBits))
                    : (int)(0.5 + v * (1 << PrecisionBits));
            }
            bounds[xx * 2] = xmin;
            bounds[xx * 2 + 1] = xmax;
        }
        return (ksize, bounds, kk);
    }

    private static byte Clip8(long v)
    {
        if (v >= (1L << PrecisionBits << 8)) return 255;
        if (v <= 0) return 0;
        return (byte)(v >> PrecisionBits);
    }

    /// <summary>Resize an RGB image to <paramref name="width"/> x <paramref name="height"/>.</summary>
    public static RgbImage Resize(RgbImage src, int width, int height)
    {
        if (width == src.Width && height == src.Height)
            return new RgbImage(width, height, (byte[])src.Data.Clone());
        var (kh, bh, kkh) = Coefficients(src.Width, width);
        var (kv, bv, kkv) = Coefficients(src.Height, height);
        byte[] img = src.Data;
        int w = src.Width, h = src.Height;
        int yFirst = bv[0];
        int yLast = bv[height * 2 - 2] + bv[height * 2 - 1];
        if (width != src.Width)
        {
            // Only the rows the vertical pass reads, as Pillow does.
            int rows = yLast - yFirst;
            var tmp = new byte[width * rows * 3];
            for (int y = 0; y < rows; y++)
            {
                int inRow = (y + yFirst) * w * 3;
                for (int xx = 0; xx < width; xx++)
                {
                    int xmin = bh[xx * 2], xmax = bh[xx * 2 + 1], ko = xx * kh;
                    long s0 = 1L << (PrecisionBits - 1), s1 = s0, s2 = s0;
                    for (int x = 0; x < xmax; x++)
                    {
                        int p = inRow + (x + xmin) * 3;
                        long c = kkh[ko + x];
                        s0 += img[p] * c; s1 += img[p + 1] * c; s2 += img[p + 2] * c;
                    }
                    int o = (y * width + xx) * 3;
                    tmp[o] = Clip8(s0); tmp[o + 1] = Clip8(s1); tmp[o + 2] = Clip8(s2);
                }
            }
            for (int i = 0; i < height; i++) bv[i * 2] -= yFirst;
            img = tmp;
            w = width;
            h = rows;
        }
        if (height == src.Height && width == src.Width)
            return new RgbImage(width, height, img);
        if (height == src.Height)
        {
            // No vertical resize: Pillow keeps the horizontal pass's rows as they are.
            return new RgbImage(width, height, img);
        }
        var outData = new byte[width * height * 3];
        for (int yy = 0; yy < height; yy++)
        {
            int ymin = bv[yy * 2], ymax = bv[yy * 2 + 1], ko = yy * kv;
            for (int xx = 0; xx < width; xx++)
            {
                long s0 = 1L << (PrecisionBits - 1), s1 = s0, s2 = s0;
                for (int y = 0; y < ymax; y++)
                {
                    int p = ((y + ymin) * w + xx) * 3;
                    long c = kkv[ko + y];
                    s0 += img[p] * c; s1 += img[p + 1] * c; s2 += img[p + 2] * c;
                }
                int o = (yy * width + xx) * 3;
                outData[o] = Clip8(s0); outData[o + 1] = Clip8(s1); outData[o + 2] = Clip8(s2);
            }
        }
        return new RgbImage(width, height, outData);
    }
}
