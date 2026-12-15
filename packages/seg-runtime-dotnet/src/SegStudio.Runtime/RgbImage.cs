// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
namespace SegStudio.Runtime;

/// <summary>How the bytes of a pixel buffer are laid out.</summary>
public enum PixelFormat
{
    /// <summary>3 bytes per pixel: red, green, blue.</summary>
    Rgb24,
    /// <summary>3 bytes per pixel: blue, green, red (OpenCV, GDI+ 24bpp).</summary>
    Bgr24,
    /// <summary>4 bytes per pixel: red, green, blue, alpha. Alpha is dropped, not composited.</summary>
    Rgba32,
    /// <summary>4 bytes per pixel: blue, green, red, alpha (Windows bitmaps, most camera SDKs).</summary>
    Bgra32,
    /// <summary>1 byte per pixel, copied to all three channels.</summary>
    Gray8,
}

/// <summary>An 8-bit RGB image, packed row by row with no padding: the form the runtime reads.</summary>
public sealed class RgbImage
{
    public int Width { get; }
    public int Height { get; }

    /// <summary>Width * Height * 3 bytes, R G B per pixel.</summary>
    public byte[] Data { get; }

    public RgbImage(int width, int height, byte[] data)
    {
        if (width <= 0 || height <= 0)
            throw new ArgumentException("an image needs a positive width and height");
        if (data.Length != width * height * 3)
            throw new ArgumentException($"expected {width * height * 3} bytes of RGB, got {data.Length}");
        Width = width;
        Height = height;
        Data = data;
    }

    /// <summary>
    /// Copy a pixel buffer from memory: a camera frame, a decoded bitmap, another library's image.
    /// </summary>
    /// <param name="pixels">The buffer.</param>
    /// <param name="width">Pixels per row.</param>
    /// <param name="height">Rows.</param>
    /// <param name="format">The byte order of a pixel.</param>
    /// <param name="stride">Bytes from one row to the next; 0 for rows packed with no padding.</param>
    public static RgbImage FromPixels(ReadOnlySpan<byte> pixels, int width, int height, PixelFormat format, int stride = 0)
    {
        int bpp = format switch
        {
            PixelFormat.Rgb24 or PixelFormat.Bgr24 => 3,
            PixelFormat.Rgba32 or PixelFormat.Bgra32 => 4,
            PixelFormat.Gray8 => 1,
            _ => throw new ArgumentOutOfRangeException(nameof(format)),
        };
        if (stride == 0) stride = width * bpp;
        if (stride < width * bpp || pixels.Length < (long)stride * (height - 1) + width * bpp)
            throw new ArgumentException("the buffer is smaller than width, height and stride describe");
        var data = new byte[width * height * 3];
        for (int y = 0; y < height; y++)
        {
            var row = pixels.Slice(y * stride, width * bpp);
            int o = y * width * 3;
            for (int x = 0; x < width; x++, o += 3)
            {
                int i = x * bpp;
                switch (format)
                {
                    case PixelFormat.Rgb24:
                    case PixelFormat.Rgba32:
                        data[o] = row[i]; data[o + 1] = row[i + 1]; data[o + 2] = row[i + 2];
                        break;
                    case PixelFormat.Bgr24:
                    case PixelFormat.Bgra32:
                        data[o] = row[i + 2]; data[o + 1] = row[i + 1]; data[o + 2] = row[i];
                        break;
                    default:
                        data[o] = data[o + 1] = data[o + 2] = row[i];
                        break;
                }
            }
        }
        return new RgbImage(width, height, data);
    }
}
