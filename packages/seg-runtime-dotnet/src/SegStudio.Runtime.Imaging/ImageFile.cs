// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
using SkiaSharp;

namespace SegStudio.Runtime.Imaging;

/// <summary>
/// Image files for the runtime, through SkiaSharp. A PNG decodes to the bytes the results tab reads (no colour
/// management, no EXIF rotation, alpha dropped). A JPEG decoder may differ from Pillow's by a level in a few
/// pixels; for an exact match, decode it the way the app does, or pass the pixels in (RgbImage.FromPixels).
/// </summary>
public static class ImageFile
{
    /// <summary>Read an image file as RGB.</summary>
    public static RgbImage Load(string path) => Decode(File.ReadAllBytes(path));

    /// <summary>Decode an encoded image (PNG, JPEG, BMP, ...) held in memory.</summary>
    public static RgbImage Decode(byte[] encoded)
    {
        using var data = SKData.CreateCopy(encoded);
        using var codec = SKCodec.Create(data) ?? throw new ArgumentException("not an image SkiaSharp can decode");
        // No colour space on the target: the decoded values are the file's, not converted to sRGB.
        var info = new SKImageInfo(codec.Info.Width, codec.Info.Height, SKColorType.Rgba8888, SKAlphaType.Unpremul);
        using var bitmap = new SKBitmap(info);
        var result = codec.GetPixels(info, bitmap.GetPixels());
        if (result != SKCodecResult.Success)
            throw new ArgumentException($"the image did not decode: {result}");
        return RgbImage.FromPixels(bitmap.GetPixelSpan(), info.Width, info.Height, PixelFormat.Rgba32, bitmap.RowBytes);
    }

    /// <summary>Save a mask as an 8-bit grey PNG holding the class id of each pixel.</summary>
    public static void SaveMask(Prediction prediction, string path)
    {
        var info = new SKImageInfo(prediction.Width, prediction.Height, SKColorType.Gray8, SKAlphaType.Opaque);
        using var bitmap = new SKBitmap(info);
        var span = bitmap.GetPixelSpan();
        for (int y = 0; y < prediction.Height; y++)
            prediction.Mask.AsSpan(y * prediction.Width, prediction.Width).CopyTo(span.Slice(y * bitmap.RowBytes));
        using var image = SKImage.FromBitmap(bitmap);
        using var png = image.Encode(SKEncodedImageFormat.Png, 100);
        File.WriteAllBytes(path, png.ToArray());
    }
}
