// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import CoreGraphics
import CoreVideo
import Foundation
import ImageIO

/// How the bytes of a pixel buffer are laid out.
public enum PixelFormat {
    /// 3 bytes per pixel: red, green, blue.
    case rgb24
    /// 3 bytes per pixel: blue, green, red.
    case bgr24
    /// 4 bytes per pixel: red, green, blue, alpha. Alpha is dropped, not composited.
    case rgba32
    /// 4 bytes per pixel: blue, green, red, alpha (`kCVPixelFormatType_32BGRA`, most camera frames).
    case bgra32
    /// 4 bytes per pixel: alpha, red, green, blue.
    case argb32
    /// 1 byte per pixel, copied to all three channels.
    case gray8

    var bytesPerPixel: Int {
        switch self {
        case .rgb24, .bgr24: return 3
        case .rgba32, .bgra32, .argb32: return 4
        case .gray8: return 1
        }
    }

    /// Where red, green and blue sit within a pixel.
    var offsets: (Int, Int, Int) {
        switch self {
        case .rgb24, .rgba32: return (0, 1, 2)
        case .bgr24, .bgra32: return (2, 1, 0)
        case .argb32: return (1, 2, 3)
        case .gray8: return (0, 0, 0)
        }
    }
}

/// An 8-bit RGB image, packed row by row with no padding: the form the runtime reads.
public struct RGBImage {
    public let width: Int
    public let height: Int
    /// `width * height * 3` bytes, R G B per pixel.
    public let data: [UInt8]

    public init(width: Int, height: Int, data: [UInt8]) throws {
        guard width > 0, height > 0 else { throw RecipeError("an image needs a positive width and height") }
        guard data.count == width * height * 3 else {
            throw RecipeError("expected \(width * height * 3) bytes of RGB, got \(data.count)")
        }
        self.width = width
        self.height = height
        self.data = data
    }

    /// Copy a pixel buffer from memory: a camera frame, a decoded bitmap, another library's image.
    /// - Parameter bytesPerRow: Bytes from one row to the next; 0 for rows packed with no padding.
    public init(pixels: UnsafeRawBufferPointer, width: Int, height: Int, format: PixelFormat, bytesPerRow: Int = 0) throws {
        let bpp = format.bytesPerPixel
        let stride = bytesPerRow == 0 ? width * bpp : bytesPerRow
        guard width > 0, height > 0, stride >= width * bpp, pixels.count >= stride * (height - 1) + width * bpp else {
            throw RecipeError("the buffer is smaller than width, height and bytesPerRow describe")
        }
        let (r, g, b) = format.offsets
        var out = [UInt8](repeating: 0, count: width * height * 3)
        for y in 0..<height {
            let row = y * stride
            var o = y * width * 3
            for x in 0..<width {
                let i = row + x * bpp
                out[o] = pixels[i + r]
                out[o + 1] = pixels[i + g]
                out[o + 2] = pixels[i + b]
                o += 3
            }
        }
        try self.init(width: width, height: height, data: out)
    }

    /// A camera frame: `kCVPixelFormatType_32BGRA`, `32ARGB`, `32RGBA` or `24RGB`.
    public init(pixelBuffer: CVPixelBuffer) throws {
        let format: PixelFormat
        switch CVPixelBufferGetPixelFormatType(pixelBuffer) {
        case kCVPixelFormatType_32BGRA: format = .bgra32
        case kCVPixelFormatType_32ARGB: format = .argb32
        case kCVPixelFormatType_32RGBA: format = .rgba32
        case kCVPixelFormatType_24RGB: format = .rgb24
        default: throw RecipeError("pixel buffers of this format are not supported; convert to 32BGRA")
        }
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { throw RecipeError("the pixel buffer has no memory") }
        let width = CVPixelBufferGetWidth(pixelBuffer), height = CVPixelBufferGetHeight(pixelBuffer)
        let stride = CVPixelBufferGetBytesPerRow(pixelBuffer)
        try self.init(pixels: UnsafeRawBufferPointer(start: base, count: stride * height),
                      width: width, height: height, format: format, bytesPerRow: stride)
    }

    /// An image file, through ImageIO.
    ///
    /// An 8-bit RGB, RGBA or grey image is read as stored, which is how the results tab (Pillow) reads it: no
    /// colour management and no EXIF rotation. Anything else is drawn into an sRGB bitmap, which can differ.
    public init(contentsOf url: URL) throws {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw RecipeError("cannot read \(url.lastPathComponent) as an image")
        }
        try self.init(cgImage: image)
    }

    /// A decoded image; see ``init(contentsOf:)`` for which ones are read as stored.
    public init(cgImage image: CGImage) throws {
        if let stored = try Self.asStored(image) {
            self = stored
            return
        }
        let width = image.width, height = image.height
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        let drawn: Bool = rgba.withUnsafeMutableBytes { buffer in
            guard let space = CGColorSpace(name: CGColorSpace.sRGB),
                  let context = CGContext(data: buffer.baseAddress, width: width, height: height, bitsPerComponent: 8,
                                          bytesPerRow: width * 4, space: space,
                                          bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return false }
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard drawn else { throw RecipeError("cannot draw the image into an RGB bitmap") }
        try self = rgba.withUnsafeBytes {
            try RGBImage(pixels: $0, width: width, height: height, format: .rgba32)
        }
    }

    private static func asStored(_ image: CGImage) throws -> RGBImage? {
        guard image.bitsPerComponent == 8, let model = image.colorSpace?.model,
              let data = image.dataProvider?.data else { return nil }
        let order = image.bitmapInfo.intersection(.byteOrderMask)
        let little = order == .byteOrder32Little
        guard order == [] || order == .byteOrderDefault || order == .byteOrder32Big || little else { return nil }
        let format: PixelFormat
        switch (model, image.bitsPerPixel, image.alphaInfo) {
        case (.rgb, 24, .none):
            format = .rgb24
        case (.rgb, 32, .last), (.rgb, 32, .noneSkipLast):
            guard !little else { return nil }   // ABGR in memory, which no camera hands over
            format = .rgba32
        case (.rgb, 32, .first), (.rgb, 32, .noneSkipFirst):
            format = little ? .bgra32 : .argb32
        case (.monochrome, 8, .none):
            format = .gray8
        default:
            // Premultiplied alpha and wider pixels are not the bytes Pillow reads.
            return nil
        }
        let bytes = CFDataGetBytePtr(data)!
        return try RGBImage(pixels: UnsafeRawBufferPointer(start: bytes, count: CFDataGetLength(data)),
                            width: image.width, height: image.height, format: format, bytesPerRow: image.bytesPerRow)
    }
}
