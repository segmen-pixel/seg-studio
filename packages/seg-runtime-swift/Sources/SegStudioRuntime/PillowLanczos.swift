// SPDX-License-Identifier: Apache-2.0 AND MIT-CMU
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
//
// Derived from Pillow's src/libImaging/Resample.c (the Lanczos filter, its fixed-point coefficients
// and the two 8-bit passes), under the MIT-CMU License:
//   Copyright © 1997-2011 by Secret Labs AB
//   Copyright © 1995-2011 by Fredrik Lundh and contributors
//   Copyright © 2010 by Jeffrey 'Alex' Clark and contributors
// The licence's text: licenses/third_party/LICENSE_Pillow_MIT-CMU.txt.
import Foundation

/// Pillow's Lanczos resize (`Image.LANCZOS`), which the results tab uses for a resized copy of a project: a
/// horizontal pass then a vertical one, each with normalised coefficients in 22-bit fixed point and the
/// intermediate rounded to 8 bits, as Pillow's Resample.c does. Another library's Lanczos filter gives slightly
/// different pixels, and a different mask at the threshold.
public enum PillowLanczos {
    private static let precisionBits = 32 - 8 - 2
    private static let support = 3.0

    private static func sinc(_ x: Double) -> Double {
        if x == 0.0 { return 1.0 }
        let px = x * Double.pi
        return sin(px) / px
    }

    private static func filter(_ x: Double) -> Double { -3.0 <= x && x < 3.0 ? sinc(x) * sinc(x / 3) : 0.0 }

    private static func coefficients(_ inSize: Int, _ outSize: Int) -> (ksize: Int, bounds: [Int], kk: [Int]) {
        let scale = Double(inSize) / Double(outSize)
        let filterscale = scale < 1.0 ? 1.0 : scale
        let sup = support * filterscale
        let ksize = Int(sup.rounded(.up)) * 2 + 1
        var bounds = [Int](repeating: 0, count: outSize * 2)
        var kk = [Int](repeating: 0, count: outSize * ksize)
        var k = [Double](repeating: 0, count: ksize)
        for xx in 0..<outSize {
            let center = (Double(xx) + 0.5) * scale
            var ww = 0.0
            let ss = 1.0 / filterscale
            var xmin = Int(center - sup + 0.5)
            if xmin < 0 { xmin = 0 }
            var xmax = Int(center + sup + 0.5)
            if xmax > inSize { xmax = inSize }
            xmax -= xmin
            for x in 0..<xmax {
                let w = filter((Double(x + xmin) - center + 0.5) * ss)
                k[x] = w
                ww += w
            }
            for x in 0..<ksize {
                let v = x < xmax ? (ww != 0.0 ? k[x] / ww : k[x]) : 0.0
                kk[xx * ksize + x] = v < 0
                    ? Int(-0.5 + v * Double(1 << precisionBits))
                    : Int(0.5 + v * Double(1 << precisionBits))
            }
            bounds[xx * 2] = xmin
            bounds[xx * 2 + 1] = xmax
        }
        return (ksize, bounds, kk)
    }

    private static func clip8(_ v: Int64) -> UInt8 {
        if v >= (Int64(1) << precisionBits) << 8 { return 255 }
        if v <= 0 { return 0 }
        return UInt8(v >> Int64(precisionBits))
    }

    /// Resize an RGB image to `width` x `height`.
    public static func resize(_ src: RGBImage, width: Int, height: Int) throws -> RGBImage {
        if width == src.width && height == src.height { return src }
        let (kh, bh, kkh) = coefficients(src.width, width)
        let vertical = coefficients(src.height, height)
        let kv = vertical.ksize, kkv = vertical.kk
        var bv = vertical.bounds
        var img = src.data
        var w = src.width
        let yFirst = bv[0]
        let yLast = bv[height * 2 - 2] + bv[height * 2 - 1]
        if width != src.width {
            // Only the rows the vertical pass reads, as Pillow does.
            let rows = yLast - yFirst
            var tmp = [UInt8](repeating: 0, count: width * rows * 3)
            for y in 0..<rows {
                let inRow = (y + yFirst) * w * 3
                for xx in 0..<width {
                    let xmin = bh[xx * 2], xmax = bh[xx * 2 + 1], ko = xx * kh
                    var s0 = Int64(1) << Int64(precisionBits - 1), s1 = s0, s2 = s0
                    for x in 0..<xmax {
                        let p = inRow + (x + xmin) * 3
                        let c = Int64(kkh[ko + x])
                        s0 += Int64(img[p]) * c
                        s1 += Int64(img[p + 1]) * c
                        s2 += Int64(img[p + 2]) * c
                    }
                    let o = (y * width + xx) * 3
                    tmp[o] = clip8(s0); tmp[o + 1] = clip8(s1); tmp[o + 2] = clip8(s2)
                }
            }
            for i in 0..<height { bv[i * 2] -= yFirst }
            img = tmp
            w = width
        }
        if height == src.height {
            // No vertical resize: Pillow keeps the horizontal pass's rows as they are.
            return try RGBImage(width: width, height: height, data: img)
        }
        var out = [UInt8](repeating: 0, count: width * height * 3)
        for yy in 0..<height {
            let ymin = bv[yy * 2], ymax = bv[yy * 2 + 1], ko = yy * kv
            for xx in 0..<width {
                var s0 = Int64(1) << Int64(precisionBits - 1), s1 = s0, s2 = s0
                for y in 0..<ymax {
                    let p = ((y + ymin) * w + xx) * 3
                    let c = Int64(kkv[ko + y])
                    s0 += Int64(img[p]) * c
                    s1 += Int64(img[p + 1]) * c
                    s2 += Int64(img[p + 2]) * c
                }
                let o = (yy * width + xx) * 3
                out[o] = clip8(s0); out[o + 1] = clip8(s1); out[o + 2] = clip8(s2)
            }
        }
        return try RGBImage(width: width, height: height, data: out)
    }
}
