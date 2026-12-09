// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import Foundation

/// The parts of the recipe that are plain arithmetic, one function per step of docs/onnx_runtime.md, kept apart
/// from Core ML so they can be checked on their own. Every probability is single precision and every sum runs in
/// the order the Python runtime's does.
public enum Steps {
    /// numpy's `mode="reflect"`: mirror without repeating the edge, for any distance outside.
    public static func reflect(_ i: Int, _ n: Int) -> Int {
        if n == 1 { return 0 }
        let period = 2 * (n - 1)
        var j = i % period
        if j < 0 { j += period }
        return j < n ? j : period - j
    }

    /// Step 3: the side a patch grid of this stride covers exactly.
    public static func paddedSize(_ dim: Int, patch: Int, stride: Int) -> Int {
        dim <= patch ? patch : Int((Double(dim - patch) / Double(stride)).rounded(.up)) * stride + patch
    }

    /// Step 7: the blend weight of one output patch.
    public static func gaussianWeight(_ patchOut: Int, sigma: Double) -> [Float] {
        var w = [Float](repeating: 0, count: patchOut * patchOut)
        // 2 * sigma^2 in double, then single, as numpy divides a float32 array by a Python float.
        let denom = Float(2 * sigma * sigma)
        let half = Float(Double(patchOut) / 2.0)
        for i in 0..<patchOut {
            let ay = Float(i) - half + 0.5
            for j in 0..<patchOut {
                let ax = Float(j) - half + 0.5
                w[i * patchOut + j] = expf(-(ax * ax + ay * ay) / denom)
            }
        }
        return w
    }

    /// Step 9: class ids at the model's output resolution. Argmax (the lowest id on a tie), then the background
    /// where the foreground probability -- every class summed in order, less the background's -- is below the
    /// threshold, compared in single precision. That is the rule `argmax_cut`, and the rule of a recipe that
    /// names none: where the background is not the most probable class the foreground already outweighs it, so
    /// the threshold can only take detections away. Under `fg_prob` a pixel the argmax gave to the background
    /// whose foreground probability reaches the threshold takes its most probable foreground class (the lowest
    /// id on a tie), so the threshold moves the decision both ways.
    public static func decide(_ probs: [Float], classes: Int, height: Int, width: Int, threshold: Double?,
                              background: Int = 0, rule: String? = nil) -> [UInt8] {
        let plane = height * width
        var pred = [UInt8](repeating: 0, count: plane)
        let cut = (threshold ?? 0) > 0 && classes > 1
        let lift = cut && rule == "fg_prob"
        let t = cut ? Float(min(threshold!, 1.0)) : 0
        for i in 0..<plane {
            var best = 0
            var bestP = probs[i]
            var total = probs[i]
            for c in 1..<max(classes, 1) {
                let p = probs[c * plane + i]
                total += p
                if p > bestP { bestP = p; best = c }
            }
            if cut && total - probs[background * plane + i] < t {
                best = background
            } else if lift && best == background {
                var bestFg = -1
                var bestFgP = -Float.infinity
                for c in 0..<classes where c != background {
                    let p = probs[c * plane + i]
                    if p > bestFgP { bestFgP = p; bestFg = c }
                }
                if bestFg >= 0 { best = bestFg }
            }
            pred[i] = UInt8(best)
        }
        return pred
    }

    /// Step 10: OpenCV's INTER_NEAREST. Destination column x takes source column floor(x * (1 / (width /
    /// srcWidth))), in double precision, held to the last column; rows the same way.
    public static func nearestResize(_ src: [UInt8], srcWidth: Int, srcHeight: Int, width: Int, height: Int) -> [UInt8] {
        let fx = 1.0 / (Double(width) / Double(srcWidth))
        let xs = (0..<width).map { min(Int((Double($0) * fx).rounded(.down)), srcWidth - 1) }
        let fy = 1.0 / (Double(height) / Double(srcHeight))
        var dst = [UInt8](repeating: 0, count: width * height)
        for y in 0..<height {
            let sy = min(Int((Double(y) * fy).rounded(.down)), srcHeight - 1)
            let so = sy * srcWidth, o = y * width
            for x in 0..<width { dst[o + x] = src[so + xs[x]] }
        }
        return dst
    }

    /// Step 11: clear each class's 4-connected regions smaller than `minArea` or larger than `maxArea` (0 turns a
    /// bound off), in place.
    public static func sizeFilter(_ mask: inout [UInt8], width: Int, height: Int, minArea: Int, maxArea: Int,
                                  background: Int = 0) {
        if minArea <= 0 && maxArea <= 0 { return }
        for region in rawRegions(mask, width: width, height: height, background: background) {
            let small = minArea > 0 && region.pixels.count < minArea
            let large = maxArea > 0 && region.pixels.count > maxArea
            if !small && !large { continue }
            for p in region.pixels { mask[p] = UInt8(background) }
        }
    }

    struct RawRegion {
        let classId: Int
        let pixels: [Int]
        let x0: Int, y0: Int, x1: Int, y1: Int
    }

    static func rawRegions(_ mask: [UInt8], width: Int, height: Int, background: Int) -> [RawRegion] {
        var seen = [Bool](repeating: false, count: mask.count)
        var stack: [Int] = []
        var regions: [RawRegion] = []
        for start in 0..<mask.count {
            let cls = mask[start]
            if Int(cls) == background || seen[start] { continue }
            var pixels: [Int] = []
            var x0 = Int.max, y0 = Int.max, x1 = -1, y1 = -1
            seen[start] = true
            stack.append(start)
            while let p = stack.popLast() {
                pixels.append(p)
                let x = p % width, y = p / width
                x0 = min(x0, x); x1 = max(x1, x); y0 = min(y0, y); y1 = max(y1, y)
                if x > 0 && !seen[p - 1] && mask[p - 1] == cls { seen[p - 1] = true; stack.append(p - 1) }
                if x < width - 1 && !seen[p + 1] && mask[p + 1] == cls { seen[p + 1] = true; stack.append(p + 1) }
                if y > 0 && !seen[p - width] && mask[p - width] == cls { seen[p - width] = true; stack.append(p - width) }
                if y < height - 1 && !seen[p + width] && mask[p + width] == cls { seen[p + width] = true; stack.append(p + width) }
            }
            regions.append(RawRegion(classId: Int(cls), pixels: pixels, x0: x0, y0: y0, x1: x1, y1: y1))
        }
        return regions
    }
}
