// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors

import Foundation

/// The steps of a counting recipe, each as seg_sdk.runtime.InstanceSegmenter takes it: the same arithmetic in the
/// same order and precision, so the runtimes find the same objects with the same pixels. Masks are row-major
/// `[Bool]` of height * width.
public enum InstanceSteps {
    /// Tile origins along one axis: every `stride`, the last pulled back to the edge.
    public static func tileStarts(_ extent: Int, patch: Int, stride: Int) -> [Int] {
        if extent <= patch { return [0] }
        var pos = Array(Swift.stride(from: 0, through: extent - patch, by: stride))
        if pos.last != extent - patch { pos.append(extent - patch) }
        return pos
    }

    private static func fold(_ i: Int, _ n: Int) -> Int {
        let k = i % (2 * n)
        return k < n ? k : 2 * n - 1 - k
    }

    /// The `size`-square view at (`x`, `y`). Where the image ends first, the view is the image's part mirrored out
    /// to the square, edge pixel included (`a b c | c b a | a b c`).
    public static func view(_ image: RGBImage, x: Int, y: Int, size: Int) throws -> RGBImage {
        let w = min(size, image.width - x), h = min(size, image.height - y)
        var data = [UInt8](repeating: 0, count: size * size * 3)
        for py in 0..<size {
            let sy = y + (h >= size ? py : fold(py, h))
            for px in 0..<size {
                let sx = x + (w >= size ? px : fold(px, w))
                let s = (sy * image.width + sx) * 3, d = (py * size + px) * 3
                data[d] = image.data[s]
                data[d + 1] = image.data[s + 1]
                data[d + 2] = image.data[s + 2]
            }
        }
        return try RGBImage(width: size, height: size, data: data)
    }

    /// Antialiased bilinear (triangle) filter taps of a resize from `inSize` to `outSize`: each output position's
    /// first source index and its normalised weights, in single precision step for step as PyTorch computes them.
    public static func aaTaps(_ inSize: Int, _ outSize: Int) -> (starts: [Int], weights: [[Float]]) {
        let scale = Float(inSize) / Float(outSize)
        let support: Float = scale >= 1 ? scale : 1
        let inv: Float = scale >= 1 ? Float(1.0 / Double(scale)) : 1
        var starts = [Int](repeating: 0, count: outSize)
        var weights = [[Float]](repeating: [], count: outSize)
        for i in 0..<outSize {
            let center = Float(Double(scale) * (Double(i) + 0.5))
            let lo = max(Int(Double(center - support) + 0.5), 0)
            let hi = min(Int(Double(center + support) + 0.5), inSize)
            var ws: [Float] = []
            var total: Float = 0
            if hi > lo {
                for j in lo..<hi {
                    let x = abs(Float((Double(Float(j) - center) + 0.5) * Double(inv)))
                    let w: Float = x < 1 ? 1 - x : 0
                    ws.append(w)
                    total += w
                }
            }
            if total != 0 { ws = ws.map { $0 / total } }
            starts[i] = lo
            weights[i] = ws
        }
        return (starts, weights)
    }

    /// The network's input for a view: (1, 3, size, size) float32. Each value divided by the divisor, resized with
    /// the antialiased bilinear filter (the width first; taps added in order in double precision, each pass held in
    /// single precision), then normalised in double precision.
    public static func networkInput(_ view: RGBImage, size: Int, divisor: Double, mean: [Double], std: [Double]) -> [Float] {
        let w = view.width, h = view.height
        let (xs, xw) = aaTaps(w, size), (ys, yw) = aaTaps(h, size)
        var tmp = [Float](repeating: 0, count: 3 * h * size)
        let data = view.data
        for c in 0..<3 {
            for r in 0..<h {
                let rowBase = r * w
                for o in 0..<size {
                    var acc = 0.0
                    let wt = xw[o]
                    for k in 0..<wt.count {
                        acc += Double(wt[k]) * (Double(data[(rowBase + xs[o] + k) * 3 + c]) / divisor)
                    }
                    tmp[(c * h + r) * size + o] = Float(acc)
                }
            }
        }
        var input = [Float](repeating: 0, count: 3 * size * size)
        for c in 0..<3 {
            for o in 0..<size {
                let wt = yw[o]
                for col in 0..<size {
                    var acc = 0.0
                    for k in 0..<wt.count {
                        acc += Double(wt[k]) * Double(tmp[(c * h + ys[o] + k) * size + col])
                    }
                    let resized = Float(acc)
                    input[(c * size + o) * size + col] = Float((Double(resized) - mean[c]) / std[c])
                }
            }
        }
        return input
    }

    /// Source indices and weight of bilinear interpolation (align_corners false), single precision as PyTorch.
    public static func linearIndex(_ inSize: Int, _ outSize: Int) -> (i0: [Int], i1: [Int], lambda: [Float]) {
        let scale = Float(inSize) / Float(outSize)
        var i0 = [Int](repeating: 0, count: outSize), i1 = i0
        var lam = [Float](repeating: 0, count: outSize)
        for o in 0..<outSize {
            var src = scale * (Float(o) + 0.5) - 0.5
            if src < 0 { src = 0 }
            let a = min(Int(src.rounded(.down)), inSize - 1)
            lam[o] = min(max(src - Float(a), 0), 1)
            i0[o] = a
            i1[o] = a < inSize - 1 ? a + 1 : a
        }
        return (i0, i1, lam)
    }

    /// One query's mask logits, `maskSize` square at `offset` in `logits`, cut at `height` x `width`: bilinear,
    /// single precision in PyTorch's order (`h0 * (w0 * a + w1 * b) + h1 * (w0 * c + w1 * d)`), above zero.
    public static func upsampleMask(_ logits: [Float], offset: Int, maskSize: Int, height: Int, width: Int) -> [Bool] {
        let (y0, y1, ly) = linearIndex(maskSize, height), (x0, x1, lx) = linearIndex(maskSize, width)
        var mask = [Bool](repeating: false, count: height * width)
        for r in 0..<height {
            let h1 = ly[r], h0: Float = 1 - h1
            let ra = offset + y0[r] * maskSize, rb = offset + y1[r] * maskSize
            for c in 0..<width {
                let w1 = lx[c], w0: Float = 1 - w1
                let p0: Float = w0 * logits[ra + x0[c]]
                let p1: Float = w1 * logits[ra + x1[c]]
                let top: Float = p0 + p1
                let q0: Float = w0 * logits[rb + x0[c]]
                let q1: Float = w1 * logits[rb + x1[c]]
                let bottom: Float = q0 + q1
                let t: Float = h0 * top
                let b: Float = h1 * bottom
                mask[r * width + c] = t + b > 0
            }
        }
        return mask
    }

    public static func sigmoid(_ logit: Float) -> Double { 1.0 / (1.0 + exp(-Double(logit))) }

    /// Indices by value, largest first; equal values keep their order.
    public static func stableDescending(_ values: [Double]) -> [Int] {
        values.indices.sorted { values[$0] > values[$1] || (values[$0] == values[$1] && $0 < $1) }
    }

    public static func boxIou(_ a: [Double], _ b: [Double]) -> Double {
        let ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        let iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        let inter = ix * iy
        if inter <= 0 { return 0 }
        let union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return union > 0 ? inter / union : 0
    }

    /// (x0, y0, x1, y1), half-open, of a mask's pixels; nil when it has none.
    public static func maskBox(_ mask: [Bool], width: Int, height: Int) -> [Int]? {
        var x0 = width, y0 = height, x1 = -1, y1 = -1
        for r in 0..<height {
            for c in 0..<width where mask[r * width + c] {
                x0 = min(x0, c); x1 = max(x1, c); y0 = min(y0, r); y1 = max(y1, r)
            }
        }
        return x1 < 0 ? nil : [x0, y0, x1 + 1, y1 + 1]
    }

    private static func countIn(_ a: [Bool], _ b: [Bool]?, width: Int, _ x0: Int, _ y0: Int, _ x1: Int, _ y1: Int) -> Int {
        var n = 0
        for r in y0..<y1 {
            for c in x0..<x1 {
                let i = r * width + c
                if a[i] && (b?[i] ?? true) { n += 1 }
            }
        }
        return n
    }

    /// Groups of views that are one object cut by tile seams: union-find on shared pixels.
    public static func mergeFragments(_ masks: [[Bool]], labels: [Int], clipped: [Bool], minShare: Double,
                                      width: Int, height: Int) -> [[Int]] {
        let n = masks.count
        var parent = Array(0..<n)
        func find(_ start: Int) -> Int {
            var i = start
            while parent[i] != i {
                parent[i] = parent[parent[i]]
                i = parent[i]
            }
            return i
        }
        let boxes = masks.map { maskBox($0, width: width, height: height) }
        let areas = (0..<n).map { i in boxes[i].map { b in countIn(masks[i], nil, width: width, b[0], b[1], b[2], b[3]) } ?? 0 }
        for i in 0..<n {
            for j in (i + 1)..<max(n, i + 1) {
                if labels[i] != labels[j] || !(clipped[i] || clipped[j]) { continue }
                let smaller = min(areas[i], areas[j])
                if smaller <= 0 { continue }
                let bi = boxes[i]!, bj = boxes[j]!
                let x0 = max(bi[0], bj[0]), y0 = max(bi[1], bj[1]), x1 = min(bi[2], bj[2]), y1 = min(bi[3], bj[3])
                if x0 >= x1 || y0 >= y1 { continue }
                let shared = countIn(masks[i], masks[j], width: width, x0, y0, x1, y1)
                if Double(shared) / Double(smaller) >= minShare {
                    let ri = find(i), rj = find(j)
                    if ri != rj { parent[ri] = rj }
                }
            }
        }
        var groups: [Int: [Int]] = [:]
        for i in 0..<n { groups[find(i), default: []].append(i) }
        return groups.keys.sorted().map { groups[$0]! }
    }

    /// Indices kept, ascending: most confident first, a box overlapping a kept box of the same label by more than
    /// `iou` is dropped.
    public static func mergeByBox(_ boxes: [[Double]], confidences: [Double], labels: [Int], iou: Double) -> [Int] {
        var keep: [Int] = []
        for i in stableDescending(confidences) {
            if keep.contains(where: { labels[i] == labels[$0] && boxIou(boxes[i], boxes[$0]) > iou }) { continue }
            keep.append(i)
        }
        return keep.sorted()
    }

    /// Indices kept, ascending: per class, most confident first, a mask overlapping a kept mask of its class by more
    /// than `iou` (intersection over union of pixels) is dropped.
    public static func dedupByMask(_ masks: [[Bool]], confidences: [Double], classes: [Int], iou: Double) -> [Int] {
        var kept: [Int] = []
        for cid in Set(classes).sorted() {
            let idx = masks.indices.filter { classes[$0] == cid }
            var mine: [Int] = []
            for local in stableDescending(idx.map { confidences[$0] }) {
                let i = idx[local]
                var dup = false
                for k in mine {
                    var inter = 0, union = 0
                    let a = masks[i], b = masks[k]
                    for p in 0..<a.count {
                        if a[p] && b[p] { inter += 1 }
                        if a[p] || b[p] { union += 1 }
                    }
                    if inter == 0 { continue }
                    if union > 0 && Double(inter) / Double(union) > iou { dup = true; break }
                }
                if !dup { mine.append(i) }
            }
            kept.append(contentsOf: mine)
        }
        return kept.sorted()
    }

    /// COCO uncompressed RLE counts of a mask: column-major runs, starting with a zero run.
    public static func encodeRle(_ mask: [Bool], width: Int, height: Int) -> [Int] {
        var counts: [Int] = []
        var current = false, run = 0
        for c in 0..<width {
            for r in 0..<height {
                let v = mask[r * width + c]
                if v != current { counts.append(run); run = 0; current = v }
                run += 1
            }
        }
        counts.append(run)
        return counts
    }
}
