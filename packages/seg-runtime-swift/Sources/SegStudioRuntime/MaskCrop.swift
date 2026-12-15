// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors

import Foundation

/// A mask kept at its object's own size: the image's pixels inside `x ..< x + width`, `y ..< y + height`, which is
/// the bounding box of the pixels set.
///
/// A photo-sized `[Bool]` per object costs the photo's size for each object, whatever the object's size: on a
/// camera frame with many objects that is seconds and gigabytes. The steps below make the decisions of the
/// photo-sized ones (``InstanceSteps/mergeFragments(_:labels:clipped:minShare:width:height:)``,
/// ``InstanceSteps/dedupByMask(_:confidences:classes:iou:)``) on these, with the same pixels counted.
public struct MaskCrop: Equatable {
    /// The box's left and top edge, in the image's pixels.
    public let x: Int, y: Int
    public let width: Int, height: Int
    /// Row-major, `width` x `height`.
    public let bits: [Bool]
    /// The number of pixels set.
    public let area: Int

    public init(x: Int, y: Int, width: Int, height: Int, bits: [Bool], area: Int) {
        precondition(bits.count == width * height, "a crop's bits are its width times its height")
        self.x = x; self.y = y; self.width = width; self.height = height; self.bits = bits; self.area = area
    }

    /// (x, y, width, height) of the pixels set.
    public var boundingBox: (x: Int, y: Int, width: Int, height: Int) { (x, y, width, height) }

    /// The mean of the pixels set, in the image's pixels: the area centroid, not the box centre.
    public var centroid: (x: Double, y: Double) {
        var sx = 0.0, sy = 0.0, n = 0.0
        bits.withUnsafeBufferPointer { b in
            for r in 0..<height {
                let base = r * width
                for c in 0..<width where b[base + c] {
                    sx += Double(x + c); sy += Double(y + r); n += 1
                }
            }
        }
        return (sx / n, sy / n)
    }

    /// Whether the image's pixel (`px`, `py`) is set.
    public func contains(x px: Int, y py: Int) -> Bool {
        px >= x && px < x + width && py >= y && py < y + height && bits[(py - y) * width + (px - x)]
    }

    /// The same pixels moved by (`dx`, `dy`): a tile's mask placed in its photo.
    public func offset(dx: Int, dy: Int) -> MaskCrop {
        MaskCrop(x: x + dx, y: y + dy, width: width, height: height, bits: bits, area: area)
    }

    /// The photo-sized mask: row-major, `imageWidth` x `imageHeight`.
    public func expanded(imageWidth: Int, imageHeight: Int) -> [Bool] {
        var full = [Bool](repeating: false, count: imageWidth * imageHeight)
        full.withUnsafeMutableBufferPointer { o in
            bits.withUnsafeBufferPointer { s in
                for r in 0..<height {
                    let dst = (y + r) * imageWidth + x, src = r * width
                    for c in 0..<width { o[dst + c] = s[src + c] }
                }
            }
        }
        return full
    }
}

extension InstanceSteps {
    /// The crop of a row-major mask of `width` x `height`; nil when it has no pixel set.
    public static func crop(_ mask: [Bool], width: Int, height: Int) -> MaskCrop? {
        mask.withUnsafeBufferPointer { tightCrop($0, stride: width, x0: 0, y0: 0, columns: width, rows: height) }
    }

    /// The tight crop of the `columns` x `rows` window of `buffer` whose first pixel is the image's (`x0`, `y0`).
    static func tightCrop(_ buffer: UnsafeBufferPointer<Bool>, stride: Int, x0: Int, y0: Int, columns: Int, rows: Int) -> MaskCrop? {
        var c0 = columns, c1 = -1, r0 = rows, r1 = -1, area = 0
        for r in 0..<rows {
            let base = r * stride
            for c in 0..<columns where buffer[base + c] {
                if c < c0 { c0 = c }
                if c > c1 { c1 = c }
                if r < r0 { r0 = r }
                r1 = r
                area += 1
            }
        }
        if c1 < 0 { return nil }
        let w = c1 - c0 + 1, h = r1 - r0 + 1
        var bits = [Bool](repeating: false, count: w * h)
        bits.withUnsafeMutableBufferPointer { o in
            for r in 0..<h {
                let src = (r0 + r) * stride + c0, dst = r * w
                for c in 0..<w { o[dst + c] = buffer[src + c] }
            }
        }
        return MaskCrop(x: x0 + c0, y: y0 + r0, width: w, height: h, bits: bits, area: area)
    }

    /// ``upsampleMask(_:offset:maskSize:height:width:)`` kept at the object's own size: the same pixels, of which
    /// only the first `clipWidth` columns and `clipHeight` rows are looked at (a tile that reaches past its photo).
    /// nil when no pixel is set.
    ///
    /// A pixel is a weighted mean of four logits, so it can be above zero only where one of them is: the rows and
    /// columns that no positive logit reaches are left out without being computed.
    public static func upsampleMaskCrop(_ logits: [Float], offset: Int, maskSize: Int, height: Int, width: Int,
                                        clipHeight: Int? = nil, clipWidth: Int? = nil) -> MaskCrop? {
        let rows = min(height, clipHeight ?? height), columns = min(width, clipWidth ?? width)
        guard rows > 0, columns > 0 else { return nil }
        // The logits' own rows and columns that hold a positive value.
        var ly0 = maskSize, ly1 = -1, lx0 = maskSize, lx1 = -1
        logits.withUnsafeBufferPointer { l in
            for r in 0..<maskSize {
                let base = offset + r * maskSize
                for c in 0..<maskSize where l[base + c] > 0 {
                    if c < lx0 { lx0 = c }
                    if c > lx1 { lx1 = c }
                    if r < ly0 { ly0 = r }
                    ly1 = r
                }
            }
        }
        if lx1 < 0 { return nil }
        let (y0, y1, ly) = linearIndex(maskSize, height), (x0, x1, lx) = linearIndex(maskSize, width)
        // Source indices grow with the output position, so the positions a positive logit reaches are one run.
        func reach(_ i0: [Int], _ i1: [Int], _ lo: Int, _ hi: Int, _ limit: Int) -> Range<Int>? {
            var first = 0
            while first < limit && i1[first] < lo { first += 1 }
            var last = limit - 1
            while last >= first && i0[last] > hi { last -= 1 }
            return first <= last ? first..<(last + 1) : nil
        }
        guard let rr = reach(y0, y1, ly0, ly1, rows), let cr = reach(x0, x1, lx0, lx1, columns) else { return nil }
        let w = cr.count, h = rr.count
        var window = [Bool](repeating: false, count: w * h)
        logits.withUnsafeBufferPointer { l in
            window.withUnsafeMutableBufferPointer { out in
                for r in rr {
                    let h1 = ly[r], h0: Float = 1 - h1
                    let ra = offset + y0[r] * maskSize, rb = offset + y1[r] * maskSize
                    let dst = (r - rr.lowerBound) * w - cr.lowerBound
                    for c in cr {
                        let w1 = lx[c], w0: Float = 1 - w1
                        let p0: Float = w0 * l[ra + x0[c]]
                        let p1: Float = w1 * l[ra + x1[c]]
                        let top: Float = p0 + p1
                        let q0: Float = w0 * l[rb + x0[c]]
                        let q1: Float = w1 * l[rb + x1[c]]
                        let bottom: Float = q0 + q1
                        let t: Float = h0 * top
                        let b: Float = h1 * bottom
                        out[dst + c] = t + b > 0
                    }
                }
            }
        }
        return window.withUnsafeBufferPointer {
            tightCrop($0, stride: w, x0: cr.lowerBound, y0: rr.lowerBound, columns: w, rows: h)
        }
    }

    /// The number of pixels set in both.
    public static func sharedPixels(_ a: MaskCrop, _ b: MaskCrop) -> Int {
        let x0 = max(a.x, b.x), y0 = max(a.y, b.y)
        let x1 = min(a.x + a.width, b.x + b.width), y1 = min(a.y + a.height, b.y + b.height)
        if x0 >= x1 || y0 >= y1 { return 0 }
        var n = 0
        a.bits.withUnsafeBufferPointer { pa in
            b.bits.withUnsafeBufferPointer { pb in
                for r in y0..<y1 {
                    let ia = (r - a.y) * a.width + (x0 - a.x), ib = (r - b.y) * b.width + (x0 - b.x)
                    for c in 0..<(x1 - x0) where pa[ia + c] && pb[ib + c] { n += 1 }
                }
            }
        }
        return n
    }

    /// The pixels set in any of `group`, which is not empty.
    public static func union(_ group: [MaskCrop]) -> MaskCrop {
        if group.count == 1 { return group[0] }
        let x0 = group.map { $0.x }.min()!, y0 = group.map { $0.y }.min()!
        let x1 = group.map { $0.x + $0.width }.max()!, y1 = group.map { $0.y + $0.height }.max()!
        let w = x1 - x0
        var bits = [Bool](repeating: false, count: w * (y1 - y0))
        bits.withUnsafeMutableBufferPointer { o in
            for g in group {
                g.bits.withUnsafeBufferPointer { s in
                    for r in 0..<g.height {
                        let dst = (g.y - y0 + r) * w + (g.x - x0), src = r * g.width
                        for c in 0..<g.width where s[src + c] { o[dst + c] = true }
                    }
                }
            }
        }
        var area = 0
        for v in bits where v { area += 1 }
        return MaskCrop(x: x0, y: y0, width: w, height: y1 - y0, bits: bits, area: area)
    }

    /// ``mergeFragments(_:labels:clipped:minShare:width:height:)`` on crops: the same groups.
    public static func mergeFragments(_ crops: [MaskCrop], labels: [Int], clipped: [Bool], minShare: Double) -> [[Int]] {
        let n = crops.count
        var parent = Array(0..<n)
        func find(_ start: Int) -> Int {
            var i = start
            while parent[i] != i {
                parent[i] = parent[parent[i]]
                i = parent[i]
            }
            return i
        }
        for i in 0..<n {
            for j in (i + 1)..<max(n, i + 1) {
                if labels[i] != labels[j] || !(clipped[i] || clipped[j]) { continue }
                let smaller = min(crops[i].area, crops[j].area)
                if smaller <= 0 { continue }
                let shared = sharedPixels(crops[i], crops[j])
                if shared == 0 { continue }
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

    /// ``dedupByMask(_:confidences:classes:iou:)`` on crops: the same indices kept.
    public static func dedupByMask(_ crops: [MaskCrop], confidences: [Double], classes: [Int], iou: Double) -> [Int] {
        var kept: [Int] = []
        for cid in Set(classes).sorted() {
            let idx = crops.indices.filter { classes[$0] == cid }
            var mine: [Int] = []
            for local in stableDescending(idx.map { confidences[$0] }) {
                let i = idx[local]
                var dup = false
                for k in mine {
                    let inter = sharedPixels(crops[i], crops[k])
                    if inter == 0 { continue }
                    let union = crops[i].area + crops[k].area - inter
                    if union > 0 && Double(inter) / Double(union) > iou { dup = true; break }
                }
                if !dup { mine.append(i) }
            }
            kept.append(contentsOf: mine)
        }
        return kept.sorted()
    }
}
