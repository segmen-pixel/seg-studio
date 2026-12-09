// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors

import CoreML
import Foundation

/// One object found in an image.
public struct Instance {
    /// The project's class id.
    public let classId: Int
    public let className: String
    /// The detector's score for this object, between 0 and 1.
    public let confidence: Double
    /// Row-major, `width` x `height`: the image's size.
    public let mask: [Bool]
    public let width: Int
    public let height: Int

    public var area: Int { mask.reduce(0) { $0 + ($1 ? 1 : 0) } }

    /// (x, y, width, height) of the mask's pixels.
    public var boundingBox: (x: Int, y: Int, width: Int, height: Int) {
        let b = InstanceSteps.maskBox(mask, width: width, height: height)!
        return (b[0], b[1], b[2] - b[0], b[3] - b[1])
    }

    /// The mean of the mask's pixels: the area centroid, not the box centre.
    public var centroid: (x: Double, y: Double) {
        var sx = 0.0, sy = 0.0, n = 0.0
        for r in 0..<height {
            for c in 0..<width where mask[r * width + c] {
                sx += Double(c); sy += Double(r); n += 1
            }
        }
        return (sx / n, sy / n)
    }
}

/// One image's objects, most confident first.
public struct InstancePrediction {
    public let instances: [Instance]
    public var count: Int { instances.count }
    public func countsByClass() -> [Int: Int] { Dictionary(grouping: instances, by: { $0.classId }).mapValues { $0.count } }
}

/// An exported Seg-Studio counting model (Core ML) and its recipe, ready to predict: the results tab's objects for an
/// image. Follows docs/onnx_runtime.md step for step, as the Python runtime (seg_sdk.runtime.InstanceSegmenter)
/// does; Core ML runs the network, one view per prediction.
///
/// ```swift
/// let seg = try InstanceSegmenter(package: URL(fileURLWithPath: "my_counting_model"))
/// let result = try seg.predict(RGBImage(contentsOf: imageURL))
/// print(result.count)
/// ```
public final class InstanceSegmenter {
    /// The recipe this model was exported with.
    public let recipe: InstanceRecipe
    /// The Core ML model.
    public let model: MLModel
    /// The score a detection needs, between 0 and 1: the recipe's (the run's own) unless set.
    public var threshold: Double
    /// The results tab's confidence: once the objects are made, any whose score, rounded to four decimals, is
    /// below it is left out, as the tab leaves it out. The recipe's unless set; 0 keeps every object.
    public var minConfidence: Double
    private let size: Int, queries: Int, columns: Int, maskSize: Int, patch: Int, stride: Int
    private let stitch: Bool
    private let classOf: [Int: Int]
    private let names: [Int: String]

    /// A package folder, or the URL of its `inference_recipe.json`. The model is compiled on load. The CPU only
    /// (`Segmenter.cpuOnly()`) matches the results tab; the GPU and the Neural Engine compute in half precision.
    public convenience init(package: URL, configuration: MLModelConfiguration = Segmenter.cpuOnly()) throws {
        var isDirectory: ObjCBool = false
        FileManager.default.fileExists(atPath: package.path, isDirectory: &isDirectory)
        let recipeURL = isDirectory.boolValue ? package.appendingPathComponent("inference_recipe.json") : package
        let recipe = try InstanceRecipe.load(contentsOf: recipeURL)
        guard recipe.model.format == "coreml" else {
            throw RecipeError("this is a \(recipe.model.format) package; the Swift runtime runs Core ML packages")
        }
        let modelURL = recipeURL.deletingLastPathComponent().appendingPathComponent(recipe.model.file)
        let compiled = try MLModel.compileModel(at: modelURL)
        try self.init(recipe: recipe, model: MLModel(contentsOf: compiled, configuration: configuration))
    }

    /// A recipe and a model already loaded: for an app that bundles the model, which Xcode compiles.
    public init(recipe: InstanceRecipe, model: MLModel) throws {
        try recipe.validate()
        self.recipe = recipe
        self.model = model
        size = recipe.model.inputSize
        queries = recipe.model.numQueries
        columns = recipe.model.numLabelColumns
        maskSize = recipe.model.maskSize
        let tile = recipe.tiling.patchSize, step = recipe.tiling.stride
        patch = tile
        stride = step
        if let span = recipe.tiling.objectSpanPx, tile > 0 {
            stitch = span > tile - step
        } else {
            stitch = false
        }
        var map: [Int: Int] = [:]
        for (key, value) in recipe.categoryToClass {
            guard let category = Int(key) else { throw RecipeError("category \(key) is not a number") }
            map[category] = value
        }
        classOf = map
        names = Dictionary(recipe.classes.map { ($0.id, $0.name) }, uniquingKeysWith: { first, _ in first })
        threshold = recipe.decision.threshold
        minConfidence = recipe.decision.minConfidence ?? 0
    }

    /// One view through the network: masks at the view's size, scores, label columns and boxes, most confident first.
    public func detect(_ view: RGBImage, threshold: Double) throws
        -> (masks: [[Bool]], scores: [Double], labels: [Int], boxes: [[Double]]) {
        let h = view.height, w = view.width
        let input = InstanceSteps.networkInput(view, size: size, divisor: recipe.preprocess.divisor,
                                               mean: recipe.preprocess.mean, std: recipe.preprocess.std)
        let (boxes, logits, maskLogits) = try run(input)
        let pairs = queries * columns, planeSize = maskSize * maskSize
        let scores = logits.map(InstanceSteps.sigmoid)
        let order = InstanceSteps.stableDescending(scores)
        var masks: [[Bool]] = [], confs: [Double] = [], labels: [Int] = [], rects: [[Double]] = []
        for flat in order.prefix(min(recipe.decision.numSelect, pairs)) {
            let score = scores[flat]
            if !(score > threshold) { continue }
            let query = flat / columns, label = flat % columns
            let cx = Double(boxes[query * 4]), cy = Double(boxes[query * 4 + 1])
            let bw = Double(boxes[query * 4 + 2]), bh = Double(boxes[query * 4 + 3])
            let W = Double(w), H = Double(h)
            let rect = [min(max((cx - 0.5 * bw) * W, 0), W), min(max((cy - 0.5 * bh) * H, 0), H),
                        min(max((cx + 0.5 * bw) * W, 0), W), min(max((cy + 0.5 * bh) * H, 0), H)]
            masks.append(InstanceSteps.upsampleMask(maskLogits, offset: query * planeSize, maskSize: maskSize, height: h, width: w))
            confs.append(score)
            labels.append(label)
            rects.append(rect)
        }
        return (masks, confs, labels, rects)
    }

    private func tiled(_ image: RGBImage, threshold: Double) throws -> (masks: [[Bool]], scores: [Double], labels: [Int]) {
        let H = image.height, W = image.width, p = patch, seam = recipe.tiling.seamMargin
        var masks: [[Bool]] = [], confs: [Double] = [], labels: [Int] = [], clipped: [Bool] = []
        for y in InstanceSteps.tileStarts(H, patch: p, stride: stride) {
            for x in InstanceSteps.tileStarts(W, patch: p, stride: stride) {
                let view = try InstanceSteps.view(image, x: x, y: y, size: p)
                let d = try detect(view, threshold: threshold)
                for i in 0..<d.masks.count {
                    let r = d.boxes[i], X = Double(x), Y = Double(y), P = Double(p)
                    let x0 = r[0] + X, y0 = r[1] + Y, x1 = r[2] + X, y1 = r[3] + Y
                    let cut = (x > 0 && x0 <= X + seam) || (y > 0 && y0 <= Y + seam)
                        || (x + p < W && x1 >= X + P - seam) || (y + p < H && y1 >= Y + P - seam)
                    if cut && !stitch { continue }
                    var full = [Bool](repeating: false, count: H * W)
                    var any = false
                    for rr in 0..<min(p, H - y) {
                        for cc in 0..<min(p, W - x) where d.masks[i][rr * p + cc] {
                            full[(y + rr) * W + x + cc] = true
                            any = true
                        }
                    }
                    if !any { continue }
                    masks.append(full); confs.append(d.scores[i]); labels.append(d.labels[i]); clipped.append(cut)
                }
            }
        }
        if stitch && !masks.isEmpty {
            var mm: [[Bool]] = [], mc: [Double] = [], ml: [Int] = []
            for group in InstanceSteps.mergeFragments(masks, labels: labels, clipped: clipped,
                                                      minShare: recipe.tiling.fragmentShare, width: W, height: H) {
                var union = masks[group[0]]
                var best = group[0]
                for i in group.dropFirst() {
                    for k in 0..<union.count where masks[i][k] { union[k] = true }
                    if confs[i] > confs[best] { best = i }
                }
                mm.append(union); mc.append(confs[best]); ml.append(labels[best])
            }
            (masks, confs, labels) = (mm, mc, ml)
        }
        let boxes = masks.map { InstanceSteps.maskBox($0, width: W, height: H)!.map(Double.init) }
        let keep = InstanceSteps.mergeByBox(boxes, confidences: confs, labels: labels, iou: recipe.tiling.mergeIou)
        return (keep.map { masks[$0] }, keep.map { confs[$0] }, keep.map { labels[$0] })
    }

    /// The results tab's objects for one image, most confident first. `threshold` overrides ``threshold`` for this call.
    public func predict(_ image: RGBImage, threshold: Double? = nil) throws -> InstancePrediction {
        let thr = threshold ?? self.threshold
        guard thr > 0 && thr < 1 else { throw RecipeError("a threshold is between 0 and 1") }
        let masks: [[Bool]], confs: [Double], labels: [Int]
        if patch > 0 {
            (masks, confs, labels) = try tiled(image, threshold: thr)
        } else {
            let d = try detect(image, threshold: thr)
            (masks, confs, labels) = (d.masks, d.scores, d.labels)
        }
        let classes = labels.map { label -> Int in
            if let c = classOf[label + 1], c != 0 { return c }
            return recipe.defaultClass
        }
        let kept = InstanceSteps.dedupByMask(masks, confidences: confs, classes: classes, iou: recipe.dedup.iou)
        let ordered = InstanceSteps.stableDescending(kept.map { confs[$0] }).map { kept[$0] }
        var instances: [Instance] = []
        for i in ordered where masks[i].contains(true) {
            if minConfidence > 0 && (confs[i] * 10000).rounded(.toNearestOrEven) / 10000 < minConfidence { continue }
            let cid = classes[i]
            instances.append(Instance(classId: cid, className: names[cid] ?? "class\(cid)", confidence: confs[i],
                                      mask: masks[i], width: image.width, height: image.height))
        }
        return InstancePrediction(instances: instances)
    }

    /// Core ML on one view: boxes (queries x 4), class logits (queries x columns), mask logits (queries x m x m).
    private func run(_ input: [Float]) throws -> (boxes: [Float], logits: [Float], masks: [Float]) {
        let array = try MLMultiArray(shape: [1, 3, NSNumber(value: size), NSNumber(value: size)], dataType: .float32)
        let strides = array.strides.map { $0.intValue }
        guard strides == [3 * size * size, size * size, size, 1] else { throw RecipeError("Core ML gave an input array with gaps") }
        let dst = array.dataPointer.bindMemory(to: Float.self, capacity: input.count)
        input.withUnsafeBufferPointer { dst.update(from: $0.baseAddress!, count: input.count) }
        let features = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: [recipe.model.input: MLFeatureValue(multiArray: array)]))
        let o = recipe.model.outputs
        return (try read(features, o.boxes, [queries, 4]), try read(features, o.logits, [queries, columns]),
                try read(features, o.masks, [queries, maskSize, maskSize]))
    }

    /// An output of the given trailing shape, read through its strides in whatever type Core ML returns.
    private func read(_ features: MLFeatureProvider, _ name: String, _ dims: [Int]) throws -> [Float] {
        guard let out = features.featureValue(for: name)?.multiArrayValue else {
            throw RecipeError("the model has no output named \(name)")
        }
        let shape = out.shape.map { $0.intValue }, strides = out.strides.map { $0.intValue }
        guard shape.count >= dims.count, Array(shape.suffix(dims.count)) == dims,
              shape.dropLast(dims.count).allSatisfy({ $0 == 1 }) else {
            throw RecipeError("output \(name) is \(shape), not \(dims)")
        }
        let st = Array(strides.suffix(dims.count))
        let total = dims.reduce(1, *)
        var values = [Float](repeating: 0, count: total)
        var index = [Int](repeating: 0, count: dims.count)
        func offset() -> Int { zip(index, st).reduce(0) { $0 + $1.0 * $1.1 } }
        func advance() {
            var d = dims.count - 1
            while d >= 0 {
                index[d] += 1
                if index[d] < dims[d] { return }
                index[d] = 0
                d -= 1
            }
        }
        switch out.dataType {
        case .float32:
            let src = out.dataPointer.bindMemory(to: Float.self, capacity: out.count)
            for i in 0..<total { values[i] = src[offset()]; advance() }
        case .double:
            let src = out.dataPointer.bindMemory(to: Double.self, capacity: out.count)
            for i in 0..<total { values[i] = Float(src[offset()]); advance() }
        default:
            let lead = [NSNumber](repeating: 0, count: shape.count - dims.count)
            for i in 0..<total { values[i] = out[lead + index.map { NSNumber(value: $0) }].floatValue; advance() }
        }
        return values
    }
}
