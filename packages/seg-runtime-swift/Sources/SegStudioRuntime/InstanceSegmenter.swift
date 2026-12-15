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

/// One object found in an image, its mask kept at the object's own size.
public struct CroppedInstance {
    /// The project's class id.
    public let classId: Int
    public let className: String
    /// The detector's score for this object, between 0 and 1.
    public let confidence: Double
    /// The object's pixels, in the image's coordinates.
    public let mask: MaskCrop

    public var area: Int { mask.area }
    /// (x, y, width, height) of the mask's pixels.
    public var boundingBox: (x: Int, y: Int, width: Int, height: Int) { mask.boundingBox }
    /// The mean of the mask's pixels: the area centroid, not the box centre.
    public var centroid: (x: Double, y: Double) { mask.centroid }
}

/// One image's objects, most confident first, each mask at its object's own size: what ``InstancePrediction``
/// holds, without a photo-sized mask per object.
public struct CroppedInstancePrediction {
    public let instances: [CroppedInstance]
    /// The image's size.
    public let width: Int
    public let height: Int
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

    /// A package folder, or the URL of its `inference_recipe.json`. The model is compiled on load.
    ///
    /// A neural network (`model.mlmodel`) computes in full precision on the CPU only (`Segmenter.cpuOnly()`), which
    /// is what matches the results tab; its GPU and Neural Engine compute in half precision. An ML program
    /// (`model.mlpackage`) computes in its own precision wherever it runs: the recipe's `compute.units` names the
    /// widest configuration that is expected to keep the results tab's count.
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

    /// ``detect(_:threshold:)`` with each mask at its object's own size, in the view's coordinates; nil for a
    /// detection with no pixel set. Only the first `clipWidth` columns and `clipHeight` rows of the view are
    /// looked at (a tile that reaches past its photo).
    public func detectCropped(_ view: RGBImage, threshold: Double, clipWidth: Int? = nil, clipHeight: Int? = nil) throws
        -> (masks: [MaskCrop?], scores: [Double], labels: [Int], boxes: [[Double]]) {
        let h = view.height, w = view.width
        let input = InstanceSteps.networkInput(view, size: size, divisor: recipe.preprocess.divisor,
                                               mean: recipe.preprocess.mean, std: recipe.preprocess.std)
        let (boxes, logits, maskLogits) = try run(input)
        let pairs = queries * columns, planeSize = maskSize * maskSize
        let scores = logits.map(InstanceSteps.sigmoid)
        let order = InstanceSteps.stableDescending(scores)
        var masks: [MaskCrop?] = [], confs: [Double] = [], labels: [Int] = [], rects: [[Double]] = []
        for flat in order.prefix(min(recipe.decision.numSelect, pairs)) {
            let score = scores[flat]
            if !(score > threshold) { continue }
            let query = flat / columns, label = flat % columns
            let cx = Double(boxes[query * 4]), cy = Double(boxes[query * 4 + 1])
            let bw = Double(boxes[query * 4 + 2]), bh = Double(boxes[query * 4 + 3])
            let W = Double(w), H = Double(h)
            let rect = [min(max((cx - 0.5 * bw) * W, 0), W), min(max((cy - 0.5 * bh) * H, 0), H),
                        min(max((cx + 0.5 * bw) * W, 0), W), min(max((cy + 0.5 * bh) * H, 0), H)]
            masks.append(InstanceSteps.upsampleMaskCrop(maskLogits, offset: query * planeSize, maskSize: maskSize,
                                                        height: h, width: w, clipHeight: clipHeight, clipWidth: clipWidth))
            confs.append(score)
            labels.append(label)
            rects.append(rect)
        }
        return (masks, confs, labels, rects)
    }

    private func tiled(_ image: RGBImage, threshold: Double) throws -> (masks: [MaskCrop], scores: [Double], labels: [Int]) {
        let H = image.height, W = image.width, p = patch, seam = recipe.tiling.seamMargin
        let byMask = recipe.tiling.seamTest == "mask"
        var masks: [MaskCrop] = [], confs: [Double] = [], labels: [Int] = [], clipped: [Bool] = []
        for y in InstanceSteps.tileStarts(H, patch: p, stride: stride) {
            for x in InstanceSteps.tileStarts(W, patch: p, stride: stride) {
                let view = try InstanceSteps.view(image, x: x, y: y, size: p)
                // Where the image ends inside the tile, the view is mirrored: only the image's part counts.
                let d = try detectCropped(view, threshold: threshold, clipWidth: min(p, W - x), clipHeight: min(p, H - y))
                for i in 0..<d.masks.count {
                    var r = d.boxes[i]
                    if byMask {
                        // The extent of the mask's own pixels: the crop is the image's part of the tile already.
                        guard let own = d.masks[i] else { continue }
                        r = [Double(own.x), Double(own.y), Double(own.x + own.width), Double(own.y + own.height)]
                    }
                    let X = Double(x), Y = Double(y), P = Double(p)
                    let x0 = r[0] + X, y0 = r[1] + Y, x1 = r[2] + X, y1 = r[3] + Y
                    let cut = (x > 0 && x0 <= X + seam) || (y > 0 && y0 <= Y + seam)
                        || (x + p < W && x1 >= X + P - seam) || (y + p < H && y1 >= Y + P - seam)
                    if cut && !stitch { continue }
                    guard let mask = d.masks[i] else { continue }
                    masks.append(mask.offset(dx: x, dy: y)); confs.append(d.scores[i]); labels.append(d.labels[i]); clipped.append(cut)
                }
            }
        }
        if stitch && !masks.isEmpty {
            var mm: [MaskCrop] = [], mc: [Double] = [], ml: [Int] = []
            for group in InstanceSteps.mergeFragments(masks, labels: labels, clipped: clipped,
                                                      minShare: recipe.tiling.fragmentShare) {
                var best = group[0]
                for i in group.dropFirst() where confs[i] > confs[best] { best = i }
                mm.append(InstanceSteps.union(group.map { masks[$0] })); mc.append(confs[best]); ml.append(labels[best])
            }
            (masks, confs, labels) = (mm, mc, ml)
        }
        let boxes = masks.map { [Double($0.x), Double($0.y), Double($0.x + $0.width), Double($0.y + $0.height)] }
        let keep = InstanceSteps.mergeByBox(boxes, confidences: confs, labels: labels, iou: recipe.tiling.mergeIou)
        return (keep.map { masks[$0] }, keep.map { confs[$0] }, keep.map { labels[$0] })
    }

    /// The results tab's objects for one image, most confident first. `threshold` overrides ``threshold`` for this call.
    ///
    /// Each object carries a mask of the image's size. On a camera frame, or with many objects, prefer
    /// ``predictCropped(_:threshold:)``: the same objects without a photo-sized mask each.
    public func predict(_ image: RGBImage, threshold: Double? = nil) throws -> InstancePrediction {
        let cropped = try predictCropped(image, threshold: threshold)
        return InstancePrediction(instances: cropped.instances.map {
            Instance(classId: $0.classId, className: $0.className, confidence: $0.confidence,
                     mask: $0.mask.expanded(imageWidth: image.width, imageHeight: image.height),
                     width: image.width, height: image.height)
        })
    }

    /// The results tab's objects for one image, most confident first, each mask at its object's own size.
    /// `threshold` overrides ``threshold`` for this call. The objects, their order and their pixels are those of
    /// ``predict(_:threshold:)``.
    public func predictCropped(_ image: RGBImage, threshold: Double? = nil) throws -> CroppedInstancePrediction {
        let thr = threshold ?? self.threshold
        guard thr > 0 && thr < 1 else { throw RecipeError("a threshold is between 0 and 1") }
        var masks: [MaskCrop] = [], confs: [Double] = [], labels: [Int] = []
        if patch > 0 {
            (masks, confs, labels) = try tiled(image, threshold: thr)
        } else {
            let d = try detectCropped(image, threshold: thr)
            // A detection with no pixel set is no object, and shares no pixel with one: it is left out here.
            for i in 0..<d.masks.count {
                guard let mask = d.masks[i] else { continue }
                masks.append(mask); confs.append(d.scores[i]); labels.append(d.labels[i])
            }
        }
        let classes = labels.map { label -> Int in
            if let c = classOf[label + 1], c != 0 { return c }
            return recipe.defaultClass
        }
        let kept = InstanceSteps.dedupByMask(masks, confidences: confs, classes: classes, iou: recipe.dedup.iou)
        let ordered = InstanceSteps.stableDescending(kept.map { confs[$0] }).map { kept[$0] }
        var instances: [CroppedInstance] = []
        for i in ordered where masks[i].area > 0 {
            if minConfidence > 0 && (confs[i] * 10000).rounded(.toNearestOrEven) / 10000 < minConfidence { continue }
            let cid = classes[i]
            instances.append(CroppedInstance(classId: cid, className: names[cid] ?? "class\(cid)", confidence: confs[i],
                                             mask: masks[i]))
        }
        return CroppedInstancePrediction(instances: instances, width: image.width, height: image.height)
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

    /// An output of the given trailing shape, in whatever type Core ML returns.
    private func read(_ features: MLFeatureProvider, _ name: String, _ dims: [Int]) throws -> [Float] {
        guard let out = features.featureValue(for: name)?.multiArrayValue else {
            throw RecipeError("the model has no output named \(name)")
        }
        return try MultiArrayReading.floats(out, trailing: dims, name: name)
    }
}
