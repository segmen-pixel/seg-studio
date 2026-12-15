// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import CoreML
import Foundation

/// An exported Seg-Studio Core ML package and its recipe, ready to predict: the results tab's mask for an image.
/// Follows docs/onnx_runtime.md step for step, as the Python runtime (seg_sdk.runtime) does; Core ML runs the
/// network, one patch per prediction, a batch of patches at a time.
///
/// ```swift
/// let seg = try Segmenter(package: URL(fileURLWithPath: "my_model"))   // the unzipped package folder
/// let result = try seg.predict(RGBImage(contentsOf: imageURL))
/// let mask = result.mask                                              // class id per pixel, the image's size
/// ```
public final class Segmenter {
    /// The recipe this model was exported with.
    public let recipe: InferenceRecipe
    /// The Core ML model.
    public let model: MLModel
    /// Patches per call to Core ML. It changes speed and memory, not the mask.
    public var batchSize = 16

    private let classes: Int, os: Int, patch: Int, stride: Int, margin: Int, patchOut: Int
    private let suppress: [Bool]
    private let weight: [Float]

    /// The CPU only: the configuration that matches the results tab. The GPU and the Neural Engine
    /// (`.all`) are faster and compute in half precision, which moves pixels near the threshold.
    public static func cpuOnly() -> MLModelConfiguration {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuOnly
        return configuration
    }

    /// A package folder, or the URL of its `inference_recipe.json`. The model is compiled on load.
    public convenience init(package: URL, configuration: MLModelConfiguration = Segmenter.cpuOnly()) throws {
        var isDirectory: ObjCBool = false
        FileManager.default.fileExists(atPath: package.path, isDirectory: &isDirectory)
        let recipeURL = isDirectory.boolValue ? package.appendingPathComponent("inference_recipe.json") : package
        let recipe = try InferenceRecipe.load(contentsOf: recipeURL)
        guard recipe.model.format == "coreml" else {
            throw RecipeError("this is a \(recipe.model.format) package; the Swift runtime runs Core ML packages")
        }
        let modelURL = recipeURL.deletingLastPathComponent().appendingPathComponent(recipe.model.file)
        let compiled = try MLModel.compileModel(at: modelURL)
        try self.init(recipe: recipe, model: MLModel(contentsOf: compiled, configuration: configuration))
    }

    /// A recipe and a model already loaded: for an app that bundles the model, which Xcode compiles.
    public init(recipe: InferenceRecipe, model: MLModel) throws {
        try recipe.validate()
        self.recipe = recipe
        self.model = model
        classes = recipe.model.numClasses
        os = recipe.model.outputStride
        patch = recipe.slidingWindow.patchSize
        stride = recipe.slidingWindow.stride
        margin = recipe.slidingWindow.margin
        patchOut = patch / os
        weight = Steps.gaussianWeight(patchOut, sigma: recipe.slidingWindow.blendSigma)
        var s = [Bool](repeating: false, count: classes)
        for c in recipe.decision.inactiveClasses where c >= 0 && c < classes { s[c] = true }
        suppress = s
    }

    /// The results tab's mask for one image, at the size it came in at.
    public func predict(_ image: RGBImage) throws -> Prediction {
        let rgb = try recipe.preprocess.resize.map { try PillowLanczos.resize(image, width: $0.width, height: $0.height) } ?? image
        let (probs, ph, pw) = try probabilities(rgb)
        let small = Steps.decide(probs, classes: classes, height: ph, width: pw, threshold: recipe.decision.threshold,
                                 background: recipe.decision.backgroundClass,
                                 rule: recipe.decision.thresholdRule)
        var mask = Steps.nearestResize(small, srcWidth: pw, srcHeight: ph, width: image.width, height: image.height)
        Steps.sizeFilter(&mask, width: image.width, height: image.height, minArea: recipe.postprocess.minArea,
                         maxArea: recipe.postprocess.maxArea, background: recipe.decision.backgroundClass)
        return Prediction(mask: mask, width: image.width, height: image.height, probabilities: probs, classes: classes,
                          probabilityWidth: pw, probabilityHeight: ph, classList: recipe.classes)
    }

    /// Steps 2 to 8: blended probabilities, (classes, height / output_stride, width / output_stride), class planes
    /// one after another.
    public func probabilities(_ rgb: RGBImage) throws -> (values: [Float], height: Int, width: Int) {
        let H = rgb.height, W = rgb.width, p = patch, s = stride, m = margin, po = patchOut
        let hEff = H + 2 * m, wEff = W + 2 * m
        let hPad = Steps.paddedSize(hEff, patch: p, stride: s), wPad = Steps.paddedSize(wEff, patch: p, stride: s)
        // A padded row or column back to the image's: the margin first, then the grid's own padding, each
        // mirrored about the edge of what it was added to.
        let rows = (0..<hPad).map { Steps.reflect(($0 < hEff ? $0 : Steps.reflect($0, hEff)) - m, H) }
        let cols = (0..<wPad).map { Steps.reflect(($0 < wEff ? $0 : Steps.reflect($0, wEff)) - m, W) }
        var positions: [(Int, Int)] = []
        for y in Swift.stride(from: 0, through: hPad - p, by: s) {
            for x in Swift.stride(from: 0, through: wPad - p, by: s) { positions.append((y, x)) }
        }

        let outH = hPad / os, outW = wPad / os, plane = outH * outW
        var accum = [Float](repeating: 0, count: classes * plane)
        var count = [Float](repeating: 0, count: plane)
        let scale = Float(recipe.preprocess.scale)
        let mean = recipe.preprocess.mean.map { Float($0) }, std = recipe.preprocess.std.map { Float($0) }
        let inactive = Float(recipe.decision.inactiveLogit)
        let patchPixels = p * p, outPixels = po * po
        var exps = [Float](repeating: 0, count: classes)
        let data = rgb.data

        var start = 0
        while start < positions.count {
            let b = min(max(1, batchSize), positions.count - start)
            var batch = [Float](repeating: 0, count: b * 3 * patchPixels)
            for j in 0..<b {
                let (y0, x0) = positions[start + j]
                for ch in 0..<3 {
                    let o = (j * 3 + ch) * patchPixels
                    for py in 0..<p {
                        let rowBase = rows[y0 + py] * W
                        for px in 0..<p {
                            var v = Float(data[(rowBase + cols[x0 + px]) * 3 + ch])
                            v *= scale
                            v -= mean[ch]
                            v /= std[ch]
                            batch[o + py * p + px] = v
                        }
                    }
                }
            }
            var logits = try run(batch, count: b)
            for j in 0..<b {
                let (y0, x0) = positions[start + j]
                let oy = y0 / os, ox = x0 / os, lo = j * classes * outPixels
                for k in 0..<outPixels {
                    var top = -Float.infinity
                    for c in 0..<classes {
                        let li = lo + c * outPixels + k
                        if suppress[c] { logits[li] = inactive }
                        if logits[li] > top { top = logits[li] }
                    }
                    var denom: Float = 0
                    for c in 0..<classes {
                        exps[c] = expf(logits[lo + c * outPixels + k] - top)
                        denom += exps[c]
                    }
                    if denom == 0 { denom = 1 }
                    let w = weight[k]
                    let ai = (oy + k / po) * outW + ox + k % po
                    for c in 0..<classes { accum[c * plane + ai] += exps[c] / denom * w }
                    count[ai] += w
                }
            }
            start += b
        }

        let mo = m / os, height = H / os, width = W / os
        var probs = [Float](repeating: 0, count: classes * height * width)
        for c in 0..<classes {
            for y in 0..<height {
                for x in 0..<width {
                    let ai = (mo + y) * outW + mo + x
                    probs[(c * height + y) * width + x] = accum[c * plane + ai] / max(count[ai], 1e-6)
                }
            }
        }
        return (probs, height, width)
    }

    /// Core ML on `count` patches: a batch of single-patch predictions. Logits, (count, classes, po, po).
    private func run(_ batch: [Float], count: Int) throws -> [Float] {
        let p = patch, inPerPatch = 3 * p * p, outPerPatch = classes * patchOut * patchOut
        var providers: [MLFeatureProvider] = []
        for j in 0..<count {
            let array = try MLMultiArray(shape: [1, 3, NSNumber(value: p), NSNumber(value: p)], dataType: .float32)
            let strides = array.strides.map { $0.intValue }
            guard strides == [inPerPatch, p * p, p, 1] else { throw RecipeError("Core ML gave an input array with gaps") }
            let dst = array.dataPointer.bindMemory(to: Float.self, capacity: inPerPatch)
            batch.withUnsafeBufferPointer { src in
                dst.update(from: src.baseAddress! + j * inPerPatch, count: inPerPatch)
            }
            providers.append(try MLDictionaryFeatureProvider(dictionary: [recipe.model.input: MLFeatureValue(multiArray: array)]))
        }
        let results = try model.predictions(fromBatch: MLArrayBatchProvider(array: providers))
        var logits = [Float](repeating: 0, count: count * outPerPatch)
        for j in 0..<count {
            guard let out = results.features(at: j).featureValue(for: recipe.model.output)?.multiArrayValue else {
                throw RecipeError("the model has no output named \(recipe.model.output)")
            }
            try copyLogits(out, into: &logits, at: j * outPerPatch)
        }
        return logits
    }

    /// One patch's (classes, po, po) logits, read through the array's strides in whatever type Core ML returns.
    private func copyLogits(_ out: MLMultiArray, into logits: inout [Float], at offset: Int) throws {
        let shape = out.shape.map { $0.intValue }, strides = out.strides.map { $0.intValue }
        guard shape.count >= 3, Array(shape.suffix(3)) == [classes, patchOut, patchOut],
              shape.dropLast(3).allSatisfy({ $0 == 1 }) else {
            throw RecipeError("the model returned \(shape), not [1, \(classes), \(patchOut), \(patchOut)]")
        }
        let sc = strides[strides.count - 3], sy = strides[strides.count - 2], sx = strides[strides.count - 1]
        let span = (classes - 1) * sc + (patchOut - 1) * sy + (patchOut - 1) * sx + 1
        func copy<T>(_ type: T.Type, _ convert: (T) -> Float) {
            let src = out.dataPointer.bindMemory(to: T.self, capacity: span)
            var i = offset
            for c in 0..<classes {
                for y in 0..<patchOut {
                    for x in 0..<patchOut {
                        logits[i] = convert(src[c * sc + y * sy + x * sx])
                        i += 1
                    }
                }
            }
        }
        switch out.dataType {
        case .float32: copy(Float.self) { $0 }
        case .double: copy(Double.self) { Float($0) }
        default:
            let lead = [NSNumber](repeating: 0, count: shape.count - 3)
            var i = offset
            for c in 0..<classes {
                for y in 0..<patchOut {
                    for x in 0..<patchOut {
                        logits[i] = out[lead + [NSNumber(value: c), NSNumber(value: y), NSNumber(value: x)]].floatValue
                        i += 1
                    }
                }
            }
        }
    }
}
