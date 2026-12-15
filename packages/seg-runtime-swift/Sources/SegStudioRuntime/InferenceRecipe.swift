// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import Foundation

/// The recipe cannot be followed by this runtime.
public struct RecipeError: Error, CustomStringConvertible {
    public let description: String
    public init(_ description: String) { self.description = description }
}

/// The inference recipe Seg-Studio exports beside the network (`inference_recipe.json`): every number the
/// results tab applies around it. docs/onnx_runtime.md is its reference.
public struct InferenceRecipe: Codable {
    /// The schema name every recipe carries.
    public static let schemaName = "seg-studio/inference-recipe"
    /// The newest recipe version this runtime follows. Version 2 added `decision.threshold_rule`; a version 1
    /// recipe names no rule and is decided under `argmax_cut`, as it always was.
    public static let supportedVersion = 2

    public struct Model: Codable {
        public var file: String
        public var format: String = "onnx"
        public var precision: String? = "fp32"
        public var input: String = "input"
        public var output: String = "logits"
        public var channels: Int = 3
        public var numClasses: Int
        public var outputStride: Int
    }

    public struct Resize: Codable {
        public var width: Int
        public var height: Int
        public var filter: String = "lanczos"
    }

    public struct Preprocess: Codable {
        public var colorOrder: String = "RGB"
        public var scale: Double
        // Read as Double and narrowed where used, as the Python runtime narrows a JSON number.
        public var mean: [Double]
        public var std: [Double]
        public var resize: Resize?
    }

    public struct SlidingWindow: Codable {
        public var patchSize: Int
        public var stride: Int
        public var margin: Int
        public var pad: String = "reflect"
        public var blend: String = "gaussian"
        public var blendSigma: Double
    }

    public struct Decision: Codable {
        public var inactiveClasses: [Int] = []
        public var inactiveLogit: Double = -1e9
        public var backgroundClass: Int = 0
        public var threshold: Double?
        /// How the threshold decides (`Steps.decide`): `argmax_cut`, or `fg_prob`. A recipe that names none --
        /// every version 1 recipe -- is decided under `argmax_cut`.
        public var thresholdRule: String?
    }

    public struct Postprocess: Codable {
        public var minArea: Int = 0
        public var maxArea: Int = 0
        public var connectivity: Int = 4
    }

    public struct ClassEntry: Codable {
        public var id: Int
        public var name: String
        public var color: [Int]
    }

    public var schema: String
    public var version: Int
    public var model: Model
    public var preprocess: Preprocess
    public var slidingWindow: SlidingWindow
    public var decision: Decision
    public var upsample: String = "nearest"
    public var postprocess: Postprocess
    public var classes: [ClassEntry] = []

    /// Read and check a recipe file.
    public static func load(contentsOf url: URL) throws -> InferenceRecipe {
        let data = try Data(contentsOf: url)
        // A counting model's recipe has sections of another shape: say what it is before reading it as this one.
        if try JSONDecoder().decode(RecipeKind.self, from: data).task == InstanceRecipe.taskName {
            throw RecipeError("\(url.lastPathComponent) is a counting model's recipe: use InstanceSegmenter")
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let recipe = try decoder.decode(InferenceRecipe.self, from: data)
        try recipe.validate(source: url.lastPathComponent)
        return recipe
    }

    /// Refuse a recipe this runtime cannot follow exactly.
    public func validate(source: String = "the recipe") throws {
        guard schema == Self.schemaName else { throw RecipeError("\(source) is not a Seg-Studio inference recipe") }
        guard version <= Self.supportedVersion else {
            throw RecipeError("recipe version \(version) is newer than this runtime (\(Self.supportedVersion))")
        }
        guard model.channels == 3 else { throw RecipeError("only 3-channel (RGB) models are supported") }
        guard model.numClasses >= 1, model.outputStride >= 1 else {
            throw RecipeError("the recipe's model section is incomplete")
        }
        guard preprocess.mean.count == 3, preprocess.std.count == 3 else {
            throw RecipeError("the recipe's preprocess section needs three means and three deviations")
        }
        guard slidingWindow.pad == "reflect", slidingWindow.blend == "gaussian", upsample == "nearest" else {
            throw RecipeError("the recipe asks for a padding, blend or upsample this runtime does not know")
        }
        guard slidingWindow.patchSize % model.outputStride == 0, slidingWindow.stride % model.outputStride == 0 else {
            throw RecipeError("the patch size and stride must be multiples of the output stride")
        }
        if let r = preprocess.resize, r.filter != "lanczos" {
            throw RecipeError("resize filter \(r.filter) is not supported")
        }
        if let rule = decision.thresholdRule, rule != "argmax_cut", rule != "fg_prob" {
            throw RecipeError("threshold rule \(rule) is not one this runtime knows")
        }
    }
}
