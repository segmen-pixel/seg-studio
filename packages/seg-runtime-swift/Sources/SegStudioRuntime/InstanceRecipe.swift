// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors

import Foundation

/// A counting model's recipe (instance segmentation, `"task": "instance_segmentation"`): everything the results tab
/// does around the RF-DETR-Seg network. docs/onnx_runtime.md is its reference.
public struct InstanceRecipe: Codable {
    /// The task a counting recipe names.
    public static let taskName = "instance_segmentation"
    /// The newest counting recipe version this runtime follows.
    public static let supportedVersion = 3

    public struct Outputs: Codable {
        public var boxes: String = "dets"
        public var logits: String = "labels"
        public var masks: String = "masks"
    }

    public struct Model: Codable {
        public var file: String
        public var format: String = "onnx"
        public var precision: String? = "fp32"
        public var input: String = "input"
        public var outputs: Outputs
        public var channels: Int = 3
        public var inputSize: Int
        public var numQueries: Int
        public var numLabelColumns: Int
        public var maskSize: Int
    }

    public struct Preprocess: Codable {
        public var colorOrder: String = "RGB"
        public var divisor: Double
        public var resize: String
        public var mean: [Double]
        public var std: [Double]
    }

    public struct Tiling: Codable {
        /// The tile's side in pixels; 0 for a run that sees the whole frame at once.
        public var patchSize: Int
        public var stride: Int
        public var pad: String = "mirror"
        public var seamMargin: Double = 1.0
        /// The longest object the run was trained on; past the tile overlap, views cut by a seam are stitched.
        public var objectSpanPx: Int?
        public var fragmentShare: Double = 0.1
        public var mergeIou: Double = 0.7
    }

    public struct Decision: Codable {
        public var threshold: Double
        public var numSelect: Int = 300
        public var maskLogitThreshold: Double = 0
        /// The results tab's confidence, applied to the objects at the end; nil or 0 keeps every object.
        public var minConfidence: Double?
    }

    public struct Dedup: Codable {
        public var iou: Double = 0.7
    }

    public var schema: String
    public var version: Int
    public var task: String?
    public var model: Model
    public var preprocess: Preprocess
    public var tiling: Tiling
    public var decision: Decision
    public var dedup: Dedup
    public var categoryToClass: [String: Int] = [:]
    public var defaultClass: Int
    public var classes: [InferenceRecipe.ClassEntry] = []

    /// Read and check a counting recipe file.
    public static func load(contentsOf url: URL) throws -> InstanceRecipe {
        let data = try Data(contentsOf: url)
        // Which kind of recipe first: a segmentation recipe's sections do not read as a counting one's.
        let kind = try JSONDecoder().decode(RecipeKind.self, from: data)
        guard kind.schema == InferenceRecipe.schemaName else {
            throw RecipeError("\(url.lastPathComponent) is not a Seg-Studio inference recipe")
        }
        guard kind.task == taskName else {
            throw RecipeError("\(url.lastPathComponent) is a segmentation recipe: use Segmenter")
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let recipe = try decoder.decode(InstanceRecipe.self, from: data)
        try recipe.validate()
        return recipe
    }

    /// Refuse a recipe this runtime cannot follow exactly.
    public func validate() throws {
        guard schema == InferenceRecipe.schemaName else { throw RecipeError("not a Seg-Studio inference recipe") }
        guard task == InstanceRecipe.taskName else { throw RecipeError("a segmentation recipe: use Segmenter") }
        guard version <= InstanceRecipe.supportedVersion else {
            throw RecipeError("recipe version \(version) is newer than this runtime (\(InstanceRecipe.supportedVersion))")
        }
        guard ["onnx", "openvino", "coreml"].contains(model.format) else {
            throw RecipeError("model format \(model.format) is not one this runtime knows")
        }
        guard model.channels == 3 else { throw RecipeError("only 3-channel (RGB) models are supported") }
        guard model.inputSize > 0, model.numQueries > 0, model.numLabelColumns > 0, model.maskSize > 0 else {
            throw RecipeError("the recipe's model section is incomplete")
        }
        guard preprocess.resize == "bilinear_antialias", tiling.pad == "mirror", decision.maskLogitThreshold == 0 else {
            throw RecipeError("the recipe asks for a resize, padding or mask cut this runtime does not know")
        }
        guard preprocess.mean.count == 3, preprocess.std.count == 3 else {
            throw RecipeError("the recipe's preprocess section needs three means and three deviations")
        }
        guard tiling.patchSize <= 0 || tiling.stride > 0 else { throw RecipeError("a tiled recipe needs a stride") }
        guard (0..<1).contains(decision.minConfidence ?? 0) else {
            throw RecipeError("the recipe's min_confidence is not between 0 and 1")
        }
    }
}

/// The two fields that say what kind of recipe a file is.
struct RecipeKind: Decodable {
    var schema: String?
    var task: String?
}
