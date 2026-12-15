// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors

import Foundation

/// A counting model's recipe (instance segmentation, `"task": "instance_segmentation"`): everything the results tab
/// does around the RF-DETR-Seg network. docs/onnx_runtime.md is its reference.
public struct InstanceRecipe: Codable {
    /// The task a counting recipe names.
    public static let taskName = "instance_segmentation"
    /// The newest counting recipe version this runtime follows.
    public static let supportedVersion = 4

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
        /// `"mlprogram"` or `"neuralnetwork"` for a Core ML model: which compute units compute in full precision
        /// depends on it. Absent in older packages (a `model.mlmodel` is a neural network).
        public var kind: String?
        /// The oldest systems that can load the model, e.g. `{"ios": "18.0", "macos": "15.0"}`.
        public var minimumOs: MinimumOS?
        /// SHA-256 (hex) of the model's weights: `weight.bin` of an ML program, the model file of a neural
        /// network. The model's identity, and a key to keep its compiled form under.
        public var weightsSha256: String?
    }

    public struct MinimumOS: Codable {
        public var ios: String?
        public var macos: String?
    }

    /// Where the model may compute and still give the results tab's count.
    public struct Compute: Codable {
        /// `"cpu_only"`, `"cpu_and_gpu"` or `"all"`: the widest set of compute units expected to give the results
        /// tab's count. An app does not go wider than this.
        public var units: String?
        /// Not written by Seg-Studio's exporter, and not read by this runtime. Room for an application that
        /// measures, on its own devices, what half precision does to the package's counts and keeps the
        /// result with the recipe; nil in a package as Seg-Studio writes it.
        public var halfPrecision: HalfPrecision?
    }

    /// An application's own measurement of half precision against full precision: how many pictures and
    /// objects, how many pictures came out with another count, the objects lost and gained.
    /// `measuredWith` labels the measurement; it is not meant for a device's or a person's name.
    public struct HalfPrecision: Codable {
        public var photos: Int?
        public var photosChanged: Int?
        public var objects: Int?
        public var lost: Int?
        public var gained: Int?
        public var measuredWith: String?
    }

    /// The pictures the run was trained and its threshold set on: a frame is to match their orientation, aspect
    /// ratio and (for a tiled run) scale.
    public struct Capture: Codable {
        public var width: Int?
        public var height: Int?
        public var objectSpanPx: Double?
        public var objectAreaPx: Double?
    }

    /// How the run did on its validation pictures, for a screen to show.
    public struct Quality: Codable {
        public var thresholdCalibrated: Bool?
        public var countExact: Int?
        public var countPhotos: Int?
    }

    /// Pictures and the results tab's answers for them, to run once on a device (see ``InstanceSelfcheck``).
    public struct SelfcheckFile: Codable {
        public var file: String?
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
        /// What a view is asked with, when the question is whether a seam of its tile cut it: `box`, the network's
        /// box, or `mask`, the extent of its own mask. A recipe that names neither asks the box.
        public var seamTest: String?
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
    // Optional sections, used when present. Version 3 packages made before them leave them out.
    public var compute: Compute?
    public var capture: Capture?
    public var quality: Quality?
    public var selfcheck: SelfcheckFile?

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
        if let test = tiling.seamTest, test != "box", test != "mask" {
            throw RecipeError("seam test \(test) is not one this runtime knows")
        }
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
