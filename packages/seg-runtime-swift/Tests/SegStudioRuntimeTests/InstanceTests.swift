// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
//
// The Swift counting runtime against the Python one (seg_sdk.runtime.InstanceSegmenter), which
// test_instance_runtime_steps holds to the app. Fixtures/instance comes from the C# runtime's
// fixtures/make_instance_fixtures.py: a small fixed detector with RF-DETR-Seg's inputs and outputs as a Core ML
// model, recipes for the whole frame, tiles and seam stitching (asking the network's box whether a seam cut a view,
// and asking the view's own mask), two images (one larger than a tile, one smaller) as Pillow reads them, and the
// Python runtime's objects (from the same network as ONNX), network inputs and mask cuts.
import CoreML
import Foundation
import XCTest
@testable import SegStudioRuntime

final class InstanceTests: XCTestCase {
    private func fixture(_ name: String) -> URL {
        Bundle.module.url(forResource: "Fixtures", withExtension: nil)!.appendingPathComponent("instance").appendingPathComponent(name)
    }

    private lazy var expected: [String: Any] = {
        let data = try! Data(contentsOf: fixture("expected.json"))
        return try! JSONSerialization.jsonObject(with: data) as! [String: Any]
    }()

    private func image(_ name: String) throws -> RGBImage {
        let size = (expected["size"] as! [String: [Int]])[name]!
        return try RGBImage(width: size[1], height: size[0], data: [UInt8](try Data(contentsOf: fixture("\(name)_rgb.bin"))))
    }

    private func floats(_ name: String) throws -> [Float] {
        try Data(contentsOf: fixture(name)).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }

    private let mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225]
    /// Every recipe of the fixtures: the last two ask a view's own mask whether a seam cut it.
    private let recipes = ["whole", "tiled", "stitched", "tiled_mask", "stitched_mask"]

    func testTheNetworkInputIsThePythonRuntimes() throws {
        for name in ["scene", "small"] {
            let ours = InstanceSteps.networkInput(try image(name), size: 64, divisor: 255, mean: mean, std: std)
            let theirs = try floats("\(name)_input.bin")
            XCTAssertEqual(ours.count, theirs.count)
            XCTAssertEqual(zip(ours, theirs).filter { $0.0.bitPattern != $0.1.bitPattern }.count, 0, "\(name): input values differ")
        }
    }

    func testTheMaskCutsAreThePythonRuntimes() throws {
        let logits = try floats("mask_logits.bin")
        for (key, value) in expected["mask_cuts"] as! [String: [Int]] {
            let hw = key.split(separator: "x").map { Int($0)! }
            let mask = InstanceSteps.upsampleMask(logits, offset: 0, maskSize: 16, height: hw[0], width: hw[1])
            XCTAssertEqual(InstanceSteps.encodeRle(mask, width: hw[1], height: hw[0]), value, key)
        }
    }

    private func pixelsDiffering(_ rle: [Int], _ mask: [Bool], width: Int, height: Int) -> Int {
        var expectedMask = [Bool](repeating: false, count: width * height)
        var p = 0, v = false
        for run in rle {
            for _ in 0..<run { expectedMask[(p % height) * width + p / height] = v; p += 1 }
            v.toggle()
        }
        return zip(expectedMask, mask).filter { $0.0 != $0.1 }.count
    }

    /// Core ML computes the network to about 1e-6 of ONNX Runtime on a CPU: the same objects, a pixel may move.
    func testCoreMLFindsTheOnnxRuntimeObjects() throws {
        let objects = expected["objects"] as! [String: [String: Any]]
        for recipe in recipes {
            let seg = try InstanceSegmenter(package: fixture("recipe_\(recipe)_coreml.json"))
            for name in ["scene", "small"] {
                let key = "\(recipe)/\(name)"
                let want = objects[key]!["instances"] as! [[String: Any]]
                let got = try seg.predict(try image(name))
                XCTAssertEqual(got.count, want.count, key)
                for (i, (e, inst)) in zip(want, got.instances).enumerated() {
                    XCTAssertEqual(inst.classId, e["class_id"] as? Int, "\(key) #\(i)")
                    XCTAssertEqual(inst.className, e["class_name"] as? String, "\(key) #\(i)")
                    XCTAssertEqual(inst.confidence, e["confidence"] as! Double, accuracy: 1e-5, "\(key) #\(i)")
                    let differing = pixelsDiffering(e["rle"] as! [Int], inst.mask, width: inst.width, height: inst.height)
                    XCTAssertLessThanOrEqual(differing, 3, "\(key) #\(i): \(differing) pixels differ")
                }
            }
        }
    }

    func testARecipeNamesWhatAViewOnATilesEdgeIsAskedWith() throws {
        // A recipe made before the key names nothing, and asks the network's box.
        XCTAssertNil(try InstanceRecipe.load(contentsOf: fixture("recipe_tiled_coreml.json")).tiling.seamTest)
        var byMask = try InstanceRecipe.load(contentsOf: fixture("recipe_tiled_mask_coreml.json"))
        XCTAssertEqual(byMask.tiling.seamTest, "mask")
        XCTAssertEqual(byMask.version, InstanceRecipe.supportedVersion)
        byMask.tiling.seamTest = "centre"
        XCTAssertThrowsError(try byMask.validate()) { XCTAssertTrue("\($0)".contains("seam test"), "\($0)") }
        byMask.tiling.seamTest = "mask"
        byMask.version = InstanceRecipe.supportedVersion + 1
        XCTAssertThrowsError(try byMask.validate()) { XCTAssertTrue("\($0)".contains("newer"), "\($0)") }
    }

    /// Else the mask recipes above would pass with the box asked in their place.
    func testTheTwoSeamTestsFindDifferentObjectsInTheScene() throws {
        let objects = expected["objects"] as! [String: [String: Any]]
        for recipe in ["tiled", "stitched"] {
            let a = try JSONSerialization.data(withJSONObject: objects["\(recipe)/scene"]!, options: .sortedKeys)
            let b = try JSONSerialization.data(withJSONObject: objects["\(recipe)_mask/scene"]!, options: .sortedKeys)
            XCTAssertNotEqual(a, b, recipe)
        }
    }

    func testAThresholdForOneCallLeavesTheRecipesAlone() throws {
        let seg = try InstanceSegmenter(package: fixture("recipe_whole_coreml.json"))
        let scene = try image("scene")
        let all = try seg.predict(scene).count
        XCTAssertLessThan(try seg.predict(scene, threshold: 0.8).count, all)
        XCTAssertEqual(try seg.predict(scene).count, all)
        XCTAssertEqual(seg.threshold, 0.4)
    }

    /// Applied as the results tab applies it: to the objects the views were stitched and merged into, at four
    /// decimals. What is left is the same objects, masks and all.
    func testTheTabsConfidenceLeavesOutObjectsOnceTheyAreMade() throws {
        let seg = try InstanceSegmenter(package: fixture("recipe_stitched_coreml.json"))
        let scene = try image("scene")
        let all = try seg.predict(scene).instances
        XCTAssertGreaterThan(all.count, 1)
        let four = { (c: Double) in (c * 10000).rounded(.toNearestOrEven) / 10000 }
        let cut = four(all.map(\.confidence).sorted()[all.count / 2])
        seg.minConfidence = cut
        let kept = try seg.predict(scene).instances
        let want = all.filter { four($0.confidence) >= cut }
        XCTAssertEqual(kept.count, want.count)
        XCTAssertTrue(kept.count > 0 && kept.count < all.count)
        for (a, b) in zip(kept, want) {
            XCTAssertEqual(a.confidence, b.confidence)
            XCTAssertEqual(a.mask, b.mask)
        }
    }

    func testTheRecipesAreNotMixedUp() throws {
        let semantic = Bundle.module.url(forResource: "Fixtures", withExtension: nil)!.appendingPathComponent("inference_recipe.json")
        XCTAssertThrowsError(try InstanceSegmenter(package: semantic)) { error in
            XCTAssertTrue("\(error)".contains("Segmenter"), "\(error)")
        }
        XCTAssertThrowsError(try Segmenter(package: fixture("recipe_whole_coreml.json"))) { error in
            XCTAssertTrue("\(error)".contains("InstanceSegmenter"), "\(error)")
        }
    }

    // MARK: - Masks at their own size, and reading outputs

    /// A small generator, so the tests below draw the same masks every run.
    private struct Lcg {
        var state: UInt64
        mutating func next() -> UInt64 {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return state >> 33
        }
        mutating func unit() -> Double { Double(next() % 1_000_000) / 1_000_000 }
    }

    func testAMaskCutAtItsOwnSizeIsTheSamePixels() throws {
        let logits = try floats("mask_logits.bin")
        for (key, _) in expected["mask_cuts"] as! [String: [Int]] {
            let hw = key.split(separator: "x").map { Int($0)! }
            let full = InstanceSteps.upsampleMask(logits, offset: 0, maskSize: 16, height: hw[0], width: hw[1])
            let crop = InstanceSteps.upsampleMaskCrop(logits, offset: 0, maskSize: 16, height: hw[0], width: hw[1])
            XCTAssertEqual(crop?.expanded(imageWidth: hw[1], imageHeight: hw[0]) ?? [Bool](repeating: false, count: full.count), full, key)
            XCTAssertEqual(crop?.area ?? 0, full.filter { $0 }.count, key)
            XCTAssertEqual(crop, InstanceSteps.crop(full, width: hw[1], height: hw[0]), key)
        }
        // Logits of every sign pattern, and a tile that reaches past its photo.
        var rng = Lcg(state: 5)
        for round in 0..<40 {
            var plane = [Float](repeating: -1, count: 16 * 16)
            for _ in 0..<(round % 5) {
                let cx = Int(rng.next() % 16), cy = Int(rng.next() % 16), radius = Int(rng.next() % 5)
                for r in max(0, cy - radius)...min(15, cy + radius) {
                    for c in max(0, cx - radius)...min(15, cx + radius) { plane[r * 16 + c] = Float(rng.unit() * 2 - 0.4) }
                }
            }
            let h = 37 + Int(rng.next() % 90), w = 41 + Int(rng.next() % 90)
            let clipH = round % 3 == 0 ? h : 1 + Int(rng.next() % UInt64(h)), clipW = round % 3 == 1 ? w : 1 + Int(rng.next() % UInt64(w))
            var full = InstanceSteps.upsampleMask(plane, offset: 0, maskSize: 16, height: h, width: w)
            for r in 0..<h { for c in 0..<w where r >= clipH || c >= clipW { full[r * w + c] = false } }
            let crop = InstanceSteps.upsampleMaskCrop(plane, offset: 0, maskSize: 16, height: h, width: w, clipHeight: clipH, clipWidth: clipW)
            XCTAssertEqual(crop, InstanceSteps.crop(full, width: w, height: h), "round \(round)")
        }
        XCTAssertNil(InstanceSteps.upsampleMaskCrop([Float](repeating: -1, count: 256), offset: 0, maskSize: 16, height: 50, width: 60))
    }

    func testTheStepsOnCropsDecideAsTheStepsOnPhotoSizedMasks() {
        let W = 90, H = 70
        var rng = Lcg(state: 11)
        for round in 0..<30 {
            var masks: [[Bool]] = [], confs: [Double] = [], labels: [Int] = [], clipped: [Bool] = []
            for _ in 0..<(3 + round % 9) {
                var m = [Bool](repeating: false, count: W * H)
                let x0 = Int(rng.next() % 60), y0 = Int(rng.next() % 45), w = 4 + Int(rng.next() % 28), h = 4 + Int(rng.next() % 22)
                for r in y0..<min(H, y0 + h) { for c in x0..<min(W, x0 + w) where rng.next() % 7 != 0 { m[r * W + c] = true } }
                guard m.contains(true) else { continue }
                masks.append(m); confs.append((rng.unit() * 20).rounded() / 20); labels.append(Int(rng.next() % 2)); clipped.append(rng.next() % 3 != 0)
            }
            let crops = masks.map { InstanceSteps.crop($0, width: W, height: H)! }
            for (m, c) in zip(masks, crops) {
                XCTAssertEqual(c.expanded(imageWidth: W, imageHeight: H), m)
                let box = InstanceSteps.maskBox(m, width: W, height: H)!
                XCTAssertEqual([c.x, c.y, c.x + c.width, c.y + c.height], box)
                let whole = Instance(classId: 1, className: "a", confidence: 1, mask: m, width: W, height: H)
                XCTAssertEqual(c.area, whole.area)
                XCTAssertEqual(c.centroid.x, whole.centroid.x)
                XCTAssertEqual(c.centroid.y, whole.centroid.y)
            }
            for share in [0.05, 0.1, 0.5] {
                let groups = InstanceSteps.mergeFragments(masks, labels: labels, clipped: clipped, minShare: share, width: W, height: H)
                XCTAssertEqual(InstanceSteps.mergeFragments(crops, labels: labels, clipped: clipped, minShare: share), groups, "round \(round)")
                for group in groups {
                    var union = masks[group[0]]
                    for i in group.dropFirst() { for k in 0..<union.count where masks[i][k] { union[k] = true } }
                    XCTAssertEqual(InstanceSteps.union(group.map { crops[$0] }), InstanceSteps.crop(union, width: W, height: H))
                }
            }
            for iou in [0.1, 0.4, 0.7] {
                XCTAssertEqual(InstanceSteps.dedupByMask(crops, confidences: confs, classes: labels, iou: iou),
                               InstanceSteps.dedupByMask(masks, confidences: confs, classes: labels, iou: iou), "round \(round)")
            }
        }
    }

    func testPredictCroppedIsPredict() throws {
        for recipe in recipes {
            let seg = try InstanceSegmenter(package: fixture("recipe_\(recipe)_coreml.json"))
            for name in ["scene", "small"] {
                let picture = try image(name)
                let whole = try seg.predict(picture), cropped = try seg.predictCropped(picture)
                XCTAssertEqual(cropped.count, whole.count)
                XCTAssertEqual(cropped.width, picture.width)
                XCTAssertEqual(cropped.height, picture.height)
                for (a, b) in zip(whole.instances, cropped.instances) {
                    XCTAssertEqual(a.classId, b.classId)
                    XCTAssertEqual(a.confidence, b.confidence)
                    XCTAssertEqual(a.mask, b.mask.expanded(imageWidth: picture.width, imageHeight: picture.height))
                    XCTAssertEqual(a.area, b.area)
                    XCTAssertTrue(a.boundingBox == b.boundingBox)
                }
            }
        }
    }

    func testOutputsAreReadFromMemoryInEveryType() throws {
        let dims = [2, 3, 4]
        let want = (0..<24).map { Float($0) * 0.25 - 2 }
        func filled(_ type: MLMultiArrayDataType, shape: [Int]) throws -> MLMultiArray {
            let array = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: type)
            for (i, v) in want.enumerated() { array[i] = NSNumber(value: v) }
            return array
        }
        var types: [MLMultiArrayDataType] = [.float32, .double]
        if #available(macOS 13.0, iOS 16.0, *) { types.append(.float16) }
        for type in types {
            XCTAssertEqual(try MultiArrayReading.floats(try filled(type, shape: [2, 3, 4]), trailing: dims, name: "x"), want)
            XCTAssertEqual(try MultiArrayReading.floats(try filled(type, shape: [1, 1, 2, 3, 4]), trailing: dims, name: "x"), want)
        }
        XCTAssertThrowsError(try MultiArrayReading.floats(try filled(.float32, shape: [2, 3, 4]), trailing: [3, 2, 4], name: "x"))
    }

    func testARecipesOptionalSectionsAreRead() throws {
        let plain = try InstanceRecipe.load(contentsOf: fixture("recipe_whole_coreml.json"))
        XCTAssertNil(plain.compute)
        XCTAssertNil(plain.capture)
        XCTAssertNil(plain.model.weightsSha256)

        var json = try JSONSerialization.jsonObject(with: Data(contentsOf: fixture("recipe_whole_coreml.json"))) as! [String: Any]
        var model = json["model"] as! [String: Any]
        model["kind"] = "mlprogram"
        model["minimum_os"] = ["ios": "18.0", "macos": "15.0"]
        model["weights_sha256"] = "ab12"
        json["model"] = model
        json["compute"] = ["units": "cpu_and_gpu", "half_precision": ["photos": 60, "photos_changed": 0, "measured_with": "x"]]
        json["capture"] = ["width": 1280, "height": 960, "object_span_px": 766, "object_area_px": 244776.5]
        json["quality"] = ["threshold_calibrated": true, "count_exact": 6, "count_photos": 7]
        json["selfcheck"] = ["file": "selfcheck.json"]
        json["something_newer"] = ["a": 1]
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("recipe-\(UUID().uuidString).json")
        try JSONSerialization.data(withJSONObject: json).write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        let recipe = try InstanceRecipe.load(contentsOf: url)
        XCTAssertEqual(recipe.model.kind, "mlprogram")
        XCTAssertEqual(recipe.model.minimumOs?.ios, "18.0")
        XCTAssertEqual(recipe.model.weightsSha256, "ab12")
        XCTAssertEqual(recipe.compute?.units, "cpu_and_gpu")
        XCTAssertEqual(recipe.compute?.halfPrecision?.photosChanged, 0)
        XCTAssertEqual(recipe.capture?.width, 1280)
        XCTAssertEqual(recipe.capture?.objectAreaPx, 244776.5)
        XCTAssertEqual(recipe.quality?.countExact, 6)
        XCTAssertEqual(recipe.selfcheck?.file, "selfcheck.json")
    }

    func testAPackagesOwnPicturesAreChecked() throws {
        // A package folder made of the fixture: its recipe, its model, one picture and the answer for it.
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("selfcheck-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder.appendingPathComponent("selfcheck"), withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        var json = try JSONSerialization.jsonObject(with: Data(contentsOf: fixture("recipe_whole_coreml.json"))) as! [String: Any]
        let modelFile = (json["model"] as! [String: Any])["file"] as! String
        try FileManager.default.copyItem(at: fixture(modelFile), to: folder.appendingPathComponent(modelFile))
        try FileManager.default.copyItem(at: fixture("scene.png"), to: folder.appendingPathComponent("selfcheck/scene.png"))
        try JSONSerialization.data(withJSONObject: json).write(to: folder.appendingPathComponent("inference_recipe.json"))
        XCTAssertNil(try InstanceSegmenter(package: folder).selfcheck(package: folder))

        json["selfcheck"] = ["file": "selfcheck.json"]
        try JSONSerialization.data(withJSONObject: json).write(to: folder.appendingPathComponent("inference_recipe.json"))
        let seg = try InstanceSegmenter(package: folder)
        let found = try seg.predictCropped(try RGBImage(contentsOf: fixture("scene.png")))
        XCTAssertGreaterThan(found.count, 0)
        let byClass = Dictionary(uniqueKeysWithValues: found.countsByClass().map { (String($0.key), $0.value) })
        func write(count: Int, classes: [String: Int]) throws {
            let check: [String: Any] = ["images": [["file": "selfcheck/scene.png", "count": count, "counts_by_class": classes]]]
            try JSONSerialization.data(withJSONObject: check).write(to: folder.appendingPathComponent("selfcheck.json"))
        }
        try write(count: found.count, classes: byClass)
        XCTAssertEqual(try seg.selfcheck(package: folder)?.passed, true)
        try write(count: found.count + 1, classes: byClass)
        let off = try seg.selfcheck(package: folder)
        XCTAssertEqual(off?.passed, false)
        XCTAssertEqual(off?.differing.count, 1)
        try write(count: found.count, classes: ["99": found.count])
        XCTAssertEqual(try seg.selfcheck(package: folder)?.passed, false)

        XCTAssertThrowsError(try InstanceSelfcheck.resolve("../outside.png", in: folder))
        XCTAssertThrowsError(try InstanceSelfcheck.resolve("/etc/hosts", in: folder))

        // A picture of another size than the list gives is not decoded.
        let scene = try RGBImage(contentsOf: fixture("scene.png"))
        func sized(_ width: Int, _ height: Int) throws {
            let check: [String: Any] = ["images": [["file": "selfcheck/scene.png", "width": width, "height": height,
                                                    "count": found.count, "counts_by_class": byClass]]]
            try JSONSerialization.data(withJSONObject: check).write(to: folder.appendingPathComponent("selfcheck.json"))
        }
        try sized(scene.width, scene.height)
        XCTAssertEqual(try seg.selfcheck(package: folder)?.passed, true)
        try sized(scene.width + 1, scene.height)
        XCTAssertThrowsError(try seg.selfcheck(package: folder))

        // A link that leads out of the package is not followed.
        let outside = FileManager.default.temporaryDirectory.appendingPathComponent("outside-\(UUID().uuidString).png")
        try FileManager.default.copyItem(at: fixture("scene.png"), to: outside)
        defer { try? FileManager.default.removeItem(at: outside) }
        try FileManager.default.createSymbolicLink(at: folder.appendingPathComponent("selfcheck/link.png"),
                                                   withDestinationURL: outside)
        XCTAssertThrowsError(try InstanceSelfcheck.resolve("selfcheck/link.png", in: folder))
        XCTAssertNoThrow(try InstanceSelfcheck.resolve("selfcheck/scene.png", in: folder))
    }
}
