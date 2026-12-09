// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
//
// The Swift counting runtime against the Python one (seg_sdk.runtime.InstanceSegmenter), which
// test_instance_runtime_steps holds to the app. Fixtures/instance comes from the C# runtime's
// fixtures/make_instance_fixtures.py: a small fixed detector with RF-DETR-Seg's inputs and outputs as a Core ML
// model, recipes for the whole frame, tiles and seam stitching, two images (one larger than a tile, one smaller) as
// Pillow reads them, and the Python runtime's objects (from the same network as ONNX), network inputs and mask cuts.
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
        for recipe in ["whole", "tiled", "stitched"] {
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
}
