// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
//
// The Swift runtime against the Python one, which test_runtime_parity holds to the app. The fixtures come from
// make_fixtures.py: a small random network as the app's Core ML package and its recipe (a suppressed class, a
// threshold that bites, a size filter that removes something), an odd-sized image and the ONNX Runtime package's
// result for it, OpenCV's nearest resize and Pillow's Lanczos resize on a few sizes.
import CoreML
import Foundation
import XCTest
@testable import SegStudioRuntime

final class RuntimeTests: XCTestCase {
    private func fixture(_ name: String) -> URL {
        Bundle.module.url(forResource: "Fixtures", withExtension: nil)!.appendingPathComponent(name)
    }

    private func bytes(_ name: String) throws -> [UInt8] { [UInt8](try Data(contentsOf: fixture(name))) }

    private func expectedMask() throws -> [UInt8] {
        let png = try RGBImage(contentsOf: fixture("expected_mask.png"))
        return (0..<(png.width * png.height)).map { png.data[$0 * 3] }
    }

    private func image() throws -> RGBImage { try RGBImage(contentsOf: fixture("image.png")) }

    func testTheRuntimeDrawsThePythonRuntimesMask() throws {
        let seg = try Segmenter(package: fixture(""))
        let result = try seg.predict(try image())
        let expected = try Data(contentsOf: fixture("expected_probs.bin")).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        XCTAssertEqual(expected.count, result.probabilities.count)
        let worst = zip(expected, result.probabilities).map { abs($0 - $1) }.max() ?? 0
        XCTAssertLessThanOrEqual(worst, 1e-5, "probabilities differ by up to \(worst)")
        XCTAssertEqual(try expectedMask(), result.mask)
        XCTAssertFalse(result.regions().isEmpty)
    }

    func testAPNGReadsAsPillowReadsIt() throws {
        XCTAssertEqual(try image().data, try bytes("image_rgb.bin"))
    }

    func testThePixelsCanComeFromMemoryInAnyLayout() throws {
        let rgb = try image()
        let w = rgb.width, h = rgb.height, stride = w * 4 + 12
        var bgra = [UInt8](repeating: 0, count: stride * h)
        for y in 0..<h {
            for x in 0..<w {
                let s = (y * w + x) * 3, d = y * stride + x * 4
                bgra[d] = rgb.data[s + 2]; bgra[d + 1] = rgb.data[s + 1]; bgra[d + 2] = rgb.data[s]; bgra[d + 3] = 255
            }
        }
        let back = try bgra.withUnsafeBytes { try RGBImage(pixels: $0, width: w, height: h, format: .bgra32, bytesPerRow: stride) }
        XCTAssertEqual(rgb.data, back.data)
        XCTAssertEqual(try expectedMask(), try Segmenter(package: fixture("")).predict(back).mask)
    }

    func testTheBatchSizeChangesNothing() throws {
        let one = try Segmenter(package: fixture(""))
        one.batchSize = 1
        let many = try Segmenter(package: fixture(""))
        many.batchSize = 64
        XCTAssertEqual(try one.predict(try image()).mask, try many.predict(try image()).mask)
    }

    func testNearestIsOpenCVs() throws {
        struct Case: Decodable { let src: [[UInt8]]; let dst: [[UInt8]] }
        for c in try JSONDecoder().decode([Case].self, from: Data(contentsOf: fixture("nearest.json"))) {
            let got = Steps.nearestResize(c.src.flatMap { $0 }, srcWidth: c.src[0].count, srcHeight: c.src.count,
                                          width: c.dst[0].count, height: c.dst.count)
            XCTAssertEqual(c.dst.flatMap { $0 }, got)
        }
    }

    func testLanczosIsPillows() throws {
        struct Case: Decodable { let width: Int; let height: Int; let file: String }
        let src = try image()
        for c in try JSONDecoder().decode([Case].self, from: Data(contentsOf: fixture("lanczos.json"))) {
            XCTAssertEqual(try bytes(c.file), try PillowLanczos.resize(src, width: c.width, height: c.height).data, c.file)
        }
    }

    func testReflectIsNumpys() {
        // np.pad([a b c d], 3, mode="reflect") == [d c b | a b c d | c b a]
        let expected = [3, 2, 1, 0, 1, 2, 3, 2, 1, 0]
        for i in -3...6 { XCTAssertEqual(expected[i + 3], Steps.reflect(i, 4)) }
    }

    func testTheSizeFilterClearsByArea() {
        // two regions of class 1 (4 and 1 pixels; the diagonal one is apart under 4-connectivity), one of class 2
        let mask: [UInt8] = [
            1, 1, 0, 0,
            1, 1, 0, 2,
            0, 0, 1, 2,
        ]
        var m = mask
        Steps.sizeFilter(&m, width: 4, height: 3, minArea: 2, maxArea: 0)
        XCTAssertEqual([1, 1, 0, 0, 1, 1, 0, 2, 0, 0, 0, 2], m)
        m = mask
        Steps.sizeFilter(&m, width: 4, height: 3, minArea: 0, maxArea: 3)
        XCTAssertEqual([0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 1, 2], m)
    }

    func testTheDecisionFollowsTheThresholdRule() throws {
        // decide_rules.json: three-class probabilities and segcore's decision at four thresholds under each rule.
        let root = try JSONSerialization.jsonObject(with: Data(contentsOf: fixture("decide_rules.json"))) as! [String: Any]
        let classes = root["classes"] as! Int, h = root["height"] as! Int, w = root["width"] as! Int
        let background = root["background"] as! Int
        let probs = (root["probs"] as! [NSNumber]).map { $0.floatValue }
        var moved = 0
        for c in root["cases"] as! [[String: Any]] {
            let threshold = (c["threshold"] as! NSNumber).doubleValue
            let rule = c["rule"] as! String
            let expected = (c["expected"] as! [NSNumber]).map { UInt8(truncating: $0) }
            XCTAssertEqual(expected, Steps.decide(probs, classes: classes, height: h, width: w, threshold: threshold,
                                                  background: background, rule: rule))
            let unnamed = Steps.decide(probs, classes: classes, height: h, width: w, threshold: threshold, background: background)
            if rule == "argmax_cut" { XCTAssertEqual(expected, unnamed) }   // a recipe that names no rule
            else if expected != unnamed { moved += 1 }
        }
        XCTAssertGreaterThan(moved, 0, "no case moves a pixel the other rule leaves alone")
    }

    func testAVersion2RecipeNamesItsThresholdRule() throws {
        var recipe = try InferenceRecipe.load(contentsOf: fixture("inference_recipe.json"))
        XCTAssertNil(recipe.decision.thresholdRule)   // version 1 names none
        recipe.version = 2
        recipe.decision.thresholdRule = "fg_prob"
        XCTAssertNoThrow(try recipe.validate())
        recipe.decision.thresholdRule = "margin"
        XCTAssertThrowsError(try recipe.validate())
    }

    func testANewerRecipeIsRefused() throws {
        var recipe = try InferenceRecipe.load(contentsOf: fixture("inference_recipe.json"))
        recipe.version = InferenceRecipe.supportedVersion + 1
        XCTAssertThrowsError(try recipe.validate())
    }

    func testAnotherFormatIsRefused() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        var json = try JSONSerialization.jsonObject(with: Data(contentsOf: fixture("inference_recipe.json"))) as! [String: Any]
        var model = json["model"] as! [String: Any]
        model["format"] = "onnx"
        model["file"] = "model.onnx"
        json["model"] = model
        try JSONSerialization.data(withJSONObject: json).write(to: dir.appendingPathComponent("inference_recipe.json"))
        XCTAssertThrowsError(try Segmenter(package: dir))
    }
}
