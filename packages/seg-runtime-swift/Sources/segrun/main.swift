// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
//
// segrun: an exported Seg-Studio Core ML package over image files, one class-id mask PNG per image.
//
//   segrun <package folder> <image>... [--out <folder>] [--batch <patches per call>] [--all]
//
// The masks are the results tab's for the same images and the settings exported with the package. --all lets
// Core ML use the GPU and the Neural Engine, which is faster and moves pixels near the threshold.
import CoreGraphics
import CoreML
import Foundation
import ImageIO
import SegStudioRuntime
import UniformTypeIdentifiers

var images: [String] = []
var package: String?
var outDir = FileManager.default.currentDirectoryPath
var batch = 16
var configuration = Segmenter.cpuOnly()
var args = CommandLine.arguments.dropFirst().makeIterator()
while let arg = args.next() {
    switch arg {
    case "--out": outDir = args.next() ?? outDir
    case "--batch": batch = Int(args.next() ?? "") ?? batch
    case "--all": configuration.computeUnits = .all
    default: if package == nil { package = arg } else { images.append(arg) }
    }
}
guard let package, !images.isEmpty else {
    FileHandle.standardError.write("usage: segrun <package folder> <image>... [--out <folder>] [--batch <patches per call>] [--all]\n".data(using: .utf8)!)
    exit(2)
}

func saveMask(_ result: Prediction, to url: URL) throws {
    let data = Data(result.mask) as CFData
    guard let provider = CGDataProvider(data: data),
          let image = CGImage(width: result.width, height: result.height, bitsPerComponent: 8, bitsPerPixel: 8,
                              bytesPerRow: result.width, space: CGColorSpaceCreateDeviceGray(), bitmapInfo: [],
                              provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent),
          let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
        throw RecipeError("cannot write \(url.path)")
    }
    CGImageDestinationAddImage(dest, image, nil)
    guard CGImageDestinationFinalize(dest) else { throw RecipeError("cannot write \(url.path)") }
}

do {
    let seg = try Segmenter(package: URL(fileURLWithPath: package), configuration: configuration)
    seg.batchSize = batch
    try FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)
    for path in images {
        let started = Date()
        let result = try seg.predict(RGBImage(contentsOf: URL(fileURLWithPath: path)))
        let regions = result.regions()
        let name = URL(fileURLWithPath: path).deletingPathExtension().lastPathComponent + ".mask.png"
        let target = URL(fileURLWithPath: outDir).appendingPathComponent(name)
        try saveMask(result, to: target)
        var perClass: [String: Int] = [:]
        for r in regions { perClass[r.className.isEmpty ? String(r.classId) : r.className, default: 0] += 1 }
        let summary = perClass.sorted { $0.key < $1.key }.map { "\($0.key) \($0.value)" }.joined(separator: ", ")
        let ms = Int(Date().timeIntervalSince(started) * 1000)
        print("\(URL(fileURLWithPath: path).lastPathComponent): \(regions.count) regions (\(summary)), \(ms) ms -> \(target.path)")
    }
} catch {
    FileHandle.standardError.write("segrun: \(error)\n".data(using: .utf8)!)
    exit(1)
}
