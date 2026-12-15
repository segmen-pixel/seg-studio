// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors

import Foundation
import ImageIO

/// A counting package's own pictures and the results tab's answers for them (`selfcheck.json`), to run once on a
/// device: the count and the classes are to come out the same there. Confidences and boxes move a little with the
/// arithmetic, and are not compared.
public struct InstanceSelfcheck: Decodable {
    public struct Picture: Decodable {
        /// The picture's path inside the package.
        public var file: String
        /// Its size, as the exporter wrote it; a picture of another size is not decoded.
        public var width: Int?
        public var height: Int?
        public var count: Int
        /// Objects per class id (as a string, as JSON keys are).
        public var countsByClass: [String: Int]?
    }

    public var images: [Picture]

    /// What a device found for the package's pictures.
    public struct Outcome {
        /// The pictures run.
        public let pictures: Int
        /// One line for each picture whose count or classes differ, e.g. `ok_001.png: 1 -> 2`.
        public let differing: [String]
        public var passed: Bool { pictures > 0 && differing.isEmpty }
    }

    public static func load(contentsOf url: URL) throws -> InstanceSelfcheck {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try decoder.decode(InstanceSelfcheck.self, from: Data(contentsOf: url))
    }

    /// A path named inside a package, which stays inside the package.
    static func resolve(_ path: String, in directory: URL) throws -> URL {
        let parts = path.split(separator: "/", omittingEmptySubsequences: true)
        guard !parts.isEmpty, !path.hasPrefix("/"), !parts.contains(".."), !parts.contains(".") else {
            throw RecipeError("\(path) is not a path inside the package")
        }
        let url = parts.reduce(directory) { $0.appendingPathComponent(String($1)) }
        // A link could lead out of the package: the file itself has to lie inside it.
        let inside = directory.resolvingSymlinksInPath().standardizedFileURL.pathComponents
        let target = url.resolvingSymlinksInPath().standardizedFileURL.pathComponents
        guard target.count > inside.count, Array(target.prefix(inside.count)) == inside else {
            throw RecipeError("\(path) leads out of the package")
        }
        return url
    }

    /// The most pixels a self-check picture may have: a 4:3 photo of 100 megapixels. Decoding takes four bytes a
    /// pixel, so a picture past this is refused before it is decoded.
    static let maxPixels = 100_000_000

    /// A picture's size, read from its header without decoding it, checked against the size `selfcheck.json`
    /// gives (when it gives one) and against ``maxPixels``.
    static func checkSize(of url: URL, as picture: Picture) throws {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let width = properties[kCGImagePropertyPixelWidth] as? Int,
              let height = properties[kCGImagePropertyPixelHeight] as? Int else {
            throw RecipeError("cannot read \(url.lastPathComponent) as an image")
        }
        if let want = picture.width, want != width { throw RecipeError("\(picture.file) is \(width) wide, not \(want)") }
        if let want = picture.height, want != height { throw RecipeError("\(picture.file) is \(height) high, not \(want)") }
        let (pixels, overflow) = width.multipliedReportingOverflow(by: height)
        guard width > 0, height > 0, !overflow, pixels <= maxPixels else {
            throw RecipeError("\(picture.file) is \(width) x \(height), more than a self-check picture holds")
        }
    }
}

extension InstanceSegmenter {
    /// Run the package's self-check pictures through this segmenter as it is configured; nil when the recipe
    /// names none. `directory` is the package folder.
    public func selfcheck(package directory: URL) throws -> InstanceSelfcheck.Outcome? {
        guard let name = recipe.selfcheck?.file else { return nil }
        let check = try InstanceSelfcheck.load(contentsOf: InstanceSelfcheck.resolve(name, in: directory))
        var differing: [String] = []
        for picture in check.images {
            let url = try InstanceSelfcheck.resolve(picture.file, in: directory)
            try InstanceSelfcheck.checkSize(of: url, as: picture)
            let image = try RGBImage(contentsOf: url)
            let got = try predictCropped(image)
            let label = picture.file.split(separator: "/").last.map(String.init) ?? picture.file
            if got.count != picture.count {
                differing.append("\(label): \(picture.count) -> \(got.count)")
            } else if let want = picture.countsByClass {
                let mine = Dictionary(uniqueKeysWithValues: got.countsByClass().map { (String($0.key), $0.value) })
                if mine != want.filter({ $0.value != 0 }) { differing.append("\(label): classes \(want) -> \(mine)") }
            }
        }
        return InstanceSelfcheck.Outcome(pictures: check.images.count, differing: differing)
    }
}
