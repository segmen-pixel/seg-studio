// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import Foundation

/// One connected region of one class in a mask.
public struct Region {
    public let classId: Int
    /// The class's name from the recipe, or "" if the recipe does not list it.
    public let className: String
    /// Pixels in the region.
    public let area: Int
    /// The bounding box.
    public let x: Int, y: Int, width: Int, height: Int
}

/// One image's result.
public struct Prediction {
    /// Class id per pixel, row by row, at the size of the image passed in.
    public let mask: [UInt8]
    public let width: Int
    public let height: Int
    /// Blended probabilities at the model's output resolution: class planes of
    /// `probabilityHeight` x `probabilityWidth`, one after another.
    public let probabilities: [Float]
    public let classes: Int
    public let probabilityWidth: Int
    public let probabilityHeight: Int
    let classList: [InferenceRecipe.ClassEntry]

    /// Every 4-connected region of every class other than the background.
    public func regions(background: Int = 0) -> [Region] {
        let names = Dictionary(classList.map { ($0.id, $0.name) }, uniquingKeysWith: { a, _ in a })
        return Steps.rawRegions(mask, width: width, height: height, background: background).map {
            Region(classId: $0.classId, className: names[$0.classId] ?? "", area: $0.pixels.count,
                   x: $0.x0, y: $0.y0, width: $0.x1 - $0.x0 + 1, height: $0.y1 - $0.y0 + 1)
        }
    }
}
