// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors

import CoreML
import Foundation

/// Reading a Core ML output's values as `Float`, in whatever type and layout Core ML returned it.
enum MultiArrayReading {
    /// An output of the given trailing shape (leading dimensions of 1 allowed), row-major.
    ///
    /// Float32, Float16 and Double are read from the array's memory. An ML program computing in half precision
    /// returns Float16: going through `NSNumber` for each of its values costs hundreds of milliseconds a view.
    static func floats(_ out: MLMultiArray, trailing dims: [Int], name: String) throws -> [Float] {
        let shape = out.shape.map { $0.intValue }, strides = out.strides.map { $0.intValue }
        guard shape.count >= dims.count, Array(shape.suffix(dims.count)) == dims,
              shape.dropLast(dims.count).allSatisfy({ $0 == 1 }) else {
            throw RecipeError("output \(name) is \(shape), not \(dims)")
        }
        let st = Array(strides.suffix(dims.count))
        let total = dims.reduce(1, *)
        // Offsets of the values in row-major order; nil when they are simply 0, 1, 2, ...
        var dense = true
        var expect = 1
        for d in stride(from: dims.count - 1, through: 0, by: -1) {
            if st[d] != expect { dense = false }
            expect *= dims[d]
        }
        func offsets() -> [Int] {
            var result = [Int](repeating: 0, count: total)
            var index = [Int](repeating: 0, count: dims.count)
            for i in 0..<total {
                var o = 0
                for d in 0..<dims.count { o += index[d] * st[d] }
                result[i] = o
                var d = dims.count - 1
                while d >= 0 {
                    index[d] += 1
                    if index[d] < dims[d] { break }
                    index[d] = 0
                    d -= 1
                }
            }
            return result
        }
        var values = [Float](repeating: 0, count: total)
        func copy<T>(_ type: T.Type, _ convert: (T) -> Float) {
            let src = out.dataPointer.bindMemory(to: T.self, capacity: out.count)
            if dense {
                for i in 0..<total { values[i] = convert(src[i]) }
            } else {
                for (i, o) in offsets().enumerated() { values[i] = convert(src[o]) }
            }
        }
        switch out.dataType {
        case .float32:
            copy(Float.self) { $0 }
            return values
        case .double:
            copy(Double.self) { Float($0) }
            return values
        default:
            break
        }
        // Float16 does not exist on an Intel Mac; there the values come the slow way below.
        #if !((os(macOS) || targetEnvironment(macCatalyst)) && arch(x86_64))
        if #available(macOS 13.0, iOS 16.0, tvOS 16.0, watchOS 9.0, *), out.dataType == .float16 {
            copy(Float16.self) { Float($0) }
            return values
        }
        #endif
        let lead = [NSNumber](repeating: 0, count: shape.count - dims.count)
        var index = [Int](repeating: 0, count: dims.count)
        for i in 0..<total {
            values[i] = out[lead + index.map { NSNumber(value: $0) }].floatValue
            var d = dims.count - 1
            while d >= 0 {
                index[d] += 1
                if index[d] < dims[d] { break }
                index[d] = 0
                d -= 1
            }
        }
        return values
    }
}
