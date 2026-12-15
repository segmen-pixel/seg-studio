// swift-tools-version:5.9
// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import PackageDescription

let package = Package(
    name: "SegStudioRuntime",
    platforms: [.macOS(.v12), .iOS(.v15)],
    products: [
        .library(name: "SegStudioRuntime", targets: ["SegStudioRuntime"]),
        .executable(name: "segrun", targets: ["segrun"]),
    ],
    targets: [
        .target(name: "SegStudioRuntime"),
        .executableTarget(name: "segrun", dependencies: ["SegStudioRuntime"]),
        .testTarget(
            name: "SegStudioRuntimeTests",
            dependencies: ["SegStudioRuntime"],
            exclude: ["make_fixtures.py"],
            resources: [.copy("Fixtures")]
        ),
    ]
)
