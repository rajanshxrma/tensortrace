// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "tensortrace",
    platforms: [.macOS(.v13)],
    targets: [
        .target(
            name: "TensorTraceKit",
            resources: [.copy("Metal")]
        ),
        .executableTarget(
            name: "tensortrace",
            dependencies: ["TensorTraceKit"]
        ),
        .testTarget(
            name: "TensorTraceKitTests",
            dependencies: ["TensorTraceKit"]
        ),
    ]
)
