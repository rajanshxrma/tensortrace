import Foundation
import Metal

public enum TTError: Error, CustomStringConvertible {
    case noDevice
    case shaderLoadFailed(String)
    case functionNotFound(String)
    case pipelineCreationFailed(String)

    public var description: String {
        switch self {
        case .noDevice:
            return "no Metal device available on this machine"
        case .shaderLoadFailed(let name):
            return "failed to load Metal shader source: \(name)"
        case .functionNotFound(let name):
            return "Metal function not found: \(name)"
        case .pipelineCreationFailed(let msg):
            return "failed to create compute pipeline: \(msg)"
        }
    }
}

/// Owns the Metal device/queue and lazily-compiled per-file libraries.
/// Each .metal file is compiled into its own MTLLibrary so that function
/// constant indices (e.g. TILE_SIZE / BLOCK_SIZE / REPEAT, all index 0) do
/// not collide across kernels defined in different files.
public final class MetalContext {
    public let device: MTLDevice
    public let queue: MTLCommandQueue
    public let deviceName: String

    private var libraries: [String: MTLLibrary] = [:]

    public init() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw TTError.noDevice
        }
        guard let queue = device.makeCommandQueue() else {
            throw TTError.noDevice
        }
        self.device = device
        self.queue = queue
        self.deviceName = device.name
    }

    /// Loads and compiles Metal/<name>.metal, caching the resulting library.
    public func library(_ name: String) throws -> MTLLibrary {
        if let cached = libraries[name] { return cached }

        guard let url = Bundle.module.url(forResource: name, withExtension: "metal", subdirectory: "Metal")
            ?? Bundle.module.url(forResource: name, withExtension: "metal")
        else {
            throw TTError.shaderLoadFailed(name)
        }
        let source = try String(contentsOf: url, encoding: .utf8)
        let library = try device.makeLibrary(source: source, options: nil)
        libraries[name] = library
        return library
    }

    public func makeBuffer<T>(_ values: [T], options: MTLResourceOptions = .storageModeShared) -> MTLBuffer {
        let size = values.count * MemoryLayout<T>.stride
        guard let buffer = device.makeBuffer(bytes: values, length: max(size, 1), options: options) else {
            fatalError("failed to allocate MTLBuffer of \(size) bytes")
        }
        return buffer
    }

    public func makeEmptyBuffer(count: Int, options: MTLResourceOptions = .storageModeShared) -> MTLBuffer {
        let size = count * MemoryLayout<Float>.stride
        guard let buffer = device.makeBuffer(length: max(size, 1), options: options) else {
            fatalError("failed to allocate MTLBuffer of \(size) bytes")
        }
        return buffer
    }

    public func makeScalarBuffer<T>(_ value: T) -> MTLBuffer {
        var v = value
        guard let buffer = device.makeBuffer(bytes: &v, length: MemoryLayout<T>.stride, options: .storageModeShared) else {
            fatalError("failed to allocate scalar MTLBuffer")
        }
        return buffer
    }

    /// Builds a compute pipeline for `function` in `libraryName`, optionally
    /// specialized with a single uint32 function constant at index 0.
    public func makePipeline(libraryName: String, function: String, uintConstant: UInt32? = nil) throws -> MTLComputePipelineState {
        let lib = try library(libraryName)
        let fn: MTLFunction
        if let constant = uintConstant {
            let values = MTLFunctionConstantValues()
            var v = constant
            values.setConstantValue(&v, type: .uint, index: 0)
            fn = try lib.makeFunction(name: function, constantValues: values)
        } else {
            guard let f = lib.makeFunction(name: function) else {
                throw TTError.functionNotFound(function)
            }
            fn = f
        }
        do {
            return try device.makeComputePipelineState(function: fn)
        } catch {
            throw TTError.pipelineCreationFailed("\(function): \(error)")
        }
    }
}

/// Wall-clock + GPU-timestamp measurement for one command buffer dispatch.
public struct DispatchTiming {
    public let gpuSeconds: Double   // commandBuffer.gpuEndTime - gpuStartTime
    public let wallSeconds: Double  // CFAbsoluteTime around commit + waitUntilCompleted
}

public func timeCommandBuffer(queue: MTLCommandQueue, encode: (MTLComputeCommandEncoder) -> Void) -> DispatchTiming {
    let cmdBuffer = queue.makeCommandBuffer()!
    let encoder = cmdBuffer.makeComputeCommandEncoder()!
    encode(encoder)
    encoder.endEncoding()

    let wallStart = CFAbsoluteTimeGetCurrent()
    cmdBuffer.commit()
    cmdBuffer.waitUntilCompleted()
    let wallEnd = CFAbsoluteTimeGetCurrent()

    let gpuSeconds = cmdBuffer.gpuEndTime - cmdBuffer.gpuStartTime
    return DispatchTiming(gpuSeconds: gpuSeconds, wallSeconds: wallEnd - wallStart)
}
