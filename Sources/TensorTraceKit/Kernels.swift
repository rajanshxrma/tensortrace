import Foundation
import Metal

/// Thin dispatch wrappers: one function per kernel variant. Each returns the
/// output array plus the DispatchTiming for that single invocation, so the
/// benchmark layer can call these in a loop and collect stats.
public enum Kernels {

    // MARK: - Matmul

    public static func matmulNaive(ctx: MetalContext, A: [Float], B: [Float], M: Int, N: Int, K: Int) throws -> ([Float], DispatchTiming) {
        let pipeline = try ctx.makePipeline(libraryName: "matmul", function: "matmul_naive")
        let bufA = ctx.makeBuffer(A)
        let bufB = ctx.makeBuffer(B)
        let bufC = ctx.makeEmptyBuffer(count: M * N)
        let bufM = ctx.makeScalarBuffer(UInt32(M))
        let bufN = ctx.makeScalarBuffer(UInt32(N))
        let bufK = ctx.makeScalarBuffer(UInt32(K))

        let grid = MTLSize(width: N, height: M, depth: 1)
        let tgSize = MTLSize(width: min(16, N), height: min(16, M), depth: 1)

        let timing = timeCommandBuffer(queue: ctx.queue) { encoder in
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(bufA, offset: 0, index: 0)
            encoder.setBuffer(bufB, offset: 0, index: 1)
            encoder.setBuffer(bufC, offset: 0, index: 2)
            encoder.setBuffer(bufM, offset: 0, index: 3)
            encoder.setBuffer(bufN, offset: 0, index: 4)
            encoder.setBuffer(bufK, offset: 0, index: 5)
            encoder.dispatchThreads(grid, threadsPerThreadgroup: tgSize)
        }
        let out = Array(UnsafeBufferPointer(start: bufC.contents().bindMemory(to: Float.self, capacity: M * N), count: M * N))
        return (out, timing)
    }

    public static func matmulTiled(ctx: MetalContext, A: [Float], B: [Float], M: Int, N: Int, K: Int, tileSize: Int) throws -> ([Float], DispatchTiming) {
        let pipeline = try ctx.makePipeline(libraryName: "matmul", function: "matmul_tiled", uintConstant: UInt32(tileSize))
        let bufA = ctx.makeBuffer(A)
        let bufB = ctx.makeBuffer(B)
        let bufC = ctx.makeEmptyBuffer(count: M * N)
        let bufM = ctx.makeScalarBuffer(UInt32(M))
        let bufN = ctx.makeScalarBuffer(UInt32(N))
        let bufK = ctx.makeScalarBuffer(UInt32(K))

        let paddedN = ((N + tileSize - 1) / tileSize) * tileSize
        let paddedM = ((M + tileSize - 1) / tileSize) * tileSize
        let grid = MTLSize(width: paddedN, height: paddedM, depth: 1)
        let tgSize = MTLSize(width: tileSize, height: tileSize, depth: 1)

        let timing = timeCommandBuffer(queue: ctx.queue) { encoder in
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(bufA, offset: 0, index: 0)
            encoder.setBuffer(bufB, offset: 0, index: 1)
            encoder.setBuffer(bufC, offset: 0, index: 2)
            encoder.setBuffer(bufM, offset: 0, index: 3)
            encoder.setBuffer(bufN, offset: 0, index: 4)
            encoder.setBuffer(bufK, offset: 0, index: 5)
            encoder.dispatchThreads(grid, threadsPerThreadgroup: tgSize)
        }
        let out = Array(UnsafeBufferPointer(start: bufC.contents().bindMemory(to: Float.self, capacity: M * N), count: M * N))
        return (out, timing)
    }

    // MARK: - Softmax / reduction

    public static func softmaxNaive(ctx: MetalContext, input: [Float], rows: Int, cols: Int) throws -> ([Float], DispatchTiming) {
        let pipeline = try ctx.makePipeline(libraryName: "reduction", function: "softmax_naive")
        let bufIn = ctx.makeBuffer(input)
        let bufOut = ctx.makeEmptyBuffer(count: rows * cols)
        let bufRows = ctx.makeScalarBuffer(UInt32(rows))
        let bufCols = ctx.makeScalarBuffer(UInt32(cols))

        let tgWidth = min(64, rows)
        let grid = MTLSize(width: rows, height: 1, depth: 1)
        let tgSize = MTLSize(width: tgWidth, height: 1, depth: 1)

        let timing = timeCommandBuffer(queue: ctx.queue) { encoder in
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(bufIn, offset: 0, index: 0)
            encoder.setBuffer(bufOut, offset: 0, index: 1)
            encoder.setBuffer(bufRows, offset: 0, index: 2)
            encoder.setBuffer(bufCols, offset: 0, index: 3)
            encoder.dispatchThreads(grid, threadsPerThreadgroup: tgSize)
        }
        let out = Array(UnsafeBufferPointer(start: bufOut.contents().bindMemory(to: Float.self, capacity: rows * cols), count: rows * cols))
        return (out, timing)
    }

    public static func softmaxParallel(ctx: MetalContext, input: [Float], rows: Int, cols: Int, blockSize: Int) throws -> ([Float], DispatchTiming) {
        let pipeline = try ctx.makePipeline(libraryName: "reduction", function: "softmax_parallel", uintConstant: UInt32(blockSize))
        let bufIn = ctx.makeBuffer(input)
        let bufOut = ctx.makeEmptyBuffer(count: rows * cols)
        let bufRows = ctx.makeScalarBuffer(UInt32(rows))
        let bufCols = ctx.makeScalarBuffer(UInt32(cols))

        let grid = MTLSize(width: blockSize * rows, height: 1, depth: 1)
        let tgSize = MTLSize(width: blockSize, height: 1, depth: 1)

        let timing = timeCommandBuffer(queue: ctx.queue) { encoder in
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(bufIn, offset: 0, index: 0)
            encoder.setBuffer(bufOut, offset: 0, index: 1)
            encoder.setBuffer(bufRows, offset: 0, index: 2)
            encoder.setBuffer(bufCols, offset: 0, index: 3)
            encoder.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: tgSize)
        }
        _ = grid
        let out = Array(UnsafeBufferPointer(start: bufOut.contents().bindMemory(to: Float.self, capacity: rows * cols), count: rows * cols))
        return (out, timing)
    }

    // MARK: - Elementwise

    public static func elementwiseAdd(ctx: MetalContext, A: [Float], B: [Float]) throws -> ([Float], DispatchTiming) {
        let pipeline = try ctx.makePipeline(libraryName: "elementwise", function: "elementwise_add")
        let bufA = ctx.makeBuffer(A)
        let bufB = ctx.makeBuffer(B)
        let bufC = ctx.makeEmptyBuffer(count: A.count)

        let grid = MTLSize(width: A.count, height: 1, depth: 1)
        let tgSize = MTLSize(width: min(256, A.count), height: 1, depth: 1)

        let timing = timeCommandBuffer(queue: ctx.queue) { encoder in
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(bufA, offset: 0, index: 0)
            encoder.setBuffer(bufB, offset: 0, index: 1)
            encoder.setBuffer(bufC, offset: 0, index: 2)
            encoder.dispatchThreads(grid, threadsPerThreadgroup: tgSize)
        }
        let out = Array(UnsafeBufferPointer(start: bufC.contents().bindMemory(to: Float.self, capacity: A.count), count: A.count))
        return (out, timing)
    }

    public static func elementwiseCompute(ctx: MetalContext, A: [Float], repeatCount: Int) throws -> ([Float], DispatchTiming) {
        let pipeline = try ctx.makePipeline(libraryName: "elementwise", function: "elementwise_compute", uintConstant: UInt32(repeatCount))
        let bufA = ctx.makeBuffer(A)
        let bufC = ctx.makeEmptyBuffer(count: A.count)

        let grid = MTLSize(width: A.count, height: 1, depth: 1)
        let tgSize = MTLSize(width: min(256, A.count), height: 1, depth: 1)

        let timing = timeCommandBuffer(queue: ctx.queue) { encoder in
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(bufA, offset: 0, index: 0)
            encoder.setBuffer(bufC, offset: 0, index: 1)
            encoder.dispatchThreads(grid, threadsPerThreadgroup: tgSize)
        }
        let out = Array(UnsafeBufferPointer(start: bufC.contents().bindMemory(to: Float.self, capacity: A.count), count: A.count))
        return (out, timing)
    }
}
