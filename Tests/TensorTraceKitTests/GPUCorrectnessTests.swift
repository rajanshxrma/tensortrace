import XCTest
@testable import TensorTraceKit

/// Layer 1 (unit), GPU half: each kernel variant checked against the CPU
/// reference on small, non-tile-aligned inputs. This is the layer that
/// actually catches "fast kernel, wrong answer" bugs -- correctness matters
/// more than speed, so every kernel variant gets its own test.
///
/// Skips (not fails) when no usable Metal device is available, which is the
/// documented, honest state on GitHub-hosted CI runners -- see README
/// "Limitations & Roadmap". Set TENSORTRACE_NO_GPU=1 to force the skip path
/// even on a machine with a GPU (used by CI to be explicit rather than rely
/// on runtime detection of a possibly-flaky virtualized GPU).
final class GPUCorrectnessTests: XCTestCase {

    func makeContextOrSkip() throws -> MetalContext {
        if ProcessInfo.processInfo.environment["TENSORTRACE_NO_GPU"] == "1" {
            throw XCTSkip("TENSORTRACE_NO_GPU=1 set (CI has no real GPU exposed to the runner) -- skipping GPU-dependent test")
        }
        do {
            return try MetalContext()
        } catch {
            throw XCTSkip("no usable Metal device on this runner (\(error)) -- skipping GPU-dependent test")
        }
    }

    func testMatmulNaiveCorrectness() throws {
        let ctx = try makeContextOrSkip()
        let m = 17, n = 23, k = 13 // non-tile-aligned on purpose
        let A = BenchmarkSuite.randomArray(m * k, seed: 11)
        let B = BenchmarkSuite.randomArray(k * n, seed: 12)
        let ref = CPUReference.matmul(A, B, M: m, N: n, K: k)
        let (out, _) = try Kernels.matmulNaive(ctx: ctx, A: A, B: B, M: m, N: n, K: k)
        XCTAssertTrue(CPUReference.allClose(out, ref), "matmul_naive diverged from CPU reference")
    }

    func testMatmulTiledCorrectnessAcrossTileSizes() throws {
        let ctx = try makeContextOrSkip()
        let m = 20, n = 20, k = 20 // exactly 20: not a multiple of 8/16/32, exercises boundary padding
        let A = BenchmarkSuite.randomArray(m * k, seed: 13)
        let B = BenchmarkSuite.randomArray(k * n, seed: 14)
        let ref = CPUReference.matmul(A, B, M: m, N: n, K: k)
        for tile in [4, 8, 16] {
            let (out, _) = try Kernels.matmulTiled(ctx: ctx, A: A, B: B, M: m, N: n, K: k, tileSize: tile)
            XCTAssertTrue(CPUReference.allClose(out, ref), "matmul_tiled(tile=\(tile)) diverged from CPU reference")
        }
    }

    func testSoftmaxNaiveCorrectness() throws {
        let ctx = try makeContextOrSkip()
        let rows = 9, cols = 41
        let input = BenchmarkSuite.randomArray(rows * cols, seed: 15)
        let ref = CPUReference.softmax(input, rows: rows, cols: cols)
        let (out, _) = try Kernels.softmaxNaive(ctx: ctx, input: input, rows: rows, cols: cols)
        XCTAssertTrue(CPUReference.allClose(out, ref), "softmax_naive diverged from CPU reference")
    }

    func testSoftmaxParallelCorrectnessAcrossBlockSizes() throws {
        let ctx = try makeContextOrSkip()
        let rows = 6, cols = 130 // cols not a multiple of block size, exercises strided-load remainder
        let input = BenchmarkSuite.randomArray(rows * cols, seed: 16)
        let ref = CPUReference.softmax(input, rows: rows, cols: cols)
        for block in [32, 64, 128] {
            let (out, _) = try Kernels.softmaxParallel(ctx: ctx, input: input, rows: rows, cols: cols, blockSize: block)
            XCTAssertTrue(CPUReference.allClose(out, ref), "softmax_parallel(block=\(block)) diverged from CPU reference")
        }
    }

    func testElementwiseAddCorrectness() throws {
        let ctx = try makeContextOrSkip()
        let A = BenchmarkSuite.randomArray(5000, seed: 17)
        let B = BenchmarkSuite.randomArray(5000, seed: 18)
        let ref = CPUReference.elementwiseAdd(A, B)
        let (out, _) = try Kernels.elementwiseAdd(ctx: ctx, A: A, B: B)
        XCTAssertTrue(CPUReference.allClose(out, ref), "elementwise_add diverged from CPU reference")
    }

    func testElementwiseComputeCorrectnessAcrossRepeatCounts() throws {
        let ctx = try makeContextOrSkip()
        let A = BenchmarkSuite.randomArray(4096, seed: 19)
        for r in [0, 1, 8, 32] {
            let ref = CPUReference.elementwiseCompute(A, repeatCount: r)
            let (out, _) = try Kernels.elementwiseCompute(ctx: ctx, A: A, repeatCount: r)
            XCTAssertTrue(CPUReference.allClose(out, ref), "elementwise_compute(repeat=\(r)) diverged from CPU reference")
        }
    }
}
