import XCTest
@testable import TensorTraceKit

/// Layer 2 (integration): a real (small/fast) benchmark run through
/// BenchmarkSuite.run, exercising the timing harness, GFLOPS/bandwidth math,
/// and JSON report serialization together -- not just individual kernels in
/// isolation. Skips on GPU-less runners for the same reason as
/// GPUCorrectnessTests.
final class IntegrationTests: XCTestCase {

    func testFullBenchmarkRunProducesSaneReport() throws {
        if ProcessInfo.processInfo.environment["TENSORTRACE_NO_GPU"] == "1" {
            throw XCTSkip("TENSORTRACE_NO_GPU=1 set -- skipping GPU-dependent integration test")
        }
        let ctx: MetalContext
        do {
            ctx = try MetalContext()
        } catch {
            throw XCTSkip("no usable Metal device on this runner (\(error))")
        }

        let report = try BenchmarkSuite.run(
            ctx: ctx,
            matmulSizes: [(32, 32, 32), (48, 48, 48)],
            softmaxSizes: [(16, 16), (64, 64)],
            elementwiseCount: 4096,
            repeatSweep: [0, 4, 16],
            warmup: 1,
            iterations: 2,
            log: { _ in } // silence during tests
        )

        XCTAssertEqual(report.matmul.count, 2)
        for m in report.matmul {
            XCTAssertTrue(m.correctness.passed, "matmul \(m.m)x\(m.n)x\(m.k) failed correctness in integration run")
            XCTAssertGreaterThan(m.naiveMs.medianMs, 0)
            XCTAssertGreaterThan(m.tiledMs.medianMs, 0)
        }

        XCTAssertEqual(report.softmax.count, 2)
        for s in report.softmax {
            XCTAssertTrue(s.correctness.passed, "softmax \(s.rows)x\(s.cols) failed correctness in integration run")
        }

        XCTAssertEqual(report.matmulTileSweep.entries.count, 4)
        XCTAssertEqual(report.elementwiseRoofline.computeSweep.count, 3)

        // Round-trip through JSON, same as the CLI's `bench` command does.
        let tmpURL = FileManager.default.temporaryDirectory.appendingPathComponent("tensortrace_integration_test.json")
        try report.write(to: tmpURL)
        defer { try? FileManager.default.removeItem(at: tmpURL) }

        let data = try Data(contentsOf: tmpURL)
        let decoded = try JSONDecoder().decode(Report.self, from: data)
        XCTAssertEqual(decoded.matmul.count, report.matmul.count)
        XCTAssertEqual(decoded.meta.device, report.meta.device)
    }

    func testTimingStatsOrderingHolds() {
        // min <= median <= mean is not guaranteed in general, but min <=
        // max always is, and our stats should never contain negative times.
        let times: [Double] = [1.2, 3.4, 0.9, 5.6, 2.1]
        let stats = TimingStats(times: times)
        XCTAssertLessThanOrEqual(stats.minMs, stats.medianMs)
        XCTAssertGreaterThan(stats.minMs, 0)
    }
}
