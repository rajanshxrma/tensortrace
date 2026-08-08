import Foundation
#if canImport(Metal)
import Metal
#endif

// MARK: - Report schema

public struct ReportMeta: Codable {
    public let device: String
    public let os: String
    public let generatedAt: String
    public let toolVersion: String
}

public struct CorrectnessCheck: Codable {
    public let maxAbsDiff: Float
    public let maxRelDiff: Float
    public let passed: Bool
}

public struct MatmulSizeResult: Codable {
    public let m: Int
    public let n: Int
    public let k: Int
    public let naiveMs: TimingStats
    public let tiledMs: TimingStats
    public let tileSize: Int
    public let speedup: Double          // naive.median / tiled.median
    public let naiveGflops: Double
    public let tiledGflops: Double
    public let correctness: CorrectnessCheck
}

public struct TileSweepEntry: Codable {
    public let tileSize: Int
    public let medianMs: Double
    public let gflops: Double
}

public struct MatmulTileSweep: Codable {
    public let m: Int
    public let n: Int
    public let k: Int
    public let entries: [TileSweepEntry]
    public let finding: String
}

public struct SoftmaxSizeResult: Codable {
    public let rows: Int
    public let cols: Int
    public let naiveMs: TimingStats
    public let parallelMs: TimingStats
    public let blockSize: Int
    public let speedup: Double
    public let correctness: CorrectnessCheck
}

public struct RooflineEntry: Codable {
    public let repeatCount: Int
    public let medianMs: Double
    public let msPerRepeatDelta: Double  // (median - baselineMedian) tracked by caller
}

public struct ElementwiseRoofline: Codable {
    public let elementCount: Int
    public let memoryBoundMs: TimingStats
    public let memoryBoundGBs: Double
    public let computeSweep: [RooflineEntry]
    public let finding: String
}

public struct Report: Codable {
    public let meta: ReportMeta
    public let matmul: [MatmulSizeResult]
    public let matmulTileSweep: MatmulTileSweep
    public let softmax: [SoftmaxSizeResult]
    public let elementwiseRoofline: ElementwiseRoofline

    public func write(to url: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(self)
        try data.write(to: url)
    }
}

// MARK: - Benchmark orchestration

public enum BenchmarkSuite {

    /// Full-size run used for the real committed results/report.json.
    public static let defaultMatmulSizes: [(Int, Int, Int)] = [(256, 256, 256), (512, 512, 512), (1024, 1024, 1024)]
    public static let defaultSoftmaxSizes: [(Int, Int)] = [(512, 512), (2048, 2048), (4096, 4096)]
    public static let defaultElementwiseCount = 16 * 1024 * 1024 // 16M floats = 64MB per buffer
    public static let defaultRepeatSweep = [0, 1, 4, 16, 64, 256, 1024]

    public static func randomArray(_ count: Int, seed: UInt64) -> [Float] {
        var rng = SplitMix64(seed: seed)
        return (0..<count).map { _ in Float(rng.nextUnit()) * 2.0 - 1.0 }
    }

    public static func run(
        ctx: MetalContext,
        matmulSizes: [(Int, Int, Int)] = defaultMatmulSizes,
        softmaxSizes: [(Int, Int)] = defaultSoftmaxSizes,
        elementwiseCount: Int = defaultElementwiseCount,
        repeatSweep: [Int] = defaultRepeatSweep,
        warmup: Int = 3,
        iterations: Int = 15,
        log: (String) -> Void = { print($0) }
    ) throws -> Report {

        // ---- matmul: naive vs tiled (TILE_SIZE = 16 as the "default" pick) ----
        var matmulResults: [MatmulSizeResult] = []
        for (m, n, k) in matmulSizes {
            log("matmul \(m)x\(k) * \(k)x\(n) ...")
            let A = randomArray(m * k, seed: 1)
            let B = randomArray(k * n, seed: 2)
            let cpuRef = CPUReference.matmul(A, B, M: m, N: n, K: k)

            var naiveOut: [Float] = []
            let naiveTimes = try measureRepeated(warmup: warmup, iterations: iterations) {
                let (out, t) = try Kernels.matmulNaive(ctx: ctx, A: A, B: B, M: m, N: n, K: k)
                naiveOut = out
                return t
            }
            var tiledOut: [Float] = []
            let tiledTimes = try measureRepeated(warmup: warmup, iterations: iterations) {
                let (out, t) = try Kernels.matmulTiled(ctx: ctx, A: A, B: B, M: m, N: n, K: k, tileSize: 16)
                tiledOut = out
                return t
            }

            let naiveStats = TimingStats(times: naiveTimes)
            let tiledStats = TimingStats(times: tiledTimes)
            let flops = 2.0 * Double(m) * Double(n) * Double(k)
            let naiveGflops = flops / (naiveStats.medianMs / 1000.0) / 1e9
            let tiledGflops = flops / (tiledStats.medianMs / 1000.0) / 1e9

            let diffA = CPUReference.maxAbsDiff(naiveOut, cpuRef)
            let diffR = CPUReference.maxAbsDiff(tiledOut, cpuRef)
            let relA = CPUReference.maxRelDiff(naiveOut, cpuRef)
            let relR = CPUReference.maxRelDiff(tiledOut, cpuRef)
            let worstAbs = max(diffA, diffR)
            let worstRel = max(relA, relR)
            // Plain relative diff blows up near legitimate zero-crossings in
            // matmul output (signed random inputs cancel in the dot
            // product), so pass/fail uses allClose (abs+rel combined), not
            // the raw relative diff -- see CPUReference.allClose doc comment.
            let passed = CPUReference.allClose(naiveOut, cpuRef) && CPUReference.allClose(tiledOut, cpuRef)

            matmulResults.append(MatmulSizeResult(
                m: m, n: n, k: k,
                naiveMs: naiveStats, tiledMs: tiledStats, tileSize: 16,
                speedup: naiveStats.medianMs / tiledStats.medianMs,
                naiveGflops: naiveGflops, tiledGflops: tiledGflops,
                correctness: CorrectnessCheck(maxAbsDiff: worstAbs, maxRelDiff: worstRel, passed: passed)
            ))
        }

        // ---- tile-size sweep ablation (largest matmul size) ----
        let (sm, sn, sk) = matmulSizes.last!
        log("matmul tile-size sweep on \(sm)x\(sk)*\(sk)x\(sn) ...")
        let sA = randomArray(sm * sk, seed: 3)
        let sB = randomArray(sk * sn, seed: 4)
        var sweepEntries: [TileSweepEntry] = []
        for tile in [4, 8, 16, 32] {
            let times = try measureRepeated(warmup: warmup, iterations: iterations) {
                let (_, t) = try Kernels.matmulTiled(ctx: ctx, A: sA, B: sB, M: sm, N: sn, K: sk, tileSize: tile)
                return t
            }
            let stats = TimingStats(times: times)
            let flops = 2.0 * Double(sm) * Double(sn) * Double(sk)
            let gflops = flops / (stats.medianMs / 1000.0) / 1e9
            sweepEntries.append(TileSweepEntry(tileSize: tile, medianMs: stats.medianMs, gflops: gflops))
        }
        let best = sweepEntries.max(by: { $0.gflops < $1.gflops })!
        let isMonotonic = zip(sweepEntries, sweepEntries.dropFirst()).allSatisfy { $0.gflops <= $1.gflops }
        let sweepFinding: String
        if isMonotonic {
            sweepFinding = "throughput increased monotonically with tile size across every size tested (\(sweepEntries.map { "\($0.tileSize)x\($0.tileSize)=\(String(format: "%.0f", $0.gflops))GFLOPS" }.joined(separator: ", "))), " +
                "best at \(best.tileSize)x\(best.tileSize). we did not test tiles larger than 32x32 because that is 1024 threads, " +
                "the hardware maximum threads-per-threadgroup on Apple GPUs -- so we could not confirm whether throughput " +
                "would keep climbing or turn over past this point. no non-monotonic sensitivity was found in the range we could test."
        } else {
            sweepFinding = "throughput was NOT monotonic in tile size (\(sweepEntries.map { "\($0.tileSize)x\($0.tileSize)=\(String(format: "%.0f", $0.gflops))GFLOPS" }.joined(separator: ", "))); " +
                "best at \(best.tileSize)x\(best.tileSize). see README for discussion of the regression."
        }
        let tileSweep = MatmulTileSweep(m: sm, n: sn, k: sk, entries: sweepEntries, finding: sweepFinding)

        // ---- softmax: naive vs parallel ----
        var softmaxResults: [SoftmaxSizeResult] = []
        for (rows, cols) in softmaxSizes {
            log("softmax \(rows)x\(cols) ...")
            let input = randomArray(rows * cols, seed: 5)
            let cpuRef = CPUReference.softmax(input, rows: rows, cols: cols)

            var naiveOut: [Float] = []
            let naiveTimes = try measureRepeated(warmup: warmup, iterations: iterations) {
                let (out, t) = try Kernels.softmaxNaive(ctx: ctx, input: input, rows: rows, cols: cols)
                naiveOut = out
                return t
            }
            var parOut: [Float] = []
            let blockSize = 256
            let parTimes = try measureRepeated(warmup: warmup, iterations: iterations) {
                let (out, t) = try Kernels.softmaxParallel(ctx: ctx, input: input, rows: rows, cols: cols, blockSize: blockSize)
                parOut = out
                return t
            }

            let naiveStats = TimingStats(times: naiveTimes)
            let parStats = TimingStats(times: parTimes)

            let diffA = CPUReference.maxAbsDiff(naiveOut, cpuRef)
            let diffR = CPUReference.maxAbsDiff(parOut, cpuRef)
            let relA = CPUReference.maxRelDiff(naiveOut, cpuRef)
            let relR = CPUReference.maxRelDiff(parOut, cpuRef)
            let passed = CPUReference.allClose(naiveOut, cpuRef) && CPUReference.allClose(parOut, cpuRef)

            softmaxResults.append(SoftmaxSizeResult(
                rows: rows, cols: cols,
                naiveMs: naiveStats, parallelMs: parStats, blockSize: blockSize,
                speedup: naiveStats.medianMs / parStats.medianMs,
                correctness: CorrectnessCheck(maxAbsDiff: max(diffA, diffR), maxRelDiff: max(relA, relR), passed: passed)
            ))
        }

        // ---- elementwise roofline: memory-bound vs. compute-intensity sweep ----
        log("elementwise roofline sweep on \(elementwiseCount) elements ...")
        let ewA = randomArray(elementwiseCount, seed: 6)
        let ewB = randomArray(elementwiseCount, seed: 7)
        let memTimes = try measureRepeated(warmup: warmup, iterations: iterations) {
            let (_, t) = try Kernels.elementwiseAdd(ctx: ctx, A: ewA, B: ewB)
            return t
        }
        let memStats = TimingStats(times: memTimes)
        let bytes = Double(elementwiseCount) * 4.0 * 3.0 // 2 reads + 1 write, 4 bytes/float
        let memGBs = bytes / (memStats.medianMs / 1000.0) / 1e9

        var sweepResults: [(Int, TimingStats)] = []
        for r in repeatSweep {
            let times = try measureRepeated(warmup: warmup, iterations: iterations) {
                let (_, t) = try Kernels.elementwiseCompute(ctx: ctx, A: ewA, repeatCount: r)
                return t
            }
            sweepResults.append((r, TimingStats(times: times)))
        }
        let baseline = sweepResults.first!.1.medianMs
        let rooflineEntries = sweepResults.map { (r, stats) in
            RooflineEntry(repeatCount: r, medianMs: stats.medianMs, msPerRepeatDelta: stats.medianMs - baseline)
        }
        let last = sweepResults.last!
        let flatUntil = sweepResults.first(where: { $0.1.medianMs > baseline * 1.15 })?.0
        let rooflineFinding: String
        if let flatUntil {
            rooflineFinding = "runtime stayed within 15% of the REPEAT=0 baseline (\(String(format: "%.3f", baseline)) ms) up to REPEAT=\(flatUntil), " +
                "then grew with REPEAT — that crossover is the empirical memory-bound to compute-bound boundary for this kernel/data size on this GPU. " +
                "At REPEAT=\(last.0) median time was \(String(format: "%.3f", last.1.medianMs)) ms."
        } else {
            rooflineFinding = "runtime grew with REPEAT across the whole sweep (no flat memory-bound region observed at this data size); " +
                "REPEAT=0 baseline \(String(format: "%.3f", baseline)) ms vs REPEAT=\(last.0) at \(String(format: "%.3f", last.1.medianMs)) ms."
        }

        let roofline = ElementwiseRoofline(
            elementCount: elementwiseCount,
            memoryBoundMs: memStats,
            memoryBoundGBs: memGBs,
            computeSweep: rooflineEntries,
            finding: rooflineFinding
        )

        let meta = ReportMeta(
            device: ctx.deviceName,
            os: ProcessInfo.processInfo.operatingSystemVersionString,
            generatedAt: ISO8601DateFormatter().string(from: Date()),
            toolVersion: "0.1.0"
        )

        return Report(
            meta: meta,
            matmul: matmulResults,
            matmulTileSweep: tileSweep,
            softmax: softmaxResults,
            elementwiseRoofline: roofline
        )
    }
}

/// Small deterministic PRNG so benchmark inputs are reproducible without
/// pulling in a dependency.
public struct SplitMix64 {
    private var state: UInt64
    public init(seed: UInt64) { self.state = seed }
    public mutating func next() -> UInt64 {
        state = state &+ 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }
    public mutating func nextUnit() -> Double {
        Double(next() >> 11) * (1.0 / 9007199254740992.0)
    }
}
