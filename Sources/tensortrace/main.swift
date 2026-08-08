import Foundation
import TensorTraceKit

func printUsage() {
    print("""
    tensortrace <command> [options]

    Commands:
      verify              Run GPU-vs-CPU correctness checks on small inputs. Exit 0 = all passed.
      bench [--out PATH]  Run the full benchmark suite and write a JSON report (default: results/report.json).
      bench --quick [--out PATH]
                           Run the same suite at reduced sizes/iterations (used by integration tests).
    """)
}

func fail(_ message: String) -> Never {
    FileHandle.standardError.write("error: \(message)\n".data(using: .utf8)!)
    exit(1)
}

let args = Array(CommandLine.arguments.dropFirst())
guard let command = args.first else {
    printUsage()
    exit(1)
}

func flagValue(_ name: String) -> String? {
    guard let idx = args.firstIndex(of: name), idx + 1 < args.count else { return nil }
    return args[idx + 1]
}
let quick = args.contains("--quick")

switch command {
case "verify":
    do {
        let ctx = try MetalContext()
        print("device: \(ctx.deviceName)")
        var allPassed = true

        // matmul
        do {
            let m = 33, n = 47, k = 29 // deliberately non-power-of-two / non-tile-aligned
            let A = BenchmarkSuite.randomArray(m * k, seed: 100)
            let B = BenchmarkSuite.randomArray(k * n, seed: 101)
            let cpuRef = CPUReference.matmul(A, B, M: m, N: n, K: k)
            let (naiveOut, _) = try Kernels.matmulNaive(ctx: ctx, A: A, B: B, M: m, N: n, K: k)
            let (tiledOut, _) = try Kernels.matmulTiled(ctx: ctx, A: A, B: B, M: m, N: n, K: k, tileSize: 8)
            let relNaive = CPUReference.maxRelDiff(naiveOut, cpuRef)
            let relTiled = CPUReference.maxRelDiff(tiledOut, cpuRef)
            let okNaive = CPUReference.allClose(naiveOut, cpuRef)
            let okTiled = CPUReference.allClose(tiledOut, cpuRef)
            allPassed = allPassed && okNaive && okTiled
            print("matmul_naive vs CPU:  maxRelDiff=\(relNaive) (allClose)  \(okNaive ? "PASS" : "FAIL")")
            print("matmul_tiled vs CPU:  maxRelDiff=\(relTiled) (allClose)  \(okTiled ? "PASS" : "FAIL")")
        }

        // softmax
        do {
            let rows = 11, cols = 97
            let input = BenchmarkSuite.randomArray(rows * cols, seed: 102)
            let cpuRef = CPUReference.softmax(input, rows: rows, cols: cols)
            let (naiveOut, _) = try Kernels.softmaxNaive(ctx: ctx, input: input, rows: rows, cols: cols)
            let (parOut, _) = try Kernels.softmaxParallel(ctx: ctx, input: input, rows: rows, cols: cols, blockSize: 32)
            let relNaive = CPUReference.maxRelDiff(naiveOut, cpuRef)
            let relPar = CPUReference.maxRelDiff(parOut, cpuRef)
            let okNaive = CPUReference.allClose(naiveOut, cpuRef)
            let okPar = CPUReference.allClose(parOut, cpuRef)
            allPassed = allPassed && okNaive && okPar
            print("softmax_naive vs CPU:    maxRelDiff=\(relNaive) (allClose)  \(okNaive ? "PASS" : "FAIL")")
            print("softmax_parallel vs CPU: maxRelDiff=\(relPar) (allClose)  \(okPar ? "PASS" : "FAIL")")
        }

        // elementwise
        do {
            let count = 10_000
            let A = BenchmarkSuite.randomArray(count, seed: 103)
            let B = BenchmarkSuite.randomArray(count, seed: 104)
            let cpuAdd = CPUReference.elementwiseAdd(A, B)
            let (gpuAdd, _) = try Kernels.elementwiseAdd(ctx: ctx, A: A, B: B)
            let cpuCompute = CPUReference.elementwiseCompute(A, repeatCount: 8)
            let (gpuCompute, _) = try Kernels.elementwiseCompute(ctx: ctx, A: A, repeatCount: 8)
            let relAdd = CPUReference.maxRelDiff(gpuAdd, cpuAdd)
            let relCompute = CPUReference.maxRelDiff(gpuCompute, cpuCompute)
            let okAdd = CPUReference.allClose(gpuAdd, cpuAdd)
            let okCompute = CPUReference.allClose(gpuCompute, cpuCompute)
            allPassed = allPassed && okAdd && okCompute
            print("elementwise_add vs CPU:     maxRelDiff=\(relAdd) (allClose)  \(okAdd ? "PASS" : "FAIL")")
            print("elementwise_compute vs CPU: maxRelDiff=\(relCompute) (allClose)  \(okCompute ? "PASS" : "FAIL")")
        }

        if allPassed {
            print("all correctness checks PASSED")
            exit(0)
        } else {
            print("one or more correctness checks FAILED")
            exit(1)
        }
    } catch {
        fail("\(error)")
    }

case "bench":
    do {
        let ctx = try MetalContext()
        print("device: \(ctx.deviceName)")
        let outPath = flagValue("--out") ?? "results/report.json"
        let report: Report
        if quick {
            report = try BenchmarkSuite.run(
                ctx: ctx,
                matmulSizes: [(64, 64, 64), (128, 128, 128)],
                softmaxSizes: [(64, 64), (256, 256)],
                elementwiseCount: 65536,
                repeatSweep: [0, 8, 64],
                warmup: 1,
                iterations: 3
            )
        } else {
            report = try BenchmarkSuite.run(ctx: ctx)
        }
        let url = URL(fileURLWithPath: outPath)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try report.write(to: url)
        print("wrote \(outPath)")
    } catch {
        fail("\(error)")
    }

default:
    printUsage()
    exit(1)
}
