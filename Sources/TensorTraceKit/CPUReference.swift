import Foundation

/// Plain-Swift reference implementations used to check GPU kernel
/// correctness. Deliberately independent of the Metal code paths (no shared
/// helper functions) so a bug can't cancel itself out on both sides.
public enum CPUReference {

    public static func matmul(_ A: [Float], _ B: [Float], M: Int, N: Int, K: Int) -> [Float] {
        var C = [Float](repeating: 0, count: M * N)
        for row in 0..<M {
            for col in 0..<N {
                var sum: Float = 0
                for k in 0..<K {
                    sum += A[row * K + k] * B[k * N + col]
                }
                C[row * N + col] = sum
            }
        }
        return C
    }

    public static func softmax(_ input: [Float], rows: Int, cols: Int) -> [Float] {
        var output = [Float](repeating: 0, count: rows * cols)
        for r in 0..<rows {
            let base = r * cols
            var maxVal: Float = -.infinity
            for c in 0..<cols { maxVal = max(maxVal, input[base + c]) }
            var sum: Float = 0
            for c in 0..<cols { sum += expf(input[base + c] - maxVal) }
            for c in 0..<cols { output[base + c] = expf(input[base + c] - maxVal) / sum }
        }
        return output
    }

    public static func elementwiseAdd(_ A: [Float], _ B: [Float]) -> [Float] {
        var C = [Float](repeating: 0, count: A.count)
        for i in 0..<A.count { C[i] = A[i] + B[i] }
        return C
    }

    public static func elementwiseCompute(_ A: [Float], repeatCount: Int) -> [Float] {
        var C = [Float](repeating: 0, count: A.count)
        for i in 0..<A.count {
            var x = A[i]
            for _ in 0..<repeatCount {
                x = sinf(x) * cosf(x) + expf(x * 0.001)
            }
            C[i] = x
        }
        return C
    }

    public static func maxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
        precondition(a.count == b.count, "size mismatch: \(a.count) vs \(b.count)")
        var worst: Float = 0
        for i in 0..<a.count {
            worst = max(worst, abs(a[i] - b[i]))
        }
        return worst
    }

    public static func maxRelDiff(_ a: [Float], _ b: [Float], epsilon: Float = 1e-6) -> Float {
        precondition(a.count == b.count, "size mismatch: \(a.count) vs \(b.count)")
        var worst: Float = 0
        for i in 0..<a.count {
            let denom = max(abs(a[i]), abs(b[i]), epsilon)
            worst = max(worst, abs(a[i] - b[i]) / denom)
        }
        return worst
    }

    /// numpy.allclose-style check: |a-b| <= atol + rtol*|reference|. This is
    /// the metric that actually decides pass/fail for kernel correctness.
    /// Plain relative error (maxRelDiff above) is reported for diagnostics
    /// only -- it blows up on dot-product outputs that legitimately land
    /// near zero from signed cancellation (e.g. matmul over signed random
    /// inputs), which is not a correctness bug, just a tiny denominator.
    public static func allClose(_ a: [Float], _ reference: [Float], atol: Float = 1e-3, rtol: Float = 1e-2) -> Bool {
        precondition(a.count == reference.count, "size mismatch: \(a.count) vs \(reference.count)")
        for i in 0..<a.count {
            if abs(a[i] - reference[i]) > atol + rtol * abs(reference[i]) {
                return false
            }
        }
        return true
    }
}
