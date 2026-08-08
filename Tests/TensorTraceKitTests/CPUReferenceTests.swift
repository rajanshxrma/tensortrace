import XCTest
@testable import TensorTraceKit

/// Layer 1 (unit): pure-CPU tests that don't touch a GPU at all. These run
/// on every platform/CI runner unconditionally -- they check the reference
/// implementations themselves are correct against hand-computable cases,
/// since the GPU-vs-CPU comparisons below are only as good as this
/// reference being right.
final class CPUReferenceTests: XCTestCase {

    func testMatmulIdentity() {
        // A * I = A
        let A: [Float] = [1, 2, 3, 4, 5, 6] // 2x3
        let I: [Float] = [1, 0, 0, 0, 1, 0, 0, 0, 1] // 3x3 identity
        let C = CPUReference.matmul(A, I, M: 2, N: 3, K: 3)
        XCTAssertEqual(C, A)
    }

    func testMatmulKnownValues() {
        // [[1,2],[3,4]] * [[5,6],[7,8]] = [[19,22],[43,50]]
        let A: [Float] = [1, 2, 3, 4]
        let B: [Float] = [5, 6, 7, 8]
        let C = CPUReference.matmul(A, B, M: 2, N: 2, K: 2)
        XCTAssertEqual(C, [19, 22, 43, 50])
    }

    func testSoftmaxSumsToOne() {
        let input: [Float] = [1, 2, 3, 4, -1, 0, 1, 100]
        let out = CPUReference.softmax(input, rows: 2, cols: 4)
        let row0Sum = out[0..<4].reduce(0, +)
        let row1Sum = out[4..<8].reduce(0, +)
        XCTAssertEqual(row0Sum, 1.0, accuracy: 1e-5)
        XCTAssertEqual(row1Sum, 1.0, accuracy: 1e-5)
    }

    func testSoftmaxKnownValues() {
        // softmax([0,0]) = [0.5, 0.5]
        let out = CPUReference.softmax([0, 0], rows: 1, cols: 2)
        XCTAssertEqual(out[0], 0.5, accuracy: 1e-6)
        XCTAssertEqual(out[1], 0.5, accuracy: 1e-6)
    }

    func testSoftmaxIsShiftInvariant() {
        // softmax(x) == softmax(x + c) for any constant c -- this is the
        // whole reason the max-subtraction trick is numerically valid.
        let a = CPUReference.softmax([1, 2, 3], rows: 1, cols: 3)
        let b = CPUReference.softmax([1001, 1002, 1003], rows: 1, cols: 3)
        for i in 0..<3 {
            XCTAssertEqual(a[i], b[i], accuracy: 1e-5)
        }
    }

    func testElementwiseAdd() {
        let out = CPUReference.elementwiseAdd([1, 2, 3], [10, 20, 30])
        XCTAssertEqual(out, [11, 22, 33])
    }

    func testAllCloseAcceptsSmallNoise() {
        let a: [Float] = [1.0, 2.0, 0.0001]
        let b: [Float] = [1.0009, 2.0009, 0.0002]
        XCTAssertTrue(CPUReference.allClose(a, b, atol: 1e-3, rtol: 1e-2))
    }

    func testAllCloseRejectsRealDifference() {
        let a: [Float] = [1.0, 2.0, 3.0]
        let b: [Float] = [1.0, 2.0, 3.5]
        XCTAssertFalse(CPUReference.allClose(a, b, atol: 1e-3, rtol: 1e-2))
    }

    func testStatsComputesMedianAndMin() {
        let stats = TimingStats(times: [5, 1, 3, 2, 4])
        XCTAssertEqual(stats.minMs, 1)
        XCTAssertEqual(stats.medianMs, 3)
        XCTAssertEqual(stats.meanMs, 3)
        XCTAssertEqual(stats.iterations, 5)
    }
}
