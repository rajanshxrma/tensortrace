import Foundation

public struct TimingStats: Codable {
    public let minMs: Double
    public let medianMs: Double
    public let meanMs: Double
    public let iterations: Int

    public init(times: [Double]) {
        precondition(!times.isEmpty, "cannot compute stats over zero samples")
        let sorted = times.sorted()
        self.minMs = sorted.first!
        self.iterations = sorted.count
        if sorted.count % 2 == 0 {
            self.medianMs = (sorted[sorted.count / 2 - 1] + sorted[sorted.count / 2]) / 2
        } else {
            self.medianMs = sorted[sorted.count / 2]
        }
        self.meanMs = sorted.reduce(0, +) / Double(sorted.count)
    }
}

/// Runs `dispatch` `warmup` times (discarded) then `iterations` times,
/// returning the GPU-timestamp duration of each measured run in milliseconds.
public func measureRepeated(warmup: Int, iterations: Int, dispatch: () throws -> DispatchTiming) rethrows -> [Double] {
    for _ in 0..<warmup { _ = try dispatch() }
    var times: [Double] = []
    times.reserveCapacity(iterations)
    for _ in 0..<iterations {
        let t = try dispatch()
        times.append(t.gpuSeconds * 1000.0)
    }
    return times
}
