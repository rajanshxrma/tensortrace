#include <metal_stdlib>
using namespace metal;

// Memory-bound: 2 reads + 1 write per element, ~0 arithmetic. This kernel's
// runtime should be dominated by DRAM/LLC bandwidth, not ALU throughput.
kernel void elementwise_add(constant float* A [[buffer(0)]],
                             constant float* B [[buffer(1)]],
                             device float* C [[buffer(2)]],
                             uint gid [[thread_position_in_grid]])
{
    C[gid] = A[gid] + B[gid];
}

// Compute-bound: 1 read + 1 write per element, but REPEAT chained
// transcendental ops in between. REPEAT is a function constant so the
// harness can sweep arithmetic intensity at fixed data size and find where
// the kernel crosses from memory-bound to compute-bound.
constant uint REPEAT [[function_constant(0)]];

kernel void elementwise_compute(constant float* A [[buffer(0)]],
                                 device float* C [[buffer(1)]],
                                 uint gid [[thread_position_in_grid]])
{
    float x = A[gid];
    for (uint i = 0; i < REPEAT; i++) {
        x = fast::sin(x) * fast::cos(x) + fast::exp(x * 0.001f);
    }
    C[gid] = x;
}
