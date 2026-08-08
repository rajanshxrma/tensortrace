#include <metal_stdlib>
using namespace metal;

// Naive row-wise softmax: one thread handles one entire row, serially.
// Simple, but leaves almost all GPU lanes idle whenever rows < thread count,
// and even when rows is large each thread does a fully serial O(cols) sweep
// with no cooperation / shared-memory reuse.
kernel void softmax_naive(constant float* input [[buffer(0)]],
                           device float* output [[buffer(1)]],
                           constant uint& rows [[buffer(2)]],
                           constant uint& cols [[buffer(3)]],
                           uint gid [[thread_position_in_grid]])
{
    if (gid >= rows) return;
    uint base = gid * cols;

    float maxVal = -INFINITY;
    for (uint i = 0; i < cols; i++) {
        maxVal = max(maxVal, input[base + i]);
    }

    float sum = 0.0f;
    for (uint i = 0; i < cols; i++) {
        sum += exp(input[base + i] - maxVal);
    }

    for (uint i = 0; i < cols; i++) {
        output[base + i] = exp(input[base + i] - maxVal) / sum;
    }
}

// Parallel row-wise softmax: one threadgroup per row. Threads cooperatively
// strided-load the row, then do a tree reduction in threadgroup memory for
// both the max pass and the sum pass. BLOCK_SIZE is a function constant that
// must equal the dispatched threadgroup width (and be a power of two).
constant uint BLOCK_SIZE [[function_constant(0)]];

kernel void softmax_parallel(constant float* input [[buffer(0)]],
                              device float* output [[buffer(1)]],
                              constant uint& rows [[buffer(2)]],
                              constant uint& cols [[buffer(3)]],
                              uint row [[threadgroup_position_in_grid]],
                              uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float shared[1024];

    if (row >= rows) return;
    uint base = row * cols;

    float localMax = -INFINITY;
    for (uint i = tid; i < cols; i += BLOCK_SIZE) {
        localMax = max(localMax, input[base + i]);
    }
    shared[tid] = localMax;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] = max(shared[tid], shared[tid + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float rowMax = shared[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float localSum = 0.0f;
    for (uint i = tid; i < cols; i += BLOCK_SIZE) {
        localSum += exp(input[base + i] - rowMax);
    }
    shared[tid] = localSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float rowSum = shared[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < cols; i += BLOCK_SIZE) {
        output[base + i] = exp(input[base + i] - rowMax) / rowSum;
    }
}
