#include <metal_stdlib>
using namespace metal;

// Naive matmul: one thread per output element, no data reuse across threads.
// C = A (MxK) * B (KxN), row-major.
kernel void matmul_naive(constant float* A [[buffer(0)]],
                          constant float* B [[buffer(1)]],
                          device float* C [[buffer(2)]],
                          constant uint& M [[buffer(3)]],
                          constant uint& N [[buffer(4)]],
                          constant uint& K [[buffer(5)]],
                          uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= N || gid.y >= M) return;
    float sum = 0.0f;
    for (uint k = 0; k < K; k++) {
        sum += A[gid.y * K + k] * B[k * N + gid.x];
    }
    C[gid.y * N + gid.x] = sum;
}

// Tiled matmul: threads in a threadgroup cooperatively stage TILE_SIZE x TILE_SIZE
// blocks of A and B into threadgroup memory and reuse each loaded element
// TILE_SIZE times, cutting global-memory traffic vs. the naive kernel.
// TILE_SIZE is a function constant so we can sweep it without recompiling
// the Swift harness (specialized at MTLLibrary.makeFunction time).
constant uint TILE_SIZE [[function_constant(0)]];

kernel void matmul_tiled(constant float* A [[buffer(0)]],
                          constant float* B [[buffer(1)]],
                          device float* C [[buffer(2)]],
                          constant uint& M [[buffer(3)]],
                          constant uint& N [[buffer(4)]],
                          constant uint& K [[buffer(5)]],
                          uint2 gid [[thread_position_in_grid]],
                          uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup float As[32][32];
    threadgroup float Bs[32][32];

    uint row = gid.y;
    uint col = gid.x;
    float sum = 0.0f;

    uint numTiles = (K + TILE_SIZE - 1) / TILE_SIZE;
    for (uint t = 0; t < numTiles; t++) {
        uint aCol = t * TILE_SIZE + tid.x;
        uint bRow = t * TILE_SIZE + tid.y;

        As[tid.y][tid.x] = (row < M && aCol < K) ? A[row * K + aCol] : 0.0f;
        Bs[tid.y][tid.x] = (bRow < K && col < N) ? B[bRow * N + col] : 0.0f;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 0; k < TILE_SIZE; k++) {
            sum += As[tid.y][k] * Bs[k][tid.x];
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}
