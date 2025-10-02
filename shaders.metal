#include <metal_stdlib>
using namespace metal;

kernel void vector_add(const device float* inA [[ buffer(0) ]],
                       const device float* inB [[ buffer(1) ]],
                       device float* result [[ buffer(2) ]],
                       uint id [[ thread_position_in_grid ]]) {
    result[id] = inA[id] + inB[id];
}

// 计算密集型任务：矩阵乘法
kernel void matrix_multiply(const device float* inA [[ buffer(0) ]],
                            const device float* inB [[ buffer(1) ]],
                            device float* result [[ buffer(2) ]],
                            constant uint& N [[ buffer(3) ]],
                            uint2 gid [[ thread_position_in_grid ]]) {
    uint row = gid.y;
    uint col = gid.x;

    if (row >= N || col >= N) return;

    float sum = 0.0;
    for (uint i = 0; i < N; i++) {
        sum += inA[row * N + i] * inB[i * N + col];
    }
    result[row * N + col] = sum;
}
