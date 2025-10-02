#include <metal_stdlib>
using namespace metal;

// ==================== 基础矩阵运算 ====================

// 1. 矩阵加法: C = A + B
kernel void matrix_add(const device float* A [[ buffer(0) ]],
                       const device float* B [[ buffer(1) ]],
                       device float* C [[ buffer(2) ]],
                       uint id [[ thread_position_in_grid ]]) {
    C[id] = A[id] + B[id];
}

// 2. 矩阵减法: C = A - B
kernel void matrix_sub(const device float* A [[ buffer(0) ]],
                       const device float* B [[ buffer(1) ]],
                       device float* C [[ buffer(2) ]],
                       uint id [[ thread_position_in_grid ]]) {
    C[id] = A[id] - B[id];
}

// 3. Element-wise 乘法: C = A * B
kernel void matrix_mul_elementwise(const device float* A [[ buffer(0) ]],
                                   const device float* B [[ buffer(1) ]],
                                   device float* C [[ buffer(2) ]],
                                   uint id [[ thread_position_in_grid ]]) {
    C[id] = A[id] * B[id];
}

// 4. 标量乘法: C = A * scalar
kernel void matrix_scale(const device float* A [[ buffer(0) ]],
                         device float* C [[ buffer(1) ]],
                         constant float& scalar [[ buffer(2) ]],
                         uint id [[ thread_position_in_grid ]]) {
    C[id] = A[id] * scalar;
}

// 5. 矩阵乘法: C = A @ B (M x K) @ (K x N) = (M x N)
kernel void matmul(const device float* A [[ buffer(0) ]],
                   const device float* B [[ buffer(1) ]],
                   device float* C [[ buffer(2) ]],
                   constant uint& M [[ buffer(3) ]],
                   constant uint& K [[ buffer(4) ]],
                   constant uint& N [[ buffer(5) ]],
                   uint2 gid [[ thread_position_in_grid ]]) {
    uint row = gid.y;
    uint col = gid.x;

    if (row >= M || col >= N) return;

    float sum = 0.0;
    for (uint i = 0; i < K; i++) {
        sum += A[row * K + i] * B[i * N + col];
    }
    C[row * N + col] = sum;
}

// 6. 矩阵转置: B = A^T
kernel void matrix_transpose(const device float* A [[ buffer(0) ]],
                             device float* B [[ buffer(1) ]],
                             constant uint& rows [[ buffer(2) ]],
                             constant uint& cols [[ buffer(3) ]],
                             uint2 gid [[ thread_position_in_grid ]]) {
    uint row = gid.y;
    uint col = gid.x;

    if (row >= rows || col >= cols) return;

    B[col * rows + row] = A[row * cols + col];
}

// ==================== 激活函数 ====================

// 7. ReLU
kernel void relu(const device float* input [[ buffer(0) ]],
                 device float* output [[ buffer(1) ]],
                 uint id [[ thread_position_in_grid ]]) {
    output[id] = max(0.0f, input[id]);
}

// 8. GELU (近似版本)
kernel void gelu(const device float* input [[ buffer(0) ]],
                 device float* output [[ buffer(1) ]],
                 uint id [[ thread_position_in_grid ]]) {
    float x = input[id];
    // GELU(x) ≈ 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x³)))
    float x3 = x * x * x;
    float inner = 0.7978845608f * (x + 0.044715f * x3);
    output[id] = 0.5f * x * (1.0f + tanh(inner));
}

// 9. Sigmoid
kernel void sigmoid(const device float* input [[ buffer(0) ]],
                    device float* output [[ buffer(1) ]],
                    uint id [[ thread_position_in_grid ]]) {
    output[id] = 1.0f / (1.0f + exp(-input[id]));
}

// 10. Tanh
kernel void tanh_activation(const device float* input [[ buffer(0) ]],
                            device float* output [[ buffer(1) ]],
                            uint id [[ thread_position_in_grid ]]) {
    output[id] = tanh(input[id]);
}

// ==================== Softmax ====================

// 11. Softmax (每行独立计算)
// Step 1: 找到每行的最大值 (数值稳定性)
kernel void softmax_max(const device float* input [[ buffer(0) ]],
                        device float* max_vals [[ buffer(1) ]],
                        constant uint& cols [[ buffer(2) ]],
                        uint row [[ thread_position_in_grid ]]) {
    float max_val = -INFINITY;
    uint offset = row * cols;
    for (uint i = 0; i < cols; i++) {
        max_val = max(max_val, input[offset + i]);
    }
    max_vals[row] = max_val;
}

// Step 2: 计算 exp(x - max) 和 sum
kernel void softmax_exp_sum(const device float* input [[ buffer(0) ]],
                            const device float* max_vals [[ buffer(1) ]],
                            device float* output [[ buffer(2) ]],
                            device float* sum_vals [[ buffer(3) ]],
                            constant uint& cols [[ buffer(4) ]],
                            uint row [[ thread_position_in_grid ]]) {
    float max_val = max_vals[row];
    float sum = 0.0;
    uint offset = row * cols;

    for (uint i = 0; i < cols; i++) {
        float exp_val = exp(input[offset + i] - max_val);
        output[offset + i] = exp_val;
        sum += exp_val;
    }
    sum_vals[row] = sum;
}

// Step 3: 归一化
kernel void softmax_normalize(device float* data [[ buffer(0) ]],
                              const device float* sum_vals [[ buffer(1) ]],
                              constant uint& cols [[ buffer(2) ]],
                              uint row [[ thread_position_in_grid ]]) {
    float sum = sum_vals[row];
    uint offset = row * cols;
    for (uint i = 0; i < cols; i++) {
        data[offset + i] /= sum;
    }
}

// ==================== Layer Normalization ====================

// 12. Layer Norm Step 1: 计算均值和方差
kernel void layernorm_stats(const device float* input [[ buffer(0) ]],
                            device float* mean [[ buffer(1) ]],
                            device float* variance [[ buffer(2) ]],
                            constant uint& hidden_size [[ buffer(3) ]],
                            uint batch_idx [[ thread_position_in_grid ]]) {
    uint offset = batch_idx * hidden_size;

    // 计算均值
    float sum = 0.0;
    for (uint i = 0; i < hidden_size; i++) {
        sum += input[offset + i];
    }
    float m = sum / hidden_size;
    mean[batch_idx] = m;

    // 计算方差
    float var_sum = 0.0;
    for (uint i = 0; i < hidden_size; i++) {
        float diff = input[offset + i] - m;
        var_sum += diff * diff;
    }
    variance[batch_idx] = var_sum / hidden_size;
}

// Step 2: 归一化并应用 gamma 和 beta
kernel void layernorm_normalize(const device float* input [[ buffer(0) ]],
                                device float* output [[ buffer(1) ]],
                                const device float* mean [[ buffer(2) ]],
                                const device float* variance [[ buffer(3) ]],
                                const device float* gamma [[ buffer(4) ]],
                                const device float* beta [[ buffer(5) ]],
                                constant uint& hidden_size [[ buffer(6) ]],
                                constant float& epsilon [[ buffer(7) ]],
                                uint2 gid [[ thread_position_in_grid ]]) {
    uint batch_idx = gid.y;
    uint feature_idx = gid.x;

    if (feature_idx >= hidden_size) return;

    uint idx = batch_idx * hidden_size + feature_idx;
    float m = mean[batch_idx];
    float v = variance[batch_idx];

    float normalized = (input[idx] - m) / sqrt(v + epsilon);
    output[idx] = gamma[feature_idx] * normalized + beta[feature_idx];
}

// ==================== 其他实用操作 ====================

// 13. 填充常量
kernel void fill_constant(device float* data [[ buffer(0) ]],
                          constant float& value [[ buffer(1) ]],
                          uint id [[ thread_position_in_grid ]]) {
    data[id] = value;
}

// 14. 复制数据
kernel void copy(const device float* src [[ buffer(0) ]],
                 device float* dst [[ buffer(1) ]],
                 uint id [[ thread_position_in_grid ]]) {
    dst[id] = src[id];
}

// 15. Masked Fill (用于注意力掩码)
kernel void masked_fill(device float* data [[ buffer(0) ]],
                        const device bool* mask [[ buffer(1) ]],
                        constant float& fill_value [[ buffer(2) ]],
                        uint id [[ thread_position_in_grid ]]) {
    if (mask[id]) {
        data[id] = fill_value;
    }
}