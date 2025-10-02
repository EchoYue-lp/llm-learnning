use crate::matrix_ops::MetalContext;
use std::collections::HashMap;

/// Feed-Forward Network 配置
#[derive(Debug, Clone)]
pub struct FFNConfig {
    pub d_model: usize,      // 输入/输出维度
    pub d_ff: usize,         // 隐藏层维度（通常是 d_model 的 4 倍）
    pub dropout: f32,        // Dropout 比例
    pub activation: Activation,  // 激活函数类型
}

/// 激活函数类型
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Activation {
    GELU,
    ReLU,
    SiLU,  // Swish
}

impl FFNConfig {
    /// GPT-2 Small 配置
    pub fn gpt2_small() -> Self {
        Self {
            d_model: 768,
            d_ff: 3072,  // 4 * 768
            dropout: 0.1,
            activation: Activation::GELU,
        }
    }

    /// GPT-2 Medium 配置
    pub fn gpt2_medium() -> Self {
        Self {
            d_model: 1024,
            d_ff: 4096,  // 4 * 1024
            dropout: 0.1,
            activation: Activation::GELU,
        }
    }

    /// Mini 配置（测试用）
    pub fn mini() -> Self {
        Self {
            d_model: 128,
            d_ff: 512,  // 4 * 128
            dropout: 0.1,
            activation: Activation::GELU,
        }
    }
}

/// Feed-Forward Network (两层 MLP)
/// FFN(x) = activation(xW₁ + b₁)W₂ + b₂
pub struct FeedForwardNetwork {
    pub config: FFNConfig,

    // 权重矩阵
    pub w1: Vec<Vec<f32>>,  // 第一层: (d_model, d_ff)
    pub w2: Vec<Vec<f32>>,  // 第二层: (d_ff, d_model)

    // 偏置项（可选）
    pub b1: Option<Vec<f32>>,  // (d_ff,)
    pub b2: Option<Vec<f32>>,  // (d_model,)
}

/// FFN 前向传播缓存（用于反向传播）
pub struct FFNCache {
    pub input: Vec<Vec<f32>>,      // 输入
    pub hidden: Vec<Vec<f32>>,     // 第一层输出（激活前）
    pub activated: Vec<Vec<f32>>,  // 激活后
    pub output: Vec<Vec<f32>>,     // 最终输出
}

/// FFN 梯度
pub struct FFNGradients {
    pub w1: Vec<Vec<f32>>,
    pub w2: Vec<Vec<f32>>,
    pub b1: Option<Vec<f32>>,
    pub b2: Option<Vec<f32>>,
}

impl FeedForwardNetwork {
    /// 创建新的 FFN
    pub fn new(config: FFNConfig, use_bias: bool) -> Self {
        let w1 = Self::init_weight(config.d_model, config.d_ff);
        let w2 = Self::init_weight(config.d_ff, config.d_model);

        Self {
            w1,
            w2,
            b1: if use_bias { Some(vec![0.0; config.d_ff]) } else { None },
            b2: if use_bias { Some(vec![0.0; config.d_model]) } else { None },
            config,
        }
    }

    /// 初始化权重（Xavier/Glorot 初始化）
    fn init_weight(in_dim: usize, out_dim: usize) -> Vec<Vec<f32>> {
        let mut rng = SimpleRng::new(456);
        let std = (2.0 / (in_dim + out_dim) as f32).sqrt();

        (0..in_dim)
            .map(|_| {
                (0..out_dim)
                    .map(|_| rng.normal(0.0, std))
                    .collect()
            })
            .collect()
    }

    /// 前向传播
    /// input: (seq_len, d_model)
    /// output: (seq_len, d_model)
    pub fn forward(&self, input: &[Vec<f32>]) -> Vec<Vec<f32>> {
        assert_eq!(input[0].len(), self.config.d_model);

        // 1. 第一层线性变换: hidden = input @ W1 + b1
        let hidden = self.linear(input, &self.w1, &self.b1);

        // 2. 激活函数
        let activated = self.apply_activation(&hidden);

        // 3. 第二层线性变换: output = activated @ W2 + b2
        let output = self.linear(&activated, &self.w2, &self.b2);

        output
    }

    /// 带缓存的前向传播（用于训练）
    pub fn forward_with_cache(&self, input: &[Vec<f32>]) -> (Vec<Vec<f32>>, FFNCache) {
        assert_eq!(input[0].len(), self.config.d_model);

        let hidden = self.linear(input, &self.w1, &self.b1);
        let activated = self.apply_activation(&hidden);
        let output = self.linear(&activated, &self.w2, &self.b2);

        let cache = FFNCache {
            input: input.to_vec(),
            hidden: hidden,
            activated: activated.clone(),
            output: output.clone(),
        };

        (output, cache)
    }

    /// 反向传播
    /// grad_output: 来自上层的梯度 (seq_len, d_model)
    /// cache: 前向传播缓存
    /// 返回: (grad_input, gradients)
    pub fn backward(
        &self,
        grad_output: &[Vec<f32>],
        cache: &FFNCache,
    ) -> (Vec<Vec<f32>>, FFNGradients) {

        // 1. 反向传播通过第二层线性变换
        // grad_activated = grad_output @ W2^T
        let grad_activated = self.linear_backward_input(grad_output, &self.w2);

        // grad_w2 = activated^T @ grad_output
        let grad_w2 = self.compute_weight_gradient(&cache.activated, grad_output);

        // grad_b2
        let grad_b2 = if self.b2.is_some() {
            Some(self.compute_bias_gradient(grad_output))
        } else {
            None
        };

        // 2. 反向传播通过激活函数
        let grad_hidden = self.activation_backward(&grad_activated, &cache.hidden, &cache.activated);

        // 3. 反向传播通过第一层线性变换
        // grad_input = grad_hidden @ W1^T
        let grad_input = self.linear_backward_input(&grad_hidden, &self.w1);

        // grad_w1 = input^T @ grad_hidden
        let grad_w1 = self.compute_weight_gradient(&cache.input, &grad_hidden);

        // grad_b1
        let grad_b1 = if self.b1.is_some() {
            Some(self.compute_bias_gradient(&grad_hidden))
        } else {
            None
        };

        let gradients = FFNGradients {
            w1: grad_w1,
            w2: grad_w2,
            b1: grad_b1,
            b2: grad_b2,
        };

        (grad_input, gradients)
    }

    /// 线性层反向传播 - 计算输入梯度
    /// grad_output: (seq_len, out_dim)
    /// weight: (in_dim, out_dim)
    /// 返回: grad_input (seq_len, in_dim)
    fn linear_backward_input(
        &self,
        grad_output: &[Vec<f32>],
        weight: &[Vec<f32>],
    ) -> Vec<Vec<f32>> {
        let seq_len = grad_output.len();
        let out_dim = grad_output[0].len();
        let in_dim = weight.len();

        let mut grad_input = vec![vec![0.0; in_dim]; seq_len];

        // grad_input = grad_output @ W^T
        // grad_input[i][j] = sum_k grad_output[i][k] * weight[j][k]
        for i in 0..seq_len {
            for j in 0..in_dim {
                let mut sum = 0.0;
                for k in 0..out_dim {
                    sum += grad_output[i][k] * weight[j][k];
                }
                grad_input[i][j] = sum;
            }
        }

        grad_input
    }

    /// 计算权重梯度: grad_w = input^T @ grad_output
    fn compute_weight_gradient(
        &self,
        input: &[Vec<f32>],
        grad_output: &[Vec<f32>],
    ) -> Vec<Vec<f32>> {
        let seq_len = input.len();
        let in_dim = input[0].len();
        let out_dim = grad_output[0].len();

        let mut grad_w = vec![vec![0.0; out_dim]; in_dim];

        for i in 0..in_dim {
            for j in 0..out_dim {
                let mut sum = 0.0;
                for t in 0..seq_len {
                    sum += input[t][i] * grad_output[t][j];
                }
                grad_w[i][j] = sum;
            }
        }

        grad_w
    }

    /// 计算偏置梯度: grad_b = sum(grad_output, axis=0)
    fn compute_bias_gradient(&self, grad_output: &[Vec<f32>]) -> Vec<f32> {
        let seq_len = grad_output.len();
        let out_dim = grad_output[0].len();

        let mut grad_b = vec![0.0; out_dim];

        for t in 0..seq_len {
            for j in 0..out_dim {
                grad_b[j] += grad_output[t][j];
            }
        }

        grad_b
    }

    /// 激活函数反向传播
    fn activation_backward(
        &self,
        grad_output: &[Vec<f32>],
        hidden: &[Vec<f32>],
        _activated: &[Vec<f32>],
    ) -> Vec<Vec<f32>> {
        match self.config.activation {
            Activation::GELU => {
                grad_output.iter().zip(hidden.iter())
                    .map(|(grad_row, h_row)| {
                        grad_row.iter().zip(h_row.iter())
                            .map(|(&g, &h)| g * gelu_derivative(h))
                            .collect()
                    })
                    .collect()
            }
            Activation::ReLU => {
                grad_output.iter().zip(hidden.iter())
                    .map(|(grad_row, h_row)| {
                        grad_row.iter().zip(h_row.iter())
                            .map(|(&g, &h)| if h > 0.0 { g } else { 0.0 })
                            .collect()
                    })
                    .collect()
            }
            Activation::SiLU => {
                grad_output.iter().zip(hidden.iter())
                    .map(|(grad_row, h_row)| {
                        grad_row.iter().zip(h_row.iter())
                            .map(|(&g, &h)| g * silu_derivative(h))
                            .collect()
                    })
                    .collect()
            }
        }
    }

    /// 线性变换: Y = XW + b
    /// X: (seq_len, in_dim)
    /// W: (in_dim, out_dim)
    /// Y: (seq_len, out_dim)
    fn linear(
        &self,
        input: &[Vec<f32>],
        weight: &[Vec<f32>],
        bias: &Option<Vec<f32>>,
    ) -> Vec<Vec<f32>> {
        let seq_len = input.len();
        let in_dim = input[0].len();
        let out_dim = weight[0].len();

        assert_eq!(weight.len(), in_dim);

        let mut output = vec![vec![0.0; out_dim]; seq_len];

        for i in 0..seq_len {
            for j in 0..out_dim {
                let mut sum = 0.0;
                for k in 0..in_dim {
                    sum += input[i][k] * weight[k][j];
                }
                if let Some(b) = bias {
                    sum += b[j];
                }
                output[i][j] = sum;
            }
        }

        output
    }

    /// 应用激活函数
    fn apply_activation(&self, input: &[Vec<f32>]) -> Vec<Vec<f32>> {
        match self.config.activation {
            Activation::GELU => input.iter()
                .map(|row| row.iter().map(|&x| gelu(x)).collect())
                .collect(),
            Activation::ReLU => input.iter()
                .map(|row| row.iter().map(|&x| relu(x)).collect())
                .collect(),
            Activation::SiLU => input.iter()
                .map(|row| row.iter().map(|&x| silu(x)).collect())
                .collect(),
        }
    }

    /// 扁平化权重
    pub fn flatten_weights(&self) -> HashMap<String, Vec<f32>> {
        let mut weights = HashMap::new();

        weights.insert("w1".to_string(), flatten_2d(&self.w1));
        weights.insert("w2".to_string(), flatten_2d(&self.w2));

        if let Some(b) = &self.b1 {
            weights.insert("b1".to_string(), b.clone());
        }
        if let Some(b) = &self.b2 {
            weights.insert("b2".to_string(), b.clone());
        }

        weights
    }

    /// 加载权重
    pub fn load_weights(&mut self, weights: HashMap<String, Vec<f32>>) {
        if let Some(w1) = weights.get("w1") {
            self.w1 = unflatten_2d(w1, self.config.d_model, self.config.d_ff);
        }
        if let Some(w2) = weights.get("w2") {
            self.w2 = unflatten_2d(w2, self.config.d_ff, self.config.d_model);
        }
        if let Some(b1) = weights.get("b1") {
            self.b1 = Some(b1.clone());
        }
        if let Some(b2) = weights.get("b2") {
            self.b2 = Some(b2.clone());
        }
    }
}

// ==================== GPU 加速版本 ====================

impl FeedForwardNetwork {
    /// GPU 加速的前向传播
    pub fn forward_gpu(&self, ctx: &MetalContext, input: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let seq_len = input.len();
        let d_model = self.config.d_model;
        let d_ff = self.config.d_ff;

        // 1. 第一层线性变换（GPU matmul）
        let input_flat = flatten_2d(input);
        let w1_flat = flatten_2d(&self.w1);
        let mut hidden_flat = crate::matrix_ops::matmul(
            ctx,
            &input_flat,
            &w1_flat,
            seq_len,
            d_model,
            d_ff
        );

        // 添加 bias（如果有）
        if let Some(b1) = &self.b1 {
            for i in 0..seq_len {
                for j in 0..d_ff {
                    hidden_flat[i * d_ff + j] += b1[j];
                }
            }
        }

        // 2. 激活函数（使用 GPU）
        let activated_flat = match self.config.activation {
            Activation::GELU => crate::matrix_ops::gelu(ctx, &hidden_flat),
            Activation::ReLU => crate::matrix_ops::relu(ctx, &hidden_flat),
            Activation::SiLU => {
                // SiLU = x * sigmoid(x)
                // 暂时用 CPU 实现
                hidden_flat.iter().map(|&x| silu(x)).collect()
            }
        };

        // 3. 第二层线性变换（GPU matmul）
        let w2_flat = flatten_2d(&self.w2);
        let mut output_flat = crate::matrix_ops::matmul(
            ctx,
            &activated_flat,
            &w2_flat,
            seq_len,
            d_ff,
            d_model
        );

        // 添加 bias（如果有）
        if let Some(b2) = &self.b2 {
            for i in 0..seq_len {
                for j in 0..d_model {
                    output_flat[i * d_model + j] += b2[j];
                }
            }
        }

        unflatten_2d(&output_flat, seq_len, d_model)
    }
}

// ==================== 激活函数 ====================

/// GELU 激活函数
/// GELU(x) ≈ 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x³)))
fn gelu(x: f32) -> f32 {
    let x3 = x * x * x;
    let inner = 0.7978845608f32 * (x + 0.044715f32 * x3);
    0.5 * x * (1.0 + inner.tanh())
}

/// GELU 导数
fn gelu_derivative(x: f32) -> f32 {
    let x3 = x * x * x;
    let inner = 0.7978845608f32 * (x + 0.044715f32 * x3);
    let tanh_inner = inner.tanh();
    let sech2 = 1.0 - tanh_inner * tanh_inner;

    0.5 * (1.0 + tanh_inner) + 0.5 * x * sech2 * 0.7978845608f32 * (1.0 + 3.0 * 0.044715f32 * x * x)
}

/// ReLU 激活函数
fn relu(x: f32) -> f32 {
    x.max(0.0)
}

/// SiLU / Swish 激活函数
/// SiLU(x) = x * sigmoid(x)
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// SiLU 导数
fn silu_derivative(x: f32) -> f32 {
    let sigmoid = 1.0 / (1.0 + (-x).exp());
    sigmoid * (1.0 + x * (1.0 - sigmoid))
}

// ==================== 工具函数 ====================

/// 简单的随机数生成器
struct SimpleRng {
    state: u64,
}

impl SimpleRng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_mul(6364136223846793005).wrapping_add(1);
        self.state
    }

    fn uniform(&mut self) -> f32 {
        (self.next() >> 32) as f32 / u32::MAX as f32
    }

    fn normal(&mut self, mean: f32, std: f32) -> f32 {
        let u1 = self.uniform();
        let u2 = self.uniform();
        let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
        mean + std * z
    }
}

/// 扁平化 2D 向量
fn flatten_2d(matrix: &[Vec<f32>]) -> Vec<f32> {
    matrix.iter().flat_map(|row| row.iter().copied()).collect()
}

/// 反扁平化 2D 向量
fn unflatten_2d(flat: &[f32], rows: usize, cols: usize) -> Vec<Vec<f32>> {
    flat.chunks(cols)
        .take(rows)
        .map(|chunk| chunk.to_vec())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ffn_config() {
        let config = FFNConfig::mini();
        assert_eq!(config.d_model, 128);
        assert_eq!(config.d_ff, 512);
        assert_eq!(config.d_ff, config.d_model * 4);
    }

    #[test]
    fn test_ffn_creation() {
        let config = FFNConfig::mini();
        let ffn = FeedForwardNetwork::new(config.clone(), true);

        assert_eq!(ffn.w1.len(), config.d_model);
        assert_eq!(ffn.w1[0].len(), config.d_ff);
        assert_eq!(ffn.w2.len(), config.d_ff);
        assert_eq!(ffn.w2[0].len(), config.d_model);
        assert!(ffn.b1.is_some());
    }

    #[test]
    fn test_ffn_forward() {
        let config = FFNConfig::mini();
        let ffn = FeedForwardNetwork::new(config.clone(), false);

        let seq_len = 4;
        let input = vec![vec![0.1; config.d_model]; seq_len];

        let output = ffn.forward(&input);

        assert_eq!(output.len(), seq_len);
        assert_eq!(output[0].len(), config.d_model);
    }

    #[test]
    fn test_gelu_activation() {
        assert!((gelu(0.0) - 0.0).abs() < 1e-6);
        assert!(gelu(1.0) > 0.8);
        assert!(gelu(-1.0) < 0.0);
    }
}
