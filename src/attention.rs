use crate::matrix_ops::MetalContext;
use std::collections::HashMap;

/// Attention 配置
#[derive(Debug, Clone)]
pub struct AttentionConfig {
    pub n_heads: usize,      // 注意力头数
    pub d_model: usize,      // 模型维度
    pub d_k: usize,          // Key/Query 维度 (通常 = d_model / n_heads)
    pub d_v: usize,          // Value 维度 (通常 = d_model / n_heads)
    pub dropout: f32,        // Dropout 比例
    pub causal: bool,        // 是否使用因果遮罩（GPT 风格）
}

impl AttentionConfig {
    /// GPT-2 Small 配置
    pub fn gpt2_small() -> Self {
        Self {
            n_heads: 12,
            d_model: 768,
            d_k: 64,  // 768 / 12
            d_v: 64,
            dropout: 0.1,
            causal: true,
        }
    }

    /// GPT-2 Medium 配置
    pub fn gpt2_medium() -> Self {
        Self {
            n_heads: 16,
            d_model: 1024,
            d_k: 64,  // 1024 / 16
            d_v: 64,
            dropout: 0.1,
            causal: true,
        }
    }

    /// Mini 配置（测试用）
    pub fn mini() -> Self {
        Self {
            n_heads: 4,
            d_model: 128,
            d_k: 32,  // 128 / 4
            d_v: 32,
            dropout: 0.1,
            causal: true,
        }
    }

    /// 验证配置
    pub fn validate(&self) -> Result<(), String> {
        if self.d_model != self.n_heads * self.d_k {
            return Err(format!(
                "d_model ({}) must equal n_heads ({}) * d_k ({})",
                self.d_model, self.n_heads, self.d_k
            ));
        }
        Ok(())
    }
}

/// Multi-Head Self-Attention
pub struct MultiHeadAttention {
    pub config: AttentionConfig,

    // 权重矩阵
    pub w_q: Vec<Vec<f32>>,  // Query 投影: (d_model, d_model)
    pub w_k: Vec<Vec<f32>>,  // Key 投影: (d_model, d_model)
    pub w_v: Vec<Vec<f32>>,  // Value 投影: (d_model, d_model)
    pub w_o: Vec<Vec<f32>>,  // Output 投影: (d_model, d_model)

    // 偏置项（可选，GPT-2 使用）
    pub b_q: Option<Vec<f32>>,
    pub b_k: Option<Vec<f32>>,
    pub b_v: Option<Vec<f32>>,
    pub b_o: Option<Vec<f32>>,
}

/// Attention 前向传播缓存
pub struct AttentionCache {
    pub input: Vec<Vec<f32>>,
    pub q: Vec<Vec<f32>>,
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    pub q_heads: Vec<Vec<Vec<f32>>>,
    pub k_heads: Vec<Vec<Vec<f32>>>,
    pub v_heads: Vec<Vec<Vec<f32>>>,
    pub attention_scores: Vec<Vec<Vec<f32>>>,  // n_heads × (seq_len, seq_len)
    pub attention_probs: Vec<Vec<Vec<f32>>>,   // n_heads × (seq_len, seq_len)
    pub attention_outputs: Vec<Vec<Vec<f32>>>, // n_heads × (seq_len, d_v)
    pub concat: Vec<Vec<f32>>,
    pub output: Vec<Vec<f32>>,
}

/// Attention 梯度
pub struct AttentionGradients {
    pub w_q: Vec<Vec<f32>>,
    pub w_k: Vec<Vec<f32>>,
    pub w_v: Vec<Vec<f32>>,
    pub w_o: Vec<Vec<f32>>,
    pub b_q: Option<Vec<f32>>,
    pub b_k: Option<Vec<f32>>,
    pub b_v: Option<Vec<f32>>,
    pub b_o: Option<Vec<f32>>,
}

impl MultiHeadAttention {
    /// 创建新的 Multi-Head Attention
    pub fn new(config: AttentionConfig, use_bias: bool) -> Self {
        config.validate().expect("Invalid attention config");

        let d_model = config.d_model;

        Self {
            w_q: Self::init_weight(d_model, d_model),
            w_k: Self::init_weight(d_model, d_model),
            w_v: Self::init_weight(d_model, d_model),
            w_o: Self::init_weight(d_model, d_model),
            b_q: if use_bias { Some(vec![0.0; d_model]) } else { None },
            b_k: if use_bias { Some(vec![0.0; d_model]) } else { None },
            b_v: if use_bias { Some(vec![0.0; d_model]) } else { None },
            b_o: if use_bias { Some(vec![0.0; d_model]) } else { None },
            config,
        }
    }

    /// 初始化权重（Xavier/Glorot 初始化）
    fn init_weight(rows: usize, cols: usize) -> Vec<Vec<f32>> {
        let mut rng = SimpleRng::new(123);
        let std = (2.0 / (rows + cols) as f32).sqrt();

        (0..rows)
            .map(|_| {
                (0..cols)
                    .map(|_| rng.normal(0.0, std))
                    .collect()
            })
            .collect()
    }

    /// 前向传播
    /// input: (seq_len, d_model)
    /// output: (seq_len, d_model)
    pub fn forward(&self, input: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let seq_len = input.len();
        assert_eq!(input[0].len(), self.config.d_model);

        // 1. 计算 Q, K, V
        let q = self.linear(input, &self.w_q, &self.b_q);
        let k = self.linear(input, &self.w_k, &self.b_k);
        let v = self.linear(input, &self.w_v, &self.b_v);

        // 2. 分割成多头
        let q_heads = self.split_heads(&q, seq_len);
        let k_heads = self.split_heads(&k, seq_len);
        let v_heads = self.split_heads(&v, seq_len);

        // 3. 对每个头计算 attention
        let mut attention_outputs = Vec::new();
        for head_idx in 0..self.config.n_heads {
            let q_head = &q_heads[head_idx];
            let k_head = &k_heads[head_idx];
            let v_head = &v_heads[head_idx];

            let head_output = self.scaled_dot_product_attention(
                q_head,
                k_head,
                v_head,
                seq_len,
            );
            attention_outputs.push(head_output);
        }

        // 4. 合并多头
        let concat = self.concat_heads(&attention_outputs, seq_len);

        // 5. 输出投影
        let output = self.linear(&concat, &self.w_o, &self.b_o);

        output
    }

    /// 线性变换: Y = XW^T + b
    fn linear(
        &self,
        input: &[Vec<f32>],
        weight: &[Vec<f32>],
        bias: &Option<Vec<f32>>,
    ) -> Vec<Vec<f32>> {
        let seq_len = input.len();
        let d_in = input[0].len();
        let d_out = weight.len();

        assert_eq!(weight[0].len(), d_in);

        let mut output = vec![vec![0.0; d_out]; seq_len];

        for i in 0..seq_len {
            for j in 0..d_out {
                let mut sum = 0.0;
                for k in 0..d_in {
                    sum += input[i][k] * weight[j][k];
                }
                if let Some(b) = bias {
                    sum += b[j];
                }
                output[i][j] = sum;
            }
        }

        output
    }

    /// 分割成多头
    /// input: (seq_len, d_model)
    /// output: n_heads × (seq_len, d_k)
    fn split_heads(&self, input: &[Vec<f32>], seq_len: usize) -> Vec<Vec<Vec<f32>>> {
        let mut heads = vec![vec![vec![0.0; self.config.d_k]; seq_len]; self.config.n_heads];

        for t in 0..seq_len {
            for h in 0..self.config.n_heads {
                for i in 0..self.config.d_k {
                    heads[h][t][i] = input[t][h * self.config.d_k + i];
                }
            }
        }

        heads
    }

    /// 合并多头
    /// input: n_heads × (seq_len, d_v)
    /// output: (seq_len, d_model)
    fn concat_heads(&self, heads: &[Vec<Vec<f32>>], seq_len: usize) -> Vec<Vec<f32>> {
        let mut output = vec![vec![0.0; self.config.d_model]; seq_len];

        for t in 0..seq_len {
            for h in 0..self.config.n_heads {
                for i in 0..self.config.d_v {
                    output[t][h * self.config.d_v + i] = heads[h][t][i];
                }
            }
        }

        output
    }

    /// Scaled Dot-Product Attention
    /// Attention(Q, K, V) = softmax(QK^T / √d_k) V
    fn scaled_dot_product_attention(
        &self,
        q: &[Vec<f32>],
        k: &[Vec<f32>],
        v: &[Vec<f32>],
        seq_len: usize,
    ) -> Vec<Vec<f32>> {
        let d_k = self.config.d_k;
        let scale = 1.0 / (d_k as f32).sqrt();

        // 计算 scores = Q @ K^T / √d_k
        let mut scores = vec![vec![0.0; seq_len]; seq_len];
        for i in 0..seq_len {
            for j in 0..seq_len {
                let mut sum = 0.0;
                for k_idx in 0..d_k {
                    sum += q[i][k_idx] * k[j][k_idx];
                }
                scores[i][j] = sum * scale;
            }
        }

        // 应用因果遮罩（如果需要）
        if self.config.causal {
            for i in 0..seq_len {
                for j in (i + 1)..seq_len {
                    scores[i][j] = f32::NEG_INFINITY;
                }
            }
        }

        // Softmax
        let attention_weights = self.softmax_2d(&scores);

        // 计算输出: attention_weights @ V
        let mut output = vec![vec![0.0; self.config.d_v]; seq_len];
        for i in 0..seq_len {
            for j in 0..self.config.d_v {
                let mut sum = 0.0;
                for k_idx in 0..seq_len {
                    sum += attention_weights[i][k_idx] * v[k_idx][j];
                }
                output[i][j] = sum;
            }
        }

        output
    }

    /// 2D Softmax（按行）
    fn softmax_2d(&self, input: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let rows = input.len();
        let cols = input[0].len();
        let mut output = vec![vec![0.0; cols]; rows];

        for i in 0..rows {
            // 找到最大值（数值稳定性）
            let max_val = input[i].iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));

            // 计算 exp
            let mut sum = 0.0;
            for j in 0..cols {
                let exp_val = (input[i][j] - max_val).exp();
                output[i][j] = exp_val;
                sum += exp_val;
            }

            // 归一化
            for j in 0..cols {
                output[i][j] /= sum;
            }
        }

        output
    }

    /// 扁平化权重（用于 GPU）
    pub fn flatten_weights(&self) -> HashMap<String, Vec<f32>> {
        let mut weights = HashMap::new();

        weights.insert("w_q".to_string(), flatten_2d(&self.w_q));
        weights.insert("w_k".to_string(), flatten_2d(&self.w_k));
        weights.insert("w_v".to_string(), flatten_2d(&self.w_v));
        weights.insert("w_o".to_string(), flatten_2d(&self.w_o));

        if let Some(b) = &self.b_q {
            weights.insert("b_q".to_string(), b.clone());
        }
        if let Some(b) = &self.b_k {
            weights.insert("b_k".to_string(), b.clone());
        }
        if let Some(b) = &self.b_v {
            weights.insert("b_v".to_string(), b.clone());
        }
        if let Some(b) = &self.b_o {
            weights.insert("b_o".to_string(), b.clone());
        }

        weights
    }

    /// 加载权重
    pub fn load_weights(&mut self, weights: HashMap<String, Vec<f32>>) {
        if let Some(w_q) = weights.get("w_q") {
            self.w_q = unflatten_2d(w_q, self.config.d_model, self.config.d_model);
        }
        if let Some(w_k) = weights.get("w_k") {
            self.w_k = unflatten_2d(w_k, self.config.d_model, self.config.d_model);
        }
        if let Some(w_v) = weights.get("w_v") {
            self.w_v = unflatten_2d(w_v, self.config.d_model, self.config.d_model);
        }
        if let Some(w_o) = weights.get("w_o") {
            self.w_o = unflatten_2d(w_o, self.config.d_model, self.config.d_model);
        }

        if let Some(b_q) = weights.get("b_q") {
            self.b_q = Some(b_q.clone());
        }
        if let Some(b_k) = weights.get("b_k") {
            self.b_k = Some(b_k.clone());
        }
        if let Some(b_v) = weights.get("b_v") {
            self.b_v = Some(b_v.clone());
        }
        if let Some(b_o) = weights.get("b_o") {
            self.b_o = Some(b_o.clone());
        }
    }
}

// ==================== GPU 加速版本 ====================

impl MultiHeadAttention {
    /// GPU 加速的前向传播
    pub fn forward_gpu(&self, ctx: &MetalContext, input: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let seq_len = input.len();
        let d_model = self.config.d_model;

        // 扁平化输入
        let input_flat = flatten_2d(input);

        // 1. QKV 投影（使用 GPU matmul）
        let w_q_flat = flatten_2d(&self.w_q);
        let w_k_flat = flatten_2d(&self.w_k);
        let w_v_flat = flatten_2d(&self.w_v);

        let q_flat = crate::matrix_ops::matmul(ctx, &input_flat, &w_q_flat, seq_len, d_model, d_model);
        let k_flat = crate::matrix_ops::matmul(ctx, &input_flat, &w_k_flat, seq_len, d_model, d_model);
        let v_flat = crate::matrix_ops::matmul(ctx, &input_flat, &w_v_flat, seq_len, d_model, d_model);

        // 转回 2D
        let q = unflatten_2d(&q_flat, seq_len, d_model);
        let k = unflatten_2d(&k_flat, seq_len, d_model);
        let v = unflatten_2d(&v_flat, seq_len, d_model);

        // 2-4. 多头注意力（CPU，后续可优化）
        let q_heads = self.split_heads(&q, seq_len);
        let k_heads = self.split_heads(&k, seq_len);
        let v_heads = self.split_heads(&v, seq_len);

        let mut attention_outputs = Vec::new();
        for head_idx in 0..self.config.n_heads {
            let head_output = self.scaled_dot_product_attention(
                &q_heads[head_idx],
                &k_heads[head_idx],
                &v_heads[head_idx],
                seq_len,
            );
            attention_outputs.push(head_output);
        }

        let concat = self.concat_heads(&attention_outputs, seq_len);

        // 5. 输出投影（GPU）
        let concat_flat = flatten_2d(&concat);
        let w_o_flat = flatten_2d(&self.w_o);
        let output_flat = crate::matrix_ops::matmul(ctx, &concat_flat, &w_o_flat, seq_len, d_model, d_model);

        unflatten_2d(&output_flat, seq_len, d_model)
    }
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
    fn test_attention_config() {
        let config = AttentionConfig::mini();
        assert!(config.validate().is_ok());
        assert_eq!(config.d_model, config.n_heads * config.d_k);
    }

    #[test]
    fn test_multi_head_attention_creation() {
        let config = AttentionConfig::mini();
        let attention = MultiHeadAttention::new(config, true);

        assert_eq!(attention.w_q.len(), 128);
        assert_eq!(attention.w_q[0].len(), 128);
        assert!(attention.b_q.is_some());
    }

    #[test]
    fn test_attention_forward() {
        let config = AttentionConfig::mini();
        let attention = MultiHeadAttention::new(config.clone(), false);

        let seq_len = 4;
        let input = vec![vec![0.1; config.d_model]; seq_len];

        let output = attention.forward(&input);

        assert_eq!(output.len(), seq_len);
        assert_eq!(output[0].len(), config.d_model);
    }
}
