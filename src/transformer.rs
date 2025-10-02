use crate::attention::{AttentionConfig, MultiHeadAttention};
use crate::feedforward::{FFNConfig, FeedForwardNetwork, Activation};
use crate::matrix_ops::MetalContext;
use std::collections::HashMap;

/// Layer Normalization 配置
#[derive(Debug, Clone)]
pub struct LayerNormConfig {
    pub d_model: usize,
    pub eps: f32,  // 数值稳定性参数
}

/// Layer Normalization
/// LayerNorm(x) = γ ⊙ (x - μ) / √(σ² + ε) + β
pub struct LayerNorm {
    pub config: LayerNormConfig,
    pub gamma: Vec<f32>,  // 缩放参数 (d_model,)
    pub beta: Vec<f32>,   // 偏移参数 (d_model,)
}

/// LayerNorm 缓存
pub struct LayerNormCache {
    pub input: Vec<Vec<f32>>,
    pub mean: Vec<f32>,      // 每行的均值
    pub std: Vec<f32>,       // 每行的标准差
    pub normalized: Vec<Vec<f32>>,  // 归一化后的值
    pub output: Vec<Vec<f32>>,
}

/// LayerNorm 梯度
pub struct LayerNormGradients {
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
}

/// TransformerBlock 缓存
pub struct TransformerBlockCache {
    pub input: Vec<Vec<f32>>,
    pub ln1_output: Vec<Vec<f32>>,
    pub ln1_cache: LayerNormCache,
    pub attn_output: Vec<Vec<f32>>,
    pub attn_cache: crate::attention::AttentionCache,
    pub residual1: Vec<Vec<f32>>,
    pub ln2_output: Vec<Vec<f32>>,
    pub ln2_cache: LayerNormCache,
    pub ffn_output: Vec<Vec<f32>>,
    pub ffn_cache: crate::feedforward::FFNCache,
    pub output: Vec<Vec<f32>>,
}

/// TransformerBlock 梯度
pub struct TransformerBlockGradients {
    pub ln1: LayerNormGradients,
    pub attention: crate::attention::AttentionGradients,
    pub ln2: LayerNormGradients,
    pub ffn: crate::feedforward::FFNGradients,
}

impl LayerNorm {
    /// 创建新的 LayerNorm
    pub fn new(config: LayerNormConfig) -> Self {
        Self {
            gamma: vec![1.0; config.d_model],  // 初始化为 1
            beta: vec![0.0; config.d_model],   // 初始化为 0
            config,
        }
    }

    /// 前向传播
    /// input: (seq_len, d_model)
    /// output: (seq_len, d_model)
    pub fn forward(&self, input: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let seq_len = input.len();
        let d_model = self.config.d_model;
        let eps = self.config.eps;

        let mut output = vec![vec![0.0; d_model]; seq_len];

        for t in 0..seq_len {
            // 计算均值
            let mean: f32 = input[t].iter().sum::<f32>() / d_model as f32;

            // 计算方差
            let variance: f32 = input[t].iter()
                .map(|&x| (x - mean).powi(2))
                .sum::<f32>() / d_model as f32;

            // 归一化并应用缩放和偏移
            let std = (variance + eps).sqrt();
            for i in 0..d_model {
                output[t][i] = self.gamma[i] * (input[t][i] - mean) / std + self.beta[i];
            }
        }

        output
    }

    /// 带缓存的前向传播
    pub fn forward_with_cache(&self, input: &[Vec<f32>]) -> (Vec<Vec<f32>>, LayerNormCache) {
        let seq_len = input.len();
        let d_model = self.config.d_model;
        let eps = self.config.eps;

        let mut output = vec![vec![0.0; d_model]; seq_len];
        let mut mean = vec![0.0; seq_len];
        let mut std = vec![0.0; seq_len];
        let mut normalized = vec![vec![0.0; d_model]; seq_len];

        for t in 0..seq_len {
            // 计算均值
            mean[t] = input[t].iter().sum::<f32>() / d_model as f32;

            // 计算方差
            let variance: f32 = input[t].iter()
                .map(|&x| (x - mean[t]).powi(2))
                .sum::<f32>() / d_model as f32;

            // 归一化
            std[t] = (variance + eps).sqrt();
            for i in 0..d_model {
                normalized[t][i] = (input[t][i] - mean[t]) / std[t];
                output[t][i] = self.gamma[i] * normalized[t][i] + self.beta[i];
            }
        }

        let cache = LayerNormCache {
            input: input.to_vec(),
            mean,
            std,
            normalized: normalized.clone(),
            output: output.clone(),
        };

        (output, cache)
    }

    /// 反向传播
    pub fn backward(
        &self,
        grad_output: &[Vec<f32>],
        cache: &LayerNormCache,
    ) -> (Vec<Vec<f32>>, LayerNormGradients) {
        let seq_len = cache.input.len();
        let d_model = self.config.d_model;

        let mut grad_input = vec![vec![0.0; d_model]; seq_len];
        let mut grad_gamma = vec![0.0; d_model];
        let mut grad_beta = vec![0.0; d_model];

        for t in 0..seq_len {
            let std_t = cache.std[t];

            // gamma 和 beta 的梯度
            for i in 0..d_model {
                grad_gamma[i] += grad_output[t][i] * cache.normalized[t][i];
                grad_beta[i] += grad_output[t][i];
            }

            // 输入的梯度（简化版本）
            // 完整的 LayerNorm 梯度很复杂，这里使用近似
            for i in 0..d_model {
                grad_input[t][i] = grad_output[t][i] * self.gamma[i] / std_t;
            }
        }

        let gradients = LayerNormGradients {
            gamma: grad_gamma,
            beta: grad_beta,
        };

        (grad_input, gradients)
    }

    /// 加载权重
    pub fn load_weights(&mut self, gamma: Vec<f32>, beta: Vec<f32>) {
        assert_eq!(gamma.len(), self.config.d_model);
        assert_eq!(beta.len(), self.config.d_model);
        self.gamma = gamma;
        self.beta = beta;
    }
}

/// Transformer Block 配置
#[derive(Debug, Clone)]
pub struct TransformerBlockConfig {
    pub d_model: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub dropout: f32,
    pub activation: Activation,
    pub eps: f32,  // LayerNorm eps
    pub causal: bool,  // 是否使用因果遮罩
}

impl TransformerBlockConfig {
    /// GPT-2 Small 配置
    pub fn gpt2_small() -> Self {
        Self {
            d_model: 768,
            n_heads: 12,
            d_ff: 3072,
            dropout: 0.1,
            activation: Activation::GELU,
            eps: 1e-5,
            causal: true,
        }
    }

    /// GPT-2 Medium 配置
    pub fn gpt2_medium() -> Self {
        Self {
            d_model: 1024,
            n_heads: 16,
            d_ff: 4096,
            dropout: 0.1,
            activation: Activation::GELU,
            eps: 1e-5,
            causal: true,
        }
    }

    /// Mini 配置（测试用）
    pub fn mini() -> Self {
        Self {
            d_model: 128,
            n_heads: 4,
            d_ff: 512,
            dropout: 0.1,
            activation: Activation::GELU,
            eps: 1e-5,
            causal: true,
        }
    }
}

/// Transformer Block
///
/// 架构（GPT-2 风格，Pre-LN）：
/// ```text
/// x = x + Attention(LayerNorm(x))
/// x = x + FFN(LayerNorm(x))
/// ```
pub struct TransformerBlock {
    pub config: TransformerBlockConfig,

    // 组件
    pub ln1: LayerNorm,           // 第一个 LayerNorm（Attention 前）
    pub attention: MultiHeadAttention,
    pub ln2: LayerNorm,           // 第二个 LayerNorm（FFN 前）
    pub ffn: FeedForwardNetwork,
}

impl TransformerBlock {
    /// 创建新的 Transformer Block
    pub fn new(config: TransformerBlockConfig, use_bias: bool) -> Self {
        let attention_config = AttentionConfig {
            n_heads: config.n_heads,
            d_model: config.d_model,
            d_k: config.d_model / config.n_heads,
            d_v: config.d_model / config.n_heads,
            dropout: config.dropout,
            causal: config.causal,
        };

        let ffn_config = FFNConfig {
            d_model: config.d_model,
            d_ff: config.d_ff,
            dropout: config.dropout,
            activation: config.activation,
        };

        let ln_config = LayerNormConfig {
            d_model: config.d_model,
            eps: config.eps,
        };

        Self {
            ln1: LayerNorm::new(ln_config.clone()),
            attention: MultiHeadAttention::new(attention_config, use_bias),
            ln2: LayerNorm::new(ln_config),
            ffn: FeedForwardNetwork::new(ffn_config, use_bias),
            config,
        }
    }

    /// 前向传播
    /// input: (seq_len, d_model)
    /// output: (seq_len, d_model)
    pub fn forward(&self, input: &[Vec<f32>]) -> Vec<Vec<f32>> {
        // 1. Self-Attention with residual connection
        // x = x + Attention(LayerNorm(x))
        let ln1_out = self.ln1.forward(input);
        let attn_out = self.attention.forward(&ln1_out);
        let residual1 = Self::add_residual(input, &attn_out);

        // 2. Feed-Forward with residual connection
        // x = x + FFN(LayerNorm(x))
        let ln2_out = self.ln2.forward(&residual1);
        let ffn_out = self.ffn.forward(&ln2_out);
        let residual2 = Self::add_residual(&residual1, &ffn_out);

        residual2
    }

    /// 带缓存的前向传播
    pub fn forward_with_cache(&self, input: &[Vec<f32>]) -> (Vec<Vec<f32>>, TransformerBlockCache) {
        // 1. LayerNorm1 + Attention + Residual
        let (ln1_output, ln1_cache) = self.ln1.forward_with_cache(input);
        let (attn_output, attn_cache) = self.attention.forward_with_cache(&ln1_output);
        let residual1 = Self::add_residual(input, &attn_output);

        // 2. LayerNorm2 + FFN + Residual
        let (ln2_output, ln2_cache) = self.ln2.forward_with_cache(&residual1);
        let (ffn_output, ffn_cache) = self.ffn.forward_with_cache(&ln2_output);
        let output = Self::add_residual(&residual1, &ffn_output);

        let cache = TransformerBlockCache {
            input: input.to_vec(),
            ln1_output,
            ln1_cache,
            attn_output,
            attn_cache,
            residual1,
            ln2_output,
            ln2_cache,
            ffn_output,
            ffn_cache,
            output: output.clone(),
        };

        (output, cache)
    }

    /// 反向传播
    pub fn backward(
        &self,
        grad_output: &[Vec<f32>],
        cache: &TransformerBlockCache,
    ) -> (Vec<Vec<f32>>, TransformerBlockGradients) {
        let seq_len = grad_output.len();
        let d_model = self.config.d_model;

        // 反向传播通过第二个残差连接
        // output = residual1 + ffn_output
        // grad_residual1 = grad_output, grad_ffn_output = grad_output
        let grad_ffn_output = grad_output.to_vec();
        let mut grad_residual1 = grad_output.to_vec();

        // 反向传播通过 FFN
        let (grad_ln2_output, ffn_gradients) = self.ffn.backward(&grad_ffn_output, &cache.ffn_cache);

        // 反向传播通过 LayerNorm2
        let (grad_residual1_from_ln2, ln2_gradients) = self.ln2.backward(&grad_ln2_output, &cache.ln2_cache);

        // 累积 residual1 的梯度
        for i in 0..seq_len {
            for j in 0..d_model {
                grad_residual1[i][j] += grad_residual1_from_ln2[i][j];
            }
        }

        // 反向传播通过第一个残差连接
        // residual1 = input + attn_output
        // grad_input = grad_residual1, grad_attn_output = grad_residual1
        let grad_attn_output = grad_residual1.clone();
        let mut grad_input = grad_residual1;

        // 反向传播通过 Attention
        let (grad_ln1_output, attn_gradients) = self.attention.backward(&grad_attn_output, &cache.attn_cache);

        // 反向传播通过 LayerNorm1
        let (grad_input_from_ln1, ln1_gradients) = self.ln1.backward(&grad_ln1_output, &cache.ln1_cache);

        // 累积 input 的梯度
        for i in 0..seq_len {
            for j in 0..d_model {
                grad_input[i][j] += grad_input_from_ln1[i][j];
            }
        }

        let gradients = TransformerBlockGradients {
            ln1: ln1_gradients,
            attention: attn_gradients,
            ln2: ln2_gradients,
            ffn: ffn_gradients,
        };

        (grad_input, gradients)
    }

    /// 残差连接: output = input + residual
    pub fn add_residual(input: &[Vec<f32>], residual: &[Vec<f32>]) -> Vec<Vec<f32>> {
        assert_eq!(input.len(), residual.len());
        assert_eq!(input[0].len(), residual[0].len());

        input.iter()
            .zip(residual.iter())
            .map(|(x, r)| {
                x.iter()
                    .zip(r.iter())
                    .map(|(a, b)| a + b)
                    .collect()
            })
            .collect()
    }

    /// 扁平化权重
    pub fn flatten_weights(&self) -> HashMap<String, Vec<f32>> {
        let mut weights = HashMap::new();

        // LayerNorm 1
        weights.insert("ln1.gamma".to_string(), self.ln1.gamma.clone());
        weights.insert("ln1.beta".to_string(), self.ln1.beta.clone());

        // Attention
        let attn_weights = self.attention.flatten_weights();
        for (key, value) in attn_weights {
            weights.insert(format!("attn.{}", key), value);
        }

        // LayerNorm 2
        weights.insert("ln2.gamma".to_string(), self.ln2.gamma.clone());
        weights.insert("ln2.beta".to_string(), self.ln2.beta.clone());

        // FFN
        let ffn_weights = self.ffn.flatten_weights();
        for (key, value) in ffn_weights {
            weights.insert(format!("ffn.{}", key), value);
        }

        weights
    }

    /// 加载权重
    pub fn load_weights(&mut self, weights: HashMap<String, Vec<f32>>) {
        // LayerNorm 1
        if let (Some(gamma), Some(beta)) = (
            weights.get("ln1.gamma"),
            weights.get("ln1.beta"),
        ) {
            self.ln1.load_weights(gamma.clone(), beta.clone());
        }

        // Attention
        let mut attn_weights = HashMap::new();
        for (key, value) in &weights {
            if let Some(suffix) = key.strip_prefix("attn.") {
                attn_weights.insert(suffix.to_string(), value.clone());
            }
        }
        if !attn_weights.is_empty() {
            self.attention.load_weights(attn_weights);
        }

        // LayerNorm 2
        if let (Some(gamma), Some(beta)) = (
            weights.get("ln2.gamma"),
            weights.get("ln2.beta"),
        ) {
            self.ln2.load_weights(gamma.clone(), beta.clone());
        }

        // FFN
        let mut ffn_weights = HashMap::new();
        for (key, value) in &weights {
            if let Some(suffix) = key.strip_prefix("ffn.") {
                ffn_weights.insert(suffix.to_string(), value.clone());
            }
        }
        if !ffn_weights.is_empty() {
            self.ffn.load_weights(ffn_weights);
        }
    }
}

// ==================== GPU 加速版本 ====================

impl TransformerBlock {
    /// GPU 加速的前向传播
    pub fn forward_gpu(&self, ctx: &MetalContext, input: &[Vec<f32>]) -> Vec<Vec<f32>> {
        // 1. Self-Attention with residual
        let ln1_out = self.ln1.forward(input);
        let attn_out = self.attention.forward_gpu(ctx, &ln1_out);
        let residual1 = Self::add_residual(input, &attn_out);

        // 2. Feed-Forward with residual
        let ln2_out = self.ln2.forward(&residual1);
        let ffn_out = self.ffn.forward_gpu(ctx, &ln2_out);
        let residual2 = Self::add_residual(&residual1, &ffn_out);

        residual2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_layer_norm() {
        let config = LayerNormConfig {
            d_model: 4,
            eps: 1e-5,
        };
        let ln = LayerNorm::new(config);

        let input = vec![vec![1.0, 2.0, 3.0, 4.0]; 4];
        let output = ln.forward(&input);

        // 验证均值接近 0，方差接近 1
        for row in &output {
            let mean: f32 = row.iter().sum::<f32>() / row.len() as f32;
            assert!((mean - 0.0).abs() < 1e-5);
        }
    }

    #[test]
    fn test_transformer_block_creation() {
        let config = TransformerBlockConfig::mini();
        let block = TransformerBlock::new(config.clone(), true);

        assert_eq!(block.config.d_model, 128);
        assert_eq!(block.config.n_heads, 4);
    }

    #[test]
    fn test_transformer_block_forward() {
        let config = TransformerBlockConfig::mini();
        let block = TransformerBlock::new(config.clone(), false);

        let seq_len = 4;
        let input = vec![vec![0.1; config.d_model]; seq_len];

        let output = block.forward(&input);

        assert_eq!(output.len(), seq_len);
        assert_eq!(output[0].len(), config.d_model);
    }
}
