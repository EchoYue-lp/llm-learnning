use crate::embedding::{Embeddings, EmbeddingConfig};
use crate::transformer::{TransformerBlock, TransformerBlockConfig};
use crate::matrix_ops::MetalContext;

/// GPT 模型配置
#[derive(Debug, Clone)]
pub struct GPTConfig {
    pub vocab_size: usize,      // 词汇表大小
    pub max_seq_len: usize,     // 最大序列长度
    pub d_model: usize,         // 模型维度
    pub n_layers: usize,        // Transformer 层数
    pub n_heads: usize,         // 注意力头数
    pub d_ff: usize,            // FFN 隐藏层维度
    pub dropout: f32,           // Dropout 比例
    pub eps: f32,               // LayerNorm epsilon
}

impl GPTConfig {
    /// GPT-2 Small 配置 (124M 参数)
    pub fn gpt2_small() -> Self {
        Self {
            vocab_size: 50257,
            max_seq_len: 1024,
            d_model: 768,
            n_layers: 12,
            n_heads: 12,
            d_ff: 3072,
            dropout: 0.1,
            eps: 1e-5,
        }
    }

    /// GPT-2 Medium 配置 (350M 参数)
    pub fn gpt2_medium() -> Self {
        Self {
            vocab_size: 50257,
            max_seq_len: 1024,
            d_model: 1024,
            n_layers: 24,
            n_heads: 16,
            d_ff: 4096,
            dropout: 0.1,
            eps: 1e-5,
        }
    }

    /// Mini 配置（用于测试和演示）
    pub fn mini() -> Self {
        Self {
            vocab_size: 1000,
            max_seq_len: 128,
            d_model: 128,
            n_layers: 4,
            n_heads: 4,
            d_ff: 512,
            dropout: 0.1,
            eps: 1e-5,
        }
    }

    /// Tiny 配置（用于快速训练演示）
    pub fn tiny() -> Self {
        Self {
            vocab_size: 256,  // 字节级别
            max_seq_len: 64,
            d_model: 64,
            n_layers: 2,
            n_heads: 2,
            d_ff: 256,
            dropout: 0.0,     // 小模型不需要 dropout
            eps: 1e-5,
        }
    }
}

/// GPT 模型
///
/// 架构：
/// ```text
/// Token IDs -> Embedding -> Transformer Blocks × N -> LM Head -> Logits
/// ```
pub struct GPT {
    pub config: GPTConfig,

    // 组件
    pub embeddings: Embeddings,
    pub blocks: Vec<TransformerBlock>,
    pub lm_head: Vec<Vec<f32>>,  // 语言模型头: (d_model, vocab_size)
}

impl GPT {
    /// 创建新的 GPT 模型
    pub fn new(config: GPTConfig, use_bias: bool) -> Self {
        // 创建 Embedding 层
        let embedding_config = EmbeddingConfig {
            vocab_size: config.vocab_size,
            d_model: config.d_model,
            max_seq_len: config.max_seq_len,
            dropout: config.dropout,
        };
        let embeddings = Embeddings::new(embedding_config, false);

        // 创建 Transformer Blocks
        let block_config = TransformerBlockConfig {
            d_model: config.d_model,
            n_heads: config.n_heads,
            d_ff: config.d_ff,
            dropout: config.dropout,
            activation: crate::feedforward::Activation::GELU,
            eps: config.eps,
            causal: true,  // GPT 使用因果遮罩
        };

        let blocks: Vec<TransformerBlock> = (0..config.n_layers)
            .map(|_| TransformerBlock::new(block_config.clone(), use_bias))
            .collect();

        // 创建 LM Head（通常与 token embedding 权重共享）
        let lm_head = Self::init_lm_head(config.d_model, config.vocab_size);

        Self {
            config,
            embeddings,
            blocks,
            lm_head,
        }
    }

    /// 初始化语言模型头
    fn init_lm_head(d_model: usize, vocab_size: usize) -> Vec<Vec<f32>> {
        let mut rng = SimpleRng::new(789);
        let std = (1.0 / d_model as f32).sqrt();

        (0..d_model)
            .map(|_| {
                (0..vocab_size)
                    .map(|_| rng.normal(0.0, std))
                    .collect()
            })
            .collect()
    }

    /// 前向传播
    /// input: token_ids (seq_len,)
    /// output: logits (seq_len, vocab_size)
    pub fn forward(&self, token_ids: &[usize]) -> Vec<Vec<f32>> {
        // 1. Embedding
        let mut hidden = self.embeddings.forward(token_ids);

        // 2. Transformer Blocks
        for block in &self.blocks {
            hidden = block.forward(&hidden);
        }

        // 3. LM Head: (seq_len, d_model) @ (d_model, vocab_size) -> (seq_len, vocab_size)
        let logits = self.apply_lm_head(&hidden);

        logits
    }

    /// 应用语言模型头
    fn apply_lm_head(&self, hidden: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let seq_len = hidden.len();
        let d_model = self.config.d_model;
        let vocab_size = self.config.vocab_size;

        let mut logits = vec![vec![0.0; vocab_size]; seq_len];

        for i in 0..seq_len {
            for j in 0..vocab_size {
                let mut sum = 0.0;
                for k in 0..d_model {
                    sum += hidden[i][k] * self.lm_head[k][j];
                }
                logits[i][j] = sum;
            }
        }

        logits
    }

    /// GPU 加速的前向传播
    pub fn forward_gpu(&self, ctx: &MetalContext, token_ids: &[usize]) -> Vec<Vec<f32>> {
        // 1. Embedding (CPU)
        let mut hidden = self.embeddings.forward(token_ids);

        // 2. Transformer Blocks (GPU)
        for block in &self.blocks {
            hidden = block.forward_gpu(ctx, &hidden);
        }

        // 3. LM Head (CPU for now)
        let logits = self.apply_lm_head(&hidden);

        logits
    }

    /// 生成文本（贪婪采样）
    pub fn generate_greedy(&self, token_ids: &[usize], max_new_tokens: usize) -> Vec<usize> {
        let mut result = token_ids.to_vec();

        for _ in 0..max_new_tokens {
            // 只取最后 max_seq_len 个 token
            let context = if result.len() > self.config.max_seq_len {
                &result[result.len() - self.config.max_seq_len..]
            } else {
                &result
            };

            // 前向传播
            let logits = self.forward(context);

            // 取最后一个位置的 logits
            let last_logits = &logits[logits.len() - 1];

            // 找到最大值的索引
            let next_token = argmax(last_logits);

            result.push(next_token);
        }

        result
    }

    /// 生成文本（温度采样）
    pub fn generate_with_temperature(
        &self,
        token_ids: &[usize],
        max_new_tokens: usize,
        temperature: f32,
    ) -> Vec<usize> {
        let mut result = token_ids.to_vec();
        let mut rng = SimpleRng::new(42);

        for _ in 0..max_new_tokens {
            let context = if result.len() > self.config.max_seq_len {
                &result[result.len() - self.config.max_seq_len..]
            } else {
                &result
            };

            let logits = self.forward(context);
            let last_logits = &logits[logits.len() - 1];

            // 应用温度
            let scaled_logits: Vec<f32> = last_logits.iter()
                .map(|&x| x / temperature)
                .collect();

            // Softmax
            let probs = softmax(&scaled_logits);

            // 采样
            let next_token = sample_from_probs(&probs, &mut rng);

            result.push(next_token);
        }

        result
    }

    /// 计算交叉熵损失
    /// logits: (seq_len, vocab_size)
    /// targets: (seq_len,) 目标 token IDs
    pub fn compute_loss(&self, logits: &[Vec<f32>], targets: &[usize]) -> f32 {
        assert_eq!(logits.len(), targets.len());

        let mut total_loss = 0.0;

        for (i, target) in targets.iter().enumerate() {
            let log_probs = log_softmax(&logits[i]);
            total_loss -= log_probs[*target];
        }

        total_loss / targets.len() as f32
    }

    /// 参数数量统计
    pub fn count_parameters(&self) -> usize {
        let mut total = 0;

        // Embeddings
        total += self.config.vocab_size * self.config.d_model;  // token embedding
        total += self.config.max_seq_len * self.config.d_model;  // position embedding

        // Transformer Blocks
        let params_per_block =
            2 * self.config.d_model * 2  // LayerNorm×2 (gamma + beta)
            + 4 * self.config.d_model * self.config.d_model  // Attention (Q, K, V, O)
            + 4 * self.config.d_model  // Attention biases
            + self.config.d_model * self.config.d_ff  // FFN W1
            + self.config.d_ff * self.config.d_model  // FFN W2
            + self.config.d_ff + self.config.d_model;  // FFN biases

        total += params_per_block * self.config.n_layers;

        // LM Head
        total += self.config.d_model * self.config.vocab_size;

        total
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

/// Softmax 函数
fn softmax(logits: &[f32]) -> Vec<f32> {
    let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&x| (x - max_logit).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.iter().map(|&x| x / sum).collect()
}

/// Log-Softmax 函数
fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&x| (x - max_logit).exp()).collect();
    let sum_exp: f32 = exps.iter().sum();
    let log_sum_exp = max_logit + sum_exp.ln();
    logits.iter().map(|&x| x - log_sum_exp).collect()
}

/// 找到最大值的索引
fn argmax(values: &[f32]) -> usize {
    values.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .map(|(idx, _)| idx)
        .unwrap()
}

/// 从概率分布中采样
fn sample_from_probs(probs: &[f32], rng: &mut SimpleRng) -> usize {
    let rand = rng.uniform();
    let mut cumsum = 0.0;

    for (i, &p) in probs.iter().enumerate() {
        cumsum += p;
        if rand < cumsum {
            return i;
        }
    }

    probs.len() - 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gpt_creation() {
        let config = GPTConfig::tiny();
        let gpt = GPT::new(config.clone(), false);

        assert_eq!(gpt.blocks.len(), config.n_layers);
        assert_eq!(gpt.config.d_model, 64);
    }

    #[test]
    fn test_gpt_forward() {
        let config = GPTConfig::tiny();
        let gpt = GPT::new(config.clone(), false);

        let token_ids = vec![1, 2, 3, 4, 5];
        let logits = gpt.forward(&token_ids);

        assert_eq!(logits.len(), 5);
        assert_eq!(logits[0].len(), config.vocab_size);
    }

    #[test]
    fn test_gpt_generation() {
        let config = GPTConfig::tiny();
        let gpt = GPT::new(config.clone(), false);

        let initial = vec![1, 2];
        let generated = gpt.generate_greedy(&initial, 5);

        assert_eq!(generated.len(), 7);  // 2 + 5
    }
}
