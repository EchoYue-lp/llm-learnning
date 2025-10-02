use crate::matrix_ops::MetalContext;
use std::collections::HashMap;

/// Embedding 配置
#[derive(Debug, Clone)]
pub struct EmbeddingConfig {
    pub vocab_size: usize,      // 词汇表大小
    pub max_seq_len: usize,     // 最大序列长度
    pub d_model: usize,         // 嵌入维度（隐藏层大小）
    pub dropout: f32,           // Dropout 比例（训练时使用）
}

impl EmbeddingConfig {
    /// 创建 GPT-2 Small 配置
    pub fn gpt2_small() -> Self {
        Self {
            vocab_size: 50257,
            max_seq_len: 1024,
            d_model: 768,
            dropout: 0.1,
        }
    }

    /// 创建 GPT-2 Medium 配置
    pub fn gpt2_medium() -> Self {
        Self {
            vocab_size: 50257,
            max_seq_len: 1024,
            d_model: 1024,
            dropout: 0.1,
        }
    }

    /// 创建 Mini GPT 配置（用于测试）
    pub fn mini() -> Self {
        Self {
            vocab_size: 1000,
            max_seq_len: 128,
            d_model: 128,
            dropout: 0.1,
        }
    }
}

/// Token Embedding 层
/// 将 token ID 映射到向量
pub struct TokenEmbedding {
    /// 嵌入权重矩阵: (vocab_size, d_model)
    /// weights[token_id] = embedding_vector
    pub weights: Vec<Vec<f32>>,
    pub vocab_size: usize,
    pub d_model: usize,
}

impl TokenEmbedding {
    /// 创建新的 Token Embedding
    pub fn new(vocab_size: usize, d_model: usize) -> Self {
        let weights = Self::init_weights(vocab_size, d_model);
        Self {
            weights,
            vocab_size,
            d_model,
        }
    }

    /// 使用正态分布初始化权重
    fn init_weights(vocab_size: usize, d_model: usize) -> Vec<Vec<f32>> {
        let mut rng = SimpleRng::new(42);
        let std = 0.02; // GPT-2 使用的标准差

        (0..vocab_size)
            .map(|_| {
                (0..d_model)
                    .map(|_| rng.normal(0.0, std))
                    .collect()
            })
            .collect()
    }

    /// 前向传播：查找 embedding
    /// input: token IDs, shape: (batch_size, seq_len)
    /// output: embeddings, shape: (batch_size, seq_len, d_model)
    pub fn forward(&self, token_ids: &[usize]) -> Vec<Vec<f32>> {
        token_ids
            .iter()
            .map(|&id| {
                if id < self.vocab_size {
                    self.weights[id].clone()
                } else {
                    // 未知 token，返回零向量
                    vec![0.0; self.d_model]
                }
            })
            .collect()
    }

    /// 扁平化输出（用于 GPU 计算）
    pub fn forward_flat(&self, token_ids: &[usize]) -> Vec<f32> {
        let embeddings = self.forward(token_ids);
        embeddings.into_iter().flat_map(|v| v).collect()
    }

    /// 从扁平化数据重建
    pub fn unflatten(flat: &[f32], seq_len: usize, d_model: usize) -> Vec<Vec<f32>> {
        flat.chunks(d_model)
            .take(seq_len)
            .map(|chunk| chunk.to_vec())
            .collect()
    }
}

/// Position Embedding 层
/// 为每个位置生成位置编码
pub struct PositionEmbedding {
    /// 位置嵌入权重矩阵: (max_seq_len, d_model)
    pub weights: Vec<Vec<f32>>,
    pub max_seq_len: usize,
    pub d_model: usize,
}

impl PositionEmbedding {
    /// 创建新的 Position Embedding（可学习）
    pub fn new_learned(max_seq_len: usize, d_model: usize) -> Self {
        let weights = Self::init_weights(max_seq_len, d_model);
        Self {
            weights,
            max_seq_len,
            d_model,
        }
    }

    /// 创建固定的正弦位置编码（Transformer 原论文）
    pub fn new_sinusoidal(max_seq_len: usize, d_model: usize) -> Self {
        let weights = Self::sinusoidal_encoding(max_seq_len, d_model);
        Self {
            weights,
            max_seq_len,
            d_model,
        }
    }

    /// 初始化可学习的位置编码
    fn init_weights(max_seq_len: usize, d_model: usize) -> Vec<Vec<f32>> {
        let mut rng = SimpleRng::new(43);
        let std = 0.02;

        (0..max_seq_len)
            .map(|_| {
                (0..d_model)
                    .map(|_| rng.normal(0.0, std))
                    .collect()
            })
            .collect()
    }

    /// 生成正弦位置编码
    /// PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
    /// PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    fn sinusoidal_encoding(max_seq_len: usize, d_model: usize) -> Vec<Vec<f32>> {
        let mut encodings = vec![vec![0.0; d_model]; max_seq_len];

        for pos in 0..max_seq_len {
            for i in 0..(d_model / 2) {
                let theta = pos as f32 / 10000_f32.powf(2.0 * i as f32 / d_model as f32);
                encodings[pos][2 * i] = theta.sin();
                encodings[pos][2 * i + 1] = theta.cos();
            }
        }

        encodings
    }

    /// 前向传播：获取位置编码
    /// seq_len: 序列长度
    /// output: position embeddings, shape: (seq_len, d_model)
    pub fn forward(&self, seq_len: usize) -> Vec<Vec<f32>> {
        assert!(seq_len <= self.max_seq_len, "Sequence length exceeds maximum");
        self.weights[..seq_len].to_vec()
    }

    /// 扁平化输出
    pub fn forward_flat(&self, seq_len: usize) -> Vec<f32> {
        let embeddings = self.forward(seq_len);
        embeddings.into_iter().flat_map(|v| v).collect()
    }
}

/// 完整的 Embedding 层（Token + Position）
pub struct Embeddings {
    pub token_embedding: TokenEmbedding,
    pub position_embedding: PositionEmbedding,
    pub config: EmbeddingConfig,
}

impl Embeddings {
    /// 创建新的 Embeddings
    pub fn new(config: EmbeddingConfig, use_sinusoidal: bool) -> Self {
        let token_embedding = TokenEmbedding::new(config.vocab_size, config.d_model);

        let position_embedding = if use_sinusoidal {
            PositionEmbedding::new_sinusoidal(config.max_seq_len, config.d_model)
        } else {
            PositionEmbedding::new_learned(config.max_seq_len, config.d_model)
        };

        Self {
            token_embedding,
            position_embedding,
            config,
        }
    }

    /// 前向传播
    /// input: token IDs, shape: (seq_len,)
    /// output: embeddings, shape: (seq_len, d_model)
    pub fn forward(&self, token_ids: &[usize]) -> Vec<Vec<f32>> {
        let seq_len = token_ids.len();
        assert!(seq_len <= self.config.max_seq_len, "Sequence too long");

        let token_embeds = self.token_embedding.forward(token_ids);
        let position_embeds = self.position_embedding.forward(seq_len);

        // 元素相加: embeddings = token_embeddings + position_embeddings
        token_embeds
            .iter()
            .zip(position_embeds.iter())
            .map(|(token_vec, pos_vec)| {
                token_vec
                    .iter()
                    .zip(pos_vec.iter())
                    .map(|(t, p)| t + p)
                    .collect()
            })
            .collect()
    }

    /// 扁平化输出（用于 GPU）
    pub fn forward_flat(&self, token_ids: &[usize]) -> Vec<f32> {
        let embeddings = self.forward(token_ids);
        embeddings.into_iter().flat_map(|v| v).collect()
    }

    /// 使用 Metal GPU 加速的前向传播
    pub fn forward_gpu(&self, ctx: &MetalContext, token_ids: &[usize]) -> Vec<f32> {
        let seq_len = token_ids.len();

        // 获取 token 和 position embeddings（扁平化）
        let token_embeds = self.token_embedding.forward_flat(token_ids);
        let position_embeds = self.position_embedding.forward_flat(seq_len);

        // 使用 GPU 进行向量加法
        crate::matrix_ops::matrix_add(ctx, &token_embeds, &position_embeds)
    }
}

// ==================== 权重加载/保存 ====================

impl Embeddings {
    /// 加载权重（从 HashMap）
    pub fn load_weights(&mut self, weights: HashMap<String, Vec<f32>>) {
        // Token embedding: "wte" (word token embedding)
        if let Some(wte) = weights.get("wte") {
            self.load_token_embedding_weights(wte);
        }

        // Position embedding: "wpe" (word position embedding)
        if let Some(wpe) = weights.get("wpe") {
            self.load_position_embedding_weights(wpe);
        }
    }

    fn load_token_embedding_weights(&mut self, flat_weights: &[f32]) {
        let expected_size = self.config.vocab_size * self.config.d_model;
        assert_eq!(
            flat_weights.len(),
            expected_size,
            "Token embedding weight size mismatch"
        );

        self.token_embedding.weights = flat_weights
            .chunks(self.config.d_model)
            .map(|chunk| chunk.to_vec())
            .collect();
    }

    fn load_position_embedding_weights(&mut self, flat_weights: &[f32]) {
        let expected_size = self.config.max_seq_len * self.config.d_model;
        assert_eq!(
            flat_weights.len(),
            expected_size,
            "Position embedding weight size mismatch"
        );

        self.position_embedding.weights = flat_weights
            .chunks(self.config.d_model)
            .map(|chunk| chunk.to_vec())
            .collect();
    }

    /// 导出权重
    pub fn export_weights(&self) -> HashMap<String, Vec<f32>> {
        let mut weights = HashMap::new();

        // Token embedding
        let wte: Vec<f32> = self
            .token_embedding
            .weights
            .iter()
            .flat_map(|v| v.iter().copied())
            .collect();
        weights.insert("wte".to_string(), wte);

        // Position embedding
        let wpe: Vec<f32> = self
            .position_embedding
            .weights
            .iter()
            .flat_map(|v| v.iter().copied())
            .collect();
        weights.insert("wpe".to_string(), wpe);

        weights
    }
}

// ==================== 简单随机数生成器 ====================

/// 简单的伪随机数生成器（用于初始化）
struct SimpleRng {
    state: u64,
}

impl SimpleRng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next(&mut self) -> u64 {
        // LCG (Linear Congruential Generator)
        self.state = self.state.wrapping_mul(6364136223846793005).wrapping_add(1);
        self.state
    }

    fn uniform(&mut self) -> f32 {
        (self.next() >> 32) as f32 / u32::MAX as f32
    }

    /// Box-Muller 变换生成正态分布
    fn normal(&mut self, mean: f32, std: f32) -> f32 {
        let u1 = self.uniform();
        let u2 = self.uniform();
        let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
        mean + std * z
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_token_embedding() {
        let vocab_size = 100;
        let d_model = 64;
        let embedding = TokenEmbedding::new(vocab_size, d_model);

        let token_ids = vec![0, 1, 2, 3];
        let output = embedding.forward(&token_ids);

        assert_eq!(output.len(), 4);
        assert_eq!(output[0].len(), d_model);
    }

    #[test]
    fn test_position_embedding() {
        let max_seq_len = 128;
        let d_model = 64;
        let embedding = PositionEmbedding::new_learned(max_seq_len, d_model);

        let seq_len = 10;
        let output = embedding.forward(seq_len);

        assert_eq!(output.len(), seq_len);
        assert_eq!(output[0].len(), d_model);
    }

    #[test]
    fn test_sinusoidal_position_embedding() {
        let max_seq_len = 128;
        let d_model = 64;
        let embedding = PositionEmbedding::new_sinusoidal(max_seq_len, d_model);

        let seq_len = 10;
        let output = embedding.forward(seq_len);

        assert_eq!(output.len(), seq_len);
        assert_eq!(output[0].len(), d_model);

        // 验证正弦编码的对称性
        println!("First position encoding: {:?}", &output[0][..8]);
    }

    #[test]
    fn test_full_embeddings() {
        let config = EmbeddingConfig::mini();
        let embeddings = Embeddings::new(config, false);

        let token_ids = vec![0, 5, 10, 15];
        let output = embeddings.forward(&token_ids);

        assert_eq!(output.len(), 4);
        assert_eq!(output[0].len(), 128);
    }
}
