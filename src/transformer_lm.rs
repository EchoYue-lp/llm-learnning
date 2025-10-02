/// 基于 Transformer 的语言模型
/// 完整使用 Transformer Block（Attention + FFN + LayerNorm + Residual）

use crate::transformer::{TransformerBlock, TransformerBlockConfig, TransformerBlockCache, TransformerBlockGradients};
use crate::optimizer::{SGD, OptimizerConfig};
use crate::checkpoint::{CheckpointWriter, CheckpointReader, CheckpointMetadata, save_checkpoint, load_checkpoint};
use std::io;

/// Transformer 语言模型配置
#[derive(Debug, Clone)]
pub struct TransformerLMConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub n_layers: usize,
    pub max_seq_len: usize,
    pub dropout: f32,
}

impl TransformerLMConfig {
    pub fn tiny() -> Self {
        Self {
            vocab_size: 256,
            d_model: 64,
            n_heads: 4,
            d_ff: 256,
            n_layers: 2,
            max_seq_len: 16,
            dropout: 0.0,
        }
    }

    pub fn small() -> Self {
        Self {
            vocab_size: 256,
            d_model: 128,
            n_heads: 8,
            d_ff: 512,
            n_layers: 4,
            max_seq_len: 32,
            dropout: 0.1,
        }
    }
}

/// Transformer 语言模型
pub struct TransformerLM {
    pub config: TransformerLMConfig,
    pub token_embedding: Vec<Vec<f32>>,  // (vocab_size, d_model)
    pub pos_embedding: Vec<Vec<f32>>,    // (max_seq_len, d_model)
    pub blocks: Vec<TransformerBlock>,
    pub output_proj: Vec<Vec<f32>>,      // (d_model, vocab_size)
}

/// 训练缓存
pub struct TransformerLMCache {
    pub token_ids: Vec<usize>,
    pub token_embeds: Vec<Vec<f32>>,
    pub pos_embeds: Vec<Vec<f32>>,
    pub input: Vec<Vec<f32>>,
    pub block_caches: Vec<TransformerBlockCache>,
    pub final_output: Vec<Vec<f32>>,
    pub logits: Vec<f32>,
}

impl TransformerLM {
    pub fn new(config: TransformerLMConfig) -> Self {
        let mut rng = SimpleRng::new(42);

        // 初始化 embeddings
        let token_embedding = Self::init_embedding(
            &mut rng,
            config.vocab_size,
            config.d_model,
        );
        let pos_embedding = Self::init_embedding(
            &mut rng,
            config.max_seq_len,
            config.d_model,
        );

        // 初始化 Transformer blocks
        let block_config = TransformerBlockConfig {
            d_model: config.d_model,
            n_heads: config.n_heads,
            d_ff: config.d_ff,
            dropout: config.dropout,
            activation: crate::feedforward::Activation::GELU,
            eps: 1e-5,
            causal: true,
        };

        let blocks: Vec<_> = (0..config.n_layers)
            .map(|_| TransformerBlock::new(block_config.clone(), true))
            .collect();

        // 输出投影
        let output_proj = Self::init_embedding(&mut rng, config.d_model, config.vocab_size);

        Self {
            config,
            token_embedding,
            pos_embedding,
            blocks,
            output_proj,
        }
    }

    fn init_embedding(rng: &mut SimpleRng, rows: usize, cols: usize) -> Vec<Vec<f32>> {
        let std = (1.0 / cols as f32).sqrt();
        (0..rows)
            .map(|_| (0..cols).map(|_| rng.normal(0.0, std)).collect())
            .collect()
    }

    /// 前向传播（用于推理）
    pub fn forward(&self, token_ids: &[usize]) -> Vec<f32> {
        let seq_len = token_ids.len();
        assert!(seq_len <= self.config.max_seq_len);

        // 1. Embedding
        let mut x = vec![vec![0.0; self.config.d_model]; seq_len];
        for (t, &token_id) in token_ids.iter().enumerate() {
            for d in 0..self.config.d_model {
                x[t][d] = self.token_embedding[token_id][d] + self.pos_embedding[t][d];
            }
        }

        // 2. Transformer blocks
        for block in &self.blocks {
            x = block.forward(&x);
        }

        // 3. 只取最后一个位置的输出
        let last_hidden = &x[seq_len - 1];

        // 4. 投影到词汇表
        self.project_to_vocab(last_hidden)
    }

    /// 带缓存的前向传播（用于训练）
    pub fn forward_with_cache(&self, token_ids: &[usize]) -> (Vec<f32>, TransformerLMCache) {
        let seq_len = token_ids.len();
        assert!(seq_len <= self.config.max_seq_len);

        // 1. Embedding
        let mut token_embeds = vec![vec![0.0; self.config.d_model]; seq_len];
        let mut pos_embeds = vec![vec![0.0; self.config.d_model]; seq_len];
        let mut x = vec![vec![0.0; self.config.d_model]; seq_len];

        for (t, &token_id) in token_ids.iter().enumerate() {
            token_embeds[t] = self.token_embedding[token_id].clone();
            pos_embeds[t] = self.pos_embedding[t].clone();
            for d in 0..self.config.d_model {
                x[t][d] = token_embeds[t][d] + pos_embeds[t][d];
            }
        }

        let input = x.clone();

        // 2. Transformer blocks
        let mut block_caches = Vec::new();
        for block in &self.blocks {
            let (output, cache) = block.forward_with_cache(&x);
            block_caches.push(cache);
            x = output;
        }

        let final_output = x.clone();

        // 3. 只取最后一个位置
        let last_hidden = &x[seq_len - 1];

        // 4. 投影到词汇表
        let logits = self.project_to_vocab(last_hidden);

        let cache = TransformerLMCache {
            token_ids: token_ids.to_vec(),
            token_embeds,
            pos_embeds,
            input,
            block_caches,
            final_output,
            logits: logits.clone(),
        };

        (logits, cache)
    }

    fn project_to_vocab(&self, hidden: &[f32]) -> Vec<f32> {
        let d_model = self.config.d_model;
        let vocab_size = self.config.vocab_size;

        let mut logits = vec![0.0; vocab_size];
        for i in 0..vocab_size {
            let mut sum = 0.0;
            for j in 0..d_model {
                sum += hidden[j] * self.output_proj[j][i];
            }
            logits[i] = sum;
        }
        logits
    }

    /// 计算损失
    pub fn compute_loss(&self, logits: &[f32], target: usize) -> f32 {
        let probs = softmax(logits);
        -probs[target].ln()
    }

    /// 生成文本
    pub fn generate(&self, start_tokens: &[usize], num_tokens: usize) -> Vec<usize> {
        let mut result = start_tokens.to_vec();

        for _ in 0..num_tokens {
            let context_len = self.config.max_seq_len;
            let start = if result.len() >= context_len {
                result.len() - context_len
            } else {
                0
            };

            let context = &result[start..];
            let logits = self.forward(context);
            let next_token = argmax(&logits);
            result.push(next_token);
        }

        result
    }

    /// 保存模型到 checkpoint
    pub fn save_checkpoint(&self, path: &str, epoch: usize, loss: f32) -> io::Result<()> {
        let metadata = CheckpointMetadata::new("TransformerLM".to_string(), epoch, loss);

        save_checkpoint(path, &metadata, |writer| {
            // 保存配置
            writer.write_usize(self.config.vocab_size)?;
            writer.write_usize(self.config.d_model)?;
            writer.write_usize(self.config.n_heads)?;
            writer.write_usize(self.config.d_ff)?;
            writer.write_usize(self.config.n_layers)?;
            writer.write_usize(self.config.max_seq_len)?;
            writer.write_f32(self.config.dropout)?;

            // 保存 embeddings
            writer.write_vec2d_f32(&self.token_embedding)?;
            writer.write_vec2d_f32(&self.pos_embedding)?;

            // 保存每个 Transformer block
            for block in &self.blocks {
                self.save_transformer_block(writer, block)?;
            }

            // 保存输出投影
            writer.write_vec2d_f32(&self.output_proj)?;

            Ok(())
        })
    }

    /// 保存单个 Transformer block
    fn save_transformer_block(&self, writer: &mut CheckpointWriter, block: &TransformerBlock) -> io::Result<()> {
        // LayerNorm1
        writer.write_vec_f32(&block.ln1.gamma)?;
        writer.write_vec_f32(&block.ln1.beta)?;

        // Attention
        writer.write_vec2d_f32(&block.attention.w_q)?;
        writer.write_vec2d_f32(&block.attention.w_k)?;
        writer.write_vec2d_f32(&block.attention.w_v)?;
        writer.write_vec2d_f32(&block.attention.w_o)?;

        // Attention biases (optional)
        let has_bias = block.attention.b_q.is_some();
        writer.write_usize(if has_bias { 1 } else { 0 })?;
        if has_bias {
            writer.write_vec_f32(block.attention.b_q.as_ref().unwrap())?;
            writer.write_vec_f32(block.attention.b_k.as_ref().unwrap())?;
            writer.write_vec_f32(block.attention.b_v.as_ref().unwrap())?;
            writer.write_vec_f32(block.attention.b_o.as_ref().unwrap())?;
        }

        // LayerNorm2
        writer.write_vec_f32(&block.ln2.gamma)?;
        writer.write_vec_f32(&block.ln2.beta)?;

        // FFN
        writer.write_vec2d_f32(&block.ffn.w1)?;
        writer.write_vec2d_f32(&block.ffn.w2)?;

        // FFN biases (optional)
        let has_ffn_bias = block.ffn.b1.is_some();
        writer.write_usize(if has_ffn_bias { 1 } else { 0 })?;
        if has_ffn_bias {
            writer.write_vec_f32(block.ffn.b1.as_ref().unwrap())?;
            writer.write_vec_f32(block.ffn.b2.as_ref().unwrap())?;
        }

        Ok(())
    }

    /// 从 checkpoint 加载模型
    pub fn load_checkpoint(path: &str) -> io::Result<(Self, CheckpointMetadata)> {
        let mut model_opt: Option<Self> = None;
        let mut metadata_opt: Option<CheckpointMetadata> = None;

        let metadata = load_checkpoint(path, |reader| {
            // 读取配置
            let vocab_size = reader.read_usize()?;
            let d_model = reader.read_usize()?;
            let n_heads = reader.read_usize()?;
            let d_ff = reader.read_usize()?;
            let n_layers = reader.read_usize()?;
            let max_seq_len = reader.read_usize()?;
            let dropout = reader.read_f32()?;

            let config = TransformerLMConfig {
                vocab_size,
                d_model,
                n_heads,
                d_ff,
                n_layers,
                max_seq_len,
                dropout,
            };

            // 读取 embeddings
            let token_embedding = reader.read_vec2d_f32()?;
            let pos_embedding = reader.read_vec2d_f32()?;

            // 读取 Transformer blocks
            let mut blocks = Vec::new();
            for _ in 0..n_layers {
                let block = Self::load_transformer_block(reader, &config)?;
                blocks.push(block);
            }

            // 读取输出投影
            let output_proj = reader.read_vec2d_f32()?;

            let model = Self {
                config,
                token_embedding,
                pos_embedding,
                blocks,
                output_proj,
            };

            model_opt = Some(model);
            Ok(())
        })?;

        metadata_opt = Some(metadata.clone());

        Ok((model_opt.unwrap(), metadata_opt.unwrap()))
    }

    /// 加载单个 Transformer block
    fn load_transformer_block(reader: &mut CheckpointReader, config: &TransformerLMConfig) -> io::Result<TransformerBlock> {
        let block_config = TransformerBlockConfig {
            d_model: config.d_model,
            n_heads: config.n_heads,
            d_ff: config.d_ff,
            dropout: config.dropout,
            activation: crate::feedforward::Activation::GELU,
            eps: 1e-5,
            causal: true,
        };

        // LayerNorm1
        let ln1_gamma = reader.read_vec_f32()?;
        let ln1_beta = reader.read_vec_f32()?;

        // Attention weights
        let attn_w_q = reader.read_vec2d_f32()?;
        let attn_w_k = reader.read_vec2d_f32()?;
        let attn_w_v = reader.read_vec2d_f32()?;
        let attn_w_o = reader.read_vec2d_f32()?;

        let has_bias = reader.read_usize()? == 1;
        let attn_biases = if has_bias {
            Some((
                reader.read_vec_f32()?,
                reader.read_vec_f32()?,
                reader.read_vec_f32()?,
                reader.read_vec_f32()?,
            ))
        } else {
            None
        };

        // LayerNorm2
        let ln2_gamma = reader.read_vec_f32()?;
        let ln2_beta = reader.read_vec_f32()?;

        // FFN weights
        let ffn_w1 = reader.read_vec2d_f32()?;
        let ffn_w2 = reader.read_vec2d_f32()?;

        let has_ffn_bias = reader.read_usize()? == 1;
        let ffn_biases = if has_ffn_bias {
            Some((reader.read_vec_f32()?, reader.read_vec_f32()?))
        } else {
            None
        };

        // 创建 block 并设置权重
        let mut block = TransformerBlock::new(block_config, has_bias);

        block.ln1.gamma = ln1_gamma;
        block.ln1.beta = ln1_beta;

        block.attention.w_q = attn_w_q;
        block.attention.w_k = attn_w_k;
        block.attention.w_v = attn_w_v;
        block.attention.w_o = attn_w_o;

        if let Some((b_q, b_k, b_v, b_o)) = attn_biases {
            block.attention.b_q = Some(b_q);
            block.attention.b_k = Some(b_k);
            block.attention.b_v = Some(b_v);
            block.attention.b_o = Some(b_o);
        }

        block.ln2.gamma = ln2_gamma;
        block.ln2.beta = ln2_beta;

        block.ffn.w1 = ffn_w1;
        block.ffn.w2 = ffn_w2;

        if let Some((b1, b2)) = ffn_biases {
            block.ffn.b1 = Some(b1);
            block.ffn.b2 = Some(b2);
        }

        Ok(block)
    }
}

/// 训练器
pub struct TransformerLMTrainer {
    pub learning_rate: f32,
}

impl TransformerLMTrainer {
    pub fn new(learning_rate: f32) -> Self {
        Self { learning_rate }
    }

    /// 训练一个 epoch
    pub fn train_epoch(
        &self,
        model: &mut TransformerLM,
        data: &[(Vec<usize>, usize)],
        optimizer: &SGD,
    ) -> f32 {
        let mut total_loss = 0.0;

        for (context, target) in data {
            // 前向传播
            let (logits, cache) = model.forward_with_cache(context);

            // 计算损失
            let loss = model.compute_loss(&logits, *target);
            total_loss += loss;

            // 反向传播
            self.backward_step(model, &logits, *target, &cache, optimizer);
        }

        total_loss / data.len() as f32
    }

    fn backward_step(
        &self,
        model: &mut TransformerLM,
        logits: &[f32],
        target: usize,
        cache: &TransformerLMCache,
        optimizer: &SGD,
    ) {
        let seq_len = cache.token_ids.len();
        let d_model = model.config.d_model;
        let vocab_size = model.config.vocab_size;

        // 1. 输出层梯度
        let probs = softmax(logits);
        let mut grad_logits = probs;
        grad_logits[target] -= 1.0;

        // 2. 反向传播通过输出投影
        let mut grad_last_hidden = vec![0.0; d_model];
        for i in 0..d_model {
            let mut sum = 0.0;
            for j in 0..vocab_size {
                sum += grad_logits[j] * model.output_proj[i][j];
            }
            grad_last_hidden[i] = sum;
        }

        // 更新输出投影
        let last_hidden = &cache.final_output[seq_len - 1];
        for i in 0..d_model {
            for j in 0..vocab_size {
                let grad = grad_logits[j] * last_hidden[i];
                model.output_proj[i][j] -= self.learning_rate * grad;
            }
        }

        // 3. 创建完整序列的梯度（只有最后一个位置有梯度）
        let mut grad_output = vec![vec![0.0; d_model]; seq_len];
        grad_output[seq_len - 1] = grad_last_hidden;

        // 4. 反向传播通过 Transformer blocks（反向顺序）
        let mut all_gradients = Vec::new();
        for layer_idx in (0..model.blocks.len()).rev() {
            let block = &model.blocks[layer_idx];
            let cache_idx = layer_idx;
            let (grad_input, gradients) = block.backward(&grad_output, &cache.block_caches[cache_idx]);

            all_gradients.push((layer_idx, gradients));
            grad_output = grad_input;
        }

        // 5. 更新所有层的权重
        for (layer_idx, gradients) in all_gradients.into_iter().rev() {
            self.update_block_weights(&mut model.blocks[layer_idx], &gradients, optimizer);
        }

        // 6. 反向传播通过 embedding
        // 简化：只更新使用过的 token embeddings
        // 完整实现需要累积所有位置的梯度
    }

    fn update_block_weights(
        &self,
        block: &mut TransformerBlock,
        gradients: &TransformerBlockGradients,
        optimizer: &SGD,
    ) {
        // 更新 LayerNorm1
        optimizer.step(&mut block.ln1.gamma, &gradients.ln1.gamma);
        optimizer.step(&mut block.ln1.beta, &gradients.ln1.beta);

        // 更新 Attention 权重
        optimizer.step_2d(&mut block.attention.w_q, &gradients.attention.w_q);
        optimizer.step_2d(&mut block.attention.w_k, &gradients.attention.w_k);
        optimizer.step_2d(&mut block.attention.w_v, &gradients.attention.w_v);
        optimizer.step_2d(&mut block.attention.w_o, &gradients.attention.w_o);

        if let (Some(ref mut b), Some(ref g)) = (&mut block.attention.b_q, &gradients.attention.b_q) {
            optimizer.step(b, g);
        }
        if let (Some(ref mut b), Some(ref g)) = (&mut block.attention.b_k, &gradients.attention.b_k) {
            optimizer.step(b, g);
        }
        if let (Some(ref mut b), Some(ref g)) = (&mut block.attention.b_v, &gradients.attention.b_v) {
            optimizer.step(b, g);
        }
        if let (Some(ref mut b), Some(ref g)) = (&mut block.attention.b_o, &gradients.attention.b_o) {
            optimizer.step(b, g);
        }

        // 更新 LayerNorm2
        optimizer.step(&mut block.ln2.gamma, &gradients.ln2.gamma);
        optimizer.step(&mut block.ln2.beta, &gradients.ln2.beta);

        // 更新 FFN 权重
        optimizer.step_2d(&mut block.ffn.w1, &gradients.ffn.w1);
        optimizer.step_2d(&mut block.ffn.w2, &gradients.ffn.w2);

        if let (Some(ref mut b), Some(ref g)) = (&mut block.ffn.b1, &gradients.ffn.b1) {
            optimizer.step(b, g);
        }
        if let (Some(ref mut b), Some(ref g)) = (&mut block.ffn.b2, &gradients.ffn.b2) {
            optimizer.step(b, g);
        }
    }

    /// 评估
    pub fn evaluate(&self, model: &TransformerLM, data: &[(Vec<usize>, usize)]) -> f32 {
        let mut total_loss = 0.0;

        for (context, target) in data {
            let logits = model.forward(context);
            let loss = model.compute_loss(&logits, *target);
            total_loss += loss;
        }

        total_loss / data.len() as f32
    }
}

/// 准备训练数据
pub fn prepare_data(text: &str, context_length: usize) -> Vec<(Vec<usize>, usize)> {
    let bytes: Vec<usize> = text.bytes().map(|b| b as usize).collect();

    let mut data = Vec::new();
    for i in 0..bytes.len().saturating_sub(context_length) {
        let context = bytes[i..i + context_length].to_vec();
        let target = bytes[i + context_length];
        data.push((context, target));
    }

    data
}

/// 训练演示
pub fn demo_transformer_lm_training() {
    println!("🤖 Transformer Language Model Training\n");

    // 1. 配置
    let config = TransformerLMConfig::tiny();
    let mut model = TransformerLM::new(config.clone());

    println!("Model Configuration:");
    println!("  vocab_size: {}", config.vocab_size);
    println!("  d_model: {}", config.d_model);
    println!("  n_heads: {}", config.n_heads);
    println!("  n_layers: {}", config.n_layers);
    println!("  max_seq_len: {}\n", config.max_seq_len);

    // 2. 准备数据
    let text = "hello world! this is a transformer test. hello again! world world world!";
    let data = prepare_data(text, config.max_seq_len);

    println!("Training data:");
    println!("  Text length: {} characters", text.len());
    println!("  Training samples: {}\n", data.len());

    // 3. 评估初始损失
    let trainer = TransformerLMTrainer::new(0.001);
    let initial_loss = trainer.evaluate(&model, &data);
    println!("Before training:");
    println!("  Loss: {:.4}\n", initial_loss);

    // 4. 训练
    let optimizer_config = OptimizerConfig::sgd(0.001);
    let optimizer = SGD::new(optimizer_config);

    println!("Training...");
    let epochs = 10;
    for epoch in 0..epochs {
        let loss = trainer.train_epoch(&mut model, &data, &optimizer);
        if epoch % 2 == 0 {
            println!("  Epoch {}/{}: loss = {:.4}", epoch + 1, epochs, loss);
        }
    }

    // 5. 训练后评估
    let final_loss = trainer.evaluate(&model, &data);
    println!("\nAfter training:");
    println!("  Loss: {:.4}", final_loss);
    println!("  Improvement: {:.2}%\n", (initial_loss - final_loss) / initial_loss * 100.0);

    // 6. 保存 checkpoint
    let checkpoint_path = "checkpoints/transformer_tiny.ckpt";
    println!("Saving checkpoint to: {}", checkpoint_path);
    match model.save_checkpoint(checkpoint_path, epochs, final_loss) {
        Ok(_) => println!("✓ Checkpoint saved successfully\n"),
        Err(e) => println!("✗ Failed to save checkpoint: {}\n", e),
    }

    // 7. 生成测试（训练后）
    println!("Generation test (after training):");
    let start: Vec<usize> = "hello world"
        .bytes()
        .map(|b| b as usize)
        .take(config.max_seq_len)
        .collect();

    let generated = model.generate(&start, 20);

    print!("  Generated: \"");
    for &token in &generated {
        if token < 128 {
            print!("{}", token as u8 as char);
        }
    }
    println!("\"\n");

    // 8. 测试加载 checkpoint
    println!("Testing checkpoint loading...");
    match TransformerLM::load_checkpoint(checkpoint_path) {
        Ok((loaded_model, metadata)) => {
            println!("✓ Checkpoint loaded successfully");
            println!("  Model type: {}", metadata.model_type);
            println!("  Epoch: {}", metadata.epoch);
            println!("  Loss: {:.4}", metadata.loss);
            println!("  Timestamp: {}\n", metadata.timestamp);

            // 验证加载的模型
            let loaded_loss = trainer.evaluate(&loaded_model, &data);
            println!("Loaded model evaluation:");
            println!("  Loss: {:.4}", loaded_loss);
            println!("  Matches saved loss: {}\n", (loaded_loss - final_loss).abs() < 1e-4);

            // 生成测试（加载后）
            println!("Generation test (after loading):");
            let generated_loaded = loaded_model.generate(&start, 20);

            print!("  Generated: \"");
            for &token in &generated_loaded {
                if token < 128 {
                    print!("{}", token as u8 as char);
                }
            }
            println!("\"\n");
        }
        Err(e) => println!("✗ Failed to load checkpoint: {}\n", e),
    }
}

// ==================== 工具函数 ====================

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

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&x| (x - max_logit).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.iter().map(|&x| x / sum).collect()
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .map(|(idx, _)| idx)
        .unwrap()
}
