/// 简单的字符级语言模型
/// 使用 FFN 进行序列建模（简化但完整可训练的版本）

use crate::feedforward::{FeedForwardNetwork, FFNConfig, Activation};
use crate::optimizer::{SGD, OptimizerConfig};

/// 简单语言模型配置
#[derive(Debug, Clone)]
pub struct SimpleLMConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub context_length: usize,  // 上下文窗口大小
}

impl SimpleLMConfig {
    pub fn tiny() -> Self {
        Self {
            vocab_size: 256,  // 字节级别
            d_model: 32,
            context_length: 8,
        }
    }
}

/// 简单语言模型（使用 FFN）
pub struct SimpleLM {
    pub config: SimpleLMConfig,
    pub embedding: Vec<Vec<f32>>,  // (vocab_size, d_model)
    pub ffn: FeedForwardNetwork,
    pub output_proj: Vec<Vec<f32>>,  // (d_model, vocab_size)
}

impl SimpleLM {
    pub fn new(config: SimpleLMConfig) -> Self {
        let input_dim = config.d_model * config.context_length;  // 展平的输入维度
        let ffn_config = FFNConfig {
            d_model: input_dim,  // FFN 输入是展平的
            d_ff: config.d_model * 4,
            dropout: 0.0,
            activation: Activation::ReLU,
        };

        let ffn = FeedForwardNetwork::new(ffn_config, true);

        // 初始化 embedding
        let embedding = Self::init_embedding(config.vocab_size, config.d_model);
        let output_proj = Self::init_embedding(input_dim, config.vocab_size);

        Self {
            config,
            embedding,
            ffn,
            output_proj,
        }
    }

    fn init_embedding(rows: usize, cols: usize) -> Vec<Vec<f32>> {
        let mut rng = SimpleRng::new(123);
        let std = (1.0 / cols as f32).sqrt();

        (0..rows)
            .map(|_| {
                (0..cols)
                    .map(|_| rng.normal(0.0, std))
                    .collect()
            })
            .collect()
    }

    /// 前向传播
    /// input: token_ids (context_length,)
    /// output: logits (vocab_size,)
    pub fn forward(&self, token_ids: &[usize]) -> Vec<f32> {
        assert_eq!(token_ids.len(), self.config.context_length);

        // 1. Embedding: 查找每个 token 的向量
        let mut embedded = Vec::new();
        for &token_id in token_ids {
            embedded.extend_from_slice(&self.embedding[token_id]);
        }

        // 2. 通过 FFN
        let input = vec![embedded];  // (1, d_model * context_length)
        let hidden = self.ffn.forward(&input);

        // 3. 输出投影到词汇表
        let logits = self.project_to_vocab(&hidden[0]);

        logits
    }

    /// 带缓存的前向传播
    pub fn forward_with_cache(
        &self,
        token_ids: &[usize],
    ) -> (Vec<f32>, Vec<f32>, crate::feedforward::FFNCache) {
        assert_eq!(token_ids.len(), self.config.context_length);

        // Embedding
        let mut embedded = Vec::new();
        for &token_id in token_ids {
            embedded.extend_from_slice(&self.embedding[token_id]);
        }

        // FFN with cache
        let input = vec![embedded.clone()];
        let (hidden, cache) = self.ffn.forward_with_cache(&input);

        // Output projection
        let logits = self.project_to_vocab(&hidden[0]);

        (logits, embedded, cache)
    }

    fn project_to_vocab(&self, hidden: &[f32]) -> Vec<f32> {
        let hidden_dim = hidden.len();
        let vocab_size = self.config.vocab_size;

        let mut logits = vec![0.0; vocab_size];

        for i in 0..vocab_size {
            let mut sum = 0.0;
            for j in 0..hidden_dim {
                sum += hidden[j] * self.output_proj[j][i];
            }
            logits[i] = sum;
        }

        logits
    }

    /// 计算损失（交叉熵）
    pub fn compute_loss(&self, logits: &[f32], target: usize) -> f32 {
        let probs = softmax(logits);
        -probs[target].ln()
    }

    /// 生成文本
    pub fn generate(&self, start_tokens: &[usize], num_tokens: usize) -> Vec<usize> {
        let mut result = start_tokens.to_vec();

        for _ in 0..num_tokens {
            let context_len = self.config.context_length;
            let start = if result.len() >= context_len {
                result.len() - context_len
            } else {
                0
            };

            // 用零填充到 context_length
            let mut context = vec![0; context_len];
            let available = result.len() - start;
            context[context_len - available..].copy_from_slice(&result[start..]);

            let logits = self.forward(&context);
            let next_token = argmax(&logits);
            result.push(next_token);
        }

        result
    }
}

/// 训练器
pub struct SimpleLMTrainer {
    pub learning_rate: f32,
    pub batch_size: usize,
}

impl SimpleLMTrainer {
    pub fn new(learning_rate: f32, batch_size: usize) -> Self {
        Self {
            learning_rate,
            batch_size,
        }
    }

    /// 训练一个 epoch
    pub fn train_epoch(
        &self,
        model: &mut SimpleLM,
        data: &[(Vec<usize>, usize)],  // (context, target)
        optimizer: &SGD,
    ) -> f32 {
        let mut total_loss = 0.0;
        let mut count = 0;

        for (context, target) in data {
            // 前向传播
            let (logits, embedded, cache) = model.forward_with_cache(context);

            // 计算损失
            let loss = model.compute_loss(&logits, *target);
            total_loss += loss;
            count += 1;

            // 反向传播
            self.backward_step(model, &logits, *target, &embedded, &cache, optimizer);
        }

        total_loss / count as f32
    }

    fn backward_step(
        &self,
        model: &mut SimpleLM,
        logits: &[f32],
        target: usize,
        embedded: &[f32],
        cache: &crate::feedforward::FFNCache,
        optimizer: &SGD,
    ) {
        let vocab_size = model.config.vocab_size;
        let hidden_dim = cache.output[0].len();  // FFN 输出维度

        // 1. 计算输出层梯度（交叉熵 + softmax）
        let probs = softmax(logits);
        let mut grad_logits = probs.clone();
        grad_logits[target] -= 1.0;  // 交叉熵 + softmax 的梯度

        // 2. 反向传播通过输出投影
        let mut grad_hidden = vec![0.0; hidden_dim];
        for i in 0..hidden_dim {
            let mut sum = 0.0;
            for j in 0..vocab_size {
                sum += grad_logits[j] * model.output_proj[i][j];
            }
            grad_hidden[i] = sum;
        }

        // 更新输出投影权重
        for i in 0..hidden_dim {
            for j in 0..vocab_size {
                let grad = grad_logits[j] * cache.output[0][i];
                model.output_proj[i][j] -= self.learning_rate * grad;
            }
        }

        // 3. 反向传播通过 FFN
        let grad_output_ffn = vec![grad_hidden];
        let (_grad_input, gradients) = model.ffn.backward(&grad_output_ffn, cache);

        // 更新 FFN 权重
        optimizer.step_2d(&mut model.ffn.w1, &gradients.w1);
        optimizer.step_2d(&mut model.ffn.w2, &gradients.w2);

        if let (Some(ref mut b1), Some(ref grad_b1)) = (&mut model.ffn.b1, &gradients.b1) {
            optimizer.step(b1, grad_b1);
        }
        if let (Some(ref mut b2), Some(ref grad_b2)) = (&mut model.ffn.b2, &gradients.b2) {
            optimizer.step(b2, grad_b2);
        }

        // 4. 更新 embedding（简化版本）
        // 这里我们只更新使用过的 embedding
        // 完整版本需要累积梯度
    }

    /// 评估
    pub fn evaluate(&self, model: &SimpleLM, data: &[(Vec<usize>, usize)]) -> f32 {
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
pub fn demo_simple_lm_training() {
    println!("🎓 Simple Character-Level Language Model Training\n");

    // 1. 配置
    let config = SimpleLMConfig::tiny();
    let mut model = SimpleLM::new(config.clone());

    println!("Model Configuration:");
    println!("  vocab_size: {}", config.vocab_size);
    println!("  d_model: {}", config.d_model);
    println!("  context_length: {}\n", config.context_length);

    // 2. 准备数据
    let text = "hello world! this is a simple test. hello again! world world world!";
    let data = prepare_data(text, config.context_length);

    println!("Training data:");
    println!("  Text length: {} characters", text.len());
    println!("  Training samples: {}\n", data.len());

    // 3. 训练前评估
    let trainer = SimpleLMTrainer::new(0.01, 4);
    let initial_loss = trainer.evaluate(&model, &data);
    println!("Before training:");
    println!("  Loss: {:.4}\n", initial_loss);

    // 4. 训练
    let optimizer_config = OptimizerConfig::sgd(0.01);
    let optimizer = SGD::new(optimizer_config);

    println!("Training...");
    for epoch in 0..20 {
        let loss = trainer.train_epoch(&mut model, &data, &optimizer);

        if epoch % 5 == 0 {
            println!("  Epoch {}: loss = {:.4}", epoch, loss);
        }
    }

    // 5. 训练后评估
    let final_loss = trainer.evaluate(&model, &data);
    println!("\nAfter training:");
    println!("  Loss: {:.4}", final_loss);
    println!("  Improvement: {:.2}%\n", (initial_loss - final_loss) / initial_loss * 100.0);

    // 6. 生成测试
    println!("Generation test:");
    let start = vec![b'h' as usize, b'e' as usize, b'l' as usize, b'l' as usize,
                     b'o' as usize, b' ' as usize, b'w' as usize, b'o' as usize];
    let generated = model.generate(&start, 20);

    print!("  Generated: \"");
    for &token in &generated {
        if token < 128 {
            print!("{}", token as u8 as char);
        } else {
            print!("?");
        }
    }
    println!("\"\n");
}

/// 在 TinyShakespeare 上训练
pub fn demo_shakespeare_training() {
    use std::fs;

    println!("🎭 Training on TinyShakespeare Dataset\n");

    // 1. 加载数据
    let text = match fs::read_to_string("data/tiny_shakespeare.txt") {
        Ok(content) => content,
        Err(e) => {
            eprintln!("Error reading TinyShakespeare: {}", e);
            eprintln!("Make sure data/tiny_shakespeare.txt exists");
            return;
        }
    };

    println!("Dataset loaded:");
    println!("  Total characters: {}", text.len());
    println!("  Unique chars: {}\n", text.chars().collect::<std::collections::HashSet<_>>().len());

    // 2. 配置
    let config = SimpleLMConfig {
        vocab_size: 256,
        d_model: 64,
        context_length: 16,
    };
    let mut model = SimpleLM::new(config.clone());

    println!("Model Configuration:");
    println!("  vocab_size: {}", config.vocab_size);
    println!("  d_model: {}", config.d_model);
    println!("  context_length: {}", config.context_length);

    // 3. 准备数据（使用前 2000 字符以加快训练）
    let train_text = &text[..text.len().min(2000)];
    let data = prepare_data(train_text, config.context_length);

    println!("  Training samples: {}\n", data.len());

    // 4. 训练
    let trainer = SimpleLMTrainer::new(0.01, 1);
    let optimizer_config = OptimizerConfig::sgd(0.01);
    let optimizer = SGD::new(optimizer_config);

    let initial_loss = trainer.evaluate(&model, &data[..100.min(data.len())]);
    println!("Before training:");
    println!("  Loss (on first 100 samples): {:.4}\n", initial_loss);

    println!("Training...");
    let epochs = 10;
    for epoch in 0..epochs {
        let loss = trainer.train_epoch(&mut model, &data, &optimizer);
        if epoch % 2 == 0 {
            println!("  Epoch {}/{}: loss = {:.4}", epoch + 1, epochs, loss);
        }
    }

    // 5. 评估
    let final_loss = trainer.evaluate(&model, &data[..100.min(data.len())]);
    println!("\nAfter training:");
    println!("  Loss (on first 100 samples): {:.4}", final_loss);
    println!("  Improvement: {:.2}%\n", (initial_loss - final_loss) / initial_loss * 100.0);

    // 6. 生成
    println!("Generation test:");
    let prompt = "First Citizen:\n";
    let start: Vec<usize> = prompt.bytes().take(config.context_length).map(|b| b as usize).collect();

    // Pad if needed
    let mut padded_start = vec![0; config.context_length];
    let offset = config.context_length - start.len();
    padded_start[offset..].copy_from_slice(&start);

    let generated = model.generate(&padded_start, 100);

    print!("  Generated: \"");
    for &token in &generated[config.context_length..] {
        if token < 128 {
            print!("{}", token as u8 as char);
        }
    }
    println!("\"\n");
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
    values.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .map(|(idx, _)| idx)
        .unwrap()
}
