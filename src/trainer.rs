use crate::gpt::GPT;
use std::time::Instant;

/// 训练配置
#[derive(Debug, Clone)]
pub struct TrainingConfig {
    pub batch_size: usize,
    pub learning_rate: f32,
    pub num_epochs: usize,
    pub eval_interval: usize,  // 每隔多少步评估一次
    pub save_interval: usize,  // 每隔多少步保存一次
}

impl TrainingConfig {
    pub fn default() -> Self {
        Self {
            batch_size: 4,
            learning_rate: 3e-4,
            num_epochs: 10,
            eval_interval: 100,
            save_interval: 500,
        }
    }
}

/// 训练数据批次
pub struct Batch {
    pub inputs: Vec<Vec<usize>>,   // (batch_size, seq_len)
    pub targets: Vec<Vec<usize>>,  // (batch_size, seq_len)
}

/// 简单的训练器（仅用于演示）
pub struct Trainer {
    pub config: TrainingConfig,
}

impl Trainer {
    pub fn new(config: TrainingConfig) -> Self {
        Self { config }
    }

    /// 训练一个 epoch
    pub fn train_epoch(
        &self,
        model: &mut GPT,
        data: &[Vec<usize>],
        epoch: usize,
    ) -> f32 {
        let mut total_loss = 0.0;
        let mut num_batches = 0;

        let batches = self.create_batches(data);

        for (step, batch) in batches.iter().enumerate() {
            let batch_loss = self.train_step(model, batch);
            total_loss += batch_loss;
            num_batches += 1;

            if step % 10 == 0 {
                println!("  Epoch {}, Step {}: loss = {:.4}", epoch, step, batch_loss);
            }
        }

        total_loss / num_batches as f32
    }

    /// 训练一步
    fn train_step(&self, model: &mut GPT, batch: &Batch) -> f32 {
        let mut total_loss = 0.0;

        // 对 batch 中的每个样本计算损失
        for i in 0..batch.inputs.len() {
            let logits = model.forward(&batch.inputs[i]);
            let loss = model.compute_loss(&logits, &batch.targets[i]);
            total_loss += loss;

            // 这里应该有反向传播和参数更新
            // 但为了演示，我们只计算损失
        }

        total_loss / batch.inputs.len() as f32
    }

    /// 创建训练批次
    fn create_batches(&self, data: &[Vec<usize>]) -> Vec<Batch> {
        let mut batches = Vec::new();

        for chunk in data.chunks(self.config.batch_size) {
            let mut inputs = Vec::new();
            let mut targets = Vec::new();

            for seq in chunk {
                if seq.len() < 2 {
                    continue;
                }

                // input: 序列前 n-1 个 token
                // target: 序列后 n-1 个 token（预测下一个 token）
                inputs.push(seq[..seq.len() - 1].to_vec());
                targets.push(seq[1..].to_vec());
            }

            if !inputs.is_empty() {
                batches.push(Batch { inputs, targets });
            }
        }

        batches
    }

    /// 评估模型
    pub fn evaluate(&self, model: &GPT, data: &[Vec<usize>]) -> f32 {
        let mut total_loss = 0.0;
        let mut num_samples = 0;

        for seq in data {
            if seq.len() < 2 {
                continue;
            }

            let input = &seq[..seq.len() - 1];
            let target = &seq[1..];

            let logits = model.forward(input);
            let loss = model.compute_loss(&logits, target);

            total_loss += loss;
            num_samples += 1;
        }

        if num_samples == 0 {
            return 0.0;
        }

        total_loss / num_samples as f32
    }
}

/// 数据集准备
pub struct Dataset {
    pub train_data: Vec<Vec<usize>>,
    pub val_data: Vec<Vec<usize>>,
}

impl Dataset {
    /// 从文本创建字符级数据集
    pub fn from_text(text: &str, seq_len: usize, train_split: f32) -> Self {
        // 字符级别的简单编码
        let mut char_to_id = std::collections::HashMap::new();
        let mut id_to_char = std::collections::HashMap::new();
        let mut next_id = 0;

        // 构建词汇表
        for ch in text.chars() {
            if !char_to_id.contains_key(&ch) {
                char_to_id.insert(ch, next_id);
                id_to_char.insert(next_id, ch);
                next_id += 1;
            }
        }

        println!("Vocabulary size: {}", char_to_id.len());

        // 编码文本
        let token_ids: Vec<usize> = text.chars()
            .filter_map(|ch| char_to_id.get(&ch).copied())
            .collect();

        // 分割成序列
        let mut sequences = Vec::new();
        for i in 0..token_ids.len().saturating_sub(seq_len) {
            sequences.push(token_ids[i..i + seq_len + 1].to_vec());
        }

        // 划分训练集和验证集
        let split_idx = (sequences.len() as f32 * train_split) as usize;
        let train_data = sequences[..split_idx].to_vec();
        let val_data = sequences[split_idx..].to_vec();

        println!("Train sequences: {}", train_data.len());
        println!("Val sequences: {}", val_data.len());

        Self {
            train_data,
            val_data,
        }
    }

    /// 创建莎士比亚数据集（经典演示数据）
    pub fn shakespeare_sample() -> &'static str {
        // 莎士比亚《哈姆雷特》片段
        "To be, or not to be, that is the question:\n\
         Whether 'tis nobler in the mind to suffer\n\
         The slings and arrows of outrageous fortune,\n\
         Or to take arms against a sea of troubles\n\
         And by opposing end them. To die—to sleep,\n\
         No more; and by a sleep to say we end\n\
         The heart-ache and the thousand natural shocks\n\
         That flesh is heir to: 'tis a consummation\n\
         Devoutly to be wish'd. To die, to sleep;\n\
         To sleep, perchance to dream—ay, there's the rub:\n\
         For in that sleep of death what dreams may come,\n\
         When we have shuffled off this mortal coil,\n\
         Must give us pause—there's the respect\n\
         That makes calamity of so long life.\n\
         For who would bear the whips and scorns of time,\n\
         Th'oppressor's wrong, the proud man's contumely,\n\
         The pangs of dispriz'd love, the law's delay,\n\
         The insolence of office, and the spurns\n\
         That patient merit of th'unworthy takes,\n\
         When he himself might his quietus make\n\
         With a bare bodkin? Who would fardels bear,\n\
         To grunt and sweat under a weary life,\n\
         But that the dread of something after death,\n\
         The undiscovere'd country, from whose bourn\n\
         No traveller returns, puzzles the will,\n\
         And makes us rather bear those ills we have\n\
         Than fly to others that we know not of?\n\
         Thus conscience doth make cowards of us all,\n\
         And thus the native hue of resolution\n\
         Is sicklied o'er with the pale cast of thought,\n\
         And enterprises of great pith and moment\n\
         With this regard their currents turn awry\n\
         And lose the name of action."
    }

    /// 创建简单的重复模式数据集（用于快速测试）
    pub fn simple_patterns() -> Self {
        // 创建简单的数字模式
        let patterns = vec![
            // 递增序列
            vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            vec![2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            // 递减序列
            vec![10, 9, 8, 7, 6, 5, 4, 3, 2, 1],
            vec![9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
            // 重复模式
            vec![1, 2, 1, 2, 1, 2, 1, 2, 1, 2],
            vec![0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            vec![1, 2, 3, 1, 2, 3, 1, 2, 3, 1],
        ];

        // 扩展数据集（重复多次）
        let mut train_data = Vec::new();
        let mut val_data = Vec::new();

        for _ in 0..50 {  // 重复 50 次
            for pattern in &patterns {
                train_data.push(pattern.clone());
            }
        }

        // 创建一些验证数据
        for pattern in &patterns[..3] {
            val_data.push(pattern.clone());
        }

        Self {
            train_data,
            val_data,
        }
    }
}

/// 训练演示
pub fn demo_training() {
    println!("🎓 GPT Training Demo\n");

    // 1. 创建小型模型
    println!("Creating tiny GPT model...");
    let config = crate::gpt::GPTConfig::tiny();
    let mut model = GPT::new(config.clone(), false);

    let params = model.count_parameters();
    println!("  Parameters: {}", params);
    println!("  Config: {:?}\n", config);

    // 2. 准备训练数据
    println!("Preparing training data...");
    let dataset = Dataset::simple_patterns();
    println!("  Train samples: {}", dataset.train_data.len());
    println!("  Val samples: {}\n", dataset.val_data.len());

    // 3. 训练前评估
    let trainer = Trainer::new(TrainingConfig::default());
    println!("Before training:");
    let initial_loss = trainer.evaluate(&model, &dataset.val_data);
    println!("  Validation loss: {:.4}\n", initial_loss);

    // 4. 训练
    println!("Training...");
    let start = Instant::now();

    for epoch in 0..3 {
        println!("\nEpoch {}:", epoch + 1);
        let train_loss = trainer.train_epoch(&mut model, &dataset.train_data, epoch + 1);
        let val_loss = trainer.evaluate(&model, &dataset.val_data);

        println!("  Train loss: {:.4}", train_loss);
        println!("  Val loss: {:.4}", val_loss);
    }

    let duration = start.elapsed();
    println!("\nTraining completed in {:.2}s\n", duration.as_secs_f32());

    // 5. 生成测试
    println!("Generation test:");
    let test_input = vec![0, 1, 2];
    println!("  Input: {:?}", test_input);

    let generated = model.generate_greedy(&test_input, 7);
    println!("  Generated (greedy): {:?}", generated);

    let generated_temp = model.generate_with_temperature(&test_input, 7, 0.8);
    println!("  Generated (temp=0.8): {:?}", generated_temp);
}
