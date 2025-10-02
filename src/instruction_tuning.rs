/// 指令微调模块 (Instruction Finetuning / Supervised Finetuning)
///
/// 支持常见的指令格式：
/// - Alpaca 格式
/// - ChatML 格式
/// - 自定义格式

use crate::transformer_lm::{TransformerLM, TransformerLMTrainer};
use crate::optimizer::{SGD, OptimizerConfig};
use std::fs;

/// 指令数据样本
#[derive(Debug, Clone)]
pub struct InstructionSample {
    pub instruction: String,
    pub input: Option<String>,
    pub output: String,
}

impl InstructionSample {
    pub fn new(instruction: String, output: String) -> Self {
        Self {
            instruction,
            input: None,
            output,
        }
    }

    pub fn with_input(instruction: String, input: String, output: String) -> Self {
        Self {
            instruction,
            input: Some(input),
            output,
        }
    }
}

/// 提示模板类型
#[derive(Debug, Clone)]
pub enum PromptTemplate {
    /// Alpaca 格式
    Alpaca,
    /// ChatML 格式
    ChatML,
    /// 简单格式
    Simple,
}

impl PromptTemplate {
    /// 格式化单个样本
    pub fn format(&self, sample: &InstructionSample) -> String {
        match self {
            PromptTemplate::Alpaca => {
                if let Some(ref input) = sample.input {
                    format!(
                        "Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.\n\n### Instruction:\n{}\n\n### Input:\n{}\n\n### Response:\n{}",
                        sample.instruction, input, sample.output
                    )
                } else {
                    format!(
                        "Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n{}\n\n### Response:\n{}",
                        sample.instruction, sample.output
                    )
                }
            }
            PromptTemplate::ChatML => {
                let input_part = if let Some(ref input) = sample.input {
                    format!("\n{}", input)
                } else {
                    String::new()
                };
                format!(
                    "<|im_start|>user\n{}{}<|im_end|>\n<|im_start|>assistant\n{}<|im_end|>",
                    sample.instruction, input_part, sample.output
                )
            }
            PromptTemplate::Simple => {
                let input_part = if let Some(ref input) = sample.input {
                    format!(" {}", input)
                } else {
                    String::new()
                };
                format!(
                    "Instruction: {}{}\nResponse: {}",
                    sample.instruction, input_part, sample.output
                )
            }
        }
    }

    /// 格式化推理提示（不包含输出）
    pub fn format_prompt(&self, instruction: &str, input: Option<&str>) -> String {
        match self {
            PromptTemplate::Alpaca => {
                if let Some(input_text) = input {
                    format!(
                        "Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.\n\n### Instruction:\n{}\n\n### Input:\n{}\n\n### Response:\n",
                        instruction, input_text
                    )
                } else {
                    format!(
                        "Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n{}\n\n### Response:\n",
                        instruction
                    )
                }
            }
            PromptTemplate::ChatML => {
                let input_part = if let Some(input_text) = input {
                    format!("\n{}", input_text)
                } else {
                    String::new()
                };
                format!(
                    "<|im_start|>user\n{}{}<|im_end|>\n<|im_start|>assistant\n",
                    instruction, input_part
                )
            }
            PromptTemplate::Simple => {
                let input_part = if let Some(input_text) = input {
                    format!(" {}", input_text)
                } else {
                    String::new()
                };
                format!("Instruction: {}{}\nResponse: ", instruction, input_part)
            }
        }
    }
}

/// 指令微调数据集
pub struct InstructionDataset {
    pub samples: Vec<InstructionSample>,
    pub template: PromptTemplate,
}

impl InstructionDataset {
    pub fn new(samples: Vec<InstructionSample>, template: PromptTemplate) -> Self {
        Self { samples, template }
    }

    /// 创建示例数据集
    pub fn create_example_dataset() -> Self {
        let samples = vec![
            InstructionSample::new(
                "What is the capital of France?".to_string(),
                "The capital of France is Paris.".to_string(),
            ),
            InstructionSample::new(
                "Translate 'hello' to Spanish.".to_string(),
                "The Spanish translation of 'hello' is 'hola'.".to_string(),
            ),
            InstructionSample::new(
                "What is 2 + 2?".to_string(),
                "2 + 2 equals 4.".to_string(),
            ),
            InstructionSample::new(
                "Name a primary color.".to_string(),
                "Red is a primary color.".to_string(),
            ),
            InstructionSample::new(
                "Complete the sentence: The sky is".to_string(),
                "The sky is blue.".to_string(),
            ),
            InstructionSample::new(
                "What comes after Monday?".to_string(),
                "Tuesday comes after Monday.".to_string(),
            ),
            InstructionSample::new(
                "Spell 'cat' backwards.".to_string(),
                "Cat spelled backwards is 'tac'.".to_string(),
            ),
            InstructionSample::new(
                "What is the opposite of hot?".to_string(),
                "The opposite of hot is cold.".to_string(),
            ),
        ];

        Self::new(samples, PromptTemplate::Simple)
    }

    /// 从 JSON 加载（简化版本）
    pub fn from_json_file(path: &str, template: PromptTemplate) -> std::io::Result<Self> {
        let content = fs::read_to_string(path)?;
        // 这里简化处理，实际应该用 serde_json
        // 暂时返回示例数据集
        Ok(Self::create_example_dataset())
    }

    /// 准备训练数据
    pub fn prepare_training_data(&self, context_length: usize) -> Vec<(Vec<usize>, usize)> {
        let mut training_data = Vec::new();

        for sample in &self.samples {
            let formatted = self.template.format(sample);
            let bytes: Vec<usize> = formatted.bytes().map(|b| b as usize).collect();

            // 创建训练样本
            for i in 0..bytes.len().saturating_sub(context_length) {
                let context = bytes[i..i + context_length].to_vec();
                let target = bytes[i + context_length];
                training_data.push((context, target));
            }
        }

        training_data
    }

    /// 获取样本数量
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }
}

/// 指令微调训练器
pub struct InstructionFinetuner {
    pub template: PromptTemplate,
    pub learning_rate: f32,
    pub epochs: usize,
}

impl InstructionFinetuner {
    pub fn new(template: PromptTemplate, learning_rate: f32, epochs: usize) -> Self {
        Self {
            template,
            learning_rate,
            epochs,
        }
    }

    /// 微调模型
    pub fn finetune(
        &self,
        model: &mut TransformerLM,
        dataset: &InstructionDataset,
    ) -> Vec<f32> {
        println!("📚 Starting Instruction Finetuning\n");

        println!("Dataset:");
        println!("  Samples: {}", dataset.len());
        println!("  Template: {:?}", self.template);
        println!("  Learning rate: {}", self.learning_rate);
        println!("  Epochs: {}\n", self.epochs);

        // 准备训练数据
        let training_data = dataset.prepare_training_data(model.config.max_seq_len);
        println!("Prepared {} training samples\n", training_data.len());

        // 创建训练器和优化器
        let trainer = TransformerLMTrainer::new(self.learning_rate);
        let optimizer_config = OptimizerConfig::sgd(self.learning_rate);
        let optimizer = SGD::new(optimizer_config);

        // 初始评估
        let initial_loss = trainer.evaluate(model, &training_data);
        println!("Before finetuning:");
        println!("  Loss: {:.4}\n", initial_loss);

        // 训练
        println!("Finetuning...");
        let mut losses = Vec::new();

        for epoch in 0..self.epochs {
            let loss = trainer.train_epoch(model, &training_data, &optimizer);
            losses.push(loss);

            if epoch % 2 == 0 || epoch == self.epochs - 1 {
                println!("  Epoch {}/{}: loss = {:.4}", epoch + 1, self.epochs, loss);
            }
        }

        // 最终评估
        let final_loss = trainer.evaluate(model, &training_data);
        println!("\nAfter finetuning:");
        println!("  Loss: {:.4}", final_loss);
        println!("  Improvement: {:.2}%\n", (initial_loss - final_loss) / initial_loss * 100.0);

        losses
    }

    /// 测试微调后的模型
    pub fn test_model(&self, model: &TransformerLM, test_instructions: &[(&str, Option<&str>)]) {
        println!("🧪 Testing finetuned model\n");

        for (i, (instruction, input)) in test_instructions.iter().enumerate() {
            println!("Test {}: {}", i + 1, instruction);
            if let Some(input_text) = input {
                println!("Input: {}", input_text);
            }

            // 格式化提示
            let prompt = self.template.format_prompt(instruction, *input);
            let prompt_tokens: Vec<usize> = prompt.bytes().map(|b| b as usize).collect();

            // 取最后 context_length 个 token 作为输入
            let context_len = model.config.max_seq_len;
            let start = if prompt_tokens.len() >= context_len {
                prompt_tokens.len() - context_len
            } else {
                0
            };
            let context = prompt_tokens[start..].to_vec();

            // 生成响应
            let generated = model.generate(&context, 30);

            // 打印生成的文本
            print!("Response: \"");
            for &token in &generated[context.len()..] {
                if token < 128 {
                    print!("{}", token as u8 as char);
                }
            }
            println!("\"\n");
        }
    }
}

/// 指令微调演示
pub fn demo_instruction_finetuning() {
    use crate::transformer_lm::{TransformerLM, TransformerLMConfig};

    println!("🎯 Instruction Finetuning Demo\n");

    // 1. 创建或加载模型
    let config = TransformerLMConfig::tiny();
    let mut model = TransformerLM::new(config.clone());

    println!("Model Configuration:");
    println!("  vocab_size: {}", config.vocab_size);
    println!("  d_model: {}", config.d_model);
    println!("  n_heads: {}", config.n_heads);
    println!("  n_layers: {}", config.n_layers);
    println!("  max_seq_len: {}\n", config.max_seq_len);

    // 2. 创建指令数据集
    let dataset = InstructionDataset::create_example_dataset();

    println!("Example instruction samples:");
    for (i, sample) in dataset.samples.iter().take(3).enumerate() {
        println!("  {}. Instruction: {}", i + 1, sample.instruction);
        println!("     Output: {}\n", sample.output);
    }

    // 3. 执行微调
    let finetuner = InstructionFinetuner::new(
        PromptTemplate::Simple,
        0.01,
        20,
    );

    let _losses = finetuner.finetune(&mut model, &dataset);

    // 4. 保存微调后的模型
    let checkpoint_path = "checkpoints/instruction_tuned.ckpt";
    match model.save_checkpoint(checkpoint_path, 20, 0.0) {
        Ok(_) => println!("✓ Finetuned model saved to {}\n", checkpoint_path),
        Err(e) => println!("✗ Failed to save: {}\n", e),
    }

    // 5. 测试微调后的模型
    let test_instructions = vec![
        ("What is the capital of France?", None),
        ("What is 2 + 2?", None),
        ("Translate 'hello' to Spanish.", None),
    ];

    finetuner.test_model(&model, &test_instructions);

    // 6. 展示不同模板
    println!("📝 Template Examples\n");

    let example = InstructionSample::new(
        "Summarize this text.".to_string(),
        "This is a summary.".to_string(),
    );

    println!("Simple template:");
    println!("{}\n", PromptTemplate::Simple.format(&example));

    println!("Alpaca template:");
    println!("{}\n", PromptTemplate::Alpaca.format(&example));

    println!("ChatML template:");
    println!("{}\n", PromptTemplate::ChatML.format(&example));
}

/// 从已有 checkpoint 继续微调
pub fn demo_finetune_from_checkpoint() {
    use crate::transformer_lm::TransformerLM;

    println!("🔄 Finetuning from Checkpoint\n");

    // 1. 加载预训练模型
    let checkpoint_path = "checkpoints/transformer_tiny.ckpt";

    match TransformerLM::load_checkpoint(checkpoint_path) {
        Ok((mut model, metadata)) => {
            println!("✓ Loaded checkpoint:");
            println!("  Epoch: {}", metadata.epoch);
            println!("  Loss: {:.4}\n", metadata.loss);

            // 2. 准备指令数据
            let dataset = InstructionDataset::create_example_dataset();

            // 3. 微调
            let finetuner = InstructionFinetuner::new(
                PromptTemplate::Simple,
                0.005,  // 较小的学习率用于微调
                15,
            );

            finetuner.finetune(&mut model, &dataset);

            // 4. 保存微调后的模型
            let new_checkpoint = "checkpoints/instruction_tuned_from_pretrained.ckpt";
            match model.save_checkpoint(new_checkpoint, 15, 0.0) {
                Ok(_) => println!("✓ Saved to {}\n", new_checkpoint),
                Err(e) => println!("✗ Failed: {}\n", e),
            }

            // 5. 测试
            let test_instructions = vec![
                ("What comes after Monday?", None),
                ("Name a primary color.", None),
            ];

            finetuner.test_model(&model, &test_instructions);
        }
        Err(e) => {
            println!("✗ Failed to load checkpoint: {}", e);
            println!("  Run 'cargo run demo transformer' first to create a checkpoint\n");
        }
    }
}
