// 测试管理模块
// 提供统一的测试入口和工具函数

use std::time::Instant;

/// 测试类型
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TestType {
    Matrix,
    Tokenizer,
    Embedding,
    All,
}

impl TestType {
    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "matrix" => Some(Self::Matrix),
            "tokenizer" => Some(Self::Tokenizer),
            "embedding" => Some(Self::Embedding),
            "all" => Some(Self::All),
            _ => None,
        }
    }

    pub fn description(&self) -> &'static str {
        match self {
            Self::Matrix => "Matrix operations (GPU accelerated)",
            Self::Tokenizer => "BPE tokenizer",
            Self::Embedding => "Embedding layers",
            Self::All => "All tests",
        }
    }
}

/// 运行指定的测试
pub fn run_test(test_type: TestType) {
    println!("🚀 Running: {}\n", test_type.description());
    let start = Instant::now();

    match test_type {
        TestType::Matrix => {
            println!("Run: cargo test test_matrix_ops");
        }
        TestType::Tokenizer => {
            println!("Run: cargo test test_bpe_tokenizer");
        }
        TestType::Embedding => {
            println!("Run: cargo test test_embedding_layers");
        }
        TestType::All => {
            println!("Run: cargo test");
        }
    }

    let duration = start.elapsed();
    println!("\n✨ Completed in {:?}", duration);
}

/// 打印可用的测试列表
pub fn print_available_tests() {
    println!("📋 Available Tests:\n");

    let tests = vec![
        TestType::Matrix,
        TestType::Tokenizer,
        TestType::Embedding,
        TestType::All,
    ];

    for test in tests {
        println!("  {:?}  - {}", test, test.description());
    }

    println!("\nUsage:");
    println!("  cargo test                  - Run all tests");
    println!("  cargo test test_matrix_ops  - Run matrix tests");
    println!("  cargo test test_tokenizer   - Run tokenizer tests");
    println!("  cargo test test_embedding   - Run embedding tests");
    println!("\nDemo commands:");
    println!("  cargo run demo matrix");
    println!("  cargo run demo tokenizer");
    println!("  cargo run demo embedding");
    println!("  cargo run demo gpt2         - Download and test GPT-2 tokenizer");
}

/// Demo 功能
pub mod demo {

    pub fn run_demo(name: &str) {
        match name {
            "matrix" => demo_matrix(),
            "tokenizer" => demo_tokenizer(),
            "embedding" => demo_embedding(),
            "gpt2" => demo_gpt2(),
            "train" => demo_train(),
            "backprop" => demo_backprop(),
            "char-lm" => demo_char_lm(),
            "shakespeare" => demo_shakespeare(),
            "transformer" => demo_transformer(),
            "instruct" => demo_instruct(),
            "instruct-resume" => demo_instruct_resume(),
            _ => {
                eprintln!("Unknown demo: {}", name);
                print_demo_usage();
            }
        }
    }

    fn demo_matrix() {
        println!("🔢 Matrix Operations Demo\n");
        println!("This demo shows GPU-accelerated matrix operations.");
        println!("Run: cargo test test_matrix_ops -- --nocapture");
    }

    fn demo_tokenizer() {
        println!("🔤 Tokenizer Demo\n");
        println!("This demo shows BPE tokenization.");
        println!("Run: cargo test test_bpe_tokenizer -- --nocapture");
    }

    fn demo_embedding() {
        println!("🎯 Embedding Demo\n");
        println!("This demo shows token and position embeddings.");
        println!("Run: cargo test test_embedding_layers -- --nocapture");
    }

    fn demo_gpt2() {
        println!("🤖 GPT-2 Tokenizer Demo\n");
        println!("This will download GPT-2 vocab files and test the tokenizer.");
        println!("Note: This is not a standard test, run manually:");
        println!("\n  // Add to main.rs and run");
        println!("  use mini_llm::tokenizer::*;");
        println!("  let tokenizer = load_simple_gpt2_tokenizer(\"gpt2_vocab/vocab.json\", \"gpt2_vocab/merges.txt\");");
    }

    fn demo_train() {
        use crate::trainer::demo_training;
        demo_training();
    }

    fn demo_backprop() {
        use crate::backprop_demo::demo_backpropagation;
        demo_backpropagation();
    }

    fn demo_char_lm() {
        use crate::simple_lm::demo_simple_lm_training;
        demo_simple_lm_training();
    }

    fn demo_shakespeare() {
        use crate::simple_lm::demo_shakespeare_training;
        demo_shakespeare_training();
    }

    fn demo_transformer() {
        use crate::transformer_lm::demo_transformer_lm_training;
        demo_transformer_lm_training();
    }

    fn demo_instruct() {
        use crate::instruction_tuning::demo_instruction_finetuning;
        demo_instruction_finetuning();
    }

    fn demo_instruct_resume() {
        use crate::instruction_tuning::demo_finetune_from_checkpoint;
        demo_finetune_from_checkpoint();
    }

    fn print_demo_usage() {
        println!("\nAvailable demos:");
        println!("  cargo run demo matrix");
        println!("  cargo run demo tokenizer");
        println!("  cargo run demo embedding");
        println!("  cargo run demo gpt2");
        println!("  cargo run demo train          - Train a tiny GPT model (forward only)");
        println!("  cargo run demo backprop       - Backpropagation demo");
        println!("  cargo run demo char-lm        - Train character-level language model");
        println!("  cargo run demo shakespeare    - Train on TinyShakespeare dataset");
        println!("  cargo run demo transformer    - Full Transformer Block training");
        println!("  cargo run demo instruct       - Instruction finetuning");
        println!("  cargo run demo instruct-resume - Finetune from checkpoint");
    }
}
