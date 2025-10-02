use mini_llm::embedding::*;
use mini_llm::matrix_ops::MetalContext;

#[test]
fn test_embedding_layers() {
    test_embeddings();
}

pub fn test_embeddings() {
    println!("🔢 Testing Embedding Layers\n");

    test_token_embedding();
    test_position_embedding_learned();
    test_position_embedding_sinusoidal();
    test_full_embeddings();
    test_gpu_embeddings();
    test_weight_loading();

    println!("\n✅ All embedding tests passed!");
}

fn test_token_embedding() {
    println!("Testing Token Embedding...");

    let vocab_size = 1000;
    let d_model = 128;
    let embedding = TokenEmbedding::new(vocab_size, d_model);

    let token_ids = vec![0, 5, 10, 99, 500];
    let output = embedding.forward(&token_ids);

    println!("  Input:  {:?}", token_ids);
    println!("  Output: {} tokens x {} dims", output.len(), output[0].len());
    println!("  First embedding (first 8 dims): {:?}", &output[0][..8]);

    assert_eq!(output.len(), 5, "Output length mismatch");
    assert_eq!(output[0].len(), d_model, "Embedding dimension mismatch");

    // 验证不同 token 有不同的 embedding
    assert_ne!(output[0], output[1], "Different tokens should have different embeddings");

    println!("  ✓ Passed\n");
}

fn test_position_embedding_learned() {
    println!("Testing Learned Position Embedding...");

    let max_seq_len = 128;
    let d_model = 64;
    let embedding = PositionEmbedding::new_learned(max_seq_len, d_model);

    let seq_len = 10;
    let output = embedding.forward(seq_len);

    println!("  Seq length: {}", seq_len);
    println!("  Output: {} positions x {} dims", output.len(), output[0].len());
    println!("  Position 0 (first 8 dims): {:?}", &output[0][..8]);
    println!("  Position 5 (first 8 dims): {:?}", &output[5][..8]);

    assert_eq!(output.len(), seq_len);
    assert_eq!(output[0].len(), d_model);

    // 验证不同位置有不同的编码
    assert_ne!(output[0], output[5]);

    println!("  ✓ Passed\n");
}

fn test_position_embedding_sinusoidal() {
    println!("Testing Sinusoidal Position Embedding...");

    let max_seq_len = 128;
    let d_model = 64;
    let embedding = PositionEmbedding::new_sinusoidal(max_seq_len, d_model);

    let seq_len = 10;
    let output = embedding.forward(seq_len);

    println!("  Seq length: {}", seq_len);
    println!("  Output: {} positions x {} dims", output.len(), output[0].len());
    println!("  Position 0 (first 8 dims): {:?}", &output[0][..8]);
    println!("  Position 5 (first 8 dims): {:?}", &output[5][..8]);

    assert_eq!(output.len(), seq_len);
    assert_eq!(output[0].len(), d_model);

    // 验证正弦编码的范围在 [-1, 1]
    for pos_embed in &output {
        for &val in pos_embed {
            assert!(val >= -1.0 && val <= 1.0, "Sinusoidal values should be in [-1, 1]");
        }
    }

    println!("  ✓ Passed\n");
}

fn test_full_embeddings() {
    println!("Testing Full Embeddings (Token + Position)...");

    let config = EmbeddingConfig {
        vocab_size: 1000,
        max_seq_len: 128,
        d_model: 64,
        dropout: 0.1,
    };

    let embeddings = Embeddings::new(config.clone(), false);

    let token_ids = vec![5, 10, 15, 20];
    let output = embeddings.forward(&token_ids);

    println!("  Config: vocab={}, max_seq={}, d_model={}",
             config.vocab_size, config.max_seq_len, config.d_model);
    println!("  Input tokens: {:?}", token_ids);
    println!("  Output: {} tokens x {} dims", output.len(), output[0].len());
    println!("  Token 0 embedding (first 8 dims): {:?}", &output[0][..8]);

    assert_eq!(output.len(), 4);
    assert_eq!(output[0].len(), 64);

    println!("  ✓ Passed\n");
}

fn test_gpu_embeddings() {
    println!("Testing GPU-Accelerated Embeddings...");

    let ctx = match MetalContext::new() {
        Ok(c) => c,
        Err(e) => {
            println!("  ⚠️  Skipped: {}", e);
            return;
        }
    };

    let config = EmbeddingConfig::mini();
    let embeddings = Embeddings::new(config.clone(), false);

    let token_ids = vec![0, 5, 10, 15];

    // CPU 版本
    let cpu_output = embeddings.forward_flat(&token_ids);

    // GPU 版本
    let gpu_output = embeddings.forward_gpu(&ctx, &token_ids);

    println!("  Input tokens: {:?}", token_ids);
    println!("  CPU output size: {}", cpu_output.len());
    println!("  GPU output size: {}", gpu_output.len());

    assert_eq!(cpu_output.len(), gpu_output.len());

    // 验证 CPU 和 GPU 结果相同
    let max_diff = cpu_output.iter()
        .zip(gpu_output.iter())
        .map(|(c, g)| (c - g).abs())
        .fold(0.0f32, |a, b| a.max(b));

    println!("  Max difference: {}", max_diff);
    assert!(max_diff < 1e-5, "CPU and GPU outputs should match");

    println!("  ✓ Passed\n");
}

fn test_weight_loading() {
    println!("Testing Weight Loading/Saving...");

    let config = EmbeddingConfig {
        vocab_size: 100,
        max_seq_len: 50,
        d_model: 32,
        dropout: 0.1,
    };

    let mut embeddings = Embeddings::new(config.clone(), false);

    // 导出权重
    let weights = embeddings.export_weights();

    println!("  Exported weights:");
    println!("    wte shape: ({}, {})", config.vocab_size, config.d_model);
    println!("    wte size: {}", weights.get("wte").unwrap().len());
    println!("    wpe shape: ({}, {})", config.max_seq_len, config.d_model);
    println!("    wpe size: {}", weights.get("wpe").unwrap().len());

    assert_eq!(weights.get("wte").unwrap().len(), config.vocab_size * config.d_model);
    assert_eq!(weights.get("wpe").unwrap().len(), config.max_seq_len * config.d_model);

    // 重新加载权重
    let mut new_embeddings = Embeddings::new(config.clone(), false);
    new_embeddings.load_weights(weights.clone());

    // 验证加载后的权重相同
    let token_ids = vec![0, 5, 10];
    let output1 = embeddings.forward(&token_ids);
    let output2 = new_embeddings.forward(&token_ids);

    assert_eq!(output1, output2, "Loaded weights should match");

    println!("  ✓ Passed\n");
}

pub fn demo_embeddings() {
    println!("\n📊 Embedding Demo\n");

    // 创建 GPT-2 Small 配置的 embeddings
    let config = EmbeddingConfig::gpt2_small();
    println!("Creating GPT-2 Small Embeddings:");
    println!("  Vocab size:    {}", config.vocab_size);
    println!("  Max seq len:   {}", config.max_seq_len);
    println!("  Embedding dim: {}", config.d_model);
    println!("  Dropout:       {}\n", config.dropout);

    let embeddings = Embeddings::new(config.clone(), false);

    // 模拟一些 token IDs
    let token_ids = vec![15496, 11, 995, 0]; // "Hello, world!" 的 token IDs
    println!("Input token IDs: {:?}", token_ids);

    let output = embeddings.forward(&token_ids);

    println!("Output shape: ({}, {})", output.len(), output[0].len());
    println!("\nFirst token embedding (first 10 dims):");
    println!("  {:?}", &output[0][..10]);
    println!("\nSecond token embedding (first 10 dims):");
    println!("  {:?}", &output[1][..10]);

    // 内存占用估算
    let token_mem = config.vocab_size * config.d_model * 4; // 4 bytes per f32
    let pos_mem = config.max_seq_len * config.d_model * 4;
    let total_mem = token_mem + pos_mem;

    println!("\nMemory usage:");
    println!("  Token embeddings: {:.2} MB", token_mem as f32 / 1_000_000.0);
    println!("  Position embeddings: {:.2} MB", pos_mem as f32 / 1_000_000.0);
    println!("  Total: {:.2} MB", total_mem as f32 / 1_000_000.0);
}

pub fn compare_position_encodings() {
    println!("\n🔬 Comparing Learned vs Sinusoidal Position Encodings\n");

    let max_seq_len = 100;
    let d_model = 64;

    let learned = PositionEmbedding::new_learned(max_seq_len, d_model);
    let sinusoidal = PositionEmbedding::new_sinusoidal(max_seq_len, d_model);

    println!("Position Encoding Comparison:");
    println!("  Max seq len: {}", max_seq_len);
    println!("  d_model: {}\n", d_model);

    println!("Learned Position Encoding (Position 0, first 8 dims):");
    println!("  {:?}", &learned.weights[0][..8]);

    println!("\nSinusoidal Position Encoding (Position 0, first 8 dims):");
    println!("  {:?}", &sinusoidal.weights[0][..8]);

    println!("\nLearned Position Encoding (Position 10, first 8 dims):");
    println!("  {:?}", &learned.weights[10][..8]);

    println!("\nSinusoidal Position Encoding (Position 10, first 8 dims):");
    println!("  {:?}", &sinusoidal.weights[10][..8]);

    println!("\nKey differences:");
    println!("  - Learned: Random initialization, needs training");
    println!("  - Sinusoidal: Fixed patterns, generalizes to unseen positions");
}
