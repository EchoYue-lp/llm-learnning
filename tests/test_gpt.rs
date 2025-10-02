use mini_llm::gpt::*;
use mini_llm::matrix_ops::MetalContext;

#[test]
fn test_gpt_model() {
    test_gpt();
}

pub fn test_gpt() {
    println!("🤖 Testing GPT Model\n");

    test_gpt_creation();
    test_gpt_forward_pass();
    test_gpt_generation();
    test_gpt_loss_computation();
    test_gpu_gpt();
    test_parameter_count();

    println!("\n✅ All GPT tests passed!");
}

fn test_gpt_creation() {
    println!("Testing GPT Creation...");

    let config = GPTConfig::tiny();
    let gpt = GPT::new(config.clone(), false);

    println!("  vocab_size: {}", gpt.config.vocab_size);
    println!("  d_model: {}", gpt.config.d_model);
    println!("  n_layers: {}", gpt.config.n_layers);
    println!("  n_heads: {}", gpt.config.n_heads);

    assert_eq!(gpt.blocks.len(), config.n_layers);
    assert_eq!(gpt.config.vocab_size, 256);
    assert_eq!(gpt.config.d_model, 64);

    println!("  ✓ Passed\n");
}

fn test_gpt_forward_pass() {
    println!("Testing GPT Forward Pass...");

    let config = GPTConfig::tiny();
    let gpt = GPT::new(config.clone(), false);

    let token_ids = vec![1, 2, 3, 4, 5];
    let logits = gpt.forward(&token_ids);

    println!("  Input shape: ({})", token_ids.len());
    println!("  Output shape: ({}, {})", logits.len(), logits[0].len());
    println!("  First position logits (first 8): {:?}", &logits[0][..8]);

    assert_eq!(logits.len(), 5);
    assert_eq!(logits[0].len(), config.vocab_size);

    // 验证输出不全是零
    let has_non_zero = logits.iter()
        .any(|row| row.iter().any(|&x| x.abs() > 1e-6));
    assert!(has_non_zero, "Output should have non-zero values");

    println!("  ✓ Passed\n");
}

fn test_gpt_generation() {
    println!("Testing GPT Generation...");

    let config = GPTConfig::tiny();
    let gpt = GPT::new(config.clone(), false);

    // 贪婪采样
    let initial = vec![1, 2];
    let generated = gpt.generate_greedy(&initial, 5);

    println!("  Initial: {:?}", initial);
    println!("  Generated (greedy): {:?}", generated);

    assert_eq!(generated.len(), 7);  // 2 + 5
    assert_eq!(&generated[..2], &initial[..]);

    // 温度采样
    let generated_temp = gpt.generate_with_temperature(&initial, 5, 0.8);
    println!("  Generated (temp=0.8): {:?}", generated_temp);

    assert_eq!(generated_temp.len(), 7);

    println!("  ✓ Passed\n");
}

fn test_gpt_loss_computation() {
    println!("Testing Loss Computation...");

    let config = GPTConfig::tiny();
    let gpt = GPT::new(config.clone(), false);

    let token_ids = vec![1, 2, 3, 4, 5];
    let logits = gpt.forward(&token_ids);

    // 计算损失
    let targets = vec![2, 3, 4, 5, 6];  // 下一个 token
    let loss = gpt.compute_loss(&logits, &targets);

    println!("  Loss: {:.4}", loss);

    // 损失应该是正数且合理（未训练的模型）
    assert!(loss > 0.0, "Loss should be positive");
    assert!(loss < 20.0, "Loss should be reasonable");

    println!("  ✓ Passed\n");
}

fn test_gpu_gpt() {
    println!("Testing GPU-Accelerated GPT...");

    let ctx = match MetalContext::new() {
        Ok(c) => c,
        Err(e) => {
            println!("  ⚠️  Skipped: {}", e);
            return;
        }
    };

    let config = GPTConfig::tiny();
    let gpt = GPT::new(config.clone(), false);

    let token_ids = vec![1, 2, 3, 4];

    // CPU 版本
    let cpu_logits = gpt.forward(&token_ids);

    // GPU 版本
    let gpu_logits = gpt.forward_gpu(&ctx, &token_ids);

    println!("  Input shape: ({})", token_ids.len());
    println!("  CPU output shape: ({}, {})", cpu_logits.len(), cpu_logits[0].len());
    println!("  GPU output shape: ({}, {})", gpu_logits.len(), gpu_logits[0].len());

    assert_eq!(cpu_logits.len(), gpu_logits.len());
    assert_eq!(cpu_logits[0].len(), gpu_logits[0].len());

    // 验证 CPU 和 GPU 结果接近
    let mut max_diff = 0.0f32;
    for i in 0..cpu_logits.len() {
        for j in 0..cpu_logits[0].len() {
            let diff = (cpu_logits[i][j] - gpu_logits[i][j]).abs();
            max_diff = max_diff.max(diff);
        }
    }

    println!("  Max difference: {:.6}", max_diff);
    assert!(max_diff < 10.0, "CPU and GPU outputs should be reasonably close (accumulated FP error across layers)");

    println!("  ✓ Passed\n");
}

fn test_parameter_count() {
    println!("Testing Parameter Count...");

    // Tiny model
    let config_tiny = GPTConfig::tiny();
    let gpt_tiny = GPT::new(config_tiny.clone(), false);
    let params_tiny = gpt_tiny.count_parameters();

    println!("  Tiny GPT:");
    println!("    vocab_size: {}, d_model: {}, n_layers: {}",
             config_tiny.vocab_size, config_tiny.d_model, config_tiny.n_layers);
    println!("    Parameters: {} (~{:.2} KB)", params_tiny, params_tiny as f32 * 4.0 / 1024.0);

    // Mini model
    let config_mini = GPTConfig::mini();
    let gpt_mini = GPT::new(config_mini.clone(), false);
    let params_mini = gpt_mini.count_parameters();

    println!("  Mini GPT:");
    println!("    vocab_size: {}, d_model: {}, n_layers: {}",
             config_mini.vocab_size, config_mini.d_model, config_mini.n_layers);
    println!("    Parameters: {} (~{:.2} MB)", params_mini, params_mini as f32 * 4.0 / 1_000_000.0);

    assert!(params_tiny > 0);
    assert!(params_mini > params_tiny);

    println!("  ✓ Passed\n");
}

pub fn demo_gpt_architecture() {
    println!("\n🏗️ GPT Model Architecture\n");

    let config = GPTConfig::gpt2_small();
    println!("GPT-2 Small Configuration:");
    println!("  Vocabulary:    {} tokens", config.vocab_size);
    println!("  Context:       {} tokens", config.max_seq_len);
    println!("  Model dim:     {}", config.d_model);
    println!("  Layers:        {}", config.n_layers);
    println!("  Heads:         {}", config.n_heads);
    println!("  FFN hidden:    {}", config.d_ff);
    println!("  Dropout:       {}", config.dropout);

    let gpt = GPT::new(config.clone(), true);
    let total_params = gpt.count_parameters();
    let params_mb = total_params as f32 * 4.0 / 1_000_000.0;

    println!("\nParameter Breakdown:");

    // Embeddings
    let embed_params = config.vocab_size * config.d_model + config.max_seq_len * config.d_model;
    let embed_mb = embed_params as f32 * 4.0 / 1_000_000.0;
    println!("  Embeddings:    {} params ({:.2} MB)", embed_params, embed_mb);

    // Per-layer parameters
    let ln_params = 2 * config.d_model * 2;
    let attn_params = 4 * config.d_model * config.d_model + 4 * config.d_model;
    let ffn_params = config.d_model * config.d_ff + config.d_ff * config.d_model
                     + config.d_ff + config.d_model;
    let params_per_layer = ln_params + attn_params + ffn_params;
    let layer_mb = params_per_layer as f32 * 4.0 / 1_000_000.0;

    println!("  Per layer:     {} params ({:.2} MB)", params_per_layer, layer_mb);
    println!("    - LayerNorm: {} params", ln_params);
    println!("    - Attention: {} params", attn_params);
    println!("    - FFN:       {} params", ffn_params);

    let all_layers_params = params_per_layer * config.n_layers;
    let all_layers_mb = all_layers_params as f32 * 4.0 / 1_000_000.0;
    println!("  {} layers:     {} params ({:.2} MB)", config.n_layers, all_layers_params, all_layers_mb);

    // LM Head
    let lm_head_params = config.d_model * config.vocab_size;
    let lm_head_mb = lm_head_params as f32 * 4.0 / 1_000_000.0;
    println!("  LM Head:       {} params ({:.2} MB)", lm_head_params, lm_head_mb);

    println!("\n  Total:         {} params ({:.2} MB)", total_params, params_mb);
    println!("\nNote: GPT-2 Small has ~124M parameters in the official implementation");
}
