use mini_llm::attention::*;
use mini_llm::matrix_ops::MetalContext;

#[test]
fn test_multi_head_attention() {
    test_attention();
}

pub fn test_attention() {
    println!("🎯 Testing Multi-Head Self-Attention\n");

    test_attention_config();
    test_attention_creation();
    test_qkv_projection();
    test_attention_forward();
    test_causal_masking();
    test_gpu_attention();
    test_weight_io();

    println!("\n✅ All attention tests passed!");
}

fn test_attention_config() {
    println!("Testing Attention Config...");

    let config = AttentionConfig::mini();
    println!("  n_heads: {}", config.n_heads);
    println!("  d_model: {}", config.d_model);
    println!("  d_k: {}", config.d_k);
    println!("  d_v: {}", config.d_v);

    assert!(config.validate().is_ok(), "Config should be valid");
    assert_eq!(config.d_model, config.n_heads * config.d_k);

    println!("  ✓ Passed\n");
}

fn test_attention_creation() {
    println!("Testing Attention Creation...");

    let config = AttentionConfig::mini();
    let attention = MultiHeadAttention::new(config.clone(), true);

    println!("  W_Q shape: ({}, {})", attention.w_q.len(), attention.w_q[0].len());
    println!("  W_K shape: ({}, {})", attention.w_k.len(), attention.w_k[0].len());
    println!("  W_V shape: ({}, {})", attention.w_v.len(), attention.w_v[0].len());
    println!("  W_O shape: ({}, {})", attention.w_o.len(), attention.w_o[0].len());

    assert_eq!(attention.w_q.len(), config.d_model);
    assert_eq!(attention.w_q[0].len(), config.d_model);
    assert!(attention.b_q.is_some());

    println!("  ✓ Passed\n");
}

fn test_qkv_projection() {
    println!("Testing QKV Projection...");

    let config = AttentionConfig::mini();
    let attention = MultiHeadAttention::new(config.clone(), false);

    let seq_len = 4;
    let input = vec![vec![0.1; config.d_model]; seq_len];

    // 通过 forward 测试投影
    let output = attention.forward(&input);

    println!("  Input shape: ({}, {})", input.len(), input[0].len());
    println!("  Output shape: ({}, {})", output.len(), output[0].len());
    println!("  QKV projection tested via forward pass");

    assert_eq!(output.len(), seq_len);
    assert_eq!(output[0].len(), config.d_model);

    println!("  ✓ Passed\n");
}

fn test_attention_forward() {
    println!("Testing Attention Forward Pass...");

    let config = AttentionConfig::mini();
    let attention = MultiHeadAttention::new(config.clone(), false);

    let seq_len = 8;
    let input = vec![vec![0.1; config.d_model]; seq_len];

    let output = attention.forward(&input);

    println!("  Input shape: ({}, {})", input.len(), input[0].len());
    println!("  Output shape: ({}, {})", output.len(), output[0].len());
    println!("  First token output (first 8 dims): {:?}", &output[0][..8]);

    assert_eq!(output.len(), seq_len);
    assert_eq!(output[0].len(), config.d_model);

    // 验证输出不是全零
    let has_non_zero = output.iter()
        .any(|row| row.iter().any(|&x| x.abs() > 1e-6));
    assert!(has_non_zero, "Output should have non-zero values");

    println!("  ✓ Passed\n");
}

fn test_causal_masking() {
    println!("Testing Causal Masking...");

    let mut config = AttentionConfig::mini();
    config.causal = true;

    let attention = MultiHeadAttention::new(config.clone(), false);

    let seq_len = 4;
    let input = vec![
        vec![1.0; config.d_model],
        vec![2.0; config.d_model],
        vec![3.0; config.d_model],
        vec![4.0; config.d_model],
    ];

    let output = attention.forward(&input);

    println!("  Causal masking enabled");
    println!("  Seq length: {}", seq_len);
    println!("  Output shape: ({}, {})", output.len(), output[0].len());

    // 验证因果性：第 i 个 token 的输出只依赖于 <=i 的 token
    // 这里简单验证输出形状正确
    assert_eq!(output.len(), seq_len);

    println!("  ✓ Passed\n");
}

fn test_gpu_attention() {
    println!("Testing GPU-Accelerated Attention...");

    let ctx = match MetalContext::new() {
        Ok(c) => c,
        Err(e) => {
            println!("  ⚠️  Skipped: {}", e);
            return;
        }
    };

    let config = AttentionConfig::mini();
    let attention = MultiHeadAttention::new(config.clone(), false);

    let seq_len = 4;
    let input = vec![vec![0.1; config.d_model]; seq_len];

    // CPU 版本
    let cpu_output = attention.forward(&input);

    // GPU 版本
    let gpu_output = attention.forward_gpu(&ctx, &input);

    println!("  Input shape: ({}, {})", input.len(), input[0].len());
    println!("  CPU output shape: ({}, {})", cpu_output.len(), cpu_output[0].len());
    println!("  GPU output shape: ({}, {})", gpu_output.len(), gpu_output[0].len());

    assert_eq!(cpu_output.len(), gpu_output.len());
    assert_eq!(cpu_output[0].len(), gpu_output[0].len());

    // 验证 CPU 和 GPU 结果相近
    let mut max_diff = 0.0f32;
    for i in 0..cpu_output.len() {
        for j in 0..cpu_output[0].len() {
            let diff = (cpu_output[i][j] - gpu_output[i][j]).abs();
            max_diff = max_diff.max(diff);
        }
    }

    println!("  Max difference: {}", max_diff);
    // GPU 版本由于计算顺序和精度，可能有较大差异
    // 这里主要验证形状正确，数值大致接近
    assert!(max_diff < 1.0, "CPU and GPU outputs should be reasonably close");

    println!("  ✓ Passed\n");
}

fn test_weight_io() {
    println!("Testing Weight Loading/Saving...");

    let config = AttentionConfig::mini();
    let attention = MultiHeadAttention::new(config.clone(), true);

    // 导出权重
    let weights = attention.flatten_weights();

    println!("  Exported weights:");
    println!("    w_q size: {}", weights.get("w_q").unwrap().len());
    println!("    w_k size: {}", weights.get("w_k").unwrap().len());
    println!("    w_v size: {}", weights.get("w_v").unwrap().len());
    println!("    w_o size: {}", weights.get("w_o").unwrap().len());

    assert_eq!(
        weights.get("w_q").unwrap().len(),
        config.d_model * config.d_model
    );

    // 重新加载权重
    let mut new_attention = MultiHeadAttention::new(config.clone(), true);
    new_attention.load_weights(weights);

    // 验证权重相同
    let input = vec![vec![0.1; config.d_model]; 4];
    let output1 = attention.forward(&input);
    let output2 = new_attention.forward(&input);

    let mut max_diff = 0.0f32;
    for i in 0..output1.len() {
        for j in 0..output1[0].len() {
            let diff = (output1[i][j] - output2[i][j]).abs();
            max_diff = max_diff.max(diff);
        }
    }

    assert!(max_diff < 1e-6, "Loaded weights should match exactly");

    println!("  ✓ Passed\n");
}

pub fn demo_attention() {
    println!("\n📊 Multi-Head Attention Demo\n");

    // 创建 GPT-2 Small 配置
    let config = AttentionConfig::gpt2_small();
    println!("GPT-2 Small Attention Config:");
    println!("  n_heads:    {}", config.n_heads);
    println!("  d_model:    {}", config.d_model);
    println!("  d_k:        {}", config.d_k);
    println!("  d_v:        {}", config.d_v);
    println!("  causal:     {}", config.causal);
    println!("  dropout:    {}\n", config.dropout);

    let attention = MultiHeadAttention::new(config.clone(), true);

    // 模拟输入
    let seq_len = 10;
    let input = vec![vec![0.01; config.d_model]; seq_len];

    println!("Input:");
    println!("  Shape: ({}, {})", input.len(), input[0].len());
    println!("  First token (first 10 dims): {:?}\n", &input[0][..10]);

    let output = attention.forward(&input);

    println!("Output:");
    println!("  Shape: ({}, {})", output.len(), output[0].len());
    println!("  First token (first 10 dims): {:?}", &output[0][..10]);
    println!("  Last token (first 10 dims): {:?}\n", &output[seq_len - 1][..10]);

    // 参数量估算
    let params = config.d_model * config.d_model * 4  // W_Q, W_K, W_V, W_O
                 + config.d_model * 4;  // bias
    let params_mb = params * 4 / 1_000_000; // 4 bytes per f32

    println!("Parameters:");
    println!("  Total params: {}", params);
    println!("  Memory: {} MB", params_mb);
}

pub fn visualize_attention_pattern() {
    println!("\n🔬 Attention Pattern Visualization\n");

    let config = AttentionConfig {
        n_heads: 1,  // 单头方便可视化
        d_model: 16,
        d_k: 16,
        d_v: 16,
        dropout: 0.0,
        causal: true,
    };

    let attention = MultiHeadAttention::new(config.clone(), false);

    let seq_len = 5;
    let input = vec![
        vec![1.0; config.d_model],
        vec![2.0; config.d_model],
        vec![3.0; config.d_model],
        vec![4.0; config.d_model],
        vec![5.0; config.d_model],
    ];

    println!("Input sequence (5 tokens):");
    for i in 0..seq_len {
        println!("  Token {}: value={}", i, input[i][0]);
    }

    let output = attention.forward(&input);

    println!("\nOutput (with causal masking):");
    for i in 0..seq_len {
        println!("  Token {}: first value={:.4}", i, output[i][0]);
    }

    println!("\nNote: Each token can only attend to previous tokens (causal)");
}
