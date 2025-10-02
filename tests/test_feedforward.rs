use mini_llm::feedforward::*;
use mini_llm::matrix_ops::MetalContext;

#[test]
fn test_feed_forward_network() {
    test_ffn();
}

pub fn test_ffn() {
    println!("🔄 Testing Feed-Forward Network\n");

    test_ffn_config();
    test_ffn_creation();
    test_activation_functions();
    test_ffn_forward();
    test_different_activations();
    test_gpu_ffn();
    test_weight_io();

    println!("\n✅ All FFN tests passed!");
}

fn test_ffn_config() {
    println!("Testing FFN Config...");

    let config = FFNConfig::mini();
    println!("  d_model: {}", config.d_model);
    println!("  d_ff: {}", config.d_ff);
    println!("  Ratio: {}", config.d_ff / config.d_model);

    assert_eq!(config.d_ff, config.d_model * 4);

    let gpt2_config = FFNConfig::gpt2_small();
    assert_eq!(gpt2_config.d_model, 768);
    assert_eq!(gpt2_config.d_ff, 3072);

    println!("  ✓ Passed\n");
}

fn test_ffn_creation() {
    println!("Testing FFN Creation...");

    let config = FFNConfig::mini();
    let ffn = FeedForwardNetwork::new(config.clone(), true);

    println!("  W1 shape: ({}, {})", ffn.w1.len(), ffn.w1[0].len());
    println!("  W2 shape: ({}, {})", ffn.w2.len(), ffn.w2[0].len());
    println!("  Bias present: {}", ffn.b1.is_some());

    assert_eq!(ffn.w1.len(), config.d_model);
    assert_eq!(ffn.w1[0].len(), config.d_ff);
    assert_eq!(ffn.w2.len(), config.d_ff);
    assert_eq!(ffn.w2[0].len(), config.d_model);
    assert!(ffn.b1.is_some());
    assert!(ffn.b2.is_some());

    println!("  ✓ Passed\n");
}

fn test_activation_functions() {
    println!("Testing Activation Functions...");

    // GELU
    let gelu_0 = gelu_test(0.0);
    let gelu_1 = gelu_test(1.0);
    let gelu_neg1 = gelu_test(-1.0);

    println!("  GELU(0.0) ≈ {:.4}", gelu_0);
    println!("  GELU(1.0) ≈ {:.4}", gelu_1);
    println!("  GELU(-1.0) ≈ {:.4}", gelu_neg1);

    assert!(gelu_0.abs() < 1e-5);
    assert!(gelu_1 > 0.8 && gelu_1 < 0.9);
    assert!(gelu_neg1 < 0.0 && gelu_neg1 > -0.2);

    // ReLU
    assert_eq!(relu_test(5.0), 5.0);
    assert_eq!(relu_test(-5.0), 0.0);
    assert_eq!(relu_test(0.0), 0.0);

    // SiLU
    let silu_0 = silu_test(0.0);
    assert!((silu_0 - 0.0).abs() < 1e-5);

    println!("  ✓ Passed\n");
}

fn test_ffn_forward() {
    println!("Testing FFN Forward Pass...");

    let config = FFNConfig::mini();
    let ffn = FeedForwardNetwork::new(config.clone(), false);

    let seq_len = 8;
    let input = vec![vec![0.1; config.d_model]; seq_len];

    let output = ffn.forward(&input);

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

fn test_different_activations() {
    println!("Testing Different Activation Functions...");

    let config_gelu = FFNConfig {
        d_model: 64,
        d_ff: 256,
        dropout: 0.0,
        activation: Activation::GELU,
    };
    let config_relu = FFNConfig {
        activation: Activation::ReLU,
        ..config_gelu.clone()
    };
    let config_silu = FFNConfig {
        activation: Activation::SiLU,
        ..config_gelu.clone()
    };

    let ffn_gelu = FeedForwardNetwork::new(config_gelu, false);
    let ffn_relu = FeedForwardNetwork::new(config_relu, false);
    let ffn_silu = FeedForwardNetwork::new(config_silu, false);

    let input = vec![vec![0.1; 64]; 4];

    let out_gelu = ffn_gelu.forward(&input);
    let out_relu = ffn_relu.forward(&input);
    let out_silu = ffn_silu.forward(&input);

    println!("  GELU output (first 5 dims): {:?}", &out_gelu[0][..5]);
    println!("  ReLU output (first 5 dims): {:?}", &out_relu[0][..5]);
    println!("  SiLU output (first 5 dims): {:?}", &out_silu[0][..5]);

    // 验证不同激活函数产生不同结果
    let gelu_relu_diff = out_gelu.iter()
        .zip(out_relu.iter())
        .any(|(g, r)| g.iter().zip(r.iter()).any(|(a, b)| (a - b).abs() > 1e-3));
    assert!(gelu_relu_diff, "Different activations should produce different outputs");

    println!("  ✓ Passed\n");
}

fn test_gpu_ffn() {
    println!("Testing GPU-Accelerated FFN...");

    let ctx = match MetalContext::new() {
        Ok(c) => c,
        Err(e) => {
            println!("  ⚠️  Skipped: {}", e);
            return;
        }
    };

    let config = FFNConfig::mini();
    let ffn = FeedForwardNetwork::new(config.clone(), true);

    let seq_len = 4;
    let input = vec![vec![0.1; config.d_model]; seq_len];

    // CPU 版本
    let cpu_output = ffn.forward(&input);

    // GPU 版本
    let gpu_output = ffn.forward_gpu(&ctx, &input);

    println!("  Input shape: ({}, {})", input.len(), input[0].len());
    println!("  CPU output shape: ({}, {})", cpu_output.len(), cpu_output[0].len());
    println!("  GPU output shape: ({}, {})", gpu_output.len(), gpu_output[0].len());

    assert_eq!(cpu_output.len(), gpu_output.len());
    assert_eq!(cpu_output[0].len(), gpu_output[0].len());

    // 验证 CPU 和 GPU 结果接近
    let mut max_diff = 0.0f32;
    for i in 0..cpu_output.len() {
        for j in 0..cpu_output[0].len() {
            let diff = (cpu_output[i][j] - gpu_output[i][j]).abs();
            max_diff = max_diff.max(diff);
        }
    }

    println!("  Max difference: {}", max_diff);
    assert!(max_diff < 0.01, "CPU and GPU outputs should be close");

    println!("  ✓ Passed\n");
}

fn test_weight_io() {
    println!("Testing Weight Loading/Saving...");

    let config = FFNConfig::mini();
    let ffn = FeedForwardNetwork::new(config.clone(), true);

    // 导出权重
    let weights = ffn.flatten_weights();

    println!("  Exported weights:");
    println!("    w1 size: {}", weights.get("w1").unwrap().len());
    println!("    w2 size: {}", weights.get("w2").unwrap().len());
    println!("    b1 size: {}", weights.get("b1").unwrap().len());
    println!("    b2 size: {}", weights.get("b2").unwrap().len());

    assert_eq!(weights.get("w1").unwrap().len(), config.d_model * config.d_ff);
    assert_eq!(weights.get("w2").unwrap().len(), config.d_ff * config.d_model);

    // 重新加载权重
    let mut new_ffn = FeedForwardNetwork::new(config.clone(), true);
    new_ffn.load_weights(weights);

    // 验证权重相同
    let input = vec![vec![0.1; config.d_model]; 4];
    let output1 = ffn.forward(&input);
    let output2 = new_ffn.forward(&input);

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

pub fn demo_ffn() {
    println!("\n📊 Feed-Forward Network Demo\n");

    // 创建 GPT-2 Small 配置
    let config = FFNConfig::gpt2_small();
    println!("GPT-2 Small FFN Config:");
    println!("  d_model:    {}", config.d_model);
    println!("  d_ff:       {}", config.d_ff);
    println!("  Ratio:      {}x", config.d_ff / config.d_model);
    println!("  Activation: {:?}", config.activation);
    println!("  Dropout:    {}\n", config.dropout);

    let ffn = FeedForwardNetwork::new(config.clone(), true);

    // 模拟输入
    let seq_len = 10;
    let input = vec![vec![0.01; config.d_model]; seq_len];

    println!("Input:");
    println!("  Shape: ({}, {})", input.len(), input[0].len());
    println!("  First token (first 10 dims): {:?}\n", &input[0][..10]);

    let output = ffn.forward(&input);

    println!("Output:");
    println!("  Shape: ({}, {})", output.len(), output[0].len());
    println!("  First token (first 10 dims): {:?}", &output[0][..10]);
    println!("  Last token (first 10 dims): {:?}\n", &output[seq_len - 1][..10]);

    // 参数量估算
    let params = config.d_model * config.d_ff  // W1
                 + config.d_ff * config.d_model  // W2
                 + config.d_ff  // b1
                 + config.d_model;  // b2
    let params_mb = params * 4 / 1_000_000; // 4 bytes per f32

    println!("Parameters:");
    println!("  W1: {} × {} = {}", config.d_model, config.d_ff, config.d_model * config.d_ff);
    println!("  W2: {} × {} = {}", config.d_ff, config.d_model, config.d_ff * config.d_model);
    println!("  Total params: {}", params);
    println!("  Memory: {} MB", params_mb);
}

// 辅助测试函数（需要访问私有函数的逻辑）
fn gelu_test(x: f32) -> f32 {
    let x3 = x * x * x;
    let inner = 0.7978845608f32 * (x + 0.044715f32 * x3);
    0.5 * x * (1.0 + inner.tanh())
}

fn relu_test(x: f32) -> f32 {
    x.max(0.0)
}

fn silu_test(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}
