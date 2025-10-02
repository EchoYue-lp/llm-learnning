use mini_llm::transformer::*;
use mini_llm::matrix_ops::MetalContext;
use mini_llm::feedforward::Activation;

#[test]
fn test_transformer_block() {
    test_transformer();
}

pub fn test_transformer() {
    println!("🔷 Testing Transformer Block\n");

    test_layer_norm();
    test_layer_norm_properties();
    test_residual_connection();
    test_transformer_block_creation();
    test_transformer_block_forward();
    test_gpu_transformer();
    test_weight_io();

    println!("\n✅ All Transformer Block tests passed!");
}

fn test_layer_norm() {
    println!("Testing Layer Normalization...");

    let config = LayerNormConfig {
        d_model: 8,
        eps: 1e-5,
    };
    let ln = LayerNorm::new(config.clone());

    let seq_len = 4;
    let input = vec![vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]; seq_len];
    let output = ln.forward(&input);

    println!("  Input shape: ({}, {})", input.len(), input[0].len());
    println!("  Output shape: ({}, {})", output.len(), output[0].len());
    println!("  First row input: {:?}", &input[0][..4]);
    println!("  First row output: {:?}", &output[0][..4]);

    assert_eq!(output.len(), seq_len);
    assert_eq!(output[0].len(), 8);

    println!("  ✓ Passed\n");
}

fn test_layer_norm_properties() {
    println!("Testing LayerNorm Properties...");

    let config = LayerNormConfig {
        d_model: 128,
        eps: 1e-5,
    };
    let ln = LayerNorm::new(config);

    // Create input with some variation (alternating values)
    let input: Vec<Vec<f32>> = (0..4)
        .map(|_| {
            (0..128).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect()
        })
        .collect();
    let output = ln.forward(&input);

    // 验证每行的均值接近 0，标准差接近 1
    for (i, row) in output.iter().enumerate() {
        let mean: f32 = row.iter().sum::<f32>() / row.len() as f32;
        let variance: f32 = row.iter()
            .map(|&x| (x - mean).powi(2))
            .sum::<f32>() / row.len() as f32;
        let std = variance.sqrt();

        println!("  Row {}: mean={:.6}, std={:.6}", i, mean, std);
        assert!((mean - 0.0).abs() < 1e-4, "Mean should be close to 0");
        assert!((std - 1.0).abs() < 1e-4, "Std should be close to 1");
    }

    println!("  ✓ Passed\n");
}

fn test_residual_connection() {
    println!("Testing Residual Connection...");

    let input = vec![
        vec![1.0, 2.0, 3.0],
        vec![4.0, 5.0, 6.0],
    ];
    let residual = vec![
        vec![0.1, 0.2, 0.3],
        vec![0.4, 0.5, 0.6],
    ];

    let output = TransformerBlock::add_residual(&input, &residual);

    println!("  Input[0]: {:?}", input[0]);
    println!("  Residual[0]: {:?}", residual[0]);
    println!("  Output[0]: {:?}", output[0]);

    assert_eq!(output[0][0], 1.1);
    assert_eq!(output[0][1], 2.2);
    assert_eq!(output[1][0], 4.4);

    println!("  ✓ Passed\n");
}

fn test_transformer_block_creation() {
    println!("Testing Transformer Block Creation...");

    let config = TransformerBlockConfig::mini();
    let block = TransformerBlock::new(config.clone(), true);

    println!("  d_model: {}", block.config.d_model);
    println!("  n_heads: {}", block.config.n_heads);
    println!("  d_ff: {}", block.config.d_ff);
    println!("  Components: LayerNorm×2, Attention, FFN");

    assert_eq!(block.config.d_model, 128);
    assert_eq!(block.config.n_heads, 4);
    assert_eq!(block.config.d_ff, 512);

    println!("  ✓ Passed\n");
}

fn test_transformer_block_forward() {
    println!("Testing Transformer Block Forward Pass...");

    let config = TransformerBlockConfig::mini();
    let block = TransformerBlock::new(config.clone(), false);

    let seq_len = 8;
    let input = vec![vec![0.1; config.d_model]; seq_len];

    let output = block.forward(&input);

    println!("  Input shape: ({}, {})", input.len(), input[0].len());
    println!("  Output shape: ({}, {})", output.len(), output[0].len());
    println!("  First token output (first 8 dims): {:?}", &output[0][..8]);
    println!("  Last token output (first 8 dims): {:?}", &output[seq_len-1][..8]);

    assert_eq!(output.len(), seq_len);
    assert_eq!(output[0].len(), config.d_model);

    // 验证输出不全是零
    let has_non_zero = output.iter()
        .any(|row| row.iter().any(|&x| x.abs() > 1e-6));
    assert!(has_non_zero, "Output should have non-zero values");

    // 验证残差连接确实改变了输入（不完全相同）
    let differs_from_input = output.iter()
        .zip(input.iter())
        .any(|(out, inp)| {
            out.iter().zip(inp.iter())
                .any(|(o, i)| (o - i).abs() > 1e-3)
        });
    assert!(differs_from_input, "Output should differ from input");

    println!("  ✓ Passed\n");
}

fn test_gpu_transformer() {
    println!("Testing GPU-Accelerated Transformer Block...");

    let ctx = match MetalContext::new() {
        Ok(c) => c,
        Err(e) => {
            println!("  ⚠️  Skipped: {}", e);
            return;
        }
    };

    let config = TransformerBlockConfig::mini();
    let block = TransformerBlock::new(config.clone(), true);

    let seq_len = 4;
    let input = vec![vec![0.1; config.d_model]; seq_len];

    // CPU 版本
    let cpu_output = block.forward(&input);

    // GPU 版本
    let gpu_output = block.forward_gpu(&ctx, &input);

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
    assert!(max_diff < 1.0, "CPU and GPU outputs should be reasonably close");

    println!("  ✓ Passed\n");
}

fn test_weight_io() {
    println!("Testing Weight Loading/Saving...");

    let config = TransformerBlockConfig::mini();
    let block = TransformerBlock::new(config.clone(), true);

    // 导出权重
    let weights = block.flatten_weights();

    println!("  Exported weights:");
    println!("    ln1.gamma: {}", weights.get("ln1.gamma").unwrap().len());
    println!("    ln1.beta: {}", weights.get("ln1.beta").unwrap().len());
    println!("    attn.w_q: {}", weights.get("attn.w_q").unwrap().len());
    println!("    ln2.gamma: {}", weights.get("ln2.gamma").unwrap().len());
    println!("    ffn.w1: {}", weights.get("ffn.w1").unwrap().len());
    println!("    Total keys: {}", weights.len());

    assert!(weights.contains_key("ln1.gamma"));
    assert!(weights.contains_key("attn.w_q"));
    assert!(weights.contains_key("ffn.w1"));

    // 重新加载权重
    let mut new_block = TransformerBlock::new(config.clone(), true);
    new_block.load_weights(weights);

    // 验证权重相同
    let input = vec![vec![0.1; config.d_model]; 4];
    let output1 = block.forward(&input);
    let output2 = new_block.forward(&input);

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

pub fn demo_transformer_block() {
    println!("\n📊 Transformer Block Demo\n");

    // 创建 GPT-2 Small 配置
    let config = TransformerBlockConfig::gpt2_small();
    println!("GPT-2 Small Transformer Block Config:");
    println!("  d_model:    {}", config.d_model);
    println!("  n_heads:    {}", config.n_heads);
    println!("  d_ff:       {}", config.d_ff);
    println!("  activation: {:?}", config.activation);
    println!("  causal:     {}", config.causal);
    println!("  eps:        {}\n", config.eps);

    let block = TransformerBlock::new(config.clone(), true);

    // 模拟输入
    let seq_len = 10;
    let input = vec![vec![0.01; config.d_model]; seq_len];

    println!("Input:");
    println!("  Shape: ({}, {})", input.len(), input[0].len());
    println!("  First token (first 10 dims): {:?}\n", &input[0][..10]);

    let output = block.forward(&input);

    println!("Output:");
    println!("  Shape: ({}, {})", output.len(), output[0].len());
    println!("  First token (first 10 dims): {:?}", &output[0][..10]);
    println!("  Last token (first 10 dims): {:?}\n", &output[seq_len - 1][..10]);

    // 参数量估算
    let ln_params = config.d_model * 2 * 2;  // 2 LayerNorms, each with gamma and beta
    let attn_params = config.d_model * config.d_model * 4  // W_Q, W_K, W_V, W_O
                      + config.d_model * 4;  // biases
    let ffn_params = config.d_model * config.d_ff  // W1
                     + config.d_ff * config.d_model  // W2
                     + config.d_ff + config.d_model;  // biases

    let total_params = ln_params + attn_params + ffn_params;
    let params_mb = total_params * 4 / 1_000_000; // 4 bytes per f32

    println!("Parameters per block:");
    println!("  LayerNorm×2: {} params", ln_params);
    println!("  Attention:   {} params", attn_params);
    println!("  FFN:         {} params", ffn_params);
    println!("  Total:       {} params ({} MB)", total_params, params_mb);
}

pub fn visualize_data_flow() {
    println!("\n🔬 Transformer Block Data Flow\n");

    let config = TransformerBlockConfig {
        d_model: 16,
        n_heads: 2,
        d_ff: 64,
        dropout: 0.0,
        activation: Activation::GELU,
        eps: 1e-5,
        causal: true,
    };

    let block = TransformerBlock::new(config.clone(), false);

    let seq_len = 3;
    let input = vec![
        vec![1.0; config.d_model],
        vec![2.0; config.d_model],
        vec![3.0; config.d_model],
    ];

    println!("Tracing forward pass:");
    println!("\n1. Input:");
    for (i, row) in input.iter().enumerate() {
        println!("   Token {}: [{:.2}, {:.2}, ...]", i, row[0], row[1]);
    }

    let ln1_out = block.ln1.forward(&input);
    println!("\n2. After LayerNorm1:");
    for (i, row) in ln1_out.iter().enumerate() {
        println!("   Token {}: [{:.2}, {:.2}, ...]", i, row[0], row[1]);
    }

    let attn_out = block.attention.forward(&ln1_out);
    println!("\n3. After Attention:");
    for (i, row) in attn_out.iter().enumerate() {
        println!("   Token {}: [{:.2}, {:.2}, ...]", i, row[0], row[1]);
    }

    let residual1 = TransformerBlock::add_residual(&input, &attn_out);
    println!("\n4. After Residual1:");
    for (i, row) in residual1.iter().enumerate() {
        println!("   Token {}: [{:.2}, {:.2}, ...]", i, row[0], row[1]);
    }

    let output = block.forward(&input);
    println!("\n5. Final Output:");
    for (i, row) in output.iter().enumerate() {
        println!("   Token {}: [{:.2}, {:.2}, ...]", i, row[0], row[1]);
    }
}
