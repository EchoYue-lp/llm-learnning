use mini_llm::feedforward::{FeedForwardNetwork, FFNConfig, Activation};
use mini_llm::optimizer::{SGD, OptimizerConfig};

#[test]
fn test_backprop() {
    test_backpropagation();
}

pub fn test_backpropagation() {
    println!("🔬 Testing Backpropagation\n");

    test_ffn_backward_shapes();
    test_gradient_descent();
    test_optimizer_sgd();
    test_optimizer_adam();

    println!("\n✅ All backpropagation tests passed!");
}

fn test_ffn_backward_shapes() {
    println!("Testing FFN Backward Pass Shapes...");

    let config = FFNConfig {
        d_model: 8,
        d_ff: 16,
        dropout: 0.0,
        activation: Activation::ReLU,
    };

    let ffn = FeedForwardNetwork::new(config.clone(), true);

    // 前向传播
    let input = vec![
        vec![1.0, 0.5, 0.3, 0.2, 0.1, 0.0, -0.1, -0.2],
        vec![0.5, 1.0, 0.5, 0.3, 0.2, 0.1, 0.0, -0.1],
    ];

    let (output, cache) = ffn.forward_with_cache(&input);

    println!("  Input shape: ({}, {})", input.len(), input[0].len());
    println!("  Output shape: ({}, {})", output.len(), output[0].len());

    // 反向传播
    let grad_output = vec![
        vec![0.1; config.d_model],
        vec![0.1; config.d_model],
    ];

    let (grad_input, gradients) = ffn.backward(&grad_output, &cache);

    println!("  Grad input shape: ({}, {})", grad_input.len(), grad_input[0].len());
    println!("  Grad w1 shape: ({}, {})", gradients.w1.len(), gradients.w1[0].len());
    println!("  Grad w2 shape: ({}, {})", gradients.w2.len(), gradients.w2[0].len());

    // 验证形状
    assert_eq!(grad_input.len(), input.len());
    assert_eq!(grad_input[0].len(), input[0].len());
    assert_eq!(gradients.w1.len(), config.d_model);
    assert_eq!(gradients.w1[0].len(), config.d_ff);
    assert_eq!(gradients.w2.len(), config.d_ff);
    assert_eq!(gradients.w2[0].len(), config.d_model);

    // 验证梯度不全为零
    let has_nonzero_grad = gradients.w1.iter()
        .any(|row| row.iter().any(|&g| g.abs() > 1e-6));
    assert!(has_nonzero_grad, "Gradients should have non-zero values");

    println!("  ✓ Passed\n");
}

fn test_gradient_descent() {
    println!("Testing Gradient Descent Convergence...");

    let config = FFNConfig {
        d_model: 4,
        d_ff: 8,
        dropout: 0.0,
        activation: Activation::ReLU,
    };

    let mut ffn = FeedForwardNetwork::new(config.clone(), true);

    // 简单任务：学习恒等映射
    let train_data = vec![
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.0, 0.0],
        vec![0.0, 0.0, 0.0, 1.0],
    ];

    let optimizer_config = OptimizerConfig::sgd(0.01);
    let optimizer = SGD::new(optimizer_config);

    // 初始损失
    let initial_loss = evaluate_ffn(&ffn, &train_data);
    println!("  Initial loss: {:.6}", initial_loss);

    // 训练 50 个 epoch
    for _ in 0..50 {
        for sample in &train_data {
            let input = vec![sample.clone()];
            let (output, cache) = ffn.forward_with_cache(&input);

            let grad_output = vec![compute_mse_gradient(&output[0], sample)];
            let (_grad_input, gradients) = ffn.backward(&grad_output, &cache);

            optimizer.step_2d(&mut ffn.w1, &gradients.w1);
            optimizer.step_2d(&mut ffn.w2, &gradients.w2);

            if let (Some(ref mut b1), Some(ref grad_b1)) = (&mut ffn.b1, &gradients.b1) {
                optimizer.step(b1, grad_b1);
            }
            if let (Some(ref mut b2), Some(ref grad_b2)) = (&mut ffn.b2, &gradients.b2) {
                optimizer.step(b2, grad_b2);
            }
        }
    }

    // 最终损失
    let final_loss = evaluate_ffn(&ffn, &train_data);
    println!("  Final loss: {:.6}", final_loss);

    // 损失应该减少
    assert!(final_loss < initial_loss, "Loss should decrease during training");
    assert!(final_loss < initial_loss * 0.5, "Loss should decrease significantly (>50%)");

    println!("  Improvement: {:.2}%", (initial_loss - final_loss) / initial_loss * 100.0);
    println!("  ✓ Passed\n");
}

fn test_optimizer_sgd() {
    println!("Testing SGD Optimizer...");

    let config = OptimizerConfig::sgd(0.1);
    let optimizer = SGD::new(config);

    let mut params = vec![1.0, 2.0, 3.0];
    let grads = vec![0.1, 0.2, 0.3];

    println!("  Before: {:?}", params);
    optimizer.step(&mut params, &grads);
    println!("  After:  {:?}", params);

    // θ = θ - lr * grad
    assert!((params[0] - 0.99).abs() < 1e-6);
    assert!((params[1] - 1.98).abs() < 1e-6);
    assert!((params[2] - 2.97).abs() < 1e-6);

    println!("  ✓ Passed\n");
}

fn test_optimizer_adam() {
    println!("Testing Adam Optimizer...");

    let config = OptimizerConfig::default();
    let mut optimizer = mini_llm::optimizer::Adam::new(config);

    let mut params = vec![1.0, 2.0];
    let grads = vec![0.1, 0.2];

    let initial_params = params.clone();
    println!("  Before: {:?}", params);

    optimizer.step("test", &mut params, &grads);
    println!("  After:  {:?}", params);

    // 参数应该改变
    assert!(params[0] != initial_params[0]);
    assert!(params[1] != initial_params[1]);

    // Adam 应该在正确的方向更新（梯度为正，参数应该减少）
    assert!(params[0] < initial_params[0]);
    assert!(params[1] < initial_params[1]);

    println!("  ✓ Passed\n");
}

// 辅助函数

fn evaluate_ffn(ffn: &FeedForwardNetwork, data: &[Vec<f32>]) -> f32 {
    let mut total_loss = 0.0;

    for sample in data {
        let input = vec![sample.clone()];
        let output = ffn.forward(&input);
        let loss = compute_mse_loss(&output[0], sample);
        total_loss += loss;
    }

    total_loss / data.len() as f32
}

fn compute_mse_loss(output: &[f32], target: &[f32]) -> f32 {
    assert_eq!(output.len(), target.len());

    let mut loss = 0.0;
    for i in 0..output.len() {
        let diff = output[i] - target[i];
        loss += diff * diff;
    }

    loss / output.len() as f32
}

fn compute_mse_gradient(output: &[f32], target: &[f32]) -> Vec<f32> {
    assert_eq!(output.len(), target.len());

    output.iter()
        .zip(target.iter())
        .map(|(&o, &t)| 2.0 * (o - t) / output.len() as f32)
        .collect()
}
