/// 反向传播演示
/// 展示如何使用反向传播训练一个简单的 FFN

use crate::feedforward::{FeedForwardNetwork, FFNConfig, Activation};
use crate::optimizer::{SGD, OptimizerConfig};

/// 演示 FFN 的反向传播和训练
pub fn demo_ffn_training() {
    println!("🎓 FFN Backpropagation Training Demo\n");

    // 1. 创建一个小型 FFN
    let config = FFNConfig {
        d_model: 8,
        d_ff: 16,
        dropout: 0.0,
        activation: Activation::ReLU,
    };

    let mut ffn = FeedForwardNetwork::new(config.clone(), true);

    println!("Model Configuration:");
    println!("  d_model: {}", config.d_model);
    println!("  d_ff: {}", config.d_ff);
    println!("  activation: {:?}\n", config.activation);

    // 2. 创建简单的训练数据
    // 任务：学习恒等映射（输出应该等于输入）
    let train_data = vec![
        vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        vec![1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    ];

    println!("Training data: {} samples\n", train_data.len());

    // 3. 创建优化器
    let optimizer_config = OptimizerConfig::sgd(0.01);
    let optimizer = SGD::new(optimizer_config);

    println!("Optimizer: SGD");
    println!("  Learning rate: {}\n", optimizer.config.learning_rate);

    // 4. 训练前评估
    let initial_loss = evaluate_ffn(&ffn, &train_data);
    println!("Before training:");
    println!("  Loss: {:.6}\n", initial_loss);

    // 5. 训练循环
    println!("Training...");
    let num_epochs = 100;

    for epoch in 0..num_epochs {
        let mut epoch_loss = 0.0;

        for sample in &train_data {
            // 前向传播
            let input = vec![sample.clone()];  // (1, d_model)
            let target = sample.clone();  // 目标是输入本身

            let (output, cache) = ffn.forward_with_cache(&input);

            // 计算损失 (MSE)
            let loss = compute_mse_loss(&output[0], &target);
            epoch_loss += loss;

            // 计算输出梯度 (MSE 的梯度)
            let grad_output = compute_mse_gradient(&output[0], &target);
            let grad_output_batch = vec![grad_output];

            // 反向传播
            let (_grad_input, gradients) = ffn.backward(&grad_output_batch, &cache);

            // 更新参数
            optimizer.step_2d(&mut ffn.w1, &gradients.w1);
            optimizer.step_2d(&mut ffn.w2, &gradients.w2);

            if let (Some(ref mut b1), Some(ref grad_b1)) = (&mut ffn.b1, &gradients.b1) {
                optimizer.step(b1, grad_b1);
            }

            if let (Some(ref mut b2), Some(ref grad_b2)) = (&mut ffn.b2, &gradients.b2) {
                optimizer.step(b2, grad_b2);
            }
        }

        epoch_loss /= train_data.len() as f32;

        if epoch % 10 == 0 {
            println!("  Epoch {}: loss = {:.6}", epoch, epoch_loss);
        }
    }

    // 6. 训练后评估
    let final_loss = evaluate_ffn(&ffn, &train_data);
    println!("\nAfter training:");
    println!("  Loss: {:.6}", final_loss);
    println!("  Improvement: {:.2}%\n", (initial_loss - final_loss) / initial_loss * 100.0);

    // 7. 测试
    println!("Testing on training data:");
    for (i, sample) in train_data.iter().enumerate().take(3) {
        let input = vec![sample.clone()];
        let output = ffn.forward(&input);

        println!("  Sample {}:", i);
        println!("    Input:  {:?}", &sample[..4]);
        println!("    Output: {:?}", &output[0][..4]);
        println!("    Error:  {:.6}", compute_mse_loss(&output[0], sample));
    }
}

/// 评估 FFN 在数据集上的损失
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

/// 计算 MSE 损失
fn compute_mse_loss(output: &[f32], target: &[f32]) -> f32 {
    assert_eq!(output.len(), target.len());

    let mut loss = 0.0;
    for i in 0..output.len() {
        let diff = output[i] - target[i];
        loss += diff * diff;
    }

    loss / output.len() as f32
}

/// 计算 MSE 损失的梯度
fn compute_mse_gradient(output: &[f32], target: &[f32]) -> Vec<f32> {
    assert_eq!(output.len(), target.len());

    output.iter()
        .zip(target.iter())
        .map(|(&o, &t)| 2.0 * (o - t) / output.len() as f32)
        .collect()
}

/// 演示梯度检查
pub fn demo_gradient_check() {
    println!("\n🔍 Gradient Checking Demo\n");

    let config = FFNConfig {
        d_model: 4,
        d_ff: 8,
        dropout: 0.0,
        activation: Activation::ReLU,
    };

    let ffn = FeedForwardNetwork::new(config.clone(), true);

    // 输入和目标
    let input = vec![vec![1.0, 0.5, 0.3, 0.2]];
    let target = vec![0.8, 0.6, 0.4, 0.3];

    // 前向传播
    let (output, cache) = ffn.forward_with_cache(&input);

    println!("Input:  {:?}", input[0]);
    println!("Output: {:?}", output[0]);
    println!("Target: {:?}", target);

    // 计算解析梯度
    let grad_output = compute_mse_gradient(&output[0], &target);
    let (_grad_input, gradients) = ffn.backward(&vec![grad_output], &cache);

    println!("\nAnalytical gradients computed");
    println!("  w1 gradient norm: {:.6}", gradient_norm_2d(&gradients.w1));
    println!("  w2 gradient norm: {:.6}", gradient_norm_2d(&gradients.w2));

    // 数值梯度检查（仅检查几个权重）
    let epsilon = 1e-5;
    let loss_fn = |ffn: &FeedForwardNetwork| {
        let out = ffn.forward(&input);
        compute_mse_loss(&out[0], &target)
    };

    println!("\nNumerical gradient check (sample):");

    // 检查 w1[0][0]
    let mut ffn_plus = ffn.clone_weights();
    ffn_plus.w1[0][0] += epsilon;
    let loss_plus = loss_fn(&ffn_plus);

    let mut ffn_minus = ffn.clone_weights();
    ffn_minus.w1[0][0] -= epsilon;
    let loss_minus = loss_fn(&ffn_minus);

    let numerical_grad = (loss_plus - loss_minus) / (2.0 * epsilon);
    let analytical_grad = gradients.w1[0][0];

    println!("  w1[0][0]:");
    println!("    Numerical:  {:.8}", numerical_grad);
    println!("    Analytical: {:.8}", analytical_grad);
    println!("    Difference: {:.8}", (numerical_grad - analytical_grad).abs());
}

impl FeedForwardNetwork {
    /// 克隆权重（用于数值梯度检查）
    fn clone_weights(&self) -> Self {
        Self {
            config: self.config.clone(),
            w1: self.w1.clone(),
            w2: self.w2.clone(),
            b1: self.b1.clone(),
            b2: self.b2.clone(),
        }
    }
}

/// 计算 2D 梯度的范数
fn gradient_norm_2d(grad: &[Vec<f32>]) -> f32 {
    grad.iter()
        .flat_map(|row| row.iter())
        .map(|&g| g * g)
        .sum::<f32>()
        .sqrt()
}

/// 完整的反向传播演示
pub fn demo_backpropagation() {
    demo_ffn_training();
    demo_gradient_check();

    println!("\n✅ Backpropagation demo completed!");
    println!("\nKey takeaways:");
    println!("  - Forward pass caches intermediate results");
    println!("  - Backward pass computes gradients using chain rule");
    println!("  - SGD optimizer updates weights: θ = θ - lr * ∇θ");
    println!("  - Loss decreases over training iterations");
    println!("  - Gradient checking validates backprop implementation");
}
