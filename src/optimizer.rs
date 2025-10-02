/// 优化器模块
/// 实现常见的优化算法（SGD, Adam）

use std::collections::HashMap;

/// 优化器配置
#[derive(Debug, Clone)]
pub struct OptimizerConfig {
    pub learning_rate: f32,
    pub weight_decay: f32,  // L2 正则化
    pub grad_clip: Option<f32>,  // 梯度裁剪
}

impl OptimizerConfig {
    pub fn default() -> Self {
        Self {
            learning_rate: 3e-4,
            weight_decay: 0.01,
            grad_clip: Some(1.0),
        }
    }

    pub fn sgd(learning_rate: f32) -> Self {
        Self {
            learning_rate,
            weight_decay: 0.0,
            grad_clip: None,
        }
    }
}

/// SGD 优化器
pub struct SGD {
    pub config: OptimizerConfig,
}

impl SGD {
    pub fn new(config: OptimizerConfig) -> Self {
        Self { config }
    }

    /// 更新参数
    /// params: 当前参数
    /// grads: 梯度
    pub fn step(&self, params: &mut [f32], grads: &[f32]) {
        assert_eq!(params.len(), grads.len());

        for i in 0..params.len() {
            let mut grad = grads[i];

            // 梯度裁剪
            if let Some(clip) = self.config.grad_clip {
                grad = grad.clamp(-clip, clip);
            }

            // 权重衰减 (L2 正则化)
            if self.config.weight_decay > 0.0 {
                grad += self.config.weight_decay * params[i];
            }

            // 参数更新: θ = θ - lr * ∇θ
            params[i] -= self.config.learning_rate * grad;
        }
    }

    /// 更新 2D 参数
    pub fn step_2d(&self, params: &mut [Vec<f32>], grads: &[Vec<f32>]) {
        assert_eq!(params.len(), grads.len());

        for i in 0..params.len() {
            assert_eq!(params[i].len(), grads[i].len());
            for j in 0..params[i].len() {
                let mut grad = grads[i][j];

                if let Some(clip) = self.config.grad_clip {
                    grad = grad.clamp(-clip, clip);
                }

                if self.config.weight_decay > 0.0 {
                    grad += self.config.weight_decay * params[i][j];
                }

                params[i][j] -= self.config.learning_rate * grad;
            }
        }
    }
}

/// Adam 优化器
pub struct Adam {
    pub config: OptimizerConfig,
    pub beta1: f32,  // 一阶矩估计的指数衰减率
    pub beta2: f32,  // 二阶矩估计的指数衰减率
    pub epsilon: f32,
    pub step_count: usize,

    // 状态
    pub m: HashMap<String, Vec<f32>>,  // 一阶矩估计（均值）
    pub v: HashMap<String, Vec<f32>>,  // 二阶矩估计（未中心化的方差）
}

impl Adam {
    pub fn new(config: OptimizerConfig) -> Self {
        Self {
            config,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            step_count: 0,
            m: HashMap::new(),
            v: HashMap::new(),
        }
    }

    /// 更新参数
    pub fn step(&mut self, param_name: &str, params: &mut [f32], grads: &[f32]) {
        assert_eq!(params.len(), grads.len());

        self.step_count += 1;

        // 初始化状态
        if !self.m.contains_key(param_name) {
            self.m.insert(param_name.to_string(), vec![0.0; params.len()]);
            self.v.insert(param_name.to_string(), vec![0.0; params.len()]);
        }

        let m = self.m.get_mut(param_name).unwrap();
        let v = self.v.get_mut(param_name).unwrap();

        let lr = self.config.learning_rate;
        let beta1 = self.beta1;
        let beta2 = self.beta2;
        let eps = self.epsilon;

        // 偏差修正
        let bias_correction1 = 1.0 - beta1.powi(self.step_count as i32);
        let bias_correction2 = 1.0 - beta2.powi(self.step_count as i32);

        for i in 0..params.len() {
            let mut grad = grads[i];

            // 梯度裁剪
            if let Some(clip) = self.config.grad_clip {
                grad = grad.clamp(-clip, clip);
            }

            // 权重衰减
            if self.config.weight_decay > 0.0 {
                grad += self.config.weight_decay * params[i];
            }

            // 更新一阶矩估计: m = β1 * m + (1 - β1) * grad
            m[i] = beta1 * m[i] + (1.0 - beta1) * grad;

            // 更新二阶矩估计: v = β2 * v + (1 - β2) * grad²
            v[i] = beta2 * v[i] + (1.0 - beta2) * grad * grad;

            // 偏差修正后的估计
            let m_hat = m[i] / bias_correction1;
            let v_hat = v[i] / bias_correction2;

            // 参数更新: θ = θ - lr * m_hat / (√v_hat + ε)
            params[i] -= lr * m_hat / (v_hat.sqrt() + eps);
        }
    }

    /// 重置优化器状态
    pub fn reset(&mut self) {
        self.step_count = 0;
        self.m.clear();
        self.v.clear();
    }
}

/// 梯度工具函数
pub mod grad_utils {
    /// 计算梯度的 L2 范数
    pub fn grad_norm(grads: &[f32]) -> f32 {
        grads.iter().map(|&g| g * g).sum::<f32>().sqrt()
    }

    /// 梯度裁剪（全局范数）
    pub fn clip_grad_norm(grads: &mut [f32], max_norm: f32) {
        let norm = grad_norm(grads);
        if norm > max_norm {
            let scale = max_norm / norm;
            for g in grads.iter_mut() {
                *g *= scale;
            }
        }
    }

    /// 将 2D 梯度扁平化
    pub fn flatten_grads(grads_2d: &[Vec<f32>]) -> Vec<f32> {
        grads_2d.iter().flat_map(|row| row.iter().copied()).collect()
    }

    /// 将扁平梯度恢复为 2D
    pub fn unflatten_grads(grads_flat: &[f32], rows: usize, cols: usize) -> Vec<Vec<f32>> {
        grads_flat.chunks(cols)
            .take(rows)
            .map(|chunk| chunk.to_vec())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sgd_step() {
        let config = OptimizerConfig::sgd(0.1);
        let optimizer = SGD::new(config);

        let mut params = vec![1.0, 2.0, 3.0];
        let grads = vec![0.1, 0.2, 0.3];

        optimizer.step(&mut params, &grads);

        // θ = θ - lr * grad
        assert!((params[0] - 0.99).abs() < 1e-6);  // 1.0 - 0.1 * 0.1
        assert!((params[1] - 1.98).abs() < 1e-6);  // 2.0 - 0.1 * 0.2
        assert!((params[2] - 2.97).abs() < 1e-6);  // 3.0 - 0.1 * 0.3
    }

    #[test]
    fn test_adam_step() {
        let config = OptimizerConfig::default();
        let mut optimizer = Adam::new(config);

        let mut params = vec![1.0, 2.0];
        let grads = vec![0.1, 0.2];

        optimizer.step("test", &mut params, &grads);

        // 参数应该改变（具体值取决于 Adam 算法）
        assert!(params[0] != 1.0);
        assert!(params[1] != 2.0);
    }

    #[test]
    fn test_grad_clip() {
        use grad_utils::*;

        let mut grads = vec![5.0, 5.0, 5.0];  // norm = √75 ≈ 8.66
        clip_grad_norm(&mut grads, 1.0);

        let norm = grad_norm(&grads);
        assert!((norm - 1.0).abs() < 1e-5);
    }
}
