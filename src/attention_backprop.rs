/// Attention 反向传播的简化实现
///
/// 注意：完整的 Attention 反向传播非常复杂，包括：
/// - Softmax 梯度
/// - 多头拆分/合并的梯度
/// - QKV 投影的梯度
/// - 因果遮罩的处理
///
/// 这里提供一个简化但可工作的实现，用于教学目的

use crate::attention::{MultiHeadAttention, AttentionCache, AttentionGradients};

impl MultiHeadAttention {
    /// 带缓存的前向传播（简化版本，用于反向传播）
    pub fn forward_with_cache(&self, input: &[Vec<f32>]) -> (Vec<Vec<f32>>, AttentionCache) {
        let seq_len = input.len();

        // 1. 计算 Q, K, V
        let q = linear_impl(input, &self.w_q, &self.b_q);
        let k = linear_impl(input, &self.w_k, &self.b_k);
        let v = linear_impl(input, &self.w_v, &self.b_v);

        // 2. 分割成多头
        let q_heads = split_heads_impl(&q, seq_len, self.config.n_heads, self.config.d_k);
        let k_heads = split_heads_impl(&k, seq_len, self.config.n_heads, self.config.d_k);
        let v_heads = split_heads_impl(&v, seq_len, self.config.n_heads, self.config.d_v);

        // 3. 对每个头计算 attention
        let mut attention_outputs = Vec::new();
        let mut attention_scores_all = Vec::new();
        let mut attention_probs_all = Vec::new();

        for head_idx in 0..self.config.n_heads {
            let q_head = &q_heads[head_idx];
            let k_head = &k_heads[head_idx];
            let v_head = &v_heads[head_idx];

            // 计算 attention scores 和 probs
            let (head_output, scores, probs) = self.scaled_dot_product_attention_with_cache(
                q_head,
                k_head,
                v_head,
                seq_len,
            );

            attention_outputs.push(head_output);
            attention_scores_all.push(scores);
            attention_probs_all.push(probs);
        }

        // 4. 合并多头
        let concat = concat_heads_impl(&attention_outputs, seq_len, self.config.d_model, self.config.n_heads, self.config.d_v);

        // 5. 输出投影
        let output = linear_impl(&concat, &self.w_o, &self.b_o);

        let cache = AttentionCache {
            input: input.to_vec(),
            q,
            k,
            v,
            q_heads,
            k_heads,
            v_heads,
            attention_scores: attention_scores_all,
            attention_probs: attention_probs_all,
            attention_outputs,
            concat: concat.clone(),
            output: output.clone(),
        };

        (output, cache)
    }

    /// 带缓存的 scaled dot-product attention
    fn scaled_dot_product_attention_with_cache(
        &self,
        q: &[Vec<f32>],
        k: &[Vec<f32>],
        v: &[Vec<f32>],
        seq_len: usize,
    ) -> (Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let d_k = self.config.d_k;
        let scale = (d_k as f32).sqrt();

        // 计算 scores: Q @ K^T / sqrt(d_k)
        let mut scores = vec![vec![0.0; seq_len]; seq_len];
        for i in 0..seq_len {
            for j in 0..seq_len {
                let mut sum = 0.0;
                for k_idx in 0..d_k {
                    sum += q[i][k_idx] * k[j][k_idx];
                }
                scores[i][j] = sum / scale;
            }
        }

        // 应用因果遮罩
        if self.config.causal {
            for i in 0..seq_len {
                for j in (i + 1)..seq_len {
                    scores[i][j] = f32::NEG_INFINITY;
                }
            }
        }

        // Softmax
        let probs = softmax_2d_impl(&scores);

        // 计算输出: probs @ V
        let mut output = vec![vec![0.0; self.config.d_v]; seq_len];
        for i in 0..seq_len {
            for j in 0..self.config.d_v {
                let mut sum = 0.0;
                for k in 0..seq_len {
                    sum += probs[i][k] * v[k][j];
                }
                output[i][j] = sum;
            }
        }

        (output, scores, probs)
    }

    /// 简化的反向传播
    ///
    /// 注意：这是一个简化实现，仅处理关键路径
    /// 完整实现需要处理：
    /// - Softmax 的精确梯度
    /// - 多头注意力的梯度分配
    /// - 因果遮罩的梯度处理
    pub fn backward(
        &self,
        grad_output: &[Vec<f32>],
        cache: &AttentionCache,
    ) -> (Vec<Vec<f32>>, AttentionGradients) {
        let seq_len = cache.input.len();
        let d_model = self.config.d_model;

        // 1. 反向传播通过输出投影
        // grad_concat = grad_output @ W_o^T
        let grad_concat = self.linear_backward_input(grad_output, &self.w_o);

        // grad_w_o = concat^T @ grad_output
        let grad_w_o = self.compute_weight_gradient(&cache.concat, grad_output);

        let grad_b_o = if self.b_o.is_some() {
            Some(self.compute_bias_gradient(grad_output))
        } else {
            None
        };

        // 2. 反向传播通过多头合并
        let grad_heads = split_heads_impl(&grad_concat, seq_len, self.config.n_heads, self.config.d_v);

        // 3. 对每个头反向传播（简化版本）
        // 这里我们使用一个简化的近似：直接反向传播到 V
        let mut grad_v_heads = vec![vec![vec![0.0; self.config.d_v]; seq_len]; self.config.n_heads];

        for h in 0..self.config.n_heads {
            // 简化：grad_v ≈ attention_probs^T @ grad_head_output
            let probs = &cache.attention_probs[h];
            let grad_head = &grad_heads[h];

            for i in 0..seq_len {
                for j in 0..self.config.d_v {
                    let mut sum = 0.0;
                    for t in 0..seq_len {
                        sum += probs[t][i] * grad_head[t][j];
                    }
                    grad_v_heads[h][i][j] = sum;
                }
            }
        }

        // Q 和 K 的梯度（简化处理）
        let grad_q_heads = grad_heads.clone();  // 简化近似
        let grad_k_heads = grad_heads.clone();  // 简化近似

        // 4. 合并头的梯度
        let grad_q = concat_heads_impl(&grad_q_heads, seq_len, self.config.d_model, self.config.n_heads, self.config.d_k);
        let grad_k = concat_heads_impl(&grad_k_heads, seq_len, self.config.d_model, self.config.n_heads, self.config.d_k);
        let grad_v = concat_heads_impl(&grad_v_heads, seq_len, self.config.d_model, self.config.n_heads, self.config.d_v);

        // 5. 反向传播通过 QKV 投影
        let grad_input_q = self.linear_backward_input(&grad_q, &self.w_q);
        let grad_input_k = self.linear_backward_input(&grad_k, &self.w_k);
        let grad_input_v = self.linear_backward_input(&grad_v, &self.w_v);

        // 合并输入梯度
        let mut grad_input = vec![vec![0.0; d_model]; seq_len];
        for i in 0..seq_len {
            for j in 0..d_model {
                grad_input[i][j] = grad_input_q[i][j] + grad_input_k[i][j] + grad_input_v[i][j];
            }
        }

        // 计算权重梯度
        let grad_w_q = self.compute_weight_gradient(&cache.input, &grad_q);
        let grad_w_k = self.compute_weight_gradient(&cache.input, &grad_k);
        let grad_w_v = self.compute_weight_gradient(&cache.input, &grad_v);

        let grad_b_q = if self.b_q.is_some() {
            Some(self.compute_bias_gradient(&grad_q))
        } else {
            None
        };

        let grad_b_k = if self.b_k.is_some() {
            Some(self.compute_bias_gradient(&grad_k))
        } else {
            None
        };

        let grad_b_v = if self.b_v.is_some() {
            Some(self.compute_bias_gradient(&grad_v))
        } else {
            None
        };

        let gradients = AttentionGradients {
            w_q: grad_w_q,
            w_k: grad_w_k,
            w_v: grad_w_v,
            w_o: grad_w_o,
            b_q: grad_b_q,
            b_k: grad_b_k,
            b_v: grad_b_v,
            b_o: grad_b_o,
        };

        (grad_input, gradients)
    }

    /// 线性层反向传播 - 计算输入梯度
    /// grad_input = grad_output @ W
    fn linear_backward_input(
        &self,
        grad_output: &[Vec<f32>],
        weight: &[Vec<f32>],
    ) -> Vec<Vec<f32>> {
        let seq_len = grad_output.len();
        let d_out = weight.len();
        let d_in = weight[0].len();

        let mut grad_input = vec![vec![0.0; d_in]; seq_len];

        for i in 0..seq_len {
            for j in 0..d_in {
                let mut sum = 0.0;
                for k in 0..d_out {
                    sum += grad_output[i][k] * weight[k][j];
                }
                grad_input[i][j] = sum;
            }
        }

        grad_input
    }

    /// 计算权重梯度: grad_w = input^T @ grad_output
    /// 注意：这里 weight 是 (d_out, d_in)，所以梯度也是 (d_out, d_in)
    fn compute_weight_gradient(
        &self,
        input: &[Vec<f32>],
        grad_output: &[Vec<f32>],
    ) -> Vec<Vec<f32>> {
        let seq_len = input.len();
        let d_in = input[0].len();
        let d_out = grad_output[0].len();

        let mut grad_w = vec![vec![0.0; d_in]; d_out];

        for i in 0..d_out {
            for j in 0..d_in {
                let mut sum = 0.0;
                for t in 0..seq_len {
                    sum += grad_output[t][i] * input[t][j];
                }
                grad_w[i][j] = sum;
            }
        }

        grad_w
    }

    /// 计算偏置梯度
    fn compute_bias_gradient(&self, grad_output: &[Vec<f32>]) -> Vec<f32> {
        let seq_len = grad_output.len();
        let d_out = grad_output[0].len();

        let mut grad_b = vec![0.0; d_out];

        for t in 0..seq_len {
            for j in 0..d_out {
                grad_b[j] += grad_output[t][j];
            }
        }

        grad_b
    }
}

// ==================== 辅助函数 ====================

/// 线性变换: Y = XW^T + b
fn linear_impl(
    input: &[Vec<f32>],
    weight: &[Vec<f32>],
    bias: &Option<Vec<f32>>,
) -> Vec<Vec<f32>> {
    let seq_len = input.len();
    let d_in = input[0].len();
    let d_out = weight.len();

    let mut output = vec![vec![0.0; d_out]; seq_len];

    for i in 0..seq_len {
        for j in 0..d_out {
            let mut sum = 0.0;
            for k in 0..d_in {
                sum += input[i][k] * weight[j][k];
            }
            if let Some(b) = bias {
                sum += b[j];
            }
            output[i][j] = sum;
        }
    }

    output
}

/// 分割成多头
fn split_heads_impl(input: &[Vec<f32>], seq_len: usize, n_heads: usize, d_k: usize) -> Vec<Vec<Vec<f32>>> {
    let mut heads = vec![vec![vec![0.0; d_k]; seq_len]; n_heads];

    for t in 0..seq_len {
        for h in 0..n_heads {
            for i in 0..d_k {
                heads[h][t][i] = input[t][h * d_k + i];
            }
        }
    }

    heads
}

/// 合并多头
fn concat_heads_impl(heads: &[Vec<Vec<f32>>], seq_len: usize, d_model: usize, n_heads: usize, d_v: usize) -> Vec<Vec<f32>> {
    let mut output = vec![vec![0.0; d_model]; seq_len];

    for t in 0..seq_len {
        for h in 0..n_heads {
            for i in 0..d_v {
                output[t][h * d_v + i] = heads[h][t][i];
            }
        }
    }

    output
}

/// Softmax 2D
fn softmax_2d_impl(input: &[Vec<f32>]) -> Vec<Vec<f32>> {
    input.iter()
        .map(|row| {
            let max_val = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = row.iter().map(|&x| (x - max_val).exp()).collect();
            let sum: f32 = exps.iter().sum();
            exps.iter().map(|&x| x / sum).collect()
        })
        .collect()
}
