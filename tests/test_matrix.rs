use mini_llm::matrix_ops::*;

#[test]
fn test_matrix_ops() {
    test_all_operations();
}

pub fn test_all_operations() {
    println!("🧪 Testing Metal Matrix Operations\n");

    let ctx = MetalContext::new().expect("Failed to create Metal context");

    test_matrix_add(&ctx);
    test_matrix_sub(&ctx);
    test_matrix_mul_elementwise(&ctx);
    test_matrix_scale(&ctx);
    test_matmul(&ctx);
    test_relu(&ctx);
    test_gelu(&ctx);
    test_softmax(&ctx);

    println!("\n✅ All tests passed!");
}

fn test_matrix_add(ctx: &MetalContext) {
    println!("Testing matrix_add...");
    let a = vec![1.0, 2.0, 3.0, 4.0];
    let b = vec![5.0, 6.0, 7.0, 8.0];
    let result = matrix_add(ctx, &a, &b);
    let expected = vec![6.0, 8.0, 10.0, 12.0];

    assert_close(&result, &expected, 1e-5);
    println!("  ✓ Result: {:?}", result);
}

fn test_matrix_sub(ctx: &MetalContext) {
    println!("Testing matrix_sub...");
    let a = vec![10.0, 20.0, 30.0, 40.0];
    let b = vec![5.0, 6.0, 7.0, 8.0];
    let result = matrix_sub(ctx, &a, &b);
    let expected = vec![5.0, 14.0, 23.0, 32.0];

    assert_close(&result, &expected, 1e-5);
    println!("  ✓ Result: {:?}", result);
}

fn test_matrix_mul_elementwise(ctx: &MetalContext) {
    println!("Testing matrix_mul_elementwise...");
    let a = vec![2.0, 3.0, 4.0, 5.0];
    let b = vec![1.0, 2.0, 3.0, 4.0];
    let result = matrix_mul_elementwise(ctx, &a, &b);
    let expected = vec![2.0, 6.0, 12.0, 20.0];

    assert_close(&result, &expected, 1e-5);
    println!("  ✓ Result: {:?}", result);
}

fn test_matrix_scale(ctx: &MetalContext) {
    println!("Testing matrix_scale...");
    let a = vec![1.0, 2.0, 3.0, 4.0];
    let scalar = 2.5;
    let result = matrix_scale(ctx, &a, scalar);
    let expected = vec![2.5, 5.0, 7.5, 10.0];

    assert_close(&result, &expected, 1e-5);
    println!("  ✓ Result: {:?}", result);
}

fn test_matmul(ctx: &MetalContext) {
    println!("Testing matmul...");
    // 2x3 @ 3x2 = 2x2
    let a = vec![
        1.0, 2.0, 3.0, // row 1
        4.0, 5.0, 6.0, // row 2
    ];
    let b = vec![
        7.0, 8.0,  // row 1
        9.0, 10.0, // row 2
        11.0, 12.0, // row 3
    ];

    let result = matmul(ctx, &a, &b, 2, 3, 2);

    // Expected:
    // [1*7 + 2*9 + 3*11,  1*8 + 2*10 + 3*12]  = [58, 64]
    // [4*7 + 5*9 + 6*11,  4*8 + 5*10 + 6*12]  = [139, 154]
    let expected = vec![58.0, 64.0, 139.0, 154.0];

    assert_close(&result, &expected, 1e-4);
    println!("  ✓ Result: {:?}", result);
}

fn test_relu(ctx: &MetalContext) {
    println!("Testing relu...");
    let input = vec![-2.0, -1.0, 0.0, 1.0, 2.0];
    let result = relu(ctx, &input);
    let expected = vec![0.0, 0.0, 0.0, 1.0, 2.0];

    assert_close(&result, &expected, 1e-5);
    println!("  ✓ Result: {:?}", result);
}

fn test_gelu(ctx: &MetalContext) {
    println!("Testing gelu...");
    let input = vec![-1.0, 0.0, 1.0, 2.0];
    let result = gelu(ctx, &input);

    // GELU 近似值验证（非精确）
    assert!(result[0] < 0.0 && result[0] > -0.2); // GELU(-1) ≈ -0.16
    assert!(result[1].abs() < 1e-5); // GELU(0) = 0
    assert!(result[2] > 0.8 && result[2] < 0.9); // GELU(1) ≈ 0.84
    assert!(result[3] > 1.9); // GELU(2) ≈ 1.96

    println!("  ✓ Result: {:?}", result);
}

fn test_softmax(ctx: &MetalContext) {
    println!("Testing softmax...");
    // 2行3列
    let input = vec![
        1.0, 2.0, 3.0, // row 1
        4.0, 5.0, 6.0, // row 2
    ];
    let result = softmax(ctx, &input, 2, 3);

    // 验证每行和为 1
    let row1_sum: f32 = result[0..3].iter().sum();
    let row2_sum: f32 = result[3..6].iter().sum();

    assert!((row1_sum - 1.0).abs() < 1e-5, "Row 1 sum: {}", row1_sum);
    assert!((row2_sum - 1.0).abs() < 1e-5, "Row 2 sum: {}", row2_sum);

    // 验证单调性（较大的输入应该有较大的输出）
    assert!(result[0] < result[1]);
    assert!(result[1] < result[2]);
    assert!(result[3] < result[4]);
    assert!(result[4] < result[5]);

    println!("  ✓ Result: {:?}", result);
}

fn assert_close(a: &[f32], b: &[f32], epsilon: f32) {
    assert_eq!(a.len(), b.len(), "Array lengths don't match");
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        assert!(
            (x - y).abs() < epsilon,
            "Mismatch at index {}: {} vs {} (diff: {})",
            i,
            x,
            y,
            (x - y).abs()
        );
    }
}