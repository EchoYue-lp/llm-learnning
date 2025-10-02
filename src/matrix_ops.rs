use metal::*;
use std::mem;

pub struct MetalContext {
    pub device: Device,
    pub command_queue: CommandQueue,
    pub library: Library,
}

impl MetalContext {
    pub fn new() -> Result<Self, String> {
        let device = Device::system_default().ok_or("No Metal device found")?;
        let command_queue = device.new_command_queue();

        let source = std::fs::read_to_string("metal_ops.metal")
            .map_err(|e| format!("Failed to read shader file: {}", e))?;

        let options = CompileOptions::new();
        let library = device
            .new_library_with_source(&source, &options)
            .map_err(|e| format!("Failed to compile shaders: {}", e))?;

        Ok(Self {
            device,
            command_queue,
            library,
        })
    }

    fn create_buffer(&self, data: &[f32]) -> Buffer {
        self.device.new_buffer_with_data(
            unsafe { mem::transmute(data.as_ptr()) },
            (data.len() * mem::size_of::<f32>()) as u64,
            MTLResourceOptions::CPUCacheModeDefaultCache,
        )
    }

    fn create_empty_buffer(&self, size: usize) -> Buffer {
        self.device.new_buffer(
            (size * mem::size_of::<f32>()) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    }

    fn read_buffer(&self, buffer: &Buffer, size: usize) -> Vec<f32> {
        let ptr = buffer.contents() as *const f32;
        let mut result = vec![0.0f32; size];
        unsafe {
            for i in 0..size {
                result[i] = *ptr.add(i);
            }
        }
        result
    }

    fn execute_kernel(
        &self,
        function_name: &str,
        buffers: &[Option<&Buffer>],
        grid_size: MTLSize,
        threadgroup_size: MTLSize,
    ) {
        let function = self.library.get_function(function_name, None).unwrap();
        let pipeline_state = self
            .device
            .new_compute_pipeline_state_with_function(&function)
            .unwrap();

        let command_buffer = self.command_queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(&pipeline_state);
        for (i, buffer) in buffers.iter().enumerate() {
            encoder.set_buffer(i as u64, buffer.map(|b| &**b), 0);
        }

        encoder.dispatch_threads(grid_size, threadgroup_size);
        encoder.end_encoding();

        command_buffer.commit();
        command_buffer.wait_until_completed();
    }
}

// ==================== 矩阵操作 API ====================

/// 矩阵加法: C = A + B
pub fn matrix_add(ctx: &MetalContext, a: &[f32], b: &[f32]) -> Vec<f32> {
    assert_eq!(a.len(), b.len(), "Matrices must have the same size");

    let buffer_a = ctx.create_buffer(a);
    let buffer_b = ctx.create_buffer(b);
    let buffer_c = ctx.create_empty_buffer(a.len());

    let grid_size = MTLSize {
        width: a.len() as u64,
        height: 1,
        depth: 1,
    };
    let threadgroup_size = MTLSize {
        width: 256,
        height: 1,
        depth: 1,
    };

    ctx.execute_kernel(
        "matrix_add",
        &[Some(&buffer_a), Some(&buffer_b), Some(&buffer_c)],
        grid_size,
        threadgroup_size,
    );

    ctx.read_buffer(&buffer_c, a.len())
}

/// 矩阵减法: C = A - B
pub fn matrix_sub(ctx: &MetalContext, a: &[f32], b: &[f32]) -> Vec<f32> {
    assert_eq!(a.len(), b.len(), "Matrices must have the same size");

    let buffer_a = ctx.create_buffer(a);
    let buffer_b = ctx.create_buffer(b);
    let buffer_c = ctx.create_empty_buffer(a.len());

    let grid_size = MTLSize {
        width: a.len() as u64,
        height: 1,
        depth: 1,
    };
    let threadgroup_size = MTLSize {
        width: 256,
        height: 1,
        depth: 1,
    };

    ctx.execute_kernel(
        "matrix_sub",
        &[Some(&buffer_a), Some(&buffer_b), Some(&buffer_c)],
        grid_size,
        threadgroup_size,
    );

    ctx.read_buffer(&buffer_c, a.len())
}

/// Element-wise 乘法: C = A * B
pub fn matrix_mul_elementwise(ctx: &MetalContext, a: &[f32], b: &[f32]) -> Vec<f32> {
    assert_eq!(a.len(), b.len(), "Matrices must have the same size");

    let buffer_a = ctx.create_buffer(a);
    let buffer_b = ctx.create_buffer(b);
    let buffer_c = ctx.create_empty_buffer(a.len());

    let grid_size = MTLSize {
        width: a.len() as u64,
        height: 1,
        depth: 1,
    };
    let threadgroup_size = MTLSize {
        width: 256,
        height: 1,
        depth: 1,
    };

    ctx.execute_kernel(
        "matrix_mul_elementwise",
        &[Some(&buffer_a), Some(&buffer_b), Some(&buffer_c)],
        grid_size,
        threadgroup_size,
    );

    ctx.read_buffer(&buffer_c, a.len())
}

/// 标量乘法: C = A * scalar
pub fn matrix_scale(ctx: &MetalContext, a: &[f32], scalar: f32) -> Vec<f32> {
    let buffer_a = ctx.create_buffer(a);
    let buffer_c = ctx.create_empty_buffer(a.len());
    let buffer_scalar = ctx.device.new_buffer_with_data(
        unsafe { mem::transmute(&scalar as *const f32) },
        mem::size_of::<f32>() as u64,
        MTLResourceOptions::CPUCacheModeDefaultCache,
    );

    let grid_size = MTLSize {
        width: a.len() as u64,
        height: 1,
        depth: 1,
    };
    let threadgroup_size = MTLSize {
        width: 256,
        height: 1,
        depth: 1,
    };

    ctx.execute_kernel(
        "matrix_scale",
        &[Some(&buffer_a), Some(&buffer_c), Some(&buffer_scalar)],
        grid_size,
        threadgroup_size,
    );

    ctx.read_buffer(&buffer_c, a.len())
}

/// 矩阵乘法: C = A @ B
/// A: (M x K), B: (K x N), C: (M x N)
pub fn matmul(ctx: &MetalContext, a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    assert_eq!(a.len(), m * k, "Matrix A size mismatch");
    assert_eq!(b.len(), k * n, "Matrix B size mismatch");

    let buffer_a = ctx.create_buffer(a);
    let buffer_b = ctx.create_buffer(b);
    let buffer_c = ctx.create_empty_buffer(m * n);

    let m_u32 = m as u32;
    let k_u32 = k as u32;
    let n_u32 = n as u32;

    let buffer_m = ctx.device.new_buffer_with_data(
        unsafe { mem::transmute(&m_u32 as *const u32) },
        mem::size_of::<u32>() as u64,
        MTLResourceOptions::CPUCacheModeDefaultCache,
    );
    let buffer_k = ctx.device.new_buffer_with_data(
        unsafe { mem::transmute(&k_u32 as *const u32) },
        mem::size_of::<u32>() as u64,
        MTLResourceOptions::CPUCacheModeDefaultCache,
    );
    let buffer_n = ctx.device.new_buffer_with_data(
        unsafe { mem::transmute(&n_u32 as *const u32) },
        mem::size_of::<u32>() as u64,
        MTLResourceOptions::CPUCacheModeDefaultCache,
    );

    let grid_size = MTLSize {
        width: n as u64,
        height: m as u64,
        depth: 1,
    };
    let threadgroup_size = MTLSize {
        width: 16,
        height: 16,
        depth: 1,
    };

    ctx.execute_kernel(
        "matmul",
        &[
            Some(&buffer_a),
            Some(&buffer_b),
            Some(&buffer_c),
            Some(&buffer_m),
            Some(&buffer_k),
            Some(&buffer_n),
        ],
        grid_size,
        threadgroup_size,
    );

    ctx.read_buffer(&buffer_c, m * n)
}

/// ReLU 激活函数
pub fn relu(ctx: &MetalContext, input: &[f32]) -> Vec<f32> {
    let buffer_input = ctx.create_buffer(input);
    let buffer_output = ctx.create_empty_buffer(input.len());

    let grid_size = MTLSize {
        width: input.len() as u64,
        height: 1,
        depth: 1,
    };
    let threadgroup_size = MTLSize {
        width: 256,
        height: 1,
        depth: 1,
    };

    ctx.execute_kernel(
        "relu",
        &[Some(&buffer_input), Some(&buffer_output)],
        grid_size,
        threadgroup_size,
    );

    ctx.read_buffer(&buffer_output, input.len())
}

/// GELU 激活函数
pub fn gelu(ctx: &MetalContext, input: &[f32]) -> Vec<f32> {
    let buffer_input = ctx.create_buffer(input);
    let buffer_output = ctx.create_empty_buffer(input.len());

    let grid_size = MTLSize {
        width: input.len() as u64,
        height: 1,
        depth: 1,
    };
    let threadgroup_size = MTLSize {
        width: 256,
        height: 1,
        depth: 1,
    };

    ctx.execute_kernel(
        "gelu",
        &[Some(&buffer_input), Some(&buffer_output)],
        grid_size,
        threadgroup_size,
    );

    ctx.read_buffer(&buffer_output, input.len())
}

/// Softmax (按行计算)
pub fn softmax(ctx: &MetalContext, input: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    assert_eq!(input.len(), rows * cols, "Input size mismatch");

    let buffer_input = ctx.create_buffer(input);
    let buffer_output = ctx.create_empty_buffer(input.len());
    let buffer_max = ctx.create_empty_buffer(rows);
    let buffer_sum = ctx.create_empty_buffer(rows);

    let cols_u32 = cols as u32;
    let buffer_cols = ctx.device.new_buffer_with_data(
        unsafe { mem::transmute(&cols_u32 as *const u32) },
        mem::size_of::<u32>() as u64,
        MTLResourceOptions::CPUCacheModeDefaultCache,
    );

    let grid_1d = MTLSize {
        width: rows as u64,
        height: 1,
        depth: 1,
    };
    let threadgroup_1d = MTLSize {
        width: 1,
        height: 1,
        depth: 1,
    };

    // Step 1: 找最大值
    ctx.execute_kernel(
        "softmax_max",
        &[Some(&buffer_input), Some(&buffer_max), Some(&buffer_cols)],
        grid_1d,
        threadgroup_1d,
    );

    // Step 2: 计算 exp 和 sum
    ctx.execute_kernel(
        "softmax_exp_sum",
        &[
            Some(&buffer_input),
            Some(&buffer_max),
            Some(&buffer_output),
            Some(&buffer_sum),
            Some(&buffer_cols),
        ],
        grid_1d,
        threadgroup_1d,
    );

    // Step 3: 归一化
    ctx.execute_kernel(
        "softmax_normalize",
        &[Some(&buffer_output), Some(&buffer_sum), Some(&buffer_cols)],
        grid_1d,
        threadgroup_1d,
    );

    ctx.read_buffer(&buffer_output, input.len())
}