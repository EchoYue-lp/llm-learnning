/// Checkpoint 模块 - 用于保存和恢复训练模型
///
/// 支持的格式：简单的二进制格式，易于读写
/// 未来可以扩展支持 safetensors 等格式

use std::fs::{File, create_dir_all};
use std::io::{self, Read, Write, BufReader, BufWriter};
use std::path::Path;

/// Checkpoint 元数据
#[derive(Debug, Clone)]
pub struct CheckpointMetadata {
    pub model_type: String,
    pub version: String,
    pub epoch: usize,
    pub loss: f32,
    pub timestamp: String,
}

impl CheckpointMetadata {
    pub fn new(model_type: String, epoch: usize, loss: f32) -> Self {
        use std::time::{SystemTime, UNIX_EPOCH};
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs()
            .to_string();

        Self {
            model_type,
            version: "0.1.0".to_string(),
            epoch,
            loss,
            timestamp,
        }
    }
}

/// Checkpoint 保存器
pub struct CheckpointWriter {
    writer: BufWriter<File>,
}

impl CheckpointWriter {
    pub fn new<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        // 确保目录存在
        if let Some(parent) = path.as_ref().parent() {
            create_dir_all(parent)?;
        }

        let file = File::create(path)?;
        let writer = BufWriter::new(file);
        Ok(Self { writer })
    }

    /// 写入元数据
    pub fn write_metadata(&mut self, metadata: &CheckpointMetadata) -> io::Result<()> {
        self.write_string(&metadata.model_type)?;
        self.write_string(&metadata.version)?;
        self.write_usize(metadata.epoch)?;
        self.write_f32(metadata.loss)?;
        self.write_string(&metadata.timestamp)?;
        Ok(())
    }

    /// 写入字符串
    pub fn write_string(&mut self, s: &str) -> io::Result<()> {
        let bytes = s.as_bytes();
        self.write_usize(bytes.len())?;
        self.writer.write_all(bytes)?;
        Ok(())
    }

    /// 写入 usize
    pub fn write_usize(&mut self, value: usize) -> io::Result<()> {
        let bytes = (value as u64).to_le_bytes();
        self.writer.write_all(&bytes)?;
        Ok(())
    }

    /// 写入 f32
    pub fn write_f32(&mut self, value: f32) -> io::Result<()> {
        let bytes = value.to_le_bytes();
        self.writer.write_all(&bytes)?;
        Ok(())
    }

    /// 写入 1D 数组
    pub fn write_vec_f32(&mut self, vec: &[f32]) -> io::Result<()> {
        self.write_usize(vec.len())?;
        for &val in vec {
            self.write_f32(val)?;
        }
        Ok(())
    }

    /// 写入 2D 数组
    pub fn write_vec2d_f32(&mut self, vec: &[Vec<f32>]) -> io::Result<()> {
        self.write_usize(vec.len())?;
        if !vec.is_empty() {
            self.write_usize(vec[0].len())?;
            for row in vec {
                for &val in row {
                    self.write_f32(val)?;
                }
            }
        } else {
            self.write_usize(0)?;
        }
        Ok(())
    }

    /// 完成写入
    pub fn finish(self) -> io::Result<()> {
        self.writer.into_inner()?.sync_all()
    }
}

/// Checkpoint 读取器
pub struct CheckpointReader {
    reader: BufReader<File>,
}

impl CheckpointReader {
    pub fn new<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        Ok(Self { reader })
    }

    /// 读取元数据
    pub fn read_metadata(&mut self) -> io::Result<CheckpointMetadata> {
        let model_type = self.read_string()?;
        let version = self.read_string()?;
        let epoch = self.read_usize()?;
        let loss = self.read_f32()?;
        let timestamp = self.read_string()?;

        Ok(CheckpointMetadata {
            model_type,
            version,
            epoch,
            loss,
            timestamp,
        })
    }

    /// 读取字符串
    pub fn read_string(&mut self) -> io::Result<String> {
        let len = self.read_usize()?;
        let mut bytes = vec![0u8; len];
        self.reader.read_exact(&mut bytes)?;
        String::from_utf8(bytes)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    /// 读取 usize
    pub fn read_usize(&mut self) -> io::Result<usize> {
        let mut bytes = [0u8; 8];
        self.reader.read_exact(&mut bytes)?;
        Ok(u64::from_le_bytes(bytes) as usize)
    }

    /// 读取 f32
    pub fn read_f32(&mut self) -> io::Result<f32> {
        let mut bytes = [0u8; 4];
        self.reader.read_exact(&mut bytes)?;
        Ok(f32::from_le_bytes(bytes))
    }

    /// 读取 1D 数组
    pub fn read_vec_f32(&mut self) -> io::Result<Vec<f32>> {
        let len = self.read_usize()?;
        let mut vec = Vec::with_capacity(len);
        for _ in 0..len {
            vec.push(self.read_f32()?);
        }
        Ok(vec)
    }

    /// 读取 2D 数组
    pub fn read_vec2d_f32(&mut self) -> io::Result<Vec<Vec<f32>>> {
        let rows = self.read_usize()?;
        let cols = self.read_usize()?;

        let mut vec = Vec::with_capacity(rows);
        for _ in 0..rows {
            let mut row = Vec::with_capacity(cols);
            for _ in 0..cols {
                row.push(self.read_f32()?);
            }
            vec.push(row);
        }
        Ok(vec)
    }
}

/// 便捷函数：保存模型权重
pub fn save_checkpoint<P: AsRef<Path>>(
    path: P,
    metadata: &CheckpointMetadata,
    save_fn: impl FnOnce(&mut CheckpointWriter) -> io::Result<()>,
) -> io::Result<()> {
    let mut writer = CheckpointWriter::new(path)?;
    writer.write_metadata(metadata)?;
    save_fn(&mut writer)?;
    writer.finish()?;
    Ok(())
}

/// 便捷函数：加载模型权重
pub fn load_checkpoint<P: AsRef<Path>>(
    path: P,
    load_fn: impl FnOnce(&mut CheckpointReader) -> io::Result<()>,
) -> io::Result<CheckpointMetadata> {
    let mut reader = CheckpointReader::new(path)?;
    let metadata = reader.read_metadata()?;
    load_fn(&mut reader)?;
    Ok(metadata)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_checkpoint_roundtrip() -> io::Result<()> {
        let temp_path = "test_checkpoint.bin";

        // 写入
        let metadata = CheckpointMetadata::new("test_model".to_string(), 5, 1.234);
        let test_vec = vec![1.0, 2.0, 3.0, 4.0];
        let test_vec2d = vec![
            vec![1.0, 2.0],
            vec![3.0, 4.0],
        ];

        save_checkpoint(temp_path, &metadata, |writer| {
            writer.write_vec_f32(&test_vec)?;
            writer.write_vec2d_f32(&test_vec2d)?;
            Ok(())
        })?;

        // 读取
        let mut loaded_vec = Vec::new();
        let mut loaded_vec2d = Vec::new();

        let loaded_metadata = load_checkpoint(temp_path, |reader| {
            loaded_vec = reader.read_vec_f32()?;
            loaded_vec2d = reader.read_vec2d_f32()?;
            Ok(())
        })?;

        // 验证
        assert_eq!(loaded_metadata.model_type, "test_model");
        assert_eq!(loaded_metadata.epoch, 5);
        assert!((loaded_metadata.loss - 1.234).abs() < 1e-6);
        assert_eq!(loaded_vec, test_vec);
        assert_eq!(loaded_vec2d, test_vec2d);

        // 清理
        std::fs::remove_file(temp_path)?;

        Ok(())
    }
}
