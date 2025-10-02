use std::collections::HashMap;
use std::fs;
use std::io::{self, BufRead};
use std::path::Path;

/// BPE Tokenizer
/// 基于 GPT-2 的 Byte-Level BPE 实现
pub struct BPETokenizer {
    /// 词汇表：token -> id
    pub vocab: HashMap<Vec<u8>, usize>,
    /// 反向词汇表：id -> token
    pub id_to_token: HashMap<usize, Vec<u8>>,
    /// BPE 合并规则：(token1, token2) -> rank (优先级)
    pub merges: HashMap<(Vec<u8>, Vec<u8>), usize>,
    /// 特殊 tokens
    pub special_tokens: HashMap<String, usize>,
}

impl BPETokenizer {
    /// 创建一个新的 tokenizer
    pub fn new(
        vocab: HashMap<Vec<u8>, usize>,
        merges: Vec<(Vec<u8>, Vec<u8>)>,
    ) -> Self {
        let id_to_token = vocab.iter()
            .map(|(token, id)| (*id, token.clone()))
            .collect();

        let merges_map = merges.into_iter()
            .enumerate()
            .map(|(rank, (a, b))| ((a, b), rank))
            .collect();

        Self {
            vocab,
            id_to_token,
            merges: merges_map,
            special_tokens: HashMap::new(),
        }
    }

    /// 添加特殊 token
    pub fn add_special_token(&mut self, token: &str) {
        let id = self.vocab.len();
        self.special_tokens.insert(token.to_string(), id);
        let bytes = token.as_bytes().to_vec();
        self.vocab.insert(bytes.clone(), id);
        self.id_to_token.insert(id, bytes);
    }

    /// 将字节序列转换为 BPE tokens
    fn bpe(&self, bytes: &[u8]) -> Vec<Vec<u8>> {
        if bytes.is_empty() {
            return vec![];
        }

        // 初始化：每个字节是一个 token
        let mut tokens: Vec<Vec<u8>> = bytes.iter()
            .map(|&b| vec![b])
            .collect();

        // 迭代合并
        loop {
            // 找到所有相邻 token 对
            let mut pairs = Vec::new();
            for i in 0..tokens.len().saturating_sub(1) {
                pairs.push((i, (&tokens[i], &tokens[i + 1])));
            }

            if pairs.is_empty() {
                break;
            }

            // 找到优先级最高的 pair（rank 最小）
            let best_pair = pairs.iter()
                .filter_map(|(idx, (t1, t2))| {
                    self.merges.get(&((*t1).clone(), (*t2).clone()))
                        .map(|&rank| (rank, *idx, (*t1).clone(), (*t2).clone()))
                })
                .min_by_key(|(rank, _, _, _)| *rank);

            if best_pair.is_none() {
                break;
            }

            let (_, _merge_idx, token1, token2) = best_pair.unwrap();

            // 合并所有相同的 pair（不只是第一个）
            let mut new_tokens = Vec::new();
            let mut i = 0;
            while i < tokens.len() {
                if i < tokens.len() - 1
                    && tokens[i] == token1
                    && tokens[i + 1] == token2 {
                    let mut merged = token1.clone();
                    merged.extend_from_slice(&token2);
                    new_tokens.push(merged);
                    i += 2;
                } else {
                    new_tokens.push(tokens[i].clone());
                    i += 1;
                }
            }

            tokens = new_tokens;
        }

        tokens
    }

    /// 编码文本为 token IDs
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let bytes = text.as_bytes();
        let tokens = self.bpe(bytes);

        tokens.iter()
            .filter_map(|token| self.vocab.get(token))
            .copied()
            .collect()
    }

    /// 解码 token IDs 为文本
    pub fn decode(&self, ids: &[usize]) -> String {
        let bytes: Vec<u8> = ids.iter()
            .filter_map(|id| self.id_to_token.get(id))
            .flat_map(|token| token.iter().copied())
            .collect();

        String::from_utf8_lossy(&bytes).to_string()
    }

    /// 获取词汇表大小
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }
}

// ==================== 简化的 GPT-2 风格 Tokenizer ====================

/// 创建一个简单的字符级 BPE tokenizer（用于测试）
pub fn create_simple_tokenizer() -> BPETokenizer {
    let mut vocab = HashMap::new();

    // 添加所有 256 个字节作为基础词汇
    for i in 0..256 {
        vocab.insert(vec![i as u8], i);
    }

    // 添加一些常见的合并规则
    let merges = vec![
        // 空格 + 常见字母
        (vec![32], vec![116]), // " t"
        (vec![32], vec![97]),  // " a"
        (vec![32], vec![105]), // " i"
        (vec![32], vec![111]), // " o"

        // 常见双字母
        (vec![116], vec![104]), // "th"
        (vec![101], vec![114]), // "er"
        (vec![111], vec![110]), // "on"
        (vec![97], vec![110]),  // "an"
        (vec![105], vec![110]), // "in"
    ];

    let mut tokenizer = BPETokenizer::new(vocab, merges);

    // 添加特殊 tokens
    tokenizer.add_special_token("<|endoftext|>");
    tokenizer.add_special_token("<|pad|>");
    tokenizer.add_special_token("<|unk|>");

    tokenizer
}

// ==================== GPT-2 Compatible Tokenizer ====================

/// GPT-2 使用的字节级别映射
/// 将所有 256 个字节映射到可打印的 Unicode 字符
pub fn bytes_to_unicode() -> HashMap<u8, char> {
    let mut map = HashMap::new();

    // 可打印 ASCII 字符
    for i in b'!'..=b'~' {
        map.insert(i, i as char);
    }
    for i in b'\xA1'..=b'\xAC' {
        map.insert(i, i as char);
    }
    for i in b'\xAE'..=b'\xFF' {
        map.insert(i, i as char);
    }

    // 不可打印字符映射到其他 Unicode 范围
    let mut n = 0;
    for i in 0u8..=255 {
        if !map.contains_key(&i) {
            map.insert(i, char::from_u32(256 + n).unwrap());
            n += 1;
        }
    }

    map
}

pub fn unicode_to_bytes() -> HashMap<char, u8> {
    bytes_to_unicode().into_iter()
        .map(|(k, v)| (v, k))
        .collect()
}

/// 用于 GPT-2 风格的 tokenizer
pub struct GPT2Tokenizer {
    tokenizer: BPETokenizer,
    byte_encoder: HashMap<u8, char>,
    byte_decoder: HashMap<char, u8>,
}

impl GPT2Tokenizer {
    pub fn new(vocab: HashMap<String, usize>, merges: Vec<(String, String)>) -> Self {
        let byte_encoder = bytes_to_unicode();
        let byte_decoder = unicode_to_bytes();

        // 将字符串 vocab 转换为字节 vocab
        let byte_vocab: HashMap<Vec<u8>, usize> = vocab.into_iter()
            .map(|(token, id)| {
                let bytes: Vec<u8> = token.chars()
                    .filter_map(|c| byte_decoder.get(&c))
                    .copied()
                    .collect();
                (bytes, id)
            })
            .collect();

        // 将字符串 merges 转换为字节 merges
        let byte_merges: Vec<(Vec<u8>, Vec<u8>)> = merges.into_iter()
            .map(|(a, b)| {
                let bytes_a: Vec<u8> = a.chars()
                    .filter_map(|c| byte_decoder.get(&c))
                    .copied()
                    .collect();
                let bytes_b: Vec<u8> = b.chars()
                    .filter_map(|c| byte_decoder.get(&c))
                    .copied()
                    .collect();
                (bytes_a, bytes_b)
            })
            .collect();

        Self {
            tokenizer: BPETokenizer::new(byte_vocab, byte_merges),
            byte_encoder,
            byte_decoder,
        }
    }

    /// 编码文本
    pub fn encode(&self, text: &str) -> Vec<usize> {
        // 使用字节级别编码
        let encoded_text: String = text.as_bytes()
            .iter()
            .filter_map(|&b| self.byte_encoder.get(&b))
            .collect();

        self.tokenizer.encode(&encoded_text)
    }

    /// 解码 token IDs
    pub fn decode(&self, ids: &[usize]) -> String {
        let decoded = self.tokenizer.decode(ids);

        let bytes: Vec<u8> = decoded.chars()
            .filter_map(|c| self.byte_decoder.get(&c))
            .copied()
            .collect();

        String::from_utf8_lossy(&bytes).to_string()
    }

    pub fn vocab_size(&self) -> usize {
        self.tokenizer.vocab_size()
    }
}

// ==================== 加载 GPT-2 词汇表 ====================

/// 从 vocab.json 加载词汇表
/// vocab.json 格式: {"token_string": id}
pub fn load_vocab(path: &str) -> Result<HashMap<String, usize>, Box<dyn std::error::Error>> {
    let content = fs::read_to_string(path)?;
    let vocab: HashMap<String, usize> = serde_json::from_str(&content)?;
    Ok(vocab)
}

/// 从 merges.txt 加载 BPE 合并规则
/// merges.txt 格式: 每行两个 token，用空格分隔
/// 例如: "Ġ t" 表示将 "Ġ" 和 "t" 合并
pub fn load_merges(path: &str) -> Result<Vec<(String, String)>, Box<dyn std::error::Error>> {
    let file = fs::File::open(path)?;
    let reader = io::BufReader::new(file);
    let mut merges = Vec::new();

    for (idx, line) in reader.lines().enumerate() {
        let line = line?;
        let line = line.trim();

        // 跳过空行和注释
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        // 跳过第一行（通常是 "#version: 0.2"）
        if idx == 0 && line.starts_with("#version") {
            continue;
        }

        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() == 2 {
            merges.push((parts[0].to_string(), parts[1].to_string()));
        }
    }

    Ok(merges)
}

/// 从文件加载 GPT-2 tokenizer
pub fn load_gpt2_tokenizer(
    vocab_path: &str,
    merges_path: &str,
) -> Result<GPT2Tokenizer, Box<dyn std::error::Error>> {
    let vocab = load_vocab(vocab_path)?;
    let merges = load_merges(merges_path)?;

    println!("Loaded vocab: {} tokens", vocab.len());
    println!("Loaded merges: {} rules", merges.len());

    Ok(GPT2Tokenizer::new(vocab, merges))
}

/// 简化版 GPT-2 Tokenizer（直接使用字符串 vocab）
pub struct SimpleGPT2Tokenizer {
    vocab: HashMap<String, usize>,
    id_to_token: HashMap<usize, String>,
    merges: HashMap<(String, String), usize>,
}

impl SimpleGPT2Tokenizer {
    pub fn new(vocab: HashMap<String, usize>, merges: Vec<(String, String)>) -> Self {
        let id_to_token = vocab.iter()
            .map(|(token, id)| (*id, token.clone()))
            .collect();

        let merges_map = merges.into_iter()
            .enumerate()
            .map(|(rank, (a, b))| ((a, b), rank))
            .collect();

        Self {
            vocab,
            id_to_token,
            merges: merges_map,
        }
    }

    /// BPE 分词
    fn bpe(&self, token: &str) -> Vec<String> {
        if token.is_empty() {
            return vec![];
        }

        let chars: Vec<char> = token.chars().collect();
        let mut word: Vec<String> = chars.iter().map(|c| c.to_string()).collect();

        loop {
            let mut pairs = Vec::new();
            for i in 0..word.len().saturating_sub(1) {
                pairs.push((i, (word[i].clone(), word[i + 1].clone())));
            }

            if pairs.is_empty() {
                break;
            }

            let best_pair = pairs.iter()
                .filter_map(|(idx, (a, b))| {
                    self.merges.get(&(a.clone(), b.clone()))
                        .map(|&rank| (rank, *idx, a.clone(), b.clone()))
                })
                .min_by_key(|(rank, _, _, _)| *rank);

            if best_pair.is_none() {
                break;
            }

            let (_, _idx, first, second) = best_pair.unwrap();

            let mut new_word = Vec::new();
            let mut i = 0;
            while i < word.len() {
                if i < word.len() - 1 && word[i] == first && word[i + 1] == second {
                    new_word.push(format!("{}{}", first, second));
                    i += 2;
                } else {
                    new_word.push(word[i].clone());
                    i += 1;
                }
            }

            word = new_word;
        }

        word
    }

    /// 编码文本
    pub fn encode(&self, text: &str) -> Vec<usize> {
        // 简单的空格分词 + BPE
        let mut tokens = Vec::new();

        // 对于每个词进行 BPE
        for word in text.split_whitespace() {
            let word_with_space = format!("Ġ{}", word); // GPT-2 使用 Ġ 表示空格
            let bpe_tokens = self.bpe(&word_with_space);

            for token in bpe_tokens {
                if let Some(&id) = self.vocab.get(&token) {
                    tokens.push(id);
                } else {
                    // 未知 token，尝试逐字符编码
                    for c in token.chars() {
                        if let Some(&id) = self.vocab.get(&c.to_string()) {
                            tokens.push(id);
                        }
                    }
                }
            }
        }

        tokens
    }

    /// 解码 token IDs
    pub fn decode(&self, ids: &[usize]) -> String {
        let tokens: Vec<String> = ids.iter()
            .filter_map(|id| self.id_to_token.get(id))
            .cloned()
            .collect();

        tokens.join("").replace("Ġ", " ").trim().to_string()
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }
}

/// 加载简化版 GPT-2 tokenizer
pub fn load_simple_gpt2_tokenizer(
    vocab_path: &str,
    merges_path: &str,
) -> Result<SimpleGPT2Tokenizer, Box<dyn std::error::Error>> {
    let vocab = load_vocab(vocab_path)?;
    let merges = load_merges(merges_path)?;

    println!("Loaded vocab: {} tokens", vocab.len());
    println!("Loaded merges: {} rules", merges.len());

    Ok(SimpleGPT2Tokenizer::new(vocab, merges))
}

/// 下载 GPT-2 词汇表文件（辅助函数）
pub fn download_gpt2_vocab_files(target_dir: &str) -> Result<(), Box<dyn std::error::Error>> {
    use std::process::Command;

    // 创建目标目录
    fs::create_dir_all(target_dir)?;

    println!("Downloading GPT-2 vocab files...");

    // GPT-2 的 vocab 和 merges 文件在 Hugging Face 上
    let base_url = "https://huggingface.co/gpt2/resolve/main";
    let files = vec![
        ("vocab.json", format!("{}/vocab.json", base_url)),
        ("merges.txt", format!("{}/merges.txt", base_url)),
    ];

    for (filename, url) in files {
        let output_path = format!("{}/{}", target_dir, filename);

        if Path::new(&output_path).exists() {
            println!("  {} already exists, skipping...", filename);
            continue;
        }

        println!("  Downloading {}...", filename);

        let status = Command::new("curl")
            .args(&["-L", "-o", &output_path, &url])
            .status()?;

        if !status.success() {
            return Err(format!("Failed to download {}", filename).into());
        }

        println!("  ✓ Downloaded {}", filename);
    }

    println!("✓ All files downloaded successfully!");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simple_tokenizer() {
        let tokenizer = create_simple_tokenizer();

        let text = "hello";
        let ids = tokenizer.encode(text);
        let decoded = tokenizer.decode(&ids);

        assert_eq!(text, decoded);
        println!("Encoded '{}' to {:?}", text, ids);
        println!("Decoded back to '{}'", decoded);
    }

    #[test]
    fn test_bpe_merge() {
        let tokenizer = create_simple_tokenizer();

        let text = "the";
        let ids = tokenizer.encode(text);

        // "th" 应该被合并
        println!("Encoded '{}' to {:?}", text, ids);
        assert!(ids.len() <= 3); // 最多 3 个 tokens
    }
}
