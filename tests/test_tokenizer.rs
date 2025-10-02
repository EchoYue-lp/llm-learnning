use mini_llm::tokenizer::*;
use std::collections::HashMap;
use std::path::Path;

#[test]
fn test_bpe_tokenizer() {
    test_tokenizer();
}

pub fn test_tokenizer() {
    println!("🔤 Testing BPE Tokenizer\n");

    test_simple_encode_decode();
    test_special_tokens();
    test_bpe_merges();
    test_empty_string();
    test_unicode();

    println!("\n✅ All tokenizer tests passed!");
}

fn test_simple_encode_decode() {
    println!("Testing simple encode/decode...");
    let tokenizer = create_simple_tokenizer();

    let text = "hello world";
    let ids = tokenizer.encode(text);
    let decoded = tokenizer.decode(&ids);

    println!("  Original: '{}'", text);
    println!("  Encoded:  {:?}", ids);
    println!("  Decoded:  '{}'", decoded);

    assert_eq!(text, decoded, "Encode/decode mismatch");
    println!("  ✓ Passed\n");
}

fn test_special_tokens() {
    println!("Testing special tokens...");
    let tokenizer = create_simple_tokenizer();

    // 检查特殊 token 是否存在
    let endoftext_id = tokenizer.special_tokens.get("<|endoftext|>");
    let pad_id = tokenizer.special_tokens.get("<|pad|>");
    let unk_id = tokenizer.special_tokens.get("<|unk|>");

    assert!(endoftext_id.is_some(), "Missing <|endoftext|>");
    assert!(pad_id.is_some(), "Missing <|pad|>");
    assert!(unk_id.is_some(), "Missing <|unk|>");

    println!("  <|endoftext|> ID: {:?}", endoftext_id.unwrap());
    println!("  <|pad|>       ID: {:?}", pad_id.unwrap());
    println!("  <|unk|>       ID: {:?}", unk_id.unwrap());
    println!("  ✓ Passed\n");
}

fn test_bpe_merges() {
    println!("Testing BPE merge rules...");
    let tokenizer = create_simple_tokenizer();

    let test_cases = vec![
        ("the", "Should merge 'th'"),
        ("and", "Should merge 'an'"),
        ("in", "Should merge 'in'"),
        ("on", "Should merge 'on'"),
    ];

    for (text, description) in test_cases {
        let ids = tokenizer.encode(text);
        println!("  '{}' -> {:?} tokens ({})", text, ids, description);

        // BPE 应该减少 token 数量
        assert!(ids.len() <= text.len(), "BPE should reduce token count");
    }

    println!("  ✓ Passed\n");
}

fn test_empty_string() {
    println!("Testing empty string...");
    let tokenizer = create_simple_tokenizer();

    let ids = tokenizer.encode("");
    let decoded = tokenizer.decode(&ids);

    assert_eq!(ids.len(), 0, "Empty string should encode to empty vec");
    assert_eq!(decoded, "", "Empty vec should decode to empty string");

    println!("  ✓ Passed\n");
}

fn test_unicode() {
    println!("Testing Unicode support...");
    let tokenizer = create_simple_tokenizer();

    let test_cases = vec![
        "Hello, 世界!",
        "Rust 🦀",
        "café",
        "привет",
    ];

    for text in test_cases {
        let ids = tokenizer.encode(text);
        let decoded = tokenizer.decode(&ids);

        println!("  '{}' -> {} tokens", text, ids.len());

        // UTF-8 字节应该能正确往返
        assert_eq!(text, decoded, "Unicode roundtrip failed for '{}'", text);
    }

    println!("  ✓ Passed\n");
}

pub fn demo_tokenizer() {
    println!("\n📊 Tokenizer Demo\n");

    let tokenizer = create_simple_tokenizer();

    let samples = vec![
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog.",
        "Rust is a systems programming language.",
        "GPT-2 uses byte-level BPE tokenization.",
    ];

    for text in samples {
        let ids = tokenizer.encode(text);
        let decoded = tokenizer.decode(&ids);

        println!("Text:     {}", text);
        println!("Tokens:   {} tokens", ids.len());
        println!("IDs:      {:?}", &ids[..ids.len().min(20)]);
        if ids.len() > 20 {
            println!("          ... ({} more)", ids.len() - 20);
        }
        println!("Decoded:  {}", decoded);
        println!("Match:    {}\n", if text == decoded { "✓" } else { "✗" });
    }

    println!("Vocab size: {}", tokenizer.vocab_size());
}

// ==================== 测试 GPT-2 风格 Tokenizer ====================

pub fn test_gpt2_style_tokenizer() {
    println!("\n🤖 Testing GPT-2 Style Tokenizer\n");

    // 创建一个最小的 GPT-2 风格 vocab (通常从文件加载)
    let byte_encoder = bytes_to_unicode();

    let mut vocab = HashMap::new();
    // 添加所有单字节
    for (byte_val, unicode_char) in &byte_encoder {
        let token = unicode_char.to_string();
        vocab.insert(token, *byte_val as usize);
    }

    // 添加一些合并后的 tokens
    let mut next_id = 256;
    vocab.insert("Ġthe".to_string(), next_id); // Ġ 表示空格前缀
    next_id += 1;
    vocab.insert("Ġa".to_string(), next_id);

    let merges = vec![]; // 简化版本，不添加复杂 merges

    let tokenizer = GPT2Tokenizer::new(vocab, merges);

    let text = "Hello, world!";
    let ids = tokenizer.encode(text);
    let decoded = tokenizer.decode(&ids);

    println!("Original: {}", text);
    println!("Encoded:  {:?}", ids);
    println!("Decoded:  {}", decoded);
    println!("Vocab size: {}", tokenizer.vocab_size());

    assert_eq!(text, decoded);
    println!("\n✓ GPT-2 style tokenizer works!\n");
}

// ==================== 测试真实 GPT-2 Tokenizer ====================

pub fn test_real_gpt2_tokenizer() {
    println!("\n🚀 Testing Real GPT-2 Tokenizer\n");

    let vocab_dir = "gpt2_vocab";
    let vocab_path = format!("{}/vocab.json", vocab_dir);
    let merges_path = format!("{}/merges.txt", vocab_dir);

    // 检查文件是否存在，不存在则下载
    if !Path::new(&vocab_path).exists() || !Path::new(&merges_path).exists() {
        println!("GPT-2 vocab files not found. Downloading...\n");
        match download_gpt2_vocab_files(vocab_dir) {
            Ok(_) => println!("Download complete!\n"),
            Err(e) => {
                eprintln!("Failed to download vocab files: {}", e);
                eprintln!("Please manually download from:");
                eprintln!("  https://huggingface.co/gpt2/resolve/main/vocab.json");
                eprintln!("  https://huggingface.co/gpt2/resolve/main/merges.txt");
                return;
            }
        }
    }

    // 加载 tokenizer（使用简化版）
    let tokenizer = match load_simple_gpt2_tokenizer(&vocab_path, &merges_path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("Failed to load tokenizer: {}", e);
            return;
        }
    };

    println!("✓ GPT-2 tokenizer loaded successfully!\n");
    println!("Vocab size: {}\n", tokenizer.vocab_size());

    // 测试一些文本
    let test_cases = vec![
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog.",
        "GPT-2 is a large language model trained by OpenAI.",
        "Rust is awesome for systems programming!",
        "今天天气真好！",
    ];

    for text in test_cases {
        let ids = tokenizer.encode(text);
        let decoded = tokenizer.decode(&ids);

        println!("Original:  {}", text);
        println!("Tokens:    {} tokens", ids.len());
        println!("Token IDs: {:?}", &ids[..ids.len().min(15)]);
        if ids.len() > 15 {
            println!("           ... ({} more)", ids.len() - 15);
        }
        println!("Decoded:   {}", decoded);
        println!("Match:     {}\n", if text == decoded { "✓" } else { "✗" });
    }
}
