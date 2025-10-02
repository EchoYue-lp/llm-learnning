use mini_llm::test::{print_available_tests, demo};
use std::env;

fn main() {
    let args: Vec<String> = env::args().collect();

    if args.len() < 2 {
        print_available_tests();
        return;
    }

    match args[1].as_str() {
        "help" | "--help" | "-h" => {
            print_available_tests();
        }
        "demo" => {
            if args.len() < 3 {
                println!("Usage: cargo run demo <name>");
                println!("Examples:");
                println!("  cargo run demo matrix");
                println!("  cargo run demo tokenizer");
                println!("  cargo run demo embedding");
            } else {
                demo::run_demo(&args[2]);
            }
        }
        _ => {
            println!("Unknown command: {}", args[1]);
            println!("\nUse 'cargo run help' to see available commands");
        }
    }
}
