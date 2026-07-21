//! 检查 GGUF tokenizer 元数据。
use moe::Model;

const MODEL_PATH: &str = "/mnt/shared_data/models/GLM-4.7-Flash-UD-Q4_K_XL.gguf";

#[test]
fn test_print_tokenizer_metadata() {
    let model = Model::load(MODEL_PATH).expect("load model");
    let kv = &model.reader.kv;

    // 打印所有 tokenizer 相关的键
    let mut keys: Vec<&String> = kv.keys().filter(|k| k.starts_with("tokenizer.")).collect();
    keys.sort();

    for k in keys {
        if let Some(v) = kv.get(k) {
            match v {
                moe::hparams::GgufValue::String(s) => {
                    println!("{} = {:?} (string, len={})", k, &s[..s.len().min(80)], s.len());
                }
                moe::hparams::GgufValue::Array(arr) => {
                    println!("{} = [array, len={}]", k, arr.len());
                    // 打印前几个元素
                    for (i, item) in arr.iter().take(5).enumerate() {
                        if let moe::hparams::GgufValue::String(s) = item {
                            println!("  [{}] = {:?} (string)", i, &s[..s.len().min(40)]);
                        } else if let moe::hparams::GgufValue::F32(f) = item {
                            println!("  [{}] = {} (f32)", i, f);
                        } else if let moe::hparams::GgufValue::I32(i_val) = item {
                            println!("  [{}] = {} (i32)", i, i_val);
                        } else {
                            println!("  [{}] = {:?} ", i, item);
                        }
                    }
                }
                moe::hparams::GgufValue::U32(v) => {
                    println!("{} = {} (u32)", k, v);
                }
                moe::hparams::GgufValue::Bool(v) => {
                    println!("{} = {} (bool)", k, v);
                }
                _ => {
                    println!("{} = {:?} ", k, v);
                }
            }
        }
    }

    // 也打印 chat template
    if let Some(moe::hparams::GgufValue::String(s)) = kv.get("tokenizer.chat_template") {
        println!("\nchat_template (len={}):", s.len());
        println!("  {}...", &s[..s.len().min(200)]);
    }
}
