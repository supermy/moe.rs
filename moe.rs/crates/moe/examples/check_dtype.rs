use moe::Model;
use moe::GgufDType;
fn main() {
    // 打印 GLM-4.7-Flash-UD-IQ3_XXS 中所有 MoE 层的 shared expert dtype
    let path = std::env::args().nth(1)
        .unwrap_or_else(|| "/mnt/shared_data/models/GLM-4.7-Flash-UD-IQ3_XXS.gguf".to_string());
    println!("== {} ==", path);
    let model = Model::load(&path).unwrap();
    let r = &model.reader;
    let n_layers = model.hparams.block_count;
    println!("n_layers = {}", n_layers);

    let name_to_str = |d: GgufDType| -> &'static str {
        match d {
            GgufDType::Q4K => "Q4_K", GgufDType::Q5K => "Q5_K",
            GgufDType::Q6K => "Q6_K", GgufDType::Q8_0 => "Q8_0",
            GgufDType::IQ3XXS => "IQ3_XXS", GgufDType::IQ3S => "IQ3_S",
            GgufDType::IQ4XS => "IQ4_XS", GgufDType::IQ4NL => "IQ4_NL",
            GgufDType::F16 => "F16", GgufDType::F32 => "F32",
            _ => "?",
        }
    };

    println!("\n--- Shared Expert Dtypes ---");
    println!("{:<6} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}",
        "Layer", "gate", "up", "down", "gate_exps", "up_exps", "down_exps");
    for i in 0..n_layers.min(48) {
        let g = r.tensor(&format!("blk.{}.ffn_gate_shexp.weight", i));
        let u = r.tensor(&format!("blk.{}.ffn_up_shexp.weight", i));
        let d = r.tensor(&format!("blk.{}.ffn_down_shexp.weight", i));
        let gex = r.tensor(&format!("blk.{}.ffn_gate_exps.weight", i));
        let uex = r.tensor(&format!("blk.{}.ffn_up_exps.weight", i));
        let dex = r.tensor(&format!("blk.{}.ffn_down_exps.weight", i));
        use moe::gguf::GgufTensor as _; // bring trait methods in scope if needed
    let fmt = |t: Option<&moe::gguf::GgufTensor>| -> &str {
            match t {
                Some(t) => name_to_str(t.dtype),
                None => "-",
            }
        };
        println!("{:<6} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}",
            i,
            fmt(g), fmt(u), fmt(d),
            fmt(gex), fmt(uex), fmt(dex));
    }
}
