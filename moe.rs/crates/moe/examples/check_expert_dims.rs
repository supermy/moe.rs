use moe::Model;
fn main() {
    let path = "/mnt/shared_data/models/GLM-4.7-Flash-UD-IQ3_XXS.gguf";
    let model = Model::load(path).unwrap();
    let hp = &model.hparams;
    println!("hparams: n_ff={} n_embd={} expert_count={} expert_used={} expert_shared={}",
        hp.expert_ffn_length, hp.embedding_length, hp.expert_count, hp.expert_used_count, hp.expert_shared_count);
    let w = &model.weights().unwrap();
    println!("\nLayer 4 ffn dims:");
    for (name, w) in [
        ("ffn_gate_inp", w.layers[4].ffn_gate_inp.as_ref()),
        ("ffn_gate_exps", w.layers[4].ffn_gate_exps.as_ref()),
        ("ffn_up_exps", w.layers[4].ffn_up_exps.as_ref()),
        ("ffn_down_exps", w.layers[4].ffn_down_exps.as_ref()),
        ("ffn_gate_shexp", w.layers[4].ffn_gate_shexp.as_ref()),
        ("ffn_up_shexp", w.layers[4].ffn_up_shexp.as_ref()),
        ("ffn_down_shexp", w.layers[4].ffn_down_shexp.as_ref()),
    ] {
        if let Some(w) = w {
            println!("  {}: dtype={:?} dims={:?} len={}", name, w.dtype, w.dims_slice(), w.data.len());
        }
    }
}
