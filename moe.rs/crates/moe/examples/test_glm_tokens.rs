fn main() {
    let model = moe::Model::load("/mnt/shared_data/models/GLM-4.7-Flash-UD-Q4_K_XL.gguf")
        .expect("model not found");
    let tok = moe::Tokenizer::from_gguf(&model.reader).expect("tokenizer");
    for id in [154820, 154821, 154822, 154823, 154824, 154825, 154826, 154827, 154828, 154829, 154840, 154841, 154842] {
        let s = tok.vocab.get(id as usize).cloned().unwrap_or_default();
        println!("{}: {:?}", id, s);
    }
}
