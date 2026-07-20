//! BPE 分词器（GLM-4.7-Flash，pre-type = "glm4"）。
//!
//! 从 GGUF `tokenizer.ggml.*` 字段加载词表与 merges，
//! 实现与 llama.cpp 兼容的 encode / decode。

use crate::gguf::GgufReader;
use regex::Regex;
use std::collections::HashMap;

/// GPT-2 BPE 字节编码表：将每个字节映射为单个 Unicode 码点字符串。
///
/// 与 llama.cpp `unicode_byte_to_utf8_map` 一致：
/// - 0x21..=0x7E, 0xA1..=0xAC, 0xAE..=0xFF 直接映射到自身
/// - 其余字节按出现顺序映射到 0x0100 起的码点
fn byte_to_utf8_map() -> HashMap<u8, String> {
    let mut map = HashMap::with_capacity(256);
    for ch in 0x21..=0x7E {
        map.insert(ch as u8, char::from_u32(ch as u32).unwrap().to_string());
    }
    for ch in 0xA1..=0xAC {
        map.insert(ch as u8, char::from_u32(ch as u32).unwrap().to_string());
    }
    for ch in 0xAE..=0xFF {
        map.insert(ch as u8, char::from_u32(ch as u32).unwrap().to_string());
    }
    let mut n = 0u32;
    for ch in 0..=255u32 {
        if !map.contains_key(&(ch as u8)) {
            map.insert(ch as u8, char::from_u32(0x0100 + n).unwrap().to_string());
            n += 1;
        }
    }
    map
}

/// 反向字节编码表：将单个 Unicode 码点字符串还原为字节。
fn utf8_to_byte_map() -> HashMap<String, u8> {
    let mut map = HashMap::with_capacity(256);
    for (byte, utf8) in byte_to_utf8_map() {
        map.insert(utf8, byte);
    }
    map
}

/// 特殊 token ID。
#[derive(Debug, Clone, Copy)]
pub struct SpecialTokens {
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub unk: Option<u32>,
    pub pad: Option<u32>,
    pub eot: Option<u32>,
    pub eom: Option<u32>,
    pub mask: Option<u32>,
}

impl Default for SpecialTokens {
    fn default() -> Self {
        Self {
            bos: None,
            eos: None,
            unk: None,
            pad: None,
            eot: None,
            eom: None,
            mask: None,
        }
    }
}

/// Token 属性标记（与 GGUF token_type 枚举一致）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum TokenAttr {
    Unknown = 1,
    Normal = 2,
    /// 控制类特殊 token，如 <|user|>、[gMASK]
    Control = 3,
    /// 用户自定义特殊 token
    UserDefined = 4,
    /// GPT-2 字节 token
    Byte = 5,
    Unused = 6,
}

impl TokenAttr {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            1 => Some(Self::Unknown),
            2 => Some(Self::Normal),
            3 => Some(Self::Control),
            4 => Some(Self::UserDefined),
            5 => Some(Self::Byte),
            6 => Some(Self::Unused),
            _ => None,
        }
    }

    pub fn is_special(self) -> bool {
        matches!(self, Self::Control | Self::UserDefined | Self::Unknown)
    }
}

/// BPE 编码片段：普通文本或已解析的特殊 token。
#[derive(Debug, Clone)]
enum Fragment {
    Text(String),
    Token(u32),
}

/// BPE 分词器。
pub struct Tokenizer {
    /// id -> token 文本
    pub vocab: Vec<String>,
    /// token 文本 -> id
    pub token_to_id: HashMap<String, u32>,
    /// BPE merge 规则：按 merge 优先级（rank 越小越优先）
    pub bpe_ranks: HashMap<(String, String), usize>,
    /// 每个 token 的属性
    pub token_attrs: Vec<TokenAttr>,
    /// 特殊 token 文本 -> id（按文本长度降序，用于 partition）
    pub special_tokens: Vec<(String, u32)>,
    /// 显式特殊 token id 集合
    pub special: SpecialTokens,
    /// 是否在编码时前置 BOS
    pub add_bos: bool,
    /// 是否在编码时追加 EOS
    pub add_eos: bool,
    /// 是否使用 GPT-2 字节编码（GLM-4 为 true）
    pub byte_encode: bool,
    /// 是否忽略 merges（部分模型启用）
    pub ignore_merges: bool,
    /// 预分词 regex 列表
    pub regex_exprs: Vec<String>,
}

/// BPE 合并过程中的一个符号。
struct Symbol {
    text: String,
    /// 0 表示已被合并为空
    n: usize,
    prev: Option<usize>,
    next: Option<usize>,
}

impl Tokenizer {
    /// 从 GGUF reader 构造 tokenizer。
    pub fn from_gguf(reader: &GgufReader) -> Result<Self, String> {
        let model_type = reader
            .kv
            .get("tokenizer.ggml.model")
            .and_then(|v| v.as_str())
            .unwrap_or("gpt2");
        let pre_type = reader
            .kv
            .get("tokenizer.ggml.pre")
            .and_then(|v| v.as_str())
            .unwrap_or("");

        if model_type != "gpt2" {
            return Err(format!(
                "tokenizer model '{}' not supported (only gpt2 BPE)",
                model_type
            ));
        }

        // 读取词表
        let vocab: Vec<String> = reader
            .kv
            .get("tokenizer.ggml.tokens")
            .ok_or("missing tokenizer.ggml.tokens")?
            .as_array()
            .ok_or("tokenizer.ggml.tokens is not an array")?
            .iter()
            .map(|v| v.as_str().unwrap_or("").to_string())
            .collect();

        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (id, text) in vocab.iter().enumerate() {
            token_to_id.insert(text.clone(), id as u32);
        }

        // 读取 token_type，默认全部为 Normal
        let mut token_attrs: Vec<TokenAttr> = vec![TokenAttr::Normal; vocab.len()];
        if let Some(tt_value) = reader.kv.get("tokenizer.ggml.token_type") {
            if let Some(tt_arr) = tt_value.as_array() {
                for (id, tt) in tt_arr.iter().enumerate() {
                    if id >= token_attrs.len() {
                        break;
                    }
                    if let Some(v) = tt.as_u32().and_then(TokenAttr::from_u32) {
                        token_attrs[id] = v;
                    }
                }
            }
        }

        // 读取 merges
        let mut bpe_ranks = HashMap::new();
        if let Some(merges_value) = reader.kv.get("tokenizer.ggml.merges") {
            if let Some(merges) = merges_value.as_array() {
                for (rank, merge) in merges.iter().enumerate() {
                    let s = merge.as_str().unwrap_or("");
                    if let Some(pos) = s.find(' ') {
                        let first = s[..pos].to_string();
                        let second = s[pos + 1..].to_string();
                        bpe_ranks.insert((first, second), rank);
                    }
                }
            }
        }

        // 读取特殊 token id
        let mut special = SpecialTokens::default();
        if let Some(v) = reader.kv.get("tokenizer.ggml.bos_token_id") {
            special.bos = v.as_u32();
        }
        if let Some(v) = reader.kv.get("tokenizer.ggml.eos_token_id") {
            special.eos = v.as_u32();
        }
        if let Some(v) = reader.kv.get("tokenizer.ggml.unknown_token_id") {
            special.unk = v.as_u32();
        }
        if let Some(v) = reader.kv.get("tokenizer.ggml.padding_token_id") {
            special.pad = v.as_u32();
        }
        if let Some(v) = reader.kv.get("tokenizer.ggml.eot_token_id") {
            special.eot = v.as_u32();
        }
        if let Some(v) = reader.kv.get("tokenizer.ggml.eom_token_id") {
            special.eom = v.as_u32();
        }
        if let Some(v) = reader.kv.get("tokenizer.ggml.mask_token_id") {
            special.mask = v.as_u32();
        }

        // 特殊 token cache：CONTROL / USER_DEFINED / UNKNOWN，按文本长度降序
        let mut special_tokens: Vec<(String, u32)> = token_attrs
            .iter()
            .enumerate()
            .filter(|(_, attr)| attr.is_special())
            .map(|(id, _)| (vocab[id].clone(), id as u32))
            .collect();
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        // GLM-4 / chatglm-bpe 使用 LLAMA_VOCAB_PRE_TYPE_CHATGLM4
        // regex 与 llama3 相同，字节编码启用，不忽略 merges，不自动加 bos/eos
        let (regex_exprs, byte_encode, ignore_merges, add_bos, add_eos) = match pre_type {
            "glm4" | "chatglm-bpe" => {
                let exprs = vec![
                    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
                        .to_string(),
                ];
                (exprs, true, false, false, false)
            }
            _ => {
                // 默认 GPT2 regex
                let exprs = vec![
                    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)"
                        .to_string(),
                ];
                (exprs, true, false, false, false)
            }
        };

        Ok(Self {
            vocab,
            token_to_id,
            bpe_ranks,
            token_attrs,
            special_tokens,
            special,
            add_bos,
            add_eos,
            byte_encode,
            ignore_merges,
            regex_exprs,
        })
    }

    /// 编码文本为 token ID 序列。
    ///
    /// `add_special`：是否添加 BOS/EOS；`parse_special`：是否解析特殊 token 文本。
    pub fn encode(&self, text: &str, add_special: bool, parse_special: bool) -> Vec<u32> {
        let mut output = Vec::new();

        if add_special && self.add_bos {
            if let Some(bos) = self.special.bos {
                output.push(bos);
            }
        }

        // 先按特殊 token 文本切分，再对每个文本片段执行 BPE
        let fragments = if parse_special {
            self.partition_special_tokens(text)
        } else {
            vec![Fragment::Text(text.to_string())]
        };

        for fragment in fragments {
            match fragment {
                Fragment::Token(id) => output.push(id),
                Fragment::Text(s) => {
                    let words = self.regex_split(&s);
                    for word in words {
                        self.encode_word(&word, &mut output);
                    }
                }
            }
        }

        if add_special && self.add_eos {
            if let Some(eos) = self.special.eos {
                output.push(eos);
            }
        }

        output
    }

    /// 查找 GLM-4.7 chat template 中使用的特殊 token ID。
    ///
    /// GLM-4.7 在词表中注册的特殊 token 文本与 ID 对照（与 llama.cpp 一致）。
    /// 这些 token 在解析 `tokenizer.chat_template` 时由 Jinja 渲染为字面字符串，
    /// `encode(..., parse_special=true)` 会将其作为单 token 输出。
    pub fn glm4_special_token_id(&self, name: &str) -> Option<u32> {
        self.token_to_id.get(name).copied()
    }

    /// GLM-4.7 chat template：构造推理 prompt 的 token 序列。
    ///
    /// 严格对齐 `tokenizer.chat_template`（Jinja）的输出。简化实现，仅支持常用路径：
    ///   - 无 tools / 无 system 消息时：`[gMASK]<sop>` + Σ `<|role|>` + content
    ///   - `add_generation_prompt=true` 时追加 `<|assistant|>` + (`<think>` 或 `</think>`)
    ///
    /// 与 llama-cli 默认（`enable_thinking=true`）输出完全一致的 token 序列，
    /// 见 `GLM_PROMPT_TOKENS` 在 `moe_cli/main.rs` 中的硬编码：
    ///   [154822, 154824, 154827, <content>, 154828, 154841]
    pub fn apply_chat_template(
        &self,
        messages: &[(&str, &str)],
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> Vec<u32> {
        // GLM-4.7 词表特殊 token（与 llama.cpp 一致）：
        //   154822: [gMASK]  154824: <sop>        154826: <|user|>
        //   154828: <|assistant|>  154829: <|observation|>
        //   154820: <|endoftext|>  1548
        // 这些 token 文本本身被 chat_template 渲染为字面字符串，encode(parse_special=true)
        // 会将其作为单 token 输出。注意 chat template 在 role 后无 \n。
        let mut out = Vec::new();
        if let Some(tid) = self.glm4_special_token_id("[gMASK]") {
            out.push(tid);
        }
        if let Some(tid) = self.glm4_special_token_id("<sop>") {
            out.push(tid);
        }

        // 2. 每条消息: <role> + content（GLM-4.7 角色 token 不带尾部 \n）
        for (role, content) in messages {
            let role_token = match *role {
                "user" => self.glm4_special_token_id("<|user|>"),
                "assistant" => self.glm4_special_token_id("<|assistant|>"),
                "system" => self.glm4_special_token_id("<|system|>"),
                _ => None,
            };
            if let Some(tid) = role_token {
                out.push(tid);
            } else {
                out.extend(self.encode(&format!("<|{}|>", role), false, true));
            }
            out.extend(self.encode(content, false, true));
        }

        // 3. 可选生成前缀: <|assistant|> + (<think> | </think>)
        if add_generation_prompt {
            if let Some(tid) = self.glm4_special_token_id("<|assistant|>") {
                out.push(tid);
            }
            if enable_thinking {
                if let Some(tid) = self.glm4_special_token_id("<think>") {
                    out.push(tid);
                }
            } else if let Some(tid) = self.glm4_special_token_id("</think>") {
                out.push(tid);
            }
        }

        out
    }

    /// 解码 token ID 序列为文本。
    pub fn decode(&self, ids: &[u32], special: bool) -> String {
        let utf8_to_byte = utf8_to_byte_map();
        let mut bytes: Vec<u8> = Vec::new();
        for &id in ids {
            if let Some(text) = self.vocab.get(id as usize) {
                // 简单处理：特殊 token 在 special=true 时输出其文本
                if special || !self.is_special_token(id) {
                    self.decode_piece_to_bytes(text, &utf8_to_byte, &mut bytes);
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// 解码单个 token ID 为原始 UTF-8 字节序列。
    ///
    /// 用于流式输出时缓冲不完整的跨 token 多字节字符。
    pub fn decode_bytes(&self, id: u32) -> Vec<u8> {
        let utf8_to_byte = utf8_to_byte_map();
        let mut bytes = Vec::new();
        if let Some(text) = self.vocab.get(id as usize) {
            if !self.is_special_token(id) {
                self.decode_piece_to_bytes(text, &utf8_to_byte, &mut bytes);
            }
        }
        bytes
    }

    /// 将单个 token 文本解码为原始字节追加到缓冲区。
    fn decode_piece_to_bytes(
        &self,
        text: &str,
        utf8_to_byte: &HashMap<String, u8>,
        out: &mut Vec<u8>,
    ) {
        if !self.byte_encode {
            out.extend_from_slice(text.as_bytes());
            return;
        }
        for ch in text.chars() {
            let s = ch.to_string();
            if let Some(&byte) = utf8_to_byte.get(&s) {
                out.push(byte);
            } else {
                out.extend_from_slice(s.as_bytes());
            }
        }
    }

    fn is_special_token(&self, id: u32) -> bool {
        [self.special.bos, self.special.eos, self.special.unk, self.special.pad]
            .iter()
            .any(|&opt| opt == Some(id))
    }

    /// 将文本按特殊 token 文本切分为片段。
    ///
    /// 与 llama.cpp `tokenizer_st_partition` 对齐：
    /// 按特殊 token 文本长度从长到短查找，把匹配位置替换为 Token fragment，
    /// 剩余文本作为 Text fragment。
    fn partition_special_tokens(&self, text: &str) -> Vec<Fragment> {
        let mut fragments = vec![Fragment::Text(text.to_string())];

        for (special_text, special_id) in &self.special_tokens {
            let mut next = Vec::new();
            for fragment in fragments {
                match fragment {
                    Fragment::Token(id) => next.push(Fragment::Token(id)),
                    Fragment::Text(s) => {
                        let mut pos = 0;
                        while pos < s.len() {
                            match s[pos..].find(special_text) {
                                Some(idx) => {
                                    let match_start = pos + idx;
                                    if match_start > pos {
                                        next.push(Fragment::Text(s[pos..match_start].to_string()));
                                    }
                                    next.push(Fragment::Token(*special_id));
                                    pos = match_start + special_text.len();
                                }
                                None => {
                                    if pos < s.len() {
                                        next.push(Fragment::Text(s[pos..].to_string()));
                                    }
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            fragments = next;
        }

        fragments.retain(|f| match f {
            Fragment::Text(s) => !s.is_empty(),
            Fragment::Token(_) => true,
        });
        fragments
    }
}

/// Unicode 字符属性（最小子集，用于 GLM-4 / LLaMA3 预分词）。
///
/// 与 llama.cpp `unicode_cpt_flags` 对齐：is_letter 对应 \p{L}，is_number 对应 \p{N}，
/// is_whitespace 对应 \s。这里使用 Rust 标准库 char 方法近似，对 GLM-4 常用文本
///（英文、中文、数字、空白）已足够；如有特殊 Unicode 字符漂移，可替换为精确表。
#[derive(Debug, Clone, Copy, Default)]
struct UnicodeFlags {
    is_letter: bool,
    is_number: bool,
    is_whitespace: bool,
}

impl UnicodeFlags {
    fn from_char(ch: char) -> Self {
        Self {
            is_letter: ch.is_alphabetic(),
            is_number: ch.is_numeric(),
            is_whitespace: ch.is_whitespace(),
        }
    }
}

impl Tokenizer {
    /// 预分词：按 regex 把文本切分为候选词列表。
    fn regex_split(&self, text: &str) -> Vec<String> {
        // GLM-4 / LLaMA3 风格 regex 使用 lookahead，Rust regex 不支持，
        // 因此使用与 llama.cpp `unicode_regex_split_custom_llama3` 对齐的自定义实现。
        if self.regex_exprs.len() == 1
            && (self.regex_exprs[0].contains("(?!\\S)") || self.regex_exprs[0].contains("\\p{"))
        {
            return self.regex_split_custom_glm4(text);
        }

        let mut words = vec![text.to_string()];
        for expr in &self.regex_exprs {
            let re = match Regex::new(expr) {
                Ok(r) => r,
                Err(_) => continue,
            };
            let mut next = Vec::new();
            for word in words {
                let mut last = 0;
                for m in re.find_iter(&word) {
                    let start = m.start();
                    if start > last {
                        next.push(word[last..start].to_string());
                    }
                    next.push(m.as_str().to_string());
                    last = m.end();
                }
                if last < word.len() {
                    next.push(word[last..].to_string());
                }
            }
            words = next;
        }
        words.retain(|w| !w.is_empty());
        words
    }

    /// GLM-4 / LLaMA3 风格预分词自定义实现。
    ///
    /// 与 llama.cpp `unicode_regex_split_custom_llama3` 对齐，直接按 Unicode 属性扫描字符。
    /// 使用 codepoint 索引进行逻辑判断，字节偏移切片字符串，保证多字节字符（中文）正确。
    fn regex_split_custom_glm4(&self, text: &str) -> Vec<String> {
        let cpts: Vec<char> = text.chars().collect();
        let byte_offsets: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
        let n = cpts.len();
        let mut words = Vec::new();
        let mut pos = 0;

        let byte_end = |idx: usize| -> usize {
            if idx < byte_offsets.len() {
                byte_offsets[idx]
            } else {
                text.len()
            }
        };
        let slice = |start: usize, end: usize| -> String {
            text[byte_offsets[start]..byte_end(end)].to_string()
        };

        while pos < n {
            let cpt = cpts[pos];
            let flags = UnicodeFlags::from_char(cpt);

            // 1. contractions: 's | 't | 're | 've | 'm | 'll | 'd
            if cpt == '\'' && pos + 1 < n {
                let next_lower = cpts[pos + 1].to_ascii_lowercase();
                if matches!(next_lower, 's' | 't' | 'm' | 'd') {
                    words.push(slice(pos, pos + 2));
                    pos += 2;
                    continue;
                }
                if pos + 2 < n {
                    let next_next_lower = cpts[pos + 2].to_ascii_lowercase();
                    if (next_lower == 'r' && next_next_lower == 'e')
                        || (next_lower == 'v' && next_next_lower == 'e')
                        || (next_lower == 'l' && next_next_lower == 'l')
                    {
                        words.push(slice(pos, pos + 3));
                        pos += 3;
                        continue;
                    }
                }
            }

            // 2. [^\r\n\p{L}\p{N}]?\p{L}+
            if !(cpt == '\r' || cpt == '\n' || flags.is_number) {
                let has_leading = !flags.is_letter && pos + 1 < n;
                let first_letter_pos = if has_leading { pos + 1 } else { pos };
                if first_letter_pos < n && UnicodeFlags::from_char(cpts[first_letter_pos]).is_letter
                {
                    let mut end = first_letter_pos + 1;
                    while end < n && UnicodeFlags::from_char(cpts[end]).is_letter {
                        end += 1;
                    }
                    words.push(slice(pos, end));
                    pos = end;
                    continue;
                }
            }

            // 3. \p{N}{1,3}
            if flags.is_number {
                let mut end = pos;
                while end < n && UnicodeFlags::from_char(cpts[end]).is_number {
                    if end - pos + 1 >= 3 {
                        words.push(slice(pos, end + 1));
                        pos = end + 1;
                        end = pos;
                    } else {
                        end += 1;
                    }
                }
                if pos < end {
                    words.push(slice(pos, end));
                }
                pos = end;
                continue;
            }

            // 4. <space>?[^\s\p{L}\p{N}]+[\r\n]*
            let start_at_space = cpt == ' ' && pos + 1 < n;
            let probe_pos = if start_at_space { pos + 1 } else { pos };
            if probe_pos < n {
                let probe_flags = UnicodeFlags::from_char(cpts[probe_pos]);
                if !probe_flags.is_whitespace && !probe_flags.is_letter && !probe_flags.is_number
                {
                    let mut end = probe_pos + 1;
                    while end < n {
                        let f = UnicodeFlags::from_char(cpts[end]);
                        if f.is_whitespace || f.is_letter || f.is_number {
                            break;
                        }
                        end += 1;
                    }
                    while end < n && (cpts[end] == '\r' || cpts[end] == '\n') {
                        end += 1;
                    }
                    words.push(slice(pos, end));
                    pos = end;
                    continue;
                }
            }

            // 统计连续空白
            let mut num_whitespace = 0;
            let mut last_end_r_or_n = 0usize;
            while pos + num_whitespace < n {
                let f = UnicodeFlags::from_char(cpts[pos + num_whitespace]);
                if !f.is_whitespace {
                    break;
                }
                if cpts[pos + num_whitespace] == '\r' || cpts[pos + num_whitespace] == '\n' {
                    last_end_r_or_n = pos + num_whitespace + 1;
                }
                num_whitespace += 1;
            }

            // 5. \s*[\r\n]+
            if last_end_r_or_n > 0 {
                words.push(slice(pos, last_end_r_or_n));
                pos = last_end_r_or_n;
                continue;
            }

            // 6. \s+(?!\S): 多个空白且后面还有非空白字符时，只取 n-1 个
            if num_whitespace > 1 && pos + num_whitespace < n {
                words.push(slice(pos, pos + num_whitespace - 1));
                pos += num_whitespace - 1;
                continue;
            }

            // 7. \s+
            if num_whitespace > 0 {
                words.push(slice(pos, pos + num_whitespace));
                pos += num_whitespace;
                continue;
            }

            // 8. fallback：单字符
            words.push(slice(pos, pos + 1));
            pos += 1;
        }

        words.retain(|w| !w.is_empty());
        words
    }

    /// 对单个候选词执行 BPE 编码。
    fn encode_word(&self, word: &str, output: &mut Vec<u32>) {
        let byte_map = byte_to_utf8_map();
        let encoded_word = if self.byte_encode {
            let mut s = String::new();
            for b in word.as_bytes() {
                s.push_str(&byte_map[b]);
            }
            s
        } else {
            word.to_string()
        };

        // 若启用 ignore_merges 且整个词在词表中，直接输出
        if self.ignore_merges {
            if let Some(&id) = self.token_to_id.get(&encoded_word) {
                output.push(id);
                return;
            }
        }

        // 初始化 symbols：每个字符一个 symbol
        let chars: Vec<String> = encoded_word.chars().map(|c| c.to_string()).collect();
        if chars.is_empty() {
            return;
        }

        let mut symbols: Vec<Symbol> = chars
            .into_iter()
            .enumerate()
            .map(|(i, c)| Symbol {
                text: c,
                n: 1,
                prev: if i == 0 { None } else { Some(i - 1) },
                next: if i + 1 == 1 { None } else { Some(i + 1) },
            })
            .collect();
        // 修正最后一个 symbol 的 next
        let last = symbols.len() - 1;
        symbols[last].next = None;

        // 优先队列：按 rank 升序，rank 相同按 left 索引升序
        let mut work: Vec<(usize, usize, usize)> = Vec::new();
        for i in 1..symbols.len() {
            self.add_new_bigram(&symbols, Some(i - 1), Some(i), &mut work);
        }

        while let Some((rank, left, right)) = work.pop() {
            // 检查当前 bigram 是否仍然有效
            if symbols[left].n == 0 || symbols[right].n == 0 {
                continue;
            }
            if self.bpe_ranks.get(&(symbols[left].text.clone(), symbols[right].text.clone())) != Some(&rank) {
                continue;
            }

            // 合并 right 到 left
            symbols[left].text = format!("{}{}", symbols[left].text, symbols[right].text);
            symbols[left].next = symbols[right].next;
            symbols[right].n = 0;
            if let Some(next) = symbols[left].next {
                symbols[next].prev = Some(left);
            }

            self.add_new_bigram(&symbols, symbols[left].prev, Some(left), &mut work);
            self.add_new_bigram(&symbols, Some(left), symbols[left].next, &mut work);
        }

        // 输出剩余的非空 symbols
        let mut idx = Some(0usize);
        while let Some(i) = idx {
            if symbols[i].n > 0 {
                let text = &symbols[i].text;
                if let Some(&id) = self.token_to_id.get(text) {
                    output.push(id);
                } else {
                    // 兜底：逐字节编码
                    for b in text.as_bytes() {
                        let byte_str = byte_map[b].clone();
                        if let Some(&id) = self.token_to_id.get(&byte_str) {
                            output.push(id);
                        }
                    }
                }
            }
            idx = symbols[i].next;
        }
    }

    fn add_new_bigram(
        &self,
        symbols: &[Symbol],
        left: Option<usize>,
        right: Option<usize>,
        work: &mut Vec<(usize, usize, usize)>,
    ) {
        let (l, r) = match (left, right) {
            (Some(l), Some(r)) => (l, r),
            _ => return,
        };
        if symbols[l].n == 0 || symbols[r].n == 0 {
            return;
        }
        if let Some(&rank) = self.bpe_ranks.get(&(symbols[l].text.clone(), symbols[r].text.clone())) {
            work.push((rank, l, r));
            // 小根堆：按 rank 升序，rank 相同则后入栈的排在后面（稳定处理）
            work.sort_by(|a, b| b.0.cmp(&a.0));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn glm4_tokenizer() -> Tokenizer {
        Tokenizer {
            vocab: Vec::new(),
            token_to_id: HashMap::new(),
            bpe_ranks: HashMap::new(),
            token_attrs: Vec::new(),
            special_tokens: Vec::new(),
            special: SpecialTokens::default(),
            add_bos: false,
            add_eos: false,
            byte_encode: true,
            ignore_merges: false,
            regex_exprs: vec![
                r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+".to_string(),
            ],
        }
    }

    #[test]
    fn test_regex_split_custom_glm4_ascii() {
        let t = glm4_tokenizer();
        assert_eq!(t.regex_split("Hello world 123"), vec!["Hello", " world", " ", "123"]);
    }

    #[test]
    fn test_regex_split_custom_glm4_chinese() {
        let t = glm4_tokenizer();
        // 中文字符属于 \p{L}，且按 codepoint/字节偏移切片，避免多字节字符切错。
        assert_eq!(t.regex_split("你好 世界"), vec!["你好", " 世界"]);
    }

    #[test]
    fn test_apply_chat_template_glm4() {
        // 用真实 GGUF 词表加载, 验证 -p "明月何曾是两乡" 的 chat template token 序列
        // 应与 GLM_PROMPT_TOKENS 完全一致:
        // [154822, 154824, 154827, 111835, 98735, 118803, 98556, 99168, 154828, 154841]
        let model = crate::Model::load("/mnt/shared_data/models/GLM-4.7-Flash-UD-Q4_K_XL.gguf")
            .expect("model not found");
        let tok = Tokenizer::from_gguf(&model.reader).expect("tokenizer");
        let prompt = tok.apply_chat_template(&[("user", "明月何曾是两乡")], true, true);
        assert_eq!(
            prompt,
            vec![154822, 154824, 154827, 111835, 98735, 118803, 98556, 99168, 154828, 154841],
            "apply_chat_template 应当与 GLM_PROMPT_TOKENS 一致"
        );
    }
}
