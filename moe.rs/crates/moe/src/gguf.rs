//! GGUF 文件格式解析。
//!
//! GGUF v3 二进制布局：
//! ```text
//! [magic: u32 = 0x46554747]
//! [version: u32 = 3]
//! [n_tensors: u64]
//! [n_kv: u64]
//! [kv pairs...]
//! [tensor infos...]
//! [padding to alignment]
//! [tensor data...]
//! ```
//!
//! 本模块基于 mmap 读取：元数据解析到内存结构，张量数据保持 mmap 零拷贝引用。

use crate::hparams::GgufValue;
use memmap2::Mmap;
use std::collections::HashMap;
use std::path::Path;
use thiserror::Error;

pub const GGUF_MAGIC: u32 = 0x46554747; // "GGUF" little-endian
pub const GGUF_VERSION: u32 = 3;
pub const GGUF_DEFAULT_ALIGNMENT: u64 = 32;

/// GGUF 张量数据类型。值与 ggml.h 中的 `ggml_type` 枚举一致。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgufDType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    IQ2XXS = 16,
    IQ2XS = 17,
    IQ3XXS = 18,
    IQ1S = 19,
    IQ4NL = 20,
    IQ3S = 21,
    IQ2S = 22,
    IQ4XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1M = 29,
    BF16 = 30,
    /// Q4_K 的一种变体，用于 Unsloth 的 UD 量化（file_type=15）。
    /// 在 GGUF v3 中作为扩展类型处理。
    Q4KXL = 31,
}

impl GgufDType {
    /// 从 u32 原始值构造，未知类型返回 None。
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            3 => Some(Self::Q4_1),
            6 => Some(Self::Q5_0),
            7 => Some(Self::Q5_1),
            8 => Some(Self::Q8_0),
            9 => Some(Self::Q8_1),
            10 => Some(Self::Q2K),
            11 => Some(Self::Q3K),
            12 => Some(Self::Q4K),
            13 => Some(Self::Q5K),
            14 => Some(Self::Q6K),
            15 => Some(Self::Q8K),
            16 => Some(Self::IQ2XXS),
            17 => Some(Self::IQ2XS),
            18 => Some(Self::IQ3XXS),
            19 => Some(Self::IQ1S),
            20 => Some(Self::IQ4NL),
            21 => Some(Self::IQ3S),
            22 => Some(Self::IQ2S),
            23 => Some(Self::IQ4XS),
            29 => Some(Self::IQ1M),
            30 => Some(Self::BF16),
            // 扩展类型按需添加
            _ => None,
        }
    }

    /// 每个元素占用的字节数（对于块量化类型，这是块内平均值）。
    pub fn type_size(&self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::I16 | Self::BF16 => 2,
            Self::F64 | Self::I64 => 8,
            Self::I8 | Self::Q8_0 | Self::Q8_1 | Self::Q8K => 1,
            Self::Q4_0 | Self::Q4_1 => 1,
            Self::Q5_0 | Self::Q5_1 => 1,
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K => 1,
            _ => 1,
        }
    }
}

/// GGUF 元数据值类型标签。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgufValueType {
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    U32 = 4,
    I32 = 5,
    F32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    U64 = 10,
    I64 = 11,
    F64 = 12,
}

impl GgufValueType {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::U8),
            1 => Some(Self::I8),
            2 => Some(Self::U16),
            3 => Some(Self::I16),
            4 => Some(Self::U32),
            5 => Some(Self::I32),
            6 => Some(Self::F32),
            7 => Some(Self::Bool),
            8 => Some(Self::String),
            9 => Some(Self::Array),
            10 => Some(Self::U64),
            11 => Some(Self::I64),
            12 => Some(Self::F64),
            _ => None,
        }
    }
}

/// 张量信息（来自 GGUF tensor info 区段）。
#[derive(Debug, Clone)]
pub struct GgufTensor {
    /// 张量名，如 `blk.0.attn_q_a.weight`。
    pub name: String,
    /// 维度数量（ggml 中 ne 的数量，最多 4 维）。
    pub n_dims: u32,
    /// 各维度大小，ne[0] 是最内层（最快变化）维度。
    pub dims: [u64; 4],
    /// 数据类型。
    pub dtype: GgufDType,
    /// 相对于数据段起始的偏移（已包含 alignment padding）。
    pub data_offset: u64,
    /// 数据字节数。
    pub data_size: u64,
}

impl GgufTensor {
    /// 元素总数。
    pub fn nelements(&self) -> u64 {
        let mut n = 1u64;
        for i in 0..self.n_dims as usize {
            n *= self.dims[i];
        }
        n
    }
}

/// GGUF 文件读取器。持有 mmap 引用，零拷贝访问张量数据。
pub struct GgufReader {
    mmap: Mmap,
    /// 元数据键值对。
    pub kv: HashMap<String, GgufValue>,
    /// 张量信息列表。
    pub tensors: Vec<GgufTensor>,
    /// 张量名 -> tensors 中的索引。
    pub tensor_index: HashMap<String, usize>,
    /// 数据段在文件中的起始偏移。
    pub data_offset: u64,
    /// 对齐粒度。
    pub alignment: u64,
}

#[derive(Error, Debug)]
pub enum GgufError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("bad magic: 0x{0:08X}, expected 0x{GGUF_MAGIC:08X}")]
    BadMagic(u32),
    #[error("unsupported version: {0}, expected {GGUF_VERSION}")]
    BadVersion(u32),
    #[error("truncated file at offset {0}")]
    Truncated(usize),
    #[error("unknown dtype value: {0}")]
    UnknownDType(u32),
    #[error("unknown value type: {0}")]
    UnknownValueType(u32),
    #[error("tensor not found: {0}")]
    TensorNotFound(String),
}

impl GgufReader {
    /// 打开并解析 GGUF 文件头部。张量数据保持 mmap 引用，不复制。
    pub fn open(path: impl AsRef<Path>) -> Result<Self, GgufError> {
        let file = std::fs::File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        let bytes = &mmap[..];

        if bytes.len() < 24 {
            return Err(GgufError::Truncated(bytes.len()));
        }

        let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        if magic != GGUF_MAGIC {
            return Err(GgufError::BadMagic(magic));
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version != GGUF_VERSION {
            return Err(GgufError::BadVersion(version));
        }
        let n_tensors = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        let n_kv = u64::from_le_bytes(bytes[16..24].try_into().unwrap());

        // 解析 KV 区段与 tensor info 区段（步骤 2 完整实现）
        // 当前骨架仅记录偏移，跳过详细解析。
        let mut pos = 24usize;
        let kv = Self::parse_kv(bytes, &mut pos, n_kv as usize)?;
        let (tensors, data_offset, alignment) = Self::parse_tensor_infos(bytes, &mut pos, n_tensors as usize, &kv)?;

        let tensor_index = tensors
            .iter()
            .enumerate()
            .map(|(i, t)| (t.name.clone(), i))
            .collect();

        Ok(Self {
            mmap,
            kv,
            tensors,
            tensor_index,
            data_offset,
            alignment,
        })
    }

    /// 获取张量的原始字节切片（零拷贝，指向 mmap）。
    pub fn tensor_data(&self, tensor: &GgufTensor) -> &[u8] {
        let start = (self.data_offset + tensor.data_offset) as usize;
        let end = start + tensor.data_size as usize;
        if end > self.mmap.len() {
            eprintln!("[GGUF-DEBUG] tensor '{}' dtype={:?} data_size={} start={} end={} mmap_len={} overflow={}",
                tensor.name, tensor.dtype, tensor.data_size, start, end, self.mmap.len(), end - self.mmap.len());
        }
        &self.mmap[start..end.min(self.mmap.len())]
    }

    /// 按名称查找张量信息。
    pub fn tensor(&self, name: &str) -> Option<&GgufTensor> {
        self.tensor_index.get(name).map(|&i| &self.tensors[i])
    }

    // --- 内部解析方法（步骤 2 完整实现） ---

    fn parse_kv(
        bytes: &[u8],
        pos: &mut usize,
        n_kv: usize,
    ) -> Result<HashMap<String, GgufValue>, GgufError> {
        let mut kv = HashMap::with_capacity(n_kv);
        for _ in 0..n_kv {
            let key = Self::read_string(bytes, pos)?;
            let value_type = Self::read_u32(bytes, pos)?;
            let vtype = GgufValueType::from_u32(value_type)
                .ok_or(GgufError::UnknownValueType(value_type))?;
            let value = Self::read_value(bytes, pos, vtype)?;
            kv.insert(key, value);
        }
        Ok(kv)
    }

    fn parse_tensor_infos(
        bytes: &[u8],
        pos: &mut usize,
        n_tensors: usize,
        kv: &HashMap<String, GgufValue>,
    ) -> Result<(Vec<GgufTensor>, u64, u64), GgufError> {
        let mut tensors = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = Self::read_string(bytes, pos)?;
            let n_dims = Self::read_u32(bytes, pos)?;
            let mut dims = [1u64; 4];
            for d in dims.iter_mut().take(n_dims as usize) {
                *d = Self::read_u64(bytes, pos)?;
            }
            let dtype_raw = Self::read_u32(bytes, pos)?;
            let dtype = GgufDType::from_u32(dtype_raw).ok_or(GgufError::UnknownDType(dtype_raw))?;
            let data_offset = Self::read_u64(bytes, pos)?;
            // GGUF v3 不存储 data_size，从 dims + dtype 计算
            let data_size = Self::calc_data_size(dtype, &dims[..n_dims as usize]);
            tensors.push(GgufTensor {
                name,
                n_dims,
                dims,
                dtype,
                data_offset,
                data_size,
            });
        }
        let alignment = kv
            .get("general.alignment")
            .and_then(|v| v.as_u32())
            .map(|v| v as u64)
            .unwrap_or(GGUF_DEFAULT_ALIGNMENT);
        // 数据段起始 = 当前 pos 向上对齐到 alignment
        let data_offset = (*pos as u64).div_ceil(alignment) * alignment;
        Ok((tensors, data_offset, alignment))
    }

    fn calc_data_size(dtype: GgufDType, dims: &[u64]) -> u64 {
        let nelems: u64 = dims.iter().product();
        nelements_to_bytes(dtype, nelems)
    }

    // --- 原始读取辅助 ---

    fn read_u32(bytes: &[u8], pos: &mut usize) -> Result<u32, GgufError> {
        if *pos + 4 > bytes.len() {
            return Err(GgufError::Truncated(*pos));
        }
        let v = u32::from_le_bytes(bytes[*pos..*pos + 4].try_into().unwrap());
        *pos += 4;
        Ok(v)
    }

    fn read_u64(bytes: &[u8], pos: &mut usize) -> Result<u64, GgufError> {
        if *pos + 8 > bytes.len() {
            return Err(GgufError::Truncated(*pos));
        }
        let v = u64::from_le_bytes(bytes[*pos..*pos + 8].try_into().unwrap());
        *pos += 8;
        Ok(v)
    }

    fn read_string(bytes: &[u8], pos: &mut usize) -> Result<String, GgufError> {
        let len = Self::read_u64(bytes, pos)? as usize;
        if *pos + len > bytes.len() {
            return Err(GgufError::Truncated(*pos));
        }
        let s = String::from_utf8_lossy(&bytes[*pos..*pos + len]).into_owned();
        *pos += len;
        Ok(s)
    }

    fn read_value(
        bytes: &[u8],
        pos: &mut usize,
        vtype: GgufValueType,
    ) -> Result<GgufValue, GgufError> {
        Ok(match vtype {
            GgufValueType::U8 => {
                let v = bytes[*pos]; *pos += 1;
                GgufValue::U32(v as u32)
            }
            GgufValueType::I8 => {
                let v = bytes[*pos] as i8; *pos += 1;
                GgufValue::I32(v as i32)
            }
            GgufValueType::U16 => {
                if *pos + 2 > bytes.len() { return Err(GgufError::Truncated(*pos)); }
                let v = u16::from_le_bytes(bytes[*pos..*pos+2].try_into().unwrap());
                *pos += 2; GgufValue::U32(v as u32)
            }
            GgufValueType::I16 => {
                if *pos + 2 > bytes.len() { return Err(GgufError::Truncated(*pos)); }
                let v = i16::from_le_bytes(bytes[*pos..*pos+2].try_into().unwrap());
                *pos += 2; GgufValue::I32(v as i32)
            }
            GgufValueType::U32 => GgufValue::U32(Self::read_u32(bytes, pos)?),
            GgufValueType::I32 => {
                if *pos + 4 > bytes.len() { return Err(GgufError::Truncated(*pos)); }
                let v = i32::from_le_bytes(bytes[*pos..*pos+4].try_into().unwrap());
                *pos += 4; GgufValue::I32(v)
            }
            GgufValueType::F32 => {
                if *pos + 4 > bytes.len() { return Err(GgufError::Truncated(*pos)); }
                let v = f32::from_le_bytes(bytes[*pos..*pos+4].try_into().unwrap());
                *pos += 4; GgufValue::F32(v)
            }
            GgufValueType::Bool => {
                let v = bytes[*pos] != 0; *pos += 1;
                GgufValue::Bool(v)
            }
            GgufValueType::String => GgufValue::String(Self::read_string(bytes, pos)?),
            GgufValueType::U64 => GgufValue::U64(Self::read_u64(bytes, pos)?),
            GgufValueType::I64 => {
                if *pos + 8 > bytes.len() { return Err(GgufError::Truncated(*pos)); }
                let v = i64::from_le_bytes(bytes[*pos..*pos+8].try_into().unwrap());
                *pos += 8; GgufValue::I64(v)
            }
            GgufValueType::F64 => {
                if *pos + 8 > bytes.len() { return Err(GgufError::Truncated(*pos)); }
                let v = f64::from_le_bytes(bytes[*pos..*pos+8].try_into().unwrap());
                *pos += 8; GgufValue::F64(v)
            }
            GgufValueType::Array => {
                let elem_type_raw = Self::read_u32(bytes, pos)?;
                let elem_type = GgufValueType::from_u32(elem_type_raw)
                    .ok_or(GgufError::UnknownValueType(elem_type_raw))?;
                let n = Self::read_u64(bytes, pos)? as usize;
                let mut arr = Vec::with_capacity(n.min(1 << 20));
                for _ in 0..n {
                    arr.push(Self::read_value(bytes, pos, elem_type)?);
                }
                GgufValue::Array(arr)
            }
        })
    }
}

/// 按块量化规则将元素数转换为字节数。
pub fn nelements_to_bytes(dtype: GgufDType, nelems: u64) -> u64 {
    match dtype {
        GgufDType::F32 => nelems * 4,
        GgufDType::F16 | GgufDType::BF16 => nelems * 2,
        GgufDType::F64 => nelems * 8,
        GgufDType::Q8_0 => {
            let blocks = nelems.div_ceil(32);
            blocks * 34 // 2B d + 32B qs
        }
        GgufDType::Q4K | GgufDType::Q4KXL => {
            let blocks = nelems.div_ceil(256);
            blocks * 144
        }
        GgufDType::Q5K => {
            let blocks = nelems.div_ceil(256);
            blocks * 176
        }
        GgufDType::Q6K => {
            let blocks = nelems.div_ceil(256);
            blocks * 210
        }
        GgufDType::Q4_0 => {
            let blocks = nelems.div_ceil(32);
            blocks * 18
        }
        GgufDType::Q4_1 => {
            let blocks = nelems.div_ceil(32);
            blocks * 20
        }
        GgufDType::Q5_0 => {
            let blocks = nelems.div_ceil(32);
            blocks * 20
        }
        GgufDType::Q5_1 => {
            let blocks = nelems.div_ceil(32);
            blocks * 22
        }
        GgufDType::Q8K => {
            let blocks = nelems.div_ceil(256);
            blocks * 260 // 2B d + 2B dmin + 256B qs
        }
        // IQ3_XXS: 256 elem/block, 2B d + 96B qs = 98B
        GgufDType::IQ3XXS => {
            let blocks = nelems.div_ceil(256);
            blocks * 98
        }
        // IQ3_S: 256 elem/block, 2B d + 64B qs + 8B qh + 32B signs + 4B scales = 110B
        GgufDType::IQ3S => {
            let blocks = nelems.div_ceil(256);
            blocks * 110
        }
        // IQ4_NL: 32 elem/block, 2B d + 16B qs = 18B
        GgufDType::IQ4NL => {
            let blocks = nelems.div_ceil(32);
            blocks * 18
        }
        // IQ4_XS: 256 elem/block, 2B d + 2B scales_h + 4B scales_l + 128B qs = 136B
        GgufDType::IQ4XS => {
            let blocks = nelems.div_ceil(256);
            blocks * 136
        }
        // IQ2_S: 256 elem/block, 2B d + 64B qs + 16B qh = 82B
        GgufDType::IQ2S => {
            let blocks = nelems.div_ceil(256);
            blocks * 82
        }
        // IQ2_XS: 256 elem/block, 2B d + 64B qs + 8B qh = 74B
        GgufDType::IQ2XS => {
            let blocks = nelems.div_ceil(256);
            blocks * 74
        }
        // IQ2_XXS: 256 elem/block, 2B d + 64B qs = 66B
        GgufDType::IQ2XXS => {
            let blocks = nelems.div_ceil(256);
            blocks * 66
        }
        // IQ1_S: 256 elem/block, 2B d + 32B qs + 16B qh = 50B
        GgufDType::IQ1S => {
            let blocks = nelems.div_ceil(256);
            blocks * 50
        }
        // IQ1_M: 256 elem/block, 32B qs + 16B qh + 8B delta = 56B
        GgufDType::IQ1M => {
            let blocks = nelems.div_ceil(256);
            blocks * 56
        }
        _ => nelems, // 未实现类型占位
    }
}
