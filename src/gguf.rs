//! Minimal GGUF v3 reader: metadata key/values and tensor descriptors; tensor data stays in an mmap.
//! Only what the Qwen3.5/3.8 hybrid (Bonsai 27B, PrismML PTQ1_0) needs.

use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;

#[derive(Debug, Clone)]
pub enum Val {
    U(u64),
    I(i64),
    F(f64),
    B(bool),
    S(String),
    Arr(Vec<Val>),
}

impl Val {
    pub fn as_u(&self) -> Option<u64> {
        match self {
            Val::U(v) => Some(*v),
            Val::I(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }
    pub fn as_f(&self) -> Option<f64> {
        match self {
            Val::F(v) => Some(*v),
            Val::U(v) => Some(*v as f64),
            Val::I(v) => Some(*v as f64),
            _ => None,
        }
    }
    pub fn as_s(&self) -> Option<&str> {
        match self {
            Val::S(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[Val]> {
        match self {
            Val::Arr(a) => Some(a),
            _ => None,
        }
    }
}

/// GGML tensor types used here.
pub const T_F32: u32 = 0;
pub const T_F16: u32 = 1;
pub const T_BF16: u32 = 30;
pub const T_PTQ1_0: u32 = 143; // PrismML ternary, 128 values in 28 bytes
pub const T_Q1_0: u32 = 41; // binary (1-bit Bonsai): 128 signs in 16 bytes + f16 scale
pub const T_Q4_0: u32 = 2;
pub const T_Q8_0: u32 = 8;
pub const T_Q3_K: u32 = 11;
pub const T_Q4_K: u32 = 12;
pub const T_Q6_K: u32 = 14;

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dims: Vec<usize>, // ne0 first (ne0 = row length)
    pub ty: u32,
    pub offset: usize, // absolute offset in the file
    pub bytes: usize,
}

impl TensorInfo {
    pub fn rows(&self) -> usize {
        self.dims[1..].iter().product()
    }
    pub fn cols(&self) -> usize {
        self.dims[0]
    }
}

pub struct Gguf {
    pub kv: HashMap<String, Val>,
    pub tensors: HashMap<String, TensorInfo>,
    pub map: &'static Mmap,
}

fn type_size(ty: u32, n: usize) -> Option<usize> {
    Some(match ty {
        T_F32 => n * 4,
        T_F16 | T_BF16 => n * 2,
        T_PTQ1_0 | T_Q1_0 => {
            if n % 128 != 0 {
                return None;
            }
            n / 128 * if ty == T_PTQ1_0 { 28 } else { 18 }
        }
        T_Q4_0 | T_Q8_0 => {
            if n % 32 != 0 {
                return None;
            }
            n / 32 * if ty == T_Q4_0 { 18 } else { 34 }
        }
        T_Q3_K | T_Q4_K | T_Q6_K => {
            if n % 256 != 0 {
                return None;
            }
            n / 256 * match ty { T_Q3_K => 110, T_Q4_K => 144, _ => 210 }
        }
        _ => return None,
    })
}

struct Rd<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> std::io::Result<&'a [u8]> {
        if self.p + n > self.b.len() {
            return Err(err("truncated GGUF header"));
        }
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    fn u32(&mut self) -> std::io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> std::io::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn str(&mut self) -> std::io::Result<String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn val(&mut self, t: u32) -> std::io::Result<Val> {
        Ok(match t {
            0 => Val::U(self.take(1)?[0] as u64),
            1 => Val::I(self.take(1)?[0] as i8 as i64),
            2 => Val::U(u16::from_le_bytes(self.take(2)?.try_into().unwrap()) as u64),
            3 => Val::I(i16::from_le_bytes(self.take(2)?.try_into().unwrap()) as i64),
            4 => Val::U(self.u32()? as u64),
            5 => Val::I(self.u32()? as i32 as i64),
            6 => Val::F(f32::from_le_bytes(self.take(4)?.try_into().unwrap()) as f64),
            7 => Val::B(self.take(1)?[0] != 0),
            8 => Val::S(self.str()?),
            9 => {
                let et = self.u32()?;
                let n = self.u64()? as usize;
                let mut v = Vec::with_capacity(n.min(1 << 20));
                for _ in 0..n {
                    v.push(self.val(et)?);
                }
                Val::Arr(v)
            }
            10 => Val::U(self.u64()?),
            11 => Val::I(self.u64()? as i64),
            12 => Val::F(f64::from_le_bytes(self.take(8)?.try_into().unwrap())),
            t => return Err(err(&format!("unknown GGUF value type {t}"))),
        })
    }
}

fn err(m: &str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string())
}

impl Gguf {
    pub fn open(path: &std::path::Path) -> std::io::Result<Self> {
        let f = File::open(path)?;
        // Leaked on purpose: weights are used straight from the mapping for the life of the program.
        let map: &'static Mmap = Box::leak(Box::new(unsafe { Mmap::map(&f)? }));
        let mut r = Rd { b: &map[..], p: 0 };
        if r.take(4)? != b"GGUF" {
            return Err(err("not a GGUF file"));
        }
        let ver = r.u32()?;
        if ver != 3 {
            return Err(err(&format!("GGUF version {ver} not supported (need 3)")));
        }
        let nt = r.u64()? as usize;
        let nkv = r.u64()? as usize;
        let mut kv = HashMap::new();
        for _ in 0..nkv {
            let k = r.str()?;
            let t = r.u32()?;
            kv.insert(k, r.val(t)?);
        }
        let align = kv.get("general.alignment").and_then(|v| v.as_u()).unwrap_or(32) as usize;
        let mut infos = Vec::with_capacity(nt);
        for _ in 0..nt {
            let name = r.str()?;
            let nd = r.u32()? as usize;
            let dims = (0..nd).map(|_| r.u64().map(|v| v as usize)).collect::<std::io::Result<Vec<_>>>()?;
            let ty = r.u32()?;
            let off = r.u64()? as usize;
            infos.push((name, dims, ty, off));
        }
        let data0 = r.p.div_ceil(align) * align;
        let mut tensors = HashMap::new();
        for (name, dims, ty, off) in infos {
            let n: usize = dims.iter().product();
            let bytes = type_size(ty, n).ok_or_else(|| err(&format!("{name}: tensor type {ty} not supported")))?;
            let offset = data0 + off;
            if offset + bytes > map.len() {
                return Err(err(&format!("{name}: data past end of file")));
            }
            tensors.insert(name, TensorInfo { dims, ty, offset, bytes });
        }
        Ok(Gguf { kv, tensors, map })
    }

    pub fn data(&self, name: &str) -> std::io::Result<(&'static [u8], &TensorInfo)> {
        let t = self.tensors.get(name).ok_or_else(|| err(&format!("missing tensor {name}")))?;
        Ok((&self.map[t.offset..t.offset + t.bytes], t))
    }

    /// f32 copy of a small F32/BF16/F16 tensor.
    pub fn f32(&self, name: &str) -> std::io::Result<Vec<f32>> {
        let (b, t) = self.data(name)?;
        Ok(match t.ty {
            T_F32 => b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            T_BF16 => b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
            T_F16 => b.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            T_Q4_0 | T_Q8_0 => {
                let (bb, deq): (usize, fn(&[u8], &mut [f32])) = if t.ty == T_Q4_0 { (18, dequant_q4_0) } else { (34, dequant_q8_0) };
                let mut out = vec![0f32; b.len() / bb * 32];
                for (blk, o) in b.chunks_exact(bb).zip(out.chunks_exact_mut(32)) {
                    deq(blk, o);
                }
                out
            }
            T_Q4_K => {
                let mut out = vec![0f32; b.len() / 144 * 256];
                for (blk, o) in b.chunks_exact(144).zip(out.chunks_exact_mut(256)) {
                    dequant_q4_k(blk, o);
                }
                out
            }
            T_Q6_K => {
                let mut out = vec![0f32; b.len() / 210 * 256];
                for (blk, o) in b.chunks_exact(210).zip(out.chunks_exact_mut(256)) {
                    dequant_q6_k(blk, o);
                }
                out
            }
            ty => return Err(err(&format!("{name}: expected a float tensor, got type {ty}"))),
        })
    }

    pub fn u(&self, k: &str) -> std::io::Result<usize> {
        self.kv.get(k).and_then(|v| v.as_u()).map(|v| v as usize).ok_or_else(|| err(&format!("missing key {k}")))
    }
    pub fn f(&self, k: &str) -> std::io::Result<f64> {
        self.kv.get(k).and_then(|v| v.as_f()).ok_or_else(|| err(&format!("missing key {k}")))
    }
}

pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            // subnormal: renormalise
            let mut e2 = 127 - 15 + 1;
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            s | ((e2 as u32) << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 {
        s | 0x7f80_0000 | (m << 13)
    } else {
        s | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

/// ggml block_q4_0: f16 d, 16 bytes of nibbles; value j = (low nibble - 8)·d, j + 16 = (high - 8)·d.
pub fn dequant_q4_0(b: &[u8], y: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
    for j in 0..16 {
        y[j] = ((b[2 + j] & 15) as i32 - 8) as f32 * d;
        y[j + 16] = ((b[2 + j] >> 4) as i32 - 8) as f32 * d;
    }
}

/// ggml block_q8_0: f16 d, 32 int8 values.
pub fn dequant_q8_0(b: &[u8], y: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
    for j in 0..32 {
        y[j] = b[2 + j] as i8 as f32 * d;
    }
}

/// ggml block_q4_K: f16 d, f16 dmin, 12 bytes of 6-bit scales/mins, 128 bytes of nibbles (256 values).
pub fn dequant_q4_k(b: &[u8], y: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([b[2], b[3]]));
    let sc = &b[4..16];
    let qs = &b[16..144];
    let get = |j: usize| -> (u8, u8) {
        if j < 4 {
            (sc[j] & 63, sc[j + 4] & 63)
        } else {
            ((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4), (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4))
        }
    };
    let mut is = 0;
    for (k, q) in qs.chunks_exact(32).enumerate() {
        let (s1, m1) = get(is);
        let (s2, m2) = get(is + 1);
        let (d1, mm1, d2, mm2) = (d * s1 as f32, dmin * m1 as f32, d * s2 as f32, dmin * m2 as f32);
        for l in 0..32 {
            y[k * 64 + l] = d1 * (q[l] & 0xF) as f32 - mm1;
            y[k * 64 + 32 + l] = d2 * (q[l] >> 4) as f32 - mm2;
        }
        is += 2;
    }
}

/// ggml block_q6_K: ql[128], qh[64], i8 scales[16], f16 d (256 values).
pub fn dequant_q6_k(b: &[u8], y: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([b[208], b[209]]));
    for half in 0..2 {
        let ql = &b[half * 64..half * 64 + 64];
        let qh = &b[128 + half * 32..128 + half * 32 + 32];
        let sc = &b[192 + half * 8..192 + half * 8 + 8];
        let yo = &mut y[half * 128..half * 128 + 128];
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
            let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
            let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
            let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
            yo[l] = d * (sc[is] as i8) as f32 * q1 as f32;
            yo[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
            yo[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
            yo[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
        }
    }
}
