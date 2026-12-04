//! Minimal `.npy` reader and writer (C order, little endian).
//!
//! Reads `f4 f8 f2 i4 i8 i2 u1 b1` arrays and converts them to `f32` or `i32`;
//! writes `f32` arrays.

use std::fs;
use std::io::Write;
use std::path::Path;

/// An array read from a `.npy` file.
pub struct Npy {
    pub shape: Vec<usize>,
    pub descr: String,
    data: Vec<u8>,
}

fn parse_header(h: &str) -> Result<(String, bool, Vec<usize>), String> {
    let get = |key: &str| -> Result<String, String> {
        let i = h.find(&format!("'{key}'")).ok_or_else(|| format!("npy header without {key}: {h}"))?;
        let rest = &h[i + key.len() + 2..];
        let rest = rest.trim_start().strip_prefix(':').ok_or("npy header")?.trim_start();
        Ok(rest.to_string())
    };
    let d = get("descr")?;
    let descr = d.split('\'').nth(1).ok_or("npy descr")?.to_string();
    let f = get("fortran_order")?;
    let fortran = f.starts_with("True");
    let s = get("shape")?;
    let inner = &s[s.find('(').ok_or("npy shape")? + 1..s.find(')').ok_or("npy shape")?];
    let shape = inner
        .split(',')
        .map(|t| t.trim())
        .filter(|t| !t.is_empty())
        .map(|t| t.parse::<usize>().map_err(|e| format!("npy shape {t}: {e}")))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((descr, fortran, shape))
}

impl Npy {
    pub fn read(path: impl AsRef<Path>) -> Result<Npy, String> {
        let path = path.as_ref();
        let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
            return Err(format!("{}: not a .npy file", path.display()));
        }
        let major = bytes[6];
        let (hlen, off) = if major == 1 {
            (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10)
        } else {
            (u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize, 12)
        };
        let header = std::str::from_utf8(&bytes[off..off + hlen]).map_err(|e| e.to_string())?;
        let (descr, fortran, shape) = parse_header(header)?;
        if fortran {
            return Err(format!("{}: Fortran-ordered arrays are not supported", path.display()));
        }
        if descr.starts_with('>') {
            return Err(format!("{}: big-endian arrays are not supported", path.display()));
        }
        let data = bytes[off + hlen..].to_vec();
        let n: usize = shape.iter().product();
        let a = Npy { shape, descr, data };
        if a.data.len() < n * a.itemsize()? {
            return Err(format!("{}: truncated", path.display()));
        }
        Ok(a)
    }

    fn kind(&self) -> &str {
        self.descr.trim_start_matches(['<', '|', '='])
    }

    fn itemsize(&self) -> Result<usize, String> {
        Ok(match self.kind() {
            "f8" | "i8" | "u8" => 8,
            "f4" | "i4" | "u4" => 4,
            "f2" | "i2" | "u2" => 2,
            "u1" | "i1" | "b1" => 1,
            k => return Err(format!("unsupported npy dtype {k}")),
        })
    }

    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    fn f64_at(&self, i: usize) -> f64 {
        let d = &self.data;
        match self.kind() {
            "f8" => f64::from_le_bytes(d[8 * i..8 * i + 8].try_into().unwrap()),
            "f4" => f32::from_le_bytes(d[4 * i..4 * i + 4].try_into().unwrap()) as f64,
            "f2" => f16_to_f32(u16::from_le_bytes([d[2 * i], d[2 * i + 1]])) as f64,
            "i8" => i64::from_le_bytes(d[8 * i..8 * i + 8].try_into().unwrap()) as f64,
            "u8" => u64::from_le_bytes(d[8 * i..8 * i + 8].try_into().unwrap()) as f64,
            "i4" => i32::from_le_bytes(d[4 * i..4 * i + 4].try_into().unwrap()) as f64,
            "u4" => u32::from_le_bytes(d[4 * i..4 * i + 4].try_into().unwrap()) as f64,
            "i2" => i16::from_le_bytes([d[2 * i], d[2 * i + 1]]) as f64,
            "u2" => u16::from_le_bytes([d[2 * i], d[2 * i + 1]]) as f64,
            "i1" => d[i] as i8 as f64,
            "u1" | "b1" => d[i] as f64,
            _ => unreachable!(),
        }
    }

    pub fn to_f32(&self) -> Vec<f32> {
        if self.kind() == "f4" {
            return self.data[..4 * self.len()].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        }
        (0..self.len()).map(|i| self.f64_at(i) as f32).collect()
    }

    pub fn to_f64(&self) -> Vec<f64> {
        (0..self.len()).map(|i| self.f64_at(i)).collect()
    }

    pub fn to_i32(&self) -> Vec<i32> {
        if self.kind() == "i4" {
            return self.data[..4 * self.len()].chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
        }
        (0..self.len()).map(|i| self.f64_at(i) as i64 as i32).collect()
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            // subnormal
            let mut e2 = 127 - 15 + 1;
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            (s << 31) | ((e2 as u32) << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 {
        (s << 31) | (0xff << 23) | (m << 13)
    } else {
        (s << 31) | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

/// Writes a C-ordered `f32` array.
pub fn write_f32(path: impl AsRef<Path>, shape: &[usize], data: &[f32]) -> Result<(), String> {
    let path = path.as_ref();
    assert_eq!(shape.iter().product::<usize>(), data.len());
    let shp = match shape.len() {
        1 => format!("({},)", shape[0]),
        _ => format!("({})", shape.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(", ")),
    };
    let mut header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {shp}, }}");
    let total = 10 + header.len() + 1;
    let pad = (64 - total % 64) % 64;
    header.push_str(&" ".repeat(pad));
    header.push('\n');
    if let Some(dir) = path.parent() {
        if !dir.as_os_str().is_empty() {
            fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
    }
    let mut f = fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = Vec::with_capacity(total + pad + 4 * data.len());
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    f.write_all(&out).map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    #[test]
    fn write_read_f32() {
        let p = std::env::temp_dir().join("hpx_unet_npy_test.npy");
        let v: Vec<f32> = (0..12).map(|i| i as f32 * 0.5).collect();
        super::write_f32(&p, &[3, 4], &v).unwrap();
        let a = super::Npy::read(&p).unwrap();
        assert_eq!(a.shape, vec![3, 4]);
        assert_eq!(a.to_f32(), v);
        std::fs::remove_file(p).ok();
    }
}
