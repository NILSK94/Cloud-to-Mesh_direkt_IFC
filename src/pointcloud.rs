//! Point cloud loading (LAS/LAZ, E57, PLY, XYZ/TXT/CSV/PTS) incl. original RGB colours and intensity.

use crate::math::*;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

pub struct PointCloud {
    pub file_name: String,
    /// Global origin (f64); points are stored relative to it.
    pub origin: V3,
    pub points: Vec<[f32; 3]>,
    /// Original colours (same order/length as `points`)
    pub rgb: Option<Vec<[u8; 3]>>,
    /// Original intensity (same order/length as `points`)
    pub intensity: Option<Vec<f32>>,
    pub bbox: Aabb,
    pub file_size: u64,
}

impl PointCloud {
    pub fn world(&self, i: usize) -> V3 {
        let p = self.points[i];
        self.origin + v3(p[0] as f64, p[1] as f64, p[2] as f64)
    }
    /// (min, max) intensity for normalisation
    pub fn intensity_range(&self) -> Option<(f32, f32)> {
        let v = self.intensity.as_ref()?;
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        for &x in v.iter().step_by((v.len() / 200_000).max(1)) {
            mn = mn.min(x);
            mx = mx.max(x);
        }
        (mx > mn).then_some((mn, mx))
    }
    pub fn attributes_label(&self) -> String {
        let mut a = Vec::new();
        if self.rgb.is_some() {
            a.push("RGB");
        }
        if self.intensity.is_some() {
            a.push("intensity");
        }
        if a.is_empty() { "XYZ only".into() } else { format!("XYZ + {}", a.join(" + ")) }
    }
}

/// Collects points; colours/intensity are pushed in lock-step with points so
/// they always stay assigned to the correct point.
struct Builder {
    origin: Option<V3>,
    points: Vec<[f32; 3]>,
    rgb: Option<Vec<[u16; 3]>>,
    rgb_max: u16,
    intensity: Option<Vec<f32>>,
    bbox: Aabb,
}

impl Builder {
    fn new(cap: usize, has_rgb: bool, has_int: bool) -> Self {
        Builder {
            origin: None,
            points: Vec::with_capacity(cap),
            rgb: has_rgb.then(|| Vec::with_capacity(cap)),
            rgb_max: 0,
            intensity: has_int.then(|| Vec::with_capacity(cap)),
            bbox: Aabb::EMPTY,
        }
    }
    /// rgb given as raw values (0..255 or 0..65535; normalised at the end)
    fn push(&mut self, x: f64, y: f64, z: f64, rgb: [u16; 3], int: f32) {
        if !(x.is_finite() && y.is_finite() && z.is_finite()) {
            return;
        }
        let o = *self.origin.get_or_insert_with(|| v3((x / 100.0).round() * 100.0, (y / 100.0).round() * 100.0, (z / 100.0).round() * 100.0));
        let p = v3(x, y, z);
        self.bbox.add(p);
        let r = p - o;
        self.points.push([r.x as f32, r.y as f32, r.z as f32]);
        if let Some(c) = &mut self.rgb {
            c.push(rgb);
            self.rgb_max = self.rgb_max.max(rgb[0]).max(rgb[1]).max(rgb[2]);
        }
        if let Some(i) = &mut self.intensity {
            i.push(int);
        }
    }
    fn finish(self, file_name: String, file_size: u64) -> Result<PointCloud, String> {
        if self.points.is_empty() {
            return Err(format!("{file_name}: no points found"));
        }
        // 16-bit colours (LAS standard) vs. 8-bit stored in 16-bit fields
        let shift = if self.rgb_max > 255 { 8 } else { 0 };
        let rgb = self.rgb.and_then(|c| {
            if self.rgb_max == 0 {
                return None; // all black -> no real colour information
            }
            Some(c.into_iter().map(|v| [(v[0] >> shift) as u8, (v[1] >> shift) as u8, (v[2] >> shift) as u8]).collect())
        });
        Ok(PointCloud {
            file_name,
            origin: self.origin.unwrap_or_default(),
            points: self.points,
            rgb,
            intensity: self.intensity,
            bbox: self.bbox,
            file_size,
        })
    }
}

pub fn load_point_cloud(path: &Path) -> Result<PointCloud, String> {
    let ext = path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    let name = path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let b = match ext.as_str() {
        "las" | "laz" => load_las(path, &name)?,
        "e57" => load_e57(path, &name)?,
        "ply" => load_ply(path, &name)?,
        _ => load_xyz(path, &name)?,
    };
    b.finish(name, size)
}

fn load_las(path: &Path, name: &str) -> Result<Builder, String> {
    use las::Reader;
    let mut reader = Reader::from_path(path).map_err(|e| format!("{name}: {e}"))?;
    let n = reader.header().number_of_points() as usize;
    let has_rgb = reader.header().point_format().has_color;
    let mut b = Builder::new(n, has_rgb, true);
    let mut pd = las::PointDataBuilder::new().for_header(reader.header()).build();
    loop {
        let got = reader.fill_points(1_000_000, &mut pd).map_err(|e| format!("{name}: {e}"))?;
        if got == 0 {
            break;
        }
        let ints: Vec<u16> = pd.intensity().collect();
        let cols: Option<Vec<(u16, u16, u16)>> = pd.rgb().map(|it| it.collect());
        for (k, ((x, y), z)) in pd.x().zip(pd.y()).zip(pd.z()).enumerate() {
            let c = cols.as_ref().and_then(|c| c.get(k)).map(|c| [c.0, c.1, c.2]).unwrap_or([0; 3]);
            b.push(x, y, z, c, ints.get(k).copied().unwrap_or(0) as f32);
        }
    }
    Ok(b)
}

fn load_e57(path: &Path, name: &str) -> Result<Builder, String> {
    use e57::{CartesianCoordinate, E57Reader, RecordName};
    let mut reader = E57Reader::from_file(path).map_err(|e| format!("{name}: {e}"))?;
    let pcs = reader.pointclouds();
    let total: u64 = pcs.iter().map(|p| p.records).sum();
    let has_rgb = pcs.iter().any(|pc| pc.prototype.iter().any(|r| r.name == RecordName::ColorRed));
    let has_int = pcs.iter().any(|pc| pc.prototype.iter().any(|r| r.name == RecordName::Intensity));
    let mut b = Builder::new(total as usize, has_rgb, has_int);
    for pc in pcs {
        let mut it = reader.pointcloud_simple(&pc).map_err(|e| format!("{name}: {e}"))?;
        it.spherical_to_cartesian(true);
        it.apply_pose(true);
        it.normalize_color(true);
        it.normalize_intensity(true);
        for p in it {
            let p = p.map_err(|e| format!("{name}: {e}"))?;
            if let CartesianCoordinate::Valid { x, y, z } = p.cartesian {
                let c = p.color.map(|c| [(c.red.clamp(0.0, 1.0) * 255.0) as u16, (c.green.clamp(0.0, 1.0) * 255.0) as u16, (c.blue.clamp(0.0, 1.0) * 255.0) as u16]).unwrap_or([0; 3]);
                b.push(x, y, z, c, p.intensity.unwrap_or(0.0));
            }
        }
    }
    Ok(b)
}

fn load_xyz(path: &Path, name: &str) -> Result<Builder, String> {
    let file = std::fs::File::open(path).map_err(|e| format!("{name}: {e}"))?;
    let size = file.metadata().map(|m| m.len()).unwrap_or(0);
    let reader = BufReader::with_capacity(1 << 20, file);
    // Column layout decided from the first data line:
    //  3: x y z | 4: x y z i | 6: x y z r g b | 7: x y z i r g b (PTS) | >=9: x y z r g b nx ny nz (if integer colours)
    let mut layout: Option<(Option<usize>, Option<usize>)> = None; // (rgb start, intensity col)
    let mut b: Option<Builder> = None;
    let mut vals: Vec<f64> = Vec::with_capacity(12);
    for line in reader.lines() {
        let line = line.map_err(|e| format!("{name}: {e}"))?;
        vals.clear();
        for s in line.split(|c: char| c == ' ' || c == ',' || c == ';' || c == '\t').filter(|s| !s.is_empty()) {
            match s.parse::<f64>() {
                Ok(v) => vals.push(v),
                Err(_) => break,
            }
        }
        if vals.len() < 3 {
            continue;
        }
        if layout.is_none() {
            let is_col = |i: usize| vals.get(i).map(|v| v.fract() == 0.0 && (0.0..=65535.0).contains(v)).unwrap_or(false);
            let l = match vals.len() {
                4 => (None, Some(3)),
                6 if is_col(3) && is_col(4) && is_col(5) => (Some(3), None),
                7 if is_col(4) && is_col(5) && is_col(6) => (Some(4), Some(3)),
                n if n >= 9 && is_col(3) && is_col(4) && is_col(5) => (Some(3), None),
                n if n >= 7 && is_col(4) && is_col(5) && is_col(6) => (Some(4), Some(3)),
                _ => (None, None),
            };
            layout = Some(l);
            b = Some(Builder::new((size / 40) as usize, l.0.is_some(), l.1.is_some()));
        }
        let (rc, ic) = layout.unwrap();
        let c = match rc {
            Some(s) if vals.len() >= s + 3 => [vals[s] as u16, vals[s + 1] as u16, vals[s + 2] as u16],
            _ => [0; 3],
        };
        let it = ic.and_then(|i| vals.get(i)).copied().unwrap_or(0.0) as f32;
        b.as_mut().unwrap().push(vals[0], vals[1], vals[2], c, it);
    }
    b.ok_or_else(|| format!("{name}: no numeric x y z lines found"))
}

// ------------------------------------------------------------------ PLY

#[derive(Clone, Copy, PartialEq, Debug)]
enum PlyFmt {
    Ascii,
    Le,
    Be,
}

struct PlyProp {
    name: String,
    ty: String,
    list: Option<(String, String)>, // (count type, item type)
}

struct PlyElem {
    name: String,
    count: usize,
    props: Vec<PlyProp>,
}

fn ply_size(t: &str) -> Option<usize> {
    Some(match t {
        "char" | "uchar" | "int8" | "uint8" => 1,
        "short" | "ushort" | "int16" | "uint16" => 2,
        "int" | "uint" | "float" | "int32" | "uint32" | "float32" => 4,
        "double" | "float64" | "int64" | "uint64" => 8,
        _ => return None,
    })
}

fn ply_is_float(t: &str) -> bool {
    matches!(t, "float" | "float32" | "double" | "float64")
}

fn ply_read(buf: &[u8], t: &str, fmt: PlyFmt) -> f64 {
    macro_rules! rd {
        ($ty:ty, $n:expr) => {{
            let mut a = [0u8; $n];
            a.copy_from_slice(&buf[..$n]);
            if fmt == PlyFmt::Be { <$ty>::from_be_bytes(a) as f64 } else { <$ty>::from_le_bytes(a) as f64 }
        }};
    }
    match t {
        "char" | "int8" => buf[0] as i8 as f64,
        "uchar" | "uint8" => buf[0] as f64,
        "short" | "int16" => rd!(i16, 2),
        "ushort" | "uint16" => rd!(u16, 2),
        "int" | "int32" => rd!(i32, 4),
        "uint" | "uint32" => rd!(u32, 4),
        "float" | "float32" => rd!(f32, 4),
        "double" | "float64" => rd!(f64, 8),
        "int64" => rd!(i64, 8),
        "uint64" => rd!(u64, 8),
        _ => 0.0,
    }
}

fn is_point_element(name: &str) -> bool {
    matches!(name.to_ascii_lowercase().as_str(), "vertex" | "vertices" | "point" | "points")
}

/// Token reader for ASCII PLY bodies (values may be spread over lines arbitrarily).
struct Tokens<R: BufRead> {
    r: R,
    line: String,
    toks: Vec<String>,
    pos: usize,
}

impl<R: BufRead> Tokens<R> {
    fn next(&mut self) -> Option<&str> {
        while self.pos >= self.toks.len() {
            self.line.clear();
            if self.r.read_line(&mut self.line).ok()? == 0 {
                return None;
            }
            self.toks = self.line.split_whitespace().map(|s| s.to_string()).collect();
            self.pos = 0;
        }
        self.pos += 1;
        Some(&self.toks[self.pos - 1])
    }
}

/// Indices of the vertex properties we use.
struct PlyMap {
    x: usize,
    y: usize,
    z: usize,
    rgb: Option<[usize; 3]>,
    rgb_float: bool,
    int: Option<usize>,
}

impl PlyMap {
    fn push(&self, b: &mut Builder, v: &[f64]) {
        let c = match self.rgb {
            Some([r, g, bb]) => {
                let f = |x: f64| -> u16 {
                    if self.rgb_float && x <= 1.0 { (x.clamp(0.0, 1.0) * 255.0).round() as u16 } else { x.clamp(0.0, 65535.0) as u16 }
                };
                [f(v[r]), f(v[g]), f(v[bb])]
            }
            None => [0; 3],
        };
        let i = self.int.map(|i| v[i] as f32).unwrap_or(0.0);
        b.push(v[self.x], v[self.y], v[self.z], c, i);
    }
}

fn load_ply(path: &Path, name: &str) -> Result<Builder, String> {
    let file = std::fs::File::open(path).map_err(|e| format!("{name}: {e}"))?;
    let mut r = BufReader::with_capacity(1 << 20, file);
    let mut raw = Vec::new();
    let mut fmt: Option<PlyFmt> = None;
    let mut elems: Vec<PlyElem> = Vec::new();
    let mut first = true;
    loop {
        raw.clear();
        if r.read_until(b'\n', &mut raw).map_err(|e| format!("{name}: {e}"))? == 0 {
            return Err(format!("{name}: unexpected end of PLY header (no 'end_header')"));
        }
        if raw.len() > 100_000 {
            return Err(format!("{name}: invalid PLY header"));
        }
        let line = String::from_utf8_lossy(&raw).to_string();
        let t: Vec<&str> = line.split_whitespace().collect();
        if first {
            first = false;
            if t.first().map(|s| s.to_ascii_lowercase()) != Some("ply".into()) {
                return Err(format!("{name}: not a PLY file (missing 'ply' magic)"));
            }
            continue;
        }
        match t.first().map(|s| s.to_ascii_lowercase()).as_deref() {
            Some("format") => {
                fmt = Some(match t.get(1).map(|s| s.to_ascii_lowercase()).as_deref() {
                    Some("binary_little_endian") => PlyFmt::Le,
                    Some("binary_big_endian") => PlyFmt::Be,
                    Some("ascii") => PlyFmt::Ascii,
                    other => return Err(format!("{name}: unsupported PLY format {:?}", other)),
                })
            }
            Some("element") => elems.push(PlyElem {
                name: t.get(1).unwrap_or(&"").to_string(),
                count: t.get(2).and_then(|s| s.parse().ok()).unwrap_or(0),
                props: Vec::new(),
            }),
            Some("property") => {
                if let Some(e) = elems.last_mut() {
                    if t.get(1).map(|s| s.eq_ignore_ascii_case("list")) == Some(true) {
                        e.props.push(PlyProp {
                            name: t.get(4).unwrap_or(&"").to_string(),
                            ty: String::new(),
                            list: Some((t.get(2).unwrap_or(&"").to_ascii_lowercase(), t.get(3).unwrap_or(&"").to_ascii_lowercase())),
                        });
                    } else {
                        e.props.push(PlyProp { name: t.get(2).unwrap_or(&"").to_string(), ty: t.get(1).unwrap_or(&"").to_ascii_lowercase(), list: None });
                    }
                }
            }
            Some("end_header") => break,
            _ => {}
        }
    }
    let fmt = fmt.ok_or_else(|| format!("{name}: PLY header has no 'format' line"))?;
    let Some(vi) = elems.iter().position(|e| is_point_element(&e.name)) else {
        let names: Vec<&str> = elems.iter().map(|e| e.name.as_str()).collect();
        return Err(format!("{name}: no vertex/point element in PLY (found: {})", names.join(", ")));
    };
    let ve = &elems[vi];
    let find = |names: &[&str]| ve.props.iter().position(|p| p.list.is_none() && names.iter().any(|n| p.name.eq_ignore_ascii_case(n)));
    let (Some(x), Some(y), Some(z)) = (find(&["x"]), find(&["y"]), find(&["z"])) else {
        let names: Vec<&str> = ve.props.iter().map(|p| p.name.as_str()).collect();
        return Err(format!("{name}: PLY vertex element has no x/y/z properties (found: {})", names.join(", ")));
    };
    let rgb = match (
        find(&["red", "r", "diffuse_red"]),
        find(&["green", "g", "diffuse_green"]),
        find(&["blue", "b", "diffuse_blue"]),
    ) {
        (Some(r), Some(g), Some(b)) => Some([r, g, b]),
        _ => None,
    };
    let rgb_float = rgb.map(|c| ply_is_float(&ve.props[c[0]].ty)).unwrap_or(false);
    let int = find(&["intensity", "scalar_intensity", "scalar_Intensity", "reflectance", "scalar_reflectance", "i"]);
    let map = PlyMap { x, y, z, rgb, rgb_float, int };
    for e in &elems[..=vi] {
        for p in &e.props {
            let ok = match &p.list {
                None => ply_size(&p.ty).is_some(),
                Some((c, i)) => ply_size(c).is_some() && ply_size(i).is_some(),
            };
            if !ok {
                return Err(format!("{name}: unknown PLY property type in '{} {}'", e.name, p.name));
            }
        }
    }
    let mut b = Builder::new(ve.count, rgb.is_some(), int.is_some());

    if fmt == PlyFmt::Ascii {
        let mut tk = Tokens { r, line: String::new(), toks: Vec::new(), pos: 0 };
        for (ei, e) in elems[..=vi].iter().enumerate() {
            let mut vals = vec![0.0f64; e.props.len()];
            for _ in 0..e.count {
                for (pi, p) in e.props.iter().enumerate() {
                    match &p.list {
                        None => {
                            let Some(s) = tk.next() else { return Ok(b) };
                            vals[pi] = s.parse().unwrap_or(f64::NAN);
                        }
                        Some(_) => {
                            let n: usize = tk.next().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0) as usize;
                            for _ in 0..n {
                                tk.next();
                            }
                        }
                    }
                }
                if ei == vi {
                    map.push(&mut b, &vals);
                }
            }
        }
        return Ok(b);
    }

    // binary
    for (ei, e) in elems[..=vi].iter().enumerate() {
        let mut vals = vec![0.0f64; e.props.len()];
        let fixed = e.props.iter().all(|p| p.list.is_none());
        if fixed {
            let offs: Vec<usize> = e.props.iter().scan(0, |acc, p| { let o = *acc; *acc += ply_size(&p.ty).unwrap(); Some(o) }).collect();
            let stride: usize = e.props.iter().map(|p| ply_size(&p.ty).unwrap()).sum();
            let chunk = 65536usize;
            let mut buf = vec![0u8; stride.max(1) * chunk];
            let mut left = e.count;
            // only decode the properties we need
            let needed: Vec<usize> = if ei == vi {
                let mut v = vec![map.x, map.y, map.z];
                if let Some(c) = map.rgb {
                    v.extend(c);
                }
                if let Some(i) = map.int {
                    v.push(i);
                }
                v
            } else {
                Vec::new()
            };
            while left > 0 {
                let n = left.min(chunk);
                if let Err(er) = r.read_exact(&mut buf[..n * stride]) {
                    if ei == vi && !b.points.is_empty() {
                        break; // truncated file: keep complete records read so far
                    }
                    return Err(format!("{name}: {er}"));
                }
                if ei == vi {
                    for k in 0..n {
                        let rec = &buf[k * stride..];
                        for &pi in &needed {
                            vals[pi] = ply_read(&rec[offs[pi]..], &e.props[pi].ty, fmt);
                        }
                        map.push(&mut b, &vals);
                    }
                }
                left -= n;
            }
        } else {
            let mut tmp = [0u8; 8];
            'rec: for _ in 0..e.count {
                for (pi, p) in e.props.iter().enumerate() {
                    match &p.list {
                        None => {
                            let s = ply_size(&p.ty).unwrap();
                            if r.read_exact(&mut tmp[..s]).is_err() {
                                break 'rec;
                            }
                            vals[pi] = ply_read(&tmp, &p.ty, fmt);
                        }
                        Some((ct, it)) => {
                            let s = ply_size(ct).unwrap();
                            if r.read_exact(&mut tmp[..s]).is_err() {
                                break 'rec;
                            }
                            let n = ply_read(&tmp, ct, fmt).max(0.0) as u64;
                            let skip = n * ply_size(it).unwrap() as u64;
                            if std::io::copy(&mut (&mut r).take(skip), &mut std::io::sink()).map_err(|e| e.to_string())? != skip {
                                break 'rec;
                            }
                        }
                    }
                }
                if ei == vi {
                    map.push(&mut b, &vals);
                }
            }
        }
    }
    Ok(b)
}

// ----------------------------------------------------------- PLY export

/// Write binary PLY with x,y,z (double), original colours/intensity (if present)
/// and scalar_distance (float) for the points `idx` (distances aligned with idx).
pub fn write_ply_with_distances(path: &Path, cloud: &PointCloud, idx: &[u32], dist: &[f32]) -> std::io::Result<()> {
    use std::io::Write;
    let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
    write!(w, "ply\nformat binary_little_endian 1.0\ncomment created by ifc_cloud_compare\nelement vertex {}\n", idx.len())?;
    write!(w, "property double x\nproperty double y\nproperty double z\n")?;
    if cloud.rgb.is_some() {
        write!(w, "property uchar red\nproperty uchar green\nproperty uchar blue\n")?;
    }
    if cloud.intensity.is_some() {
        write!(w, "property float scalar_intensity\n")?;
    }
    write!(w, "property float scalar_distance\nend_header\n")?;
    for (k, &i) in idx.iter().enumerate() {
        let p = cloud.world(i as usize);
        w.write_all(&p.x.to_le_bytes())?;
        w.write_all(&p.y.to_le_bytes())?;
        w.write_all(&p.z.to_le_bytes())?;
        if let Some(c) = &cloud.rgb {
            w.write_all(&c[i as usize])?;
        }
        if let Some(it) = &cloud.intensity {
            w.write_all(&it[i as usize].to_le_bytes())?;
        }
        w.write_all(&dist[k].to_le_bytes())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn tmp(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join("icc_tests");
        std::fs::create_dir_all(&d).unwrap();
        d.join(name)
    }

    #[test]
    fn ply_ascii_crlf_with_colors_and_faces() {
        let p = tmp("a.ply");
        std::fs::write(
            &p,
            "ply\r\nformat ascii 1.0\r\ncomment test\r\nelement vertex 3\r\nproperty float x\r\nproperty float y\r\nproperty float z\r\nproperty uchar red\r\nproperty uchar green\r\nproperty uchar blue\r\nelement face 1\r\nproperty list uchar int vertex_indices\r\nend_header\r\n1 2 3 255 0 0\r\n4 5 6 0 255 0\r\n7 8 9 0 0 255\r\n3 0 1 2\r\n",
        )
        .unwrap();
        let c = load_point_cloud(&p).unwrap();
        assert_eq!(c.points.len(), 3);
        assert!((c.world(1).y - 5.0).abs() < 1e-5);
        assert_eq!(c.rgb.as_ref().unwrap()[1], [0, 255, 0]);
    }

    #[test]
    fn ply_binary_point_element_uppercase_and_list_before() {
        let p = tmp("b.ply");
        let mut f = std::fs::File::create(&p).unwrap();
        write!(f, "ply\nformat binary_little_endian 1.0\nelement camera 1\nproperty list uchar float params\nelement point 2\nproperty double X\nproperty double Y\nproperty double Z\nproperty ushort red\nproperty ushort green\nproperty ushort blue\nproperty float intensity\nend_header\n").unwrap();
        f.write_all(&[2u8]).unwrap();
        f.write_all(&1.0f32.to_le_bytes()).unwrap();
        f.write_all(&2.0f32.to_le_bytes()).unwrap();
        for (k, v) in [[100.5f64, 200.25, 3.0], [101.0, 201.0, 4.0]].iter().enumerate() {
            for x in v {
                f.write_all(&x.to_le_bytes()).unwrap();
            }
            for c in [65535u16, 0, 32768 * (k as u16)] {
                f.write_all(&c.to_le_bytes()).unwrap();
            }
            f.write_all(&(0.5f32 + k as f32).to_le_bytes()).unwrap();
        }
        drop(f);
        let c = load_point_cloud(&p).unwrap();
        assert_eq!(c.points.len(), 2);
        assert!((c.world(0).x - 100.5).abs() < 1e-4);
        assert!((c.world(1).z - 4.0).abs() < 1e-4);
        assert_eq!(c.rgb.as_ref().unwrap()[0], [255, 0, 0]);
        assert_eq!(c.rgb.as_ref().unwrap()[1], [255, 0, 128]);
        assert_eq!(c.intensity.as_ref().unwrap()[1], 1.5);
    }

    #[test]
    fn ply_binary_vertex_with_list_property_and_float_colors() {
        let p = tmp("c.ply");
        let mut f = std::fs::File::create(&p).unwrap();
        write!(f, "ply\nformat binary_big_endian 1.0\nelement vertex 2\nproperty float x\nproperty list uchar int idx\nproperty float y\nproperty float z\nproperty float red\nproperty float green\nproperty float blue\nend_header\n").unwrap();
        for k in 0..2 {
            f.write_all(&(k as f32).to_be_bytes()).unwrap();
            f.write_all(&[1u8]).unwrap();
            f.write_all(&7i32.to_be_bytes()).unwrap();
            for v in [2.0f32, 3.0, 1.0, 0.5, 0.0] {
                f.write_all(&v.to_be_bytes()).unwrap();
            }
        }
        drop(f);
        let c = load_point_cloud(&p).unwrap();
        assert_eq!(c.points.len(), 2);
        assert!((c.world(1).x - 1.0).abs() < 1e-5);
        assert_eq!(c.rgb.as_ref().unwrap()[0], [255, 128, 0]);
    }

    #[test]
    fn xyz_pts_with_intensity_and_rgb() {
        let p = tmp("d.pts");
        std::fs::write(&p, "2\n1.0 2.0 3.0 -1200 10 20 30\n4.0 5.0 6.0 -900 40 50 60\n").unwrap();
        let c = load_point_cloud(&p).unwrap();
        assert_eq!(c.points.len(), 2);
        assert_eq!(c.rgb.as_ref().unwrap()[1], [40, 50, 60]);
        assert_eq!(c.intensity.as_ref().unwrap()[0], -1200.0);
    }

    #[test]
    fn export_roundtrip_keeps_colors() {
        let p = tmp("e.ply");
        std::fs::write(&p, "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n1 2 3 255 0 0\n4 5 6 0 255 0\n7 8 9 0 0 255\n").unwrap();
        let c = load_point_cloud(&p).unwrap();
        let out = tmp("rt.ply");
        // export only points 2 and 0 (as after cropping) -> colours must follow the points
        write_ply_with_distances(&out, &c, &[2, 0], &[0.5, 0.25]).unwrap();
        let c2 = load_point_cloud(&out).unwrap();
        assert_eq!(c2.points.len(), 2);
        assert!((c2.world(0).x - 7.0).abs() < 1e-5);
        assert_eq!(c2.rgb.as_ref().unwrap()[0], [0, 0, 255]);
        assert_eq!(c2.rgb.as_ref().unwrap()[1], [255, 0, 0]);
    }
}
