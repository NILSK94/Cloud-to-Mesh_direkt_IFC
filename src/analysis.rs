//! Distance computation and RMSE statistics.

use crate::bvh::Bvh;
use crate::math::*;
use crate::pointcloud::PointCloud;
use rayon::prelude::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Unit {
    Mm,
    Cm,
    M,
}

impl Unit {
    pub fn label(self) -> &'static str {
        match self {
            Unit::Mm => "mm",
            Unit::Cm => "cm",
            Unit::M => "m",
        }
    }
    /// metres per unit
    pub fn to_m(self) -> f64 {
        match self {
            Unit::Mm => 0.001,
            Unit::Cm => 0.01,
            Unit::M => 1.0,
        }
    }
}

/// Merged mesh of all active IFC elements in a local frame.
pub struct ModelMesh {
    pub origin: V3,
    pub verts: Vec<[f32; 3]>,
    pub tris: Vec<[u32; 3]>,
    pub bvh: Bvh,
    pub bbox: Aabb,
    pub label: String,
}

impl ModelMesh {
    pub fn build(verts_world: &[V3], tris: Vec<[u32; 3]>, label: String) -> ModelMesh {
        let mut bbox = Aabb::EMPTY;
        for t in &tris {
            for &i in t {
                bbox.add(verts_world[i as usize]);
            }
        }
        let origin = if bbox.is_valid() { bbox.center() } else { V3::default() };
        let verts: Vec<[f32; 3]> = verts_world
            .iter()
            .map(|p| {
                let r = *p - origin;
                [r.x as f32, r.y as f32, r.z as f32]
            })
            .collect();
        let tri_pts: Vec<[[f32; 3]; 3]> = tris.iter().map(|t| [verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize]]).collect();
        let bvh = Bvh::build(tri_pts);
        ModelMesh { origin, verts, tris, bvh, bbox, label }
    }
}

/// Crop box in world coordinates (each axis optional).
#[derive(Clone, Copy, Debug)]
pub struct CropBox {
    pub enabled: bool,
    pub min: [f64; 3],
    pub max: [f64; 3],
    pub use_axis: [bool; 3],
}

impl Default for CropBox {
    fn default() -> Self {
        CropBox { enabled: false, min: [0.0; 3], max: [0.0; 3], use_axis: [true; 3] }
    }
}

impl CropBox {
    pub fn contains(&self, p: V3) -> bool {
        if !self.enabled {
            return true;
        }
        let c = [p.x, p.y, p.z];
        (0..3).all(|k| !self.use_axis[k] || (c[k] >= self.min[k] && c[k] <= self.max[k]))
    }
}

/// Per-cloud comparison result.
pub struct Comparison {
    pub cloud_name: String,
    pub ifc_label: String,
    /// indices of points used (after crop)
    pub idx: Vec<u32>,
    /// unsigned distance in metres, aligned with idx
    pub dist: Vec<f32>,
    /// sign (+1 / -1) aligned with idx
    pub sign: Vec<i8>,
    /// sorted unsigned distances
    pub sorted: Vec<f32>,
    pub total_points: usize,
}

#[derive(Clone, Debug)]
pub struct StatRow {
    pub label: String,
    pub n: usize,
    pub share: f64,
    pub rmse: f64,
    pub mean: f64,
    pub std: f64,
    pub median: f64,
    pub max: f64,
}

/// `offset` is added to cloud coordinates before comparing.
pub fn compare(cloud: &PointCloud, model: &ModelMesh, crop: &CropBox, offset: V3) -> Comparison {
    let shift = cloud.origin + offset - model.origin;
    let idx: Vec<u32> = (0..cloud.points.len() as u32)
        .into_par_iter()
        .filter(|&i| crop.contains(cloud.world(i as usize) + offset))
        .collect();
    let res: Vec<(f32, i8)> = idx
        .par_iter()
        .map(|&i| {
            let p = cloud.points[i as usize];
            let q = [
                (p[0] as f64 + shift.x) as f32,
                (p[1] as f64 + shift.y) as f32,
                (p[2] as f64 + shift.z) as f32,
            ];
            let (d, s) = model.bvh.nearest(q);
            (d, if s >= 0.0 { 1 } else { -1 })
        })
        .collect();
    let dist: Vec<f32> = res.iter().map(|r| r.0).collect();
    let sign: Vec<i8> = res.iter().map(|r| r.1).collect();
    let mut sorted = dist.clone();
    sorted.par_sort_unstable_by(|a, b| a.total_cmp(b));
    Comparison {
        cloud_name: cloud.file_name.clone(),
        ifc_label: model.label.clone(),
        total_points: cloud.points.len(),
        idx,
        dist,
        sign,
        sorted,
    }
}

/// Statistics for "all" and each threshold (thresholds given in `unit`).
pub fn stats(c: &Comparison, thresholds: &[f64], unit: Unit) -> Vec<StatRow> {
    let s = &c.sorted;
    let total = s.len();
    let k = 1.0 / unit.to_m();
    let row = |label: String, n: usize| -> StatRow {
        if n == 0 {
            return StatRow { label, n: 0, share: 0.0, rmse: f64::NAN, mean: f64::NAN, std: f64::NAN, median: f64::NAN, max: f64::NAN };
        }
        let sl = &s[..n];
        let (sum, sum2) = sl.par_iter().map(|&d| (d as f64, (d as f64) * (d as f64))).reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
        let mean = sum / n as f64;
        let var = (sum2 / n as f64 - mean * mean).max(0.0);
        let median = if n % 2 == 1 { sl[n / 2] as f64 } else { (sl[n / 2 - 1] as f64 + sl[n / 2] as f64) / 2.0 };
        StatRow {
            label,
            n,
            share: if total > 0 { 100.0 * n as f64 / total as f64 } else { 0.0 },
            rmse: (sum2 / n as f64).sqrt() * k,
            mean: mean * k,
            std: var.sqrt() * k,
            median: median * k,
            max: sl[n - 1] as f64 * k,
        }
    };
    let mut rows = vec![row("All points".to_string(), total)];
    for &t in thresholds {
        let tm = (t * unit.to_m()) as f32;
        let n = s.partition_point(|&d| d < tm);
        rows.push(row(format!("d < {} {}", fmt_num(t), unit.label()), n));
    }
    rows
}

pub fn fmt_num(v: f64) -> String {
    if (v - v.round()).abs() < 1e-9 {
        format!("{}", v.round() as i64)
    } else {
        let s = format!("{v:.3}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

pub const HEADERS: [&str; 8] = ["Subset", "Points", "Share [%]", "RMSE", "Mean", "Std. dev.", "Median", "Max"];

pub fn row_cells(r: &StatRow, decimals: usize) -> [String; 8] {
    let f = |v: f64| if v.is_nan() { "-".to_string() } else { format!("{v:.decimals$}") };
    [
        r.label.clone(),
        r.n.to_string(),
        format!("{:.1}", r.share),
        f(r.rmse),
        f(r.mean),
        f(r.std),
        f(r.median),
        f(r.max),
    ]
}

pub fn headers_with_unit(unit: Unit) -> Vec<String> {
    HEADERS
        .iter()
        .enumerate()
        .map(|(i, h)| if i >= 3 { format!("{h} [{}]", unit.label()) } else { h.to_string() })
        .collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum TableFormat {
    Plain,
    Tsv,
    Markdown,
    Latex,
    Csv,
}

pub fn format_table(title: &str, rows: &[StatRow], unit: Unit, decimals: usize, fmt: TableFormat) -> String {
    let head = headers_with_unit(unit);
    let cells: Vec<[String; 8]> = rows.iter().map(|r| row_cells(r, decimals)).collect();
    let mut out = String::new();
    match fmt {
        TableFormat::Plain => {
            let mut w = head.iter().map(|h| h.chars().count()).collect::<Vec<_>>();
            for c in &cells {
                for (i, s) in c.iter().enumerate() {
                    w[i] = w[i].max(s.chars().count());
                }
            }
            out.push_str(title);
            out.push('\n');
            let line = |cols: &[String]| -> String {
                cols.iter()
                    .enumerate()
                    .map(|(i, s)| if i == 0 { format!("{:<width$}", s, width = w[i]) } else { format!("{:>width$}", s, width = w[i]) })
                    .collect::<Vec<_>>()
                    .join("  ")
            };
            let hl = line(&head);
            out.push_str(&hl);
            out.push('\n');
            out.push_str(&"-".repeat(hl.chars().count()));
            out.push('\n');
            for c in &cells {
                out.push_str(&line(c));
                out.push('\n');
            }
        }
        TableFormat::Tsv | TableFormat::Csv => {
            let sep = if fmt == TableFormat::Tsv { "\t" } else { "," };
            out.push_str(title);
            out.push('\n');
            out.push_str(&head.join(sep));
            out.push('\n');
            for c in &cells {
                out.push_str(&c.join(sep));
                out.push('\n');
            }
        }
        TableFormat::Markdown => {
            out.push_str(&format!("**{title}**\n\n"));
            out.push_str(&format!("| {} |\n", head.join(" | ")));
            out.push_str(&format!("|{}|\n", head.iter().enumerate().map(|(i, _)| if i == 0 { ":---" } else { "---:" }).collect::<Vec<_>>().join("|")));
            for c in &cells {
                out.push_str(&format!("| {} |\n", c.join(" | ")));
            }
        }
        TableFormat::Latex => {
            let esc = |s: &str| s.replace('%', "\\%").replace('_', "\\_").replace('&', "\\&").replace('#', "\\#");
            out.push_str("\\begin{table}[htbp]\n\\centering\n");
            out.push_str(&format!("\\caption{{{}}}\n", esc(title)));
            out.push_str("\\begin{tabular}{lrrrrrrr}\n\\hline\n");
            out.push_str(&format!("{} \\\\\n\\hline\n", head.iter().map(|h| esc(h)).collect::<Vec<_>>().join(" & ")));
            for c in &cells {
                let mut c = c.clone();
                c[0] = c[0].replace('<', "$<$");
                out.push_str(&format!("{} \\\\\n", c.iter().map(|h| if h.contains('$') { h.clone() } else { esc(h) }).collect::<Vec<_>>().join(" & ")));
            }
            out.push_str("\\hline\n\\end{tabular}\n\\end{table}\n");
        }
    }
    out
}

/// 1234567 -> "1,234,567"
pub fn fmt_int(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}
