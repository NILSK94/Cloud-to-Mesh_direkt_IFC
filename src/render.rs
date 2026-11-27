//! Software renderer for dense deviation heatmaps with IFC overlay.

use crate::analysis::{fmt_num, Comparison, CropBox, ModelMesh, Unit};
use crate::colormap::Colormap;
use crate::math::*;
use crate::pointcloud::PointCloud;
use ab_glyph::{Font, FontArc, PxScale, ScaleFont};
use image::{Rgba, RgbaImage};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct View {
    pub az: f64,
    pub el: f64,
    pub center: V3,
    /// metres visible over the image height
    pub view_h: f64,
}

impl View {
    pub fn basis(&self) -> (V3, V3, V3) {
        let (az, el) = (self.az.to_radians(), self.el.to_radians());
        let d = v3(-az.sin() * el.cos(), -az.cos() * el.cos(), el.sin()); // towards camera
        let r = v3(az.cos(), -az.sin(), 0.0);
        let u = d.cross(r);
        (r, u, d)
    }
    pub fn name(&self) -> String {
        let presets = [
            (0.0, 90.0, "Top view"),
            (0.0, -90.0, "Bottom view"),
            (0.0, 0.0, "Front view (looking north)"),
            (180.0, 0.0, "Back view (looking south)"),
            (90.0, 0.0, "Right view (looking west)"),
            (270.0, 0.0, "Left view (looking east)"),
        ];
        let a = self.az.rem_euclid(360.0);
        for (pa, pe, n) in presets {
            if (a - pa).abs() < 0.01 && (self.el - pe).abs() < 0.01 {
                return n.to_string();
            }
        }
        format!("Azimuth {:.0}°, elevation {:.0}°", a, self.el)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Beyond {
    Clamp,
    Gray,
    Hide,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PointColors {
    Deviation,
    Rgb,
    Intensity,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EdgeMode {
    Visible,
    All,
    Off,
}

#[derive(Clone, Debug)]
pub struct Style {
    pub colormap: Colormap,
    pub signed: bool,
    /// max colour value (metres)
    pub max_m: f64,
    pub classes: bool,
    pub class_thresholds_m: Vec<f64>,
    pub beyond: Beyond,
    /// sizes relative to an image height of 1000 px
    pub point_radius: f32,
    pub gap_fill: f32,
    pub edge_width: f32,
    pub edge_color: [u8; 3],
    pub edge_mode: EdgeMode,
    pub halo: bool,
    pub faces: bool,
    pub face_color: [u8; 3],
    pub background: [u8; 4],
    pub clip_model_to_crop: bool,
    pub unit: Unit,
    pub raw_color: [u8; 3],
    pub point_colors: PointColors,
}

pub struct Scene<'a> {
    pub cloud: Option<&'a PointCloud>,
    pub cmp: Option<&'a Comparison>,
    pub offset: V3,
    pub crop: CropBox,
    pub model: Option<&'a ModelMesh>,
    pub edges: &'a [[[f32; 3]; 2]],
}

/// Compute feature edges (boundary + crease > angle) in the mesh's local frame.
pub fn feature_edges(m: &ModelMesh, crease_deg: f32) -> Vec<[[f32; 3]; 2]> {
    let q = |p: [f32; 3]| -> [i64; 3] { [(p[0] * 2000.0).round() as i64, (p[1] * 2000.0).round() as i64, (p[2] * 2000.0).round() as i64] };
    let mut map: HashMap<([i64; 3], [i64; 3]), (u32, [f32; 3], [[f32; 3]; 2])> = HashMap::new();
    let mut out = Vec::new();
    let cos_lim = crease_deg.to_radians().cos();
    for t in &m.tris {
        let p = [m.verts[t[0] as usize], m.verts[t[1] as usize], m.verts[t[2] as usize]];
        let a = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
        let b = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
        let mut n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if l < 1e-12 {
            continue;
        }
        n = [n[0] / l, n[1] / l, n[2] / l];
        for k in 0..3 {
            let (pa, pb) = (p[k], p[(k + 1) % 3]);
            let (qa, qb) = (q(pa), q(pb));
            if qa == qb {
                continue;
            }
            let key = if qa < qb { (qa, qb) } else { (qb, qa) };
            match map.get_mut(&key) {
                None => {
                    map.insert(key, (1, n, [pa, pb]));
                }
                Some(e) => {
                    if e.0 == 1 {
                        let c = (e.1[0] * n[0] + e.1[1] * n[1] + e.1[2] * n[2]).abs();
                        // treat opposite normals (thin plates) as crease as well
                        if c < cos_lim {
                            e.0 = 100; // mark as crease
                        } else {
                            e.0 = 2;
                        }
                    } else if e.0 == 2 {
                        e.0 = 3; // non-manifold, keep as feature
                    }
                }
            }
        }
    }
    for (_, (c, _, seg)) in map {
        if c != 2 {
            out.push(seg);
        }
    }
    out
}

#[inline]
fn depth_key(d: f32) -> u32 {
    let b = d.to_bits();
    if b & 0x8000_0000 != 0 {
        !b
    } else {
        b | 0x8000_0000
    }
}

pub struct RenderOut {
    pub image: RgbaImage,
}

pub fn render(scene: &Scene, view: &View, style: &Style, w: u32, h: u32, max_points: usize) -> RenderOut {
    let (w_us, h_us) = (w as usize, h as usize);
    let npx = w_us * h_us;
    let (r, u, d) = view.basis();
    let scale = h as f64 / view.view_h.max(1e-9); // px per metre
    let k_rel = h as f32 / 1000.0;
    let (rf, uf, df) = (to_f(r), to_f(u), to_f(d));
    let (sf, cx, cy) = (scale as f32, w as f32 * 0.5, h as f32 * 0.5);

    // ---------------- points
    let pt_buf: Vec<AtomicU64> = (0..npx).map(|_| AtomicU64::new(u64::MAX)).collect();
    let rad = (style.point_radius * k_rel).max(0.0);
    let ri = rad.ceil() as i32;
    let rad2 = rad * rad + 0.25;
    // list of (point index in cloud, value index)
    let mut have_points = false;
    if let Some(cloud) = scene.cloud {
        have_points = true;
        let shift = to_f(cloud.origin + scene.offset - view.center);
        let splat = |pi: usize, vi: u32| {
            let p = cloud.points[pi];
            let q = [p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]];
            let sx = cx + dotf(q, rf) * sf;
            let sy = cy - dotf(q, uf) * sf;
            if sx < -rad - 1.0 || sy < -rad - 1.0 || sx > w as f32 + rad || sy > h as f32 + rad {
                return;
            }
            let depth = -dotf(q, df);
            let key = ((depth_key(depth) as u64) << 32) | vi as u64;
            let (px, py) = (sx.floor() as i32, sy.floor() as i32);
            for oy in -ri..=ri {
                for ox in -ri..=ri {
                    if (ox * ox + oy * oy) as f32 > rad2 {
                        continue;
                    }
                    let (x, y) = (px + ox, py + oy);
                    if x < 0 || y < 0 || x >= w as i32 || y >= h as i32 {
                        continue;
                    }
                    pt_buf[y as usize * w_us + x as usize].fetch_min(key, Ordering::Relaxed);
                }
            }
        };
        match scene.cmp {
            Some(c) => {
                let n = c.idx.len();
                let stride = (n / max_points.max(1)).max(1);
                (0..n).into_par_iter().step_by(stride).for_each(|k| {
                    if style.beyond == Beyond::Hide && (c.dist[k] as f64) >= style.max_m {
                        return;
                    }
                    splat(c.idx[k] as usize, k as u32)
                });
            }
            None => {
                let n = cloud.points.len();
                let stride = (n / max_points.max(1)).max(1);
                (0..n).into_par_iter().step_by(stride).for_each(|i| {
                    if scene.crop.enabled && !scene.crop.contains(cloud.world(i) + scene.offset) {
                        return;
                    }
                    splat(i, i as u32)
                });
            }
        }
    }
    let mut pix: Vec<u64> = pt_buf.into_iter().map(|a| a.into_inner()).collect();
    let _ = have_points;

    // gap filling (directional, keeps silhouettes)
    let gap = (style.gap_fill * k_rel).round() as usize;
    if gap > 0 {
        for _ in 0..2 {
            fill_rows(&mut pix, w_us, h_us, gap, 1.0 / sf);
            fill_cols(&mut pix, w_us, h_us, gap, 1.0 / sf);
        }
    }

    // ---------------- model raster (depth + faces)
    let crop_local = |p: [f32; 3], m: &ModelMesh| -> bool {
        if !(style.clip_model_to_crop && scene.crop.enabled) {
            return true;
        }
        let wp = m.origin + v3(p[0] as f64, p[1] as f64, p[2] as f64);
        scene.crop.contains(wp)
    };
    let need_model_raster = scene.model.is_some() && (style.faces || style.edge_mode == EdgeMode::Visible);
    let mut model_depth: Vec<f32> = Vec::new();
    let mut model_tri: Vec<u32> = Vec::new();
    if let (true, Some(m)) = (need_model_raster, scene.model) {
        let mbuf: Vec<AtomicU64> = (0..npx).map(|_| AtomicU64::new(u64::MAX)).collect();
        let shift = to_f(m.origin - view.center);
        let clip = style.clip_model_to_crop && scene.crop.enabled;
        m.tris.par_iter().enumerate().for_each(|(ti, t)| {
            let mut sp = [[0f32; 3]; 3];
            let mut lp = [[0f32; 3]; 3];
            for k in 0..3 {
                let p = m.verts[t[k] as usize];
                lp[k] = p;
                let q = [p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]];
                sp[k] = [cx + dotf(q, rf) * sf, cy - dotf(q, uf) * sf, -dotf(q, df)];
            }
            let minx = sp.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min).floor().max(0.0) as i32;
            let maxx = sp.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max).ceil().min(w as f32 - 1.0) as i32;
            let miny = sp.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min).floor().max(0.0) as i32;
            let maxy = sp.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max).ceil().min(h as f32 - 1.0) as i32;
            if minx > maxx || miny > maxy {
                return;
            }
            let area = (sp[1][0] - sp[0][0]) * (sp[2][1] - sp[0][1]) - (sp[1][1] - sp[0][1]) * (sp[2][0] - sp[0][0]);
            if area.abs() < 1e-12 {
                return;
            }
            for y in miny..=maxy {
                for x in minx..=maxx {
                    let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                    let w0 = ((sp[1][0] - px) * (sp[2][1] - py) - (sp[1][1] - py) * (sp[2][0] - px)) / area;
                    let w1 = ((sp[2][0] - px) * (sp[0][1] - py) - (sp[2][1] - py) * (sp[0][0] - px)) / area;
                    let w2 = 1.0 - w0 - w1;
                    if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                        continue;
                    }
                    if clip {
                        let lpp = [
                            lp[0][0] * w0 + lp[1][0] * w1 + lp[2][0] * w2,
                            lp[0][1] * w0 + lp[1][1] * w1 + lp[2][1] * w2,
                            lp[0][2] * w0 + lp[1][2] * w1 + lp[2][2] * w2,
                        ];
                        if !crop_local(lpp, m) {
                            continue;
                        }
                    }
                    let z = sp[0][2] * w0 + sp[1][2] * w1 + sp[2][2] * w2;
                    let key = ((depth_key(z) as u64) << 32) | ti as u64;
                    mbuf[y as usize * w_us + x as usize].fetch_min(key, Ordering::Relaxed);
                }
            }
        });
        model_depth = vec![f32::INFINITY; npx];
        model_tri = vec![u32::MAX; npx];
        for (i, a) in mbuf.into_iter().enumerate() {
            let v = a.into_inner();
            if v != u64::MAX {
                let kb = (v >> 32) as u32;
                let bits = if kb & 0x8000_0000 != 0 { kb & 0x7fff_ffff } else { !kb };
                model_depth[i] = f32::from_bits(bits);
                model_tri[i] = (v & 0xffff_ffff) as u32;
            }
        }
    }

    // ---------------- compose base image
    let bg = style.background;
    let mut img = RgbaImage::from_pixel(w, h, Rgba(bg));
    let face_shade: Vec<f32> = match (style.faces, scene.model) {
        (true, Some(m)) => m
            .tris
            .iter()
            .map(|t| {
                let p = [m.verts[t[0] as usize], m.verts[t[1] as usize], m.verts[t[2] as usize]];
                let a = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
                let b = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
                let n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
                let l = dotf(n, n).sqrt().max(1e-20);
                let c = (dotf(n, df) / l).abs();
                0.72 + 0.28 * c
            })
            .collect(),
        _ => Vec::new(),
    };
    let class_th = {
        let mut t = style.class_thresholds_m.clone();
        t.sort_by(|a, b| a.total_cmp(b));
        t
    };
    let int_range = scene.cloud.and_then(|c| c.intensity_range());
    // vi = index into comparison (if any), otherwise index into the cloud
    let color_of = |vi: usize| -> Option<[u8; 3]> {
        let pt = match scene.cmp {
            Some(c) => c.idx[vi] as usize,
            None => vi,
        };
        match style.point_colors {
            PointColors::Rgb => {
                if let Some(rgb) = scene.cloud.and_then(|c| c.rgb.as_ref()) {
                    return Some(rgb[pt]);
                }
            }
            PointColors::Intensity => {
                if let (Some(iv), Some((mn, mx))) = (scene.cloud.and_then(|c| c.intensity.as_ref()), int_range) {
                    let g = ((iv[pt] - mn) / (mx - mn)).clamp(0.0, 1.0);
                    let g = (40.0 + 215.0 * g) as u8;
                    return Some([g, g, g]);
                }
            }
            PointColors::Deviation => {}
        }
        match scene.cmp {
            Some(c) => color_for_value(style, &class_th, c.dist[vi] as f64, c.sign[vi] as f64),
            None => Some(style.raw_color),
        }
    };
    img.par_chunks_mut(4).enumerate().for_each(|(i, px)| {
        let v = pix[i];
        if v != u64::MAX {
            let col = color_of((v & 0xffff_ffff) as usize);
            if let Some(c) = col {
                px.copy_from_slice(&[c[0], c[1], c[2], 255]);
                return;
            }
        }
        if !face_shade.is_empty() {
            let t = model_tri.get(i).copied().unwrap_or(u32::MAX);
            if t != u32::MAX {
                let s = face_shade[t as usize];
                let fc = style.face_color;
                px.copy_from_slice(&[(fc[0] as f32 * s) as u8, (fc[1] as f32 * s) as u8, (fc[2] as f32 * s) as u8, 255]);
            }
        }
    });

    // ---------------- edges
    if let (Some(m), true) = (scene.model, style.edge_mode != EdgeMode::Off) {
        let ew = (style.edge_width * k_rel).max(0.6);
        let halo_w = if style.halo { ew + 2.0 * (1.2 * k_rel).max(1.0) } else { 0.0 };
        let edge_a: Vec<AtomicU32> = (0..npx).map(|_| AtomicU32::new(0)).collect();
        let halo_a: Vec<AtomicU32> = if style.halo { (0..npx).map(|_| AtomicU32::new(0)).collect() } else { Vec::new() };
        let shift = to_f(m.origin - view.center);
        let eps = (0.01f32).max(3.0 / sf);
        let check_vis = style.edge_mode == EdgeMode::Visible && !model_depth.is_empty();
        let clip = style.clip_model_to_crop && scene.crop.enabled;
        let crop_min = to_f(v3(scene.crop.min[0], scene.crop.min[1], scene.crop.min[2]) - m.origin);
        let crop_max = to_f(v3(scene.crop.max[0], scene.crop.max[1], scene.crop.max[2]) - m.origin);
        scene.edges.par_iter().for_each(|e| {
            let (mut a, mut b) = (e[0], e[1]);
            if clip {
                match clip_seg(a, b, crop_min, crop_max, scene.crop.use_axis) {
                    Some((ca, cb)) => {
                        a = ca;
                        b = cb;
                    }
                    None => return,
                }
            }
            let pa = [a[0] + shift[0], a[1] + shift[1], a[2] + shift[2]];
            let pb = [b[0] + shift[0], b[1] + shift[1], b[2] + shift[2]];
            let s0 = [cx + dotf(pa, rf) * sf, cy - dotf(pa, uf) * sf, -dotf(pa, df)];
            let s1 = [cx + dotf(pb, rf) * sf, cy - dotf(pb, uf) * sf, -dotf(pb, df)];
            let maxw = ew.max(halo_w) * 0.5 + 1.0;
            let minx = (s0[0].min(s1[0]) - maxw).floor().max(0.0) as i32;
            let maxx = (s0[0].max(s1[0]) + maxw).ceil().min(w as f32 - 1.0) as i32;
            let miny = (s0[1].min(s1[1]) - maxw).floor().max(0.0) as i32;
            let maxy = (s0[1].max(s1[1]) + maxw).ceil().min(h as f32 - 1.0) as i32;
            if minx > maxx || miny > maxy {
                return;
            }
            if (maxx - minx) as i64 * (maxy - miny) as i64 > 400_000_000 {
                return;
            }
            let (dx, dy) = (s1[0] - s0[0], s1[1] - s0[1]);
            let len2 = dx * dx + dy * dy;
            for y in miny..=maxy {
                for x in minx..=maxx {
                    let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                    let t = if len2 > 1e-12 { (((px - s0[0]) * dx + (py - s0[1]) * dy) / len2).clamp(0.0, 1.0) } else { 0.0 };
                    let (qx, qy) = (s0[0] + dx * t, s0[1] + dy * t);
                    let dist = ((px - qx) * (px - qx) + (py - qy) * (py - qy)).sqrt();
                    let idx = y as usize * w_us + x as usize;
                    let a_edge = (ew * 0.5 + 0.5 - dist).clamp(0.0, 1.0);
                    let a_halo = if style.halo { (halo_w * 0.5 + 0.5 - dist).clamp(0.0, 1.0) } else { 0.0 };
                    if a_edge <= 0.0 && a_halo <= 0.0 {
                        continue;
                    }
                    if check_vis {
                        // visible if not behind model surface (check a small neighbourhood around the closest point)
                        let z = s0[2] + (s1[2] - s0[2]) * t;
                        let (ix, iy) = (qx.floor() as i32, qy.floor() as i32);
                        let mut vis = false;
                        'o: for oy in -1..=1 {
                            for ox in -1..=1 {
                                let (xx, yy) = (ix + ox, iy + oy);
                                if xx < 0 || yy < 0 || xx >= w as i32 || yy >= h as i32 {
                                    vis = true;
                                    break 'o;
                                }
                                if z <= model_depth[yy as usize * w_us + xx as usize] + eps {
                                    vis = true;
                                    break 'o;
                                }
                            }
                        }
                        if !vis {
                            continue;
                        }
                    }
                    if a_edge > 0.0 {
                        edge_a[idx].fetch_max((a_edge * 255.0) as u32, Ordering::Relaxed);
                    }
                    if a_halo > 0.0 {
                        halo_a[idx].fetch_max((a_halo * 255.0) as u32, Ordering::Relaxed);
                    }
                }
            }
        });
        let ec = style.edge_color;
        img.par_chunks_mut(4).enumerate().for_each(|(i, px)| {
            if style.halo {
                let a = halo_a[i].load(Ordering::Relaxed) as f32 / 255.0;
                if a > 0.0 {
                    blend(px, [255, 255, 255], a * 0.85);
                }
            }
            let a = edge_a[i].load(Ordering::Relaxed) as f32 / 255.0;
            if a > 0.0 {
                blend(px, ec, a);
            }
        });
    }
    RenderOut { image: img }
}

pub fn color_for_value(style: &Style, class_th: &[f64], dist: f64, sign: f64) -> Option<[u8; 3]> {
    let beyond = dist >= style.max_m;
    if beyond {
        match style.beyond {
            Beyond::Hide => return None,
            Beyond::Gray => return Some([150, 150, 150]),
            Beyond::Clamp => {}
        }
    }
    if style.classes && !class_th.is_empty() {
        let n = class_th.len();
        let ci = class_th.iter().position(|&t| dist < t).unwrap_or(n);
        if ci >= n {
            return match style.beyond {
                Beyond::Gray => Some([150, 150, 150]),
                Beyond::Hide => None,
                Beyond::Clamp => Some(darken(style.colormap.eval(1.0))),
            };
        }
        let t = if n > 1 { ci as f32 / (n - 1) as f32 } else { 0.0 };
        if style.signed {
            let t = 0.5 + 0.5 * sign as f32 * (ci as f32 + 1.0) / n as f32;
            return Some(style.colormap.eval(t));
        }
        return Some(style.colormap.eval(t));
    }
    let t = (dist / style.max_m.max(1e-12)) as f32;
    if style.signed {
        Some(style.colormap.eval(0.5 + 0.5 * (t.min(1.0) * sign as f32)))
    } else {
        Some(style.colormap.eval(t))
    }
}

fn darken(c: [u8; 3]) -> [u8; 3] {
    [(c[0] as f32 * 0.55) as u8, (c[1] as f32 * 0.55) as u8, (c[2] as f32 * 0.55) as u8]
}

#[inline]
fn blend(px: &mut [u8], c: [u8; 3], a: f32) {
    for k in 0..3 {
        px[k] = (px[k] as f32 * (1.0 - a) + c[k] as f32 * a).round() as u8;
    }
    px[3] = (px[3] as f32 * (1.0 - a) + 255.0 * a).round() as u8;
}

fn clip_seg(a: [f32; 3], b: [f32; 3], mn: [f32; 3], mx: [f32; 3], use_axis: [bool; 3]) -> Option<([f32; 3], [f32; 3])> {
    let (mut t0, mut t1) = (0f32, 1f32);
    for k in 0..3 {
        if !use_axis[k] {
            continue;
        }
        let d = b[k] - a[k];
        if d.abs() < 1e-12 {
            if a[k] < mn[k] || a[k] > mx[k] {
                return None;
            }
            continue;
        }
        let mut ta = (mn[k] - a[k]) / d;
        let mut tb = (mx[k] - a[k]) / d;
        if ta > tb {
            std::mem::swap(&mut ta, &mut tb);
        }
        t0 = t0.max(ta);
        t1 = t1.min(tb);
        if t0 > t1 {
            return None;
        }
    }
    let lerp = |t: f32| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
    Some((lerp(t0), lerp(t1)))
}

fn fill_rows(pix: &mut [u64], w: usize, _h: usize, gap: usize, mpp: f32) {
    pix.par_chunks_mut(w).for_each(|row| fill_line(row, gap, mpp));
}

fn fill_cols(pix: &mut [u64], w: usize, h: usize, gap: usize, mpp: f32) {
    // transpose-free: process columns in parallel by collecting them
    let cols: Vec<Vec<u64>> = (0..w)
        .into_par_iter()
        .map(|x| {
            let mut c: Vec<u64> = (0..h).map(|y| pix[y * w + x]).collect();
            fill_line(&mut c, gap, mpp);
            c
        })
        .collect();
    for (x, c) in cols.into_iter().enumerate() {
        for (y, v) in c.into_iter().enumerate() {
            pix[y * w + x] = v;
        }
    }
}

/// Fill runs of empty cells of length <= 2*gap that are bounded on both sides.
fn fill_line(line: &mut [u64], gap: usize, mpp: f32) {
    let n = line.len();
    let mut last: Option<usize> = None;
    let mut i = 0;
    while i < n {
        if line[i] != u64::MAX {
            if let Some(l) = last {
                let run = i - l - 1;
                if run > 0 && run <= 2 * gap && (key_depth(line[l]) - key_depth(line[i])).abs() <= 0.02 + 3.0 * (run + 1) as f32 * mpp {
                    let (a, b) = (line[l], line[i]);
                    // depth similarity: only fill if both ends are not wildly different (use key order roughly)
                    for k in 1..=run {
                        line[l + k] = if k <= run / 2 { a } else { b };
                    }
                }
            }
            last = Some(i);
        }
        i += 1;
    }
}

#[inline]
fn to_f(v: V3) -> [f32; 3] {
    [v.x as f32, v.y as f32, v.z as f32]
}
#[inline]
fn dotf(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Fit view to a bounding box (keeps az/el)
pub fn fit_view(view: &mut View, bbox: &Aabb, aspect: f64) {
    if !bbox.is_valid() {
        return;
    }
    let (r, u, _) = view.basis();
    let c = bbox.center();
    let (mut xr, mut yr) = (0.0f64, 0.0f64);
    for i in 0..8 {
        let p = v3(
            if i & 1 == 0 { bbox.min.x } else { bbox.max.x },
            if i & 2 == 0 { bbox.min.y } else { bbox.max.y },
            if i & 4 == 0 { bbox.min.z } else { bbox.max.z },
        ) - c;
        xr = xr.max(p.dot(r).abs());
        yr = yr.max(p.dot(u).abs());
    }
    view.center = c;
    view.view_h = (2.0 * yr).max(2.0 * xr / aspect).max(0.01) * 1.04;
}

// ====================================================================== annotation

pub fn load_font() -> FontArc {
    for p in [
        "C:\\Windows\\Fonts\\segoeui.ttf",
        "C:\\Windows\\Fonts\\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ] {
        if let Ok(data) = std::fs::read(p) {
            if let Ok(f) = FontArc::try_from_vec(data) {
                return f;
            }
        }
    }
    FontArc::try_from_slice(epaint_default_fonts::UBUNTU_LIGHT).expect("font")
}

pub fn text_width(font: &FontArc, text: &str, px: f32) -> f32 {
    let sf = font.as_scaled(PxScale::from(px));
    let mut wdt = 0.0;
    let mut prev = None;
    for ch in text.chars() {
        let g = sf.glyph_id(ch);
        if let Some(p) = prev {
            wdt += sf.kern(p, g);
        }
        wdt += sf.h_advance(g);
        prev = Some(g);
    }
    wdt
}

/// Draw text with top-left corner at (x, y).
pub fn draw_text(img: &mut RgbaImage, font: &FontArc, text: &str, x: f32, y: f32, px: f32, color: [u8; 3]) {
    let sf = font.as_scaled(PxScale::from(px));
    let mut pen = x;
    let base = y + sf.ascent();
    let mut prev = None;
    for ch in text.chars() {
        let gid = sf.glyph_id(ch);
        if let Some(p) = prev {
            pen += sf.kern(p, gid);
        }
        let g = gid.with_scale_and_position(PxScale::from(px), ab_glyph::point(pen, base));
        pen += sf.h_advance(gid);
        prev = Some(gid);
        if let Some(og) = font.outline_glyph(g) {
            let bb = og.px_bounds();
            og.draw(|gx, gy, c| {
                let xx = bb.min.x as i32 + gx as i32;
                let yy = bb.min.y as i32 + gy as i32;
                if xx >= 0 && yy >= 0 && (xx as u32) < img.width() && (yy as u32) < img.height() {
                    let p = img.get_pixel_mut(xx as u32, yy as u32);
                    blend(&mut p.0, color, c.clamp(0.0, 1.0));
                }
            });
        }
    }
}

fn fill_rect(img: &mut RgbaImage, x0: i32, y0: i32, x1: i32, y1: i32, c: [u8; 3]) {
    for y in y0.max(0)..y1.min(img.height() as i32) {
        for x in x0.max(0)..x1.min(img.width() as i32) {
            img.put_pixel(x as u32, y as u32, Rgba([c[0], c[1], c[2], 255]));
        }
    }
}

pub struct Annotation {
    pub cloud_name: String,
    pub ifc_name: String,
    pub view_name: String,
    pub extra: String,
    pub show_scale_bar: bool,
    pub has_values: bool,
    /// shown instead of the colour bar when points use original colours
    pub color_note: Option<String>,
}

/// Compose plot image + title + colour bar + legend.
pub fn annotate(plot: &RgbaImage, font: &FontArc, ann: &Annotation, style: &Style, view: &View) -> RgbaImage {
    let (w, h) = (plot.width(), plot.height());
    let fs = (h as f32 / 38.0).max(11.0);
    let pad = (fs * 0.8) as u32;
    let title_h = (fs * 3.4) as u32;
    let panel_w = (fs * 11.0) as u32;
    let tw = w + panel_w + 2 * pad;
    let th = h + title_h + 2 * pad;
    let mut img = RgbaImage::from_pixel(tw, th, Rgba([255, 255, 255, 255]));
    // plot (alpha over white)
    for (x, y, p) in plot.enumerate_pixels() {
        let dst = img.get_pixel_mut(x + pad, y + title_h + pad);
        let a = p.0[3] as f32 / 255.0;
        blend(&mut dst.0, [p.0[0], p.0[1], p.0[2]], a);
    }
    // frame
    let fc = [120, 120, 120];
    let (fx0, fy0, fx1, fy1) = (pad as i32 - 1, (title_h + pad) as i32 - 1, (pad + w) as i32, (title_h + pad + h) as i32);
    fill_rect(&mut img, fx0, fy0, fx1 + 1, fy0 + 1, fc);
    fill_rect(&mut img, fx0, fy1, fx1 + 1, fy1 + 1, fc);
    fill_rect(&mut img, fx0, fy0, fx0 + 1, fy1 + 1, fc);
    fill_rect(&mut img, fx1, fy0, fx1 + 1, fy1 + 1, fc);

    let black = [20, 20, 20];
    let gray = [80, 80, 80];
    // title
    let t1 = format!("Point cloud: {}   |   IFC: {}", ann.cloud_name, ann.ifc_name);
    let mut fs1 = fs * 1.25;
    while text_width(font, &t1, fs1) > (tw - 2 * pad) as f32 && fs1 > 8.0 {
        fs1 *= 0.92;
    }
    draw_text(&mut img, font, &t1, pad as f32, pad as f32 * 0.6, fs1, black);
    let t2 = if ann.extra.is_empty() { ann.view_name.clone() } else { format!("{}   ·   {}", ann.view_name, ann.extra) };
    let mut fs2 = fs * 0.95;
    while text_width(font, &t2, fs2) > (tw - 2 * pad) as f32 && fs2 > 7.0 {
        fs2 *= 0.92;
    }
    draw_text(&mut img, font, &t2, pad as f32, pad as f32 * 0.6 + fs1 * 1.35, fs2, gray);

    // right panel
    let px0 = (pad + w + pad) as f32 + fs * 0.6;
    let mut y = (title_h + pad) as f32;
    let unit = style.unit;
    let k = 1.0 / unit.to_m();
    if let Some(note) = &ann.color_note {
        draw_text(&mut img, font, note, px0, y, fs * 0.85, black);
        y += fs * 2.0;
    } else if ann.has_values {
        let label = if style.signed { format!("Signed deviation [{}]", unit.label()) } else { format!("Deviation |d| [{}]", unit.label()) };
        draw_text(&mut img, font, &label, px0, y, fs * 0.9, black);
        y += fs * 1.6;
        let bar_w = fs * 1.4;
        let bar_h = (h as f32 * 0.55).max(fs * 6.0);
        let mut th_sorted = style.class_thresholds_m.clone();
        th_sorted.sort_by(|a, b| a.total_cmp(b));
        if style.classes && !th_sorted.is_empty() {
            // discrete legend boxes
            let n = th_sorted.len();
            let mut entries: Vec<([u8; 3], String)> = Vec::new();
            for i in 0..n {
                let lo = if i == 0 { 0.0 } else { th_sorted[i - 1] };
                let d = (lo + th_sorted[i]) * 0.5;
                let c = color_for_value(&Style { beyond: Beyond::Clamp, max_m: f64::INFINITY, ..style.clone() }, &th_sorted, d, 1.0).unwrap_or([0, 0, 0]);
                let lbl = if i == 0 { format!("< {}", fmt_num(th_sorted[0] * k)) } else { format!("{} – {}", fmt_num(lo * k), fmt_num(th_sorted[i] * k)) };
                entries.push((c, lbl));
            }
            match style.beyond {
                Beyond::Hide => {}
                Beyond::Gray => entries.push(([150, 150, 150], format!("≥ {}", fmt_num(th_sorted[n - 1] * k)))),
                Beyond::Clamp => entries.push((darken(style.colormap.eval(1.0)), format!("≥ {}", fmt_num(th_sorted[n - 1] * k)))),
            }
            let bh = fs * 1.3;
            for (c, l) in entries {
                fill_rect(&mut img, px0 as i32, y as i32, (px0 + bar_w) as i32, (y + bh * 0.85) as i32, c);
                draw_text(&mut img, font, &l, px0 + bar_w + fs * 0.5, y + bh * 0.05, fs * 0.85, black);
                y += bh;
            }
            y += fs;
        } else {
            for i in 0..bar_h as i32 {
                let t = 1.0 - i as f32 / bar_h;
                let c = if style.signed { style.colormap.eval(t) } else { style.colormap.eval(t) };
                fill_rect(&mut img, px0 as i32, y as i32 + i, (px0 + bar_w) as i32, y as i32 + i + 1, c);
            }
            // ticks
            let maxv = style.max_m * k;
            let ticks = nice_ticks(if style.signed { -maxv } else { 0.0 }, maxv, 6);
            for tv in ticks {
                let t = if style.signed { (tv / maxv + 1.0) / 2.0 } else { tv / maxv };
                let ty = y + bar_h * (1.0 - t as f32);
                fill_rect(&mut img, (px0 + bar_w) as i32, ty as i32, (px0 + bar_w + fs * 0.35) as i32, ty as i32 + 1.max((fs / 12.0) as i32), black);
                let lbl = if (tv - maxv).abs() < 1e-9 && style.beyond == Beyond::Clamp && !style.signed { format!("≥ {}", fmt_num(tv)) } else { fmt_num(tv) };
                draw_text(&mut img, font, &lbl, px0 + bar_w + fs * 0.55, ty - fs * 0.5, fs * 0.85, black);
            }
            y += bar_h + fs * 0.8;
            if style.beyond == Beyond::Gray {
                fill_rect(&mut img, px0 as i32, y as i32, (px0 + bar_w) as i32, (y + fs) as i32, [150, 150, 150]);
                draw_text(&mut img, font, &format!("> {}", fmt_num(maxv)), px0 + bar_w + fs * 0.5, y, fs * 0.85, black);
                y += fs * 1.6;
            }
            y += fs * 0.5;
        }
    } else {
        draw_text(&mut img, font, "Point cloud (no deviations computed)", px0, y, fs * 0.8, black);
        y += fs * 2.0;
    }
    // IFC legend
    if style.edge_mode != EdgeMode::Off {
        let lw = (style.edge_width * h as f32 / 1000.0).max(1.0);
        let ly = y + fs * 0.5;
        fill_rect(&mut img, px0 as i32, (ly - lw / 2.0) as i32, (px0 + fs * 1.8) as i32, (ly + lw / 2.0).max(ly - lw / 2.0 + 1.0) as i32, style.edge_color);
        draw_text(&mut img, font, "IFC model (edges)", px0 + fs * 2.2, y, fs * 0.85, black);
        y += fs * 1.5;
    }
    if style.faces {
        let c = style.face_color;
        fill_rect(&mut img, px0 as i32, y as i32, (px0 + fs * 1.8) as i32, (y + fs) as i32, c);
        draw_text(&mut img, font, "IFC model (surfaces)", px0 + fs * 2.2, y, fs * 0.85, black);
        y += fs * 1.5;
    }
    // scale bar
    if ann.show_scale_bar {
        let ppm = h as f64 / view.view_h;
        let target = (panel_w as f64 * 0.6) / ppm;
        let len = nice_len(target);
        let lpx = (len * ppm) as f32;
        y += fs * 0.6;
        let bh = (fs * 0.35).max(3.0);
        fill_rect(&mut img, px0 as i32, y as i32, (px0 + lpx) as i32, (y + bh) as i32, black);
        fill_rect(&mut img, px0 as i32, (y - bh) as i32, (px0 + 2.0) as i32, (y + bh * 2.0) as i32, black);
        fill_rect(&mut img, (px0 + lpx - 2.0) as i32, (y - bh) as i32, (px0 + lpx) as i32, (y + bh * 2.0) as i32, black);
        let lbl = if len >= 1.0 { format!("{} m", fmt_num(len)) } else { format!("{} cm", fmt_num(len * 100.0)) };
        draw_text(&mut img, font, &lbl, px0, y + bh * 2.5, fs * 0.85, black);
    }
    img
}

fn nice_len(x: f64) -> f64 {
    let e = x.log10().floor();
    let b = 10f64.powf(e);
    for m in [5.0, 2.0, 1.0] {
        if m * b <= x {
            return m * b;
        }
    }
    b
}

fn nice_ticks(lo: f64, hi: f64, n: usize) -> Vec<f64> {
    if hi <= lo {
        return vec![lo];
    }
    let raw = (hi - lo) / n as f64;
    let e = raw.log10().floor();
    let b = 10f64.powf(e);
    let step = [1.0, 2.0, 2.5, 5.0, 10.0].iter().map(|m| m * b).find(|s| *s >= raw).unwrap_or(10.0 * b);
    let mut v = (lo / step).ceil() * step;
    let mut out = Vec::new();
    while v <= hi + step * 1e-6 {
        out.push(if v.abs() < step * 1e-9 { 0.0 } else { v });
        v += step;
    }
    if (out.last().copied().unwrap_or(lo) - hi).abs() > step * 0.3 {
        out.push(hi);
    }
    out
}

#[inline]
fn key_depth(v: u64) -> f32 {
    let kb = (v >> 32) as u32;
    let bits = if kb & 0x8000_0000 != 0 { kb & 0x7fff_ffff } else { !kb };
    f32::from_bits(bits)
}
