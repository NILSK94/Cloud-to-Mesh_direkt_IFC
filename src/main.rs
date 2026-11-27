#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use eframe::egui;
use egui::{pos2, vec2, Color32, Pos2, Rect, RichText, Stroke};
use icc_core::analysis::*;
use icc_core::colormap::Colormap;
use icc_core::ifc::{self, IfcModel};
use icc_core::math::*;
use icc_core::pointcloud::{self, PointCloud};
use icc_core::render::*;
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1400.0, 880.0])
            .with_maximized(true)
            .with_title("IFC ↔ Point Cloud Deviation Analysis")
            .with_drag_and_drop(true),
        ..Default::default()
    };
    eframe::run_native("ifc_cloud_compare", options, Box::new(|_cc| Ok(Box::new(App::new()))))
}

type Edges = Arc<Vec<[[f32; 3]; 2]>>;
/// (cloud id, sorted ifc ids)
type PairKey = (u64, Vec<u64>);

enum Job {
    Ifc(u64, PathBuf, Result<IfcModel, String>),
    Cloud(u64, PathBuf, Result<PointCloud, String>),
    Model(Vec<u64>, u64, Arc<ModelMesh>, Edges),
    Compare(Vec<(PairKey, Arc<Comparison>, Arc<ModelMesh>, Edges, String)>, f64),
    Message(String),
    Done,
}

struct IfcEntry {
    id: u64,
    model: Arc<IfcModel>,
    enabled: bool,
}

struct CloudEntry {
    id: u64,
    cloud: Arc<PointCloud>,
    enabled: bool,
    offset: [f64; 3],
}

struct Pending {
    id: u64,
    name: String,
    is_ifc: bool,
}

struct ModelSlot {
    generation: u64,
    mesh: Option<Arc<ModelMesh>>,
    edges: Edges,
    pending_gen: Option<u64>,
}

struct ResultEntry {
    cmp: Arc<Comparison>,
    mesh: Arc<ModelMesh>,
    edges: Edges,
    sig: String,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Side {
    Cloud(u64),
    Ifc(u64),
}

#[derive(PartialEq, Clone, Copy)]
enum Tab {
    Files,
    Heatmap,
    Results,
    Log,
}

#[derive(PartialEq, Clone, Copy)]
enum Bg {
    White,
    Transparent,
    Black,
}

const PALETTE: [[u8; 3]; 8] = [
    [31, 119, 180],
    [255, 127, 14],
    [44, 160, 44],
    [214, 39, 40],
    [148, 103, 189],
    [140, 86, 75],
    [227, 119, 194],
    [23, 190, 207],
];

struct App {
    next_id: u64,
    ifcs: Vec<IfcEntry>,
    clouds: Vec<CloudEntry>,
    pending: Vec<Pending>,
    links: Vec<(u64, u64)>,
    merge_per_cloud: bool,
    link_drag: Option<Side>,
    link_click: Option<Side>,

    class_enabled: BTreeMap<String, bool>,
    apply_map_conversion: bool,
    crease_angle: f32,
    model_settings_gen: u64,
    models: HashMap<Vec<u64>, ModelSlot>,
    models_version: u64,

    crop: CropBox,
    crop_margin: f64,
    thresholds_str: String,
    unit: Unit,
    decimals: usize,

    results: HashMap<PairKey, ResultEntry>,
    results_gen: u64,
    selected: Option<PairKey>,

    tx: Sender<Job>,
    rx: Receiver<Job>,
    busy: usize,
    log: Vec<String>,

    view: View,
    style: Style,
    max_val: f64,
    bg: Bg,
    export_w: u32,
    export_h: u32,
    preview_points: usize,
    annotate_preview: bool,
    show_scale_bar: bool,
    tex: Option<egui::TextureHandle>,
    last_key: String,
    preview_plot_h: f32,
    tab: Tab,
    font: ab_glyph::FontArc,
    need_fit: bool,
    startup_files: Vec<PathBuf>,
}

fn build_model(models: &[Arc<IfcModel>], classes: &BTreeMap<String, bool>, use_map: bool, label: String, crease: f32) -> (ModelMesh, Vec<[[f32; 3]; 2]>) {
    let mut verts: Vec<V3> = Vec::new();
    let mut tris: Vec<[u32; 3]> = Vec::new();
    for m in models {
        let base = verts.len() as u32;
        match (use_map, m.map_conversion) {
            (true, Some(mc)) => verts.extend(m.vertices.iter().map(|p| mc.apply(*p))),
            _ => verts.extend(m.vertices.iter().copied()),
        }
        for el in &m.elements {
            if !classes.get(&el.class).copied().unwrap_or(true) {
                continue;
            }
            for t in &m.triangles[el.tri_start..el.tri_start + el.tri_count] {
                tris.push([t[0] + base, t[1] + base, t[2] + base]);
            }
        }
    }
    let mesh = ModelMesh::build(&verts, tris, label);
    let edges = feature_edges(&mesh, crease);
    (mesh, edges)
}

fn strip_ext(s: &str) -> String {
    s.rsplit_once('.').map(|(a, _)| a.to_string()).unwrap_or_else(|| s.to_string())
}

impl App {
    fn new() -> Self {
        let (tx, rx) = channel();
        let mut s = App {
            next_id: 1,
            ifcs: Vec::new(),
            clouds: Vec::new(),
            pending: Vec::new(),
            links: Vec::new(),
            merge_per_cloud: false,
            link_drag: None,
            link_click: None,
            class_enabled: BTreeMap::new(),
            apply_map_conversion: false,
            crease_angle: 30.0,
            model_settings_gen: 1,
            models: HashMap::new(),
            models_version: 0,
            crop: CropBox::default(),
            crop_margin: 0.5,
            thresholds_str: "5, 10, 20, 50, 100".into(),
            unit: Unit::Cm,
            decimals: 2,
            results: HashMap::new(),
            results_gen: 0,
            selected: None,
            tx,
            rx,
            busy: 0,
            log: Vec::new(),
            view: View { az: 0.0, el: 90.0, center: V3::default(), view_h: 10.0 },
            style: Style {
                colormap: Colormap::Turbo,
                signed: false,
                max_m: 0.1,
                classes: false,
                class_thresholds_m: vec![],
                beyond: Beyond::Clamp,
                point_radius: 1.5,
                gap_fill: 6.0,
                edge_width: 2.2,
                edge_color: [10, 10, 10],
                edge_mode: EdgeMode::Visible,
                halo: true,
                faces: true,
                face_color: [228, 228, 228],
                background: [255, 255, 255, 255],
                clip_model_to_crop: true,
                unit: Unit::Cm,
                raw_color: [90, 110, 160],
                point_colors: PointColors::Deviation,
            },
            max_val: 10.0,
            bg: Bg::White,
            export_w: 3000,
            export_h: 2000,
            preview_points: 2_500_000,
            annotate_preview: true,
            show_scale_bar: true,
            tex: None,
            last_key: String::new(),
            preview_plot_h: 600.0,
            tab: Tab::Files,
            font: load_font(),
            need_fit: true,
            startup_files: std::env::args().skip(1).map(PathBuf::from).collect(),
        };
        s.log("Ready. Add point clouds (left) and IFC files (right), then connect them.");
        s
    }

    fn log(&mut self, m: impl Into<String>) {
        self.log.push(m.into());
    }

    fn thresholds(&self) -> Vec<f64> {
        let mut v: Vec<f64> = self
            .thresholds_str
            .split(|c: char| c == ',' || c == ';' || c.is_whitespace())
            .filter_map(|s| s.trim().parse::<f64>().ok())
            .filter(|v| *v > 0.0)
            .collect();
        v.sort_by(|a, b| a.total_cmp(b));
        v.dedup();
        v
    }

    // ------------------------------------------------------------------ entities

    fn cloud(&self, id: u64) -> Option<&CloudEntry> {
        self.clouds.iter().find(|c| c.id == id)
    }
    fn ifc(&self, id: u64) -> Option<&IfcEntry> {
        self.ifcs.iter().find(|c| c.id == id)
    }

    fn ifc_names(&self, ids: &[u64]) -> String {
        let n: Vec<String> = ids.iter().filter_map(|i| self.ifc(*i)).map(|e| e.model.file_name.clone()).collect();
        if n.is_empty() { "-".into() } else { n.join(" + ") }
    }

    /// Comparison pairs derived from the links.
    fn pairs(&self) -> Vec<PairKey> {
        let mut out: Vec<PairKey> = Vec::new();
        for c in self.clouds.iter().filter(|c| c.enabled) {
            let mut ids: Vec<u64> = self
                .ifcs
                .iter()
                .filter(|i| i.enabled && self.links.contains(&(c.id, i.id)))
                .map(|i| i.id)
                .collect();
            if ids.is_empty() {
                continue;
            }
            if self.merge_per_cloud {
                ids.sort();
                out.push((c.id, ids));
            } else {
                for i in ids {
                    out.push((c.id, vec![i]));
                }
            }
        }
        out
    }

    fn pair_label(&self, k: &PairKey) -> String {
        format!("{}  ↔  {}", self.cloud(k.0).map(|c| c.cloud.file_name.as_str()).unwrap_or("?"), self.ifc_names(&k.1))
    }

    fn toggle_link(&mut self, c: u64, i: u64) {
        if let Some(p) = self.links.iter().position(|l| *l == (c, i)) {
            self.links.remove(p);
        } else {
            self.links.push((c, i));
        }
    }

    fn terrain_info(&self, ids: &[u64]) -> Option<bool> {
        let has = ids.iter().filter_map(|i| self.ifc(*i)).any(|e| ifc::TERRAIN_CLASSES.iter().any(|t| e.model.class_stats.contains_key(*t)));
        if !has {
            return None;
        }
        Some(ifc::TERRAIN_CLASSES.iter().any(|c| self.class_enabled.get(*c).copied().unwrap_or(false)))
    }

    fn has_terrain(&self) -> bool {
        ifc::TERRAIN_CLASSES.iter().any(|c| self.class_enabled.contains_key(*c))
    }
    fn terrain_enabled(&self) -> bool {
        ifc::TERRAIN_CLASSES.iter().any(|c| self.class_enabled.get(*c).copied().unwrap_or(false))
    }

    fn model_settings_changed(&mut self) {
        self.model_settings_gen += 1;
    }

    fn result_sig(&self, k: &PairKey) -> String {
        let off = self.cloud(k.0).map(|c| c.offset).unwrap_or_default();
        format!("{}|{}|{:?}|{:?}", self.model_settings_gen, self.apply_map_conversion, self.crop, off)
    }

    /// Returns the (possibly stale) model for a set of IFCs and triggers a rebuild if needed.
    fn ensure_model(&mut self, ids: &[u64]) -> Option<(Arc<ModelMesh>, Edges)> {
        let cur = self.model_settings_gen;
        let slot = self.models.entry(ids.to_vec()).or_insert(ModelSlot { generation: 0, mesh: None, edges: Arc::new(Vec::new()), pending_gen: None });
        let up_to_date = slot.generation == cur && slot.mesh.is_some();
        if !up_to_date && slot.pending_gen != Some(cur) {
            slot.pending_gen = Some(cur);
            let models: Vec<Arc<IfcModel>> = ids.iter().filter_map(|i| self.ifcs.iter().find(|e| e.id == *i)).map(|e| e.model.clone()).collect();
            let classes = self.class_enabled.clone();
            let use_map = self.apply_map_conversion;
            let label = self.ifc_names(ids);
            let crease = self.crease_angle;
            let tx = self.tx.clone();
            let key = ids.to_vec();
            self.busy += 1;
            std::thread::spawn(move || {
                let (m, e) = build_model(&models, &classes, use_map, label, crease);
                let _ = tx.send(Job::Model(key, cur, Arc::new(m), Arc::new(e)));
                let _ = tx.send(Job::Done);
            });
        }
        let slot = self.models.get(ids)?;
        slot.mesh.clone().map(|m| (m, slot.edges.clone()))
    }

    fn load_files(&mut self, paths: Vec<PathBuf>, ctx: &egui::Context) {
        for p in paths {
            let ext = p.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
            let is_ifc = ext == "ifc";
            if !is_ifc && !["las", "laz", "e57", "ply", "xyz", "txt", "csv", "pts", "asc"].contains(&ext.as_str()) {
                self.log(format!("Unknown file type ignored: {}", p.display()));
                continue;
            }
            let id = self.next_id;
            self.next_id += 1;
            let name = p.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
            self.pending.push(Pending { id, name, is_ifc });
            let tx = self.tx.clone();
            let ctx2 = ctx.clone();
            self.busy += 1;
            self.log(format!("Loading {} ...", p.display()));
            std::thread::spawn(move || {
                if is_ifc {
                    let r = ifc::load_ifc(&p);
                    let _ = tx.send(Job::Ifc(id, p, r));
                } else {
                    let r = pointcloud::load_point_cloud(&p);
                    let _ = tx.send(Job::Cloud(id, p, r));
                }
                let _ = tx.send(Job::Done);
                ctx2.request_repaint();
            });
        }
    }

    fn poll(&mut self) {
        while let Ok(j) = self.rx.try_recv() {
            match j {
                Job::Done => self.busy = self.busy.saturating_sub(1),
                Job::Message(m) => self.log(m),
                Job::Ifc(id, _, r) => {
                    self.pending.retain(|p| p.id != id);
                    match r {
                        Ok(m) => {
                            self.log(format!(
                                "IFC loaded: {} (schema {}, unit {} m, {} elements, {} triangles)",
                                m.file_name,
                                m.schema,
                                m.unit_scale,
                                m.elements.len(),
                                fmt_int(m.triangles.len())
                            ));
                            for w in &m.warnings {
                                self.log(format!("  warning: {w}"));
                            }
                            let mut new_class = false;
                            for c in m.class_stats.keys() {
                                if !self.class_enabled.contains_key(c) {
                                    self.class_enabled.insert(c.clone(), !ifc::DEFAULT_EXCLUDED.contains(&c.as_str()));
                                    new_class = true;
                                }
                            }
                            if new_class {
                                self.model_settings_changed();
                            }
                            self.ifcs.push(IfcEntry { id, model: Arc::new(m), enabled: true });
                            // auto-connect: if this is the only IFC, connect all unconnected clouds
                            if self.ifcs.len() == 1 {
                                let unlinked: Vec<u64> = self.clouds.iter().filter(|c| !self.links.iter().any(|l| l.0 == c.id)).map(|c| c.id).collect();
                                for c in unlinked {
                                    self.links.push((c, id));
                                }
                            }
                            self.need_fit = true;
                        }
                        Err(e) => self.log(format!("ERROR: {e}")),
                    }
                }
                Job::Cloud(id, _, r) => {
                    self.pending.retain(|p| p.id != id);
                    match r {
                        Ok(c) => {
                            self.log(format!(
                                "Point cloud loaded: {} ({} points, {}, X {:.2}..{:.2}, Y {:.2}..{:.2}, Z {:.2}..{:.2})",
                                c.file_name,
                                fmt_int(c.points.len()),
                                c.attributes_label(),
                                c.bbox.min.x,
                                c.bbox.max.x,
                                c.bbox.min.y,
                                c.bbox.max.y,
                                c.bbox.min.z,
                                c.bbox.max.z
                            ));
                            if !self.crop.enabled && self.clouds.is_empty() {
                                self.crop.min = [c.bbox.min.x, c.bbox.min.y, c.bbox.min.z];
                                self.crop.max = [c.bbox.max.x, c.bbox.max.y, c.bbox.max.z];
                            }
                            self.clouds.push(CloudEntry { id, cloud: Arc::new(c), enabled: true, offset: [0.0; 3] });
                            if self.ifcs.len() == 1 {
                                let i = self.ifcs[0].id;
                                self.links.push((id, i));
                            }
                            self.need_fit = true;
                        }
                        Err(e) => self.log(format!("ERROR: {e}")),
                    }
                }
                Job::Model(key, generation, m, e) => {
                    let slot = self.models.entry(key).or_insert(ModelSlot { generation: 0, mesh: None, edges: Arc::new(Vec::new()), pending_gen: None });
                    if generation >= slot.generation {
                        slot.generation = generation;
                        slot.mesh = Some(m);
                        slot.edges = e;
                        if slot.pending_gen == Some(generation) {
                            slot.pending_gen = None;
                        }
                        self.models_version += 1;
                    }
                }
                Job::Compare(r, secs) => {
                    let n = r.len();
                    for (k, cmp, mesh, edges, sig) in r {
                        self.results.insert(k, ResultEntry { cmp, mesh, edges, sig });
                    }
                    self.results_gen += 1;
                    self.log(format!("Deviation computation finished: {n} comparison(s) in {secs:.1} s."));
                    self.need_fit = true;
                    self.tab = Tab::Results;
                }
            }
        }
    }

    fn start_compare(&mut self) {
        let pairs = self.pairs();
        if pairs.is_empty() {
            self.log("No connections. Connect point clouds with IFC files in the 'Files' tab.");
            return;
        }
        let cur = self.model_settings_gen;
        let mut jobs = Vec::new();
        for k in &pairs {
            let Some(c) = self.cloud(k.0) else { continue };
            let cached = self.models.get(&k.1).filter(|s| s.generation == cur).and_then(|s| s.mesh.clone().map(|m| (m, s.edges.clone())));
            let models: Vec<Arc<IfcModel>> = k.1.iter().filter_map(|i| self.ifc(*i)).map(|e| e.model.clone()).collect();
            jobs.push((k.clone(), c.cloud.clone(), v3(c.offset[0], c.offset[1], c.offset[2]), models, cached, self.ifc_names(&k.1), self.result_sig(k)));
        }
        let crop = self.crop;
        let classes = self.class_enabled.clone();
        let use_map = self.apply_map_conversion;
        let crease = self.crease_angle;
        let tx = self.tx.clone();
        self.busy += 1;
        self.log(format!("Computing deviations for {} connection(s) ...", jobs.len()));
        std::thread::spawn(move || {
            let t0 = std::time::Instant::now();
            let mut out = Vec::new();
            for (key, cloud, offset, models, cached, label, sig) in jobs {
                let (mesh, edges) = match cached {
                    Some(x) => x,
                    None => {
                        let (m, e) = build_model(&models, &classes, use_map, label, crease);
                        let (m, e) = (Arc::new(m), Arc::new(e));
                        let _ = tx.send(Job::Model(key.1.clone(), cur, m.clone(), e.clone()));
                        (m, e)
                    }
                };
                if mesh.tris.is_empty() {
                    let _ = tx.send(Job::Message(format!("  {}: IFC model has no triangles with the current class selection – skipped", cloud.file_name)));
                    continue;
                }
                let r = compare(&cloud, &mesh, &crop, offset);
                let _ = tx.send(Job::Message(format!(
                    "  {} ↔ {}: {} of {} points used after cropping",
                    cloud.file_name,
                    mesh.label,
                    fmt_int(r.idx.len()),
                    fmt_int(cloud.points.len())
                )));
                out.push((key, Arc::new(r), mesh, edges, sig));
            }
            let _ = tx.send(Job::Compare(out, t0.elapsed().as_secs_f64()));
            let _ = tx.send(Job::Done);
        });
    }

    fn selected_pair(&mut self) -> Option<PairKey> {
        let pairs = self.pairs();
        if let Some(s) = &self.selected {
            if pairs.contains(s) {
                return Some(s.clone());
            }
        }
        self.selected = pairs.first().cloned();
        self.selected.clone()
    }

    fn scene_bbox(&self, k: &PairKey) -> Aabb {
        let mut b = Aabb::EMPTY;
        if let Some(c) = self.cloud(k.0) {
            let o = v3(c.offset[0], c.offset[1], c.offset[2]);
            let mut cb = Aabb { min: c.cloud.bbox.min + o, max: c.cloud.bbox.max + o };
            if self.crop.enabled {
                let mn = v3(
                    if self.crop.use_axis[0] { self.crop.min[0] } else { f64::NEG_INFINITY },
                    if self.crop.use_axis[1] { self.crop.min[1] } else { f64::NEG_INFINITY },
                    if self.crop.use_axis[2] { self.crop.min[2] } else { f64::NEG_INFINITY },
                );
                let mx = v3(
                    if self.crop.use_axis[0] { self.crop.max[0] } else { f64::INFINITY },
                    if self.crop.use_axis[1] { self.crop.max[1] } else { f64::INFINITY },
                    if self.crop.use_axis[2] { self.crop.max[2] } else { f64::INFINITY },
                );
                cb.min = cb.min.max(mn);
                cb.max = cb.max.min(mx);
            }
            if cb.is_valid() {
                b = cb;
            }
        }
        if !b.is_valid() {
            if let Some(s) = self.models.get(&k.1).and_then(|s| s.mesh.as_ref()) {
                b = s.bbox;
            }
        }
        b
    }

    fn effective_style(&self) -> Style {
        let mut s = self.style.clone();
        s.unit = self.unit;
        s.max_m = self.max_val * self.unit.to_m();
        s.class_thresholds_m = self.thresholds().iter().map(|t| t * self.unit.to_m()).collect();
        s.background = match self.bg {
            Bg::White => [255, 255, 255, 255],
            Bg::Transparent => [255, 255, 255, 0],
            Bg::Black => [0, 0, 0, 255],
        };
        s
    }

    fn annotation(&self, k: &PairKey, cmp: Option<&Comparison>, view: &View) -> Annotation {
        let cloud = self.cloud(k.0);
        let cloud_name = cloud.map(|c| c.cloud.file_name.clone()).unwrap_or_else(|| "-".into());
        let mut ifc_name = self.ifc_names(&k.1);
        match self.terrain_info(&k.1) {
            Some(true) => ifc_name.push_str(" (incl. terrain)"),
            Some(false) => ifc_name.push_str(" (terrain excluded)"),
            None => {}
        }
        let mut extra = Vec::new();
        if let Some(c) = cmp {
            let rows = stats(c, &[], self.unit);
            extra.push(format!("n = {} points", fmt_int(c.idx.len())));
            if let Some(r) = rows.first() {
                if !r.rmse.is_nan() {
                    extra.push(format!("RMSE (all points) = {:.prec$} {}", r.rmse, self.unit.label(), prec = self.decimals));
                }
            }
        }
        let color_note = match self.style.point_colors {
            PointColors::Rgb if cloud.map(|c| c.cloud.rgb.is_some()).unwrap_or(false) => Some("Point colours: original RGB".to_string()),
            PointColors::Intensity if cloud.map(|c| c.cloud.intensity.is_some()).unwrap_or(false) => Some("Point colours: intensity".to_string()),
            _ => None,
        };
        Annotation {
            cloud_name,
            ifc_name,
            view_name: view.name(),
            extra: extra.join("   ·   "),
            show_scale_bar: self.show_scale_bar,
            has_values: cmp.is_some(),
            color_note,
        }
    }

    fn file_stem(&self, k: &PairKey, view: &View) -> String {
        let cloud = self.cloud(k.0).map(|c| strip_ext(&c.cloud.file_name)).unwrap_or_default();
        let ifcn: Vec<String> = k.1.iter().filter_map(|i| self.ifc(*i)).map(|e| strip_ext(&e.model.file_name)).collect();
        let v = view.name().split(' ').next().unwrap_or("view").to_lowercase();
        let mode = match self.style.point_colors {
            PointColors::Deviation => "",
            PointColors::Rgb => "_rgb",
            PointColors::Intensity => "_intensity",
        };
        sanitize(&format!("{}_vs_{}_{}{}", cloud, ifcn.join("+"), v, mode))
    }

    /// Render a pair. Uses the computed result if available, otherwise the raw cloud + model.
    fn render_pair(&self, k: &PairKey, view: &View, w: u32, h: u32, max_points: usize, with_labels: bool) -> Option<image::RgbaImage> {
        let c = self.cloud(k.0)?;
        let res = self.results.get(k);
        let (mesh, edges) = match res {
            Some(r) => (Some(r.mesh.clone()), r.edges.clone()),
            None => match self.models.get(&k.1) {
                Some(s) => (s.mesh.clone(), s.edges.clone()),
                None => (None, Arc::new(Vec::new())),
            },
        };
        let cmp = res.map(|r| r.cmp.clone());
        let style = self.effective_style();
        let scene = Scene {
            cloud: Some(&c.cloud),
            cmp: cmp.as_deref(),
            offset: v3(c.offset[0], c.offset[1], c.offset[2]),
            crop: self.crop,
            model: mesh.as_deref(),
            edges: &edges,
        };
        let out = render(&scene, view, &style, w, h, max_points);
        Some(if with_labels {
            let ann = self.annotation(k, cmp.as_deref(), view);
            annotate(&out.image, &self.font, &ann, &style, view)
        } else {
            out.image
        })
    }

    // ============================================================== Files tab

    fn files_ui(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.horizontal(|ui| {
            if ui.button(RichText::new("➕ Add point clouds…").size(14.0)).on_hover_text("LAS, LAZ, E57, PLY, XYZ/TXT/CSV/PTS").clicked() {
                if let Some(files) = rfd::FileDialog::new()
                    .add_filter("Point clouds", &["las", "laz", "e57", "ply", "xyz", "txt", "csv", "pts", "asc", "LAS", "LAZ", "E57", "PLY", "XYZ", "TXT", "PTS"])
                    .pick_files()
                {
                    self.load_files(files, ctx);
                }
            }
            ui.separator();
            if ui.button("Connect all").on_hover_text("Connect every point cloud with every IFC").clicked() {
                let pairs: Vec<(u64, u64)> = self.clouds.iter().flat_map(|c| self.ifcs.iter().map(move |i| (c.id, i.id))).collect();
                for p in pairs {
                    if !self.links.contains(&p) {
                        self.links.push(p);
                    }
                }
            }
            if ui.button("Clear connections").clicked() {
                self.links.clear();
            }
            ui.checkbox(&mut self.merge_per_cloud, "Merge IFCs connected to the same cloud")
                .on_hover_text("On: all IFCs connected to a point cloud form ONE model (e.g. architecture + structure).\nOff: every connection is a separate comparison.");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button(RichText::new("➕ Add IFC…").size(14.0)).clicked() {
                    if let Some(files) = rfd::FileDialog::new().add_filter("IFC", &["ifc", "IFC"]).pick_files() {
                        self.load_files(files, ctx);
                    }
                }
            });
        });
        ui.label(
            RichText::new("Connect: drag from the ● of a point cloud to an IFC (or the other way round), or click two ● one after another. Click × on a line to remove it. Files can be dropped from the Explorer anywhere into the window.")
                .small()
                .weak(),
        );
        ui.separator();

        let mut actions: Vec<Box<dyn FnOnce(&mut App)>> = Vec::new();
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            let full = ui.available_rect_before_wrap();
            let w = full.width();
            let cw = (w * 0.36).clamp(230.0, 430.0);
            let top = full.min;
            let lrect = Rect::from_min_size(top, vec2(cw - 14.0, 1.0e6));
            let rrect = Rect::from_min_size(pos2(full.max.x - cw + 14.0, top.y), vec2(cw - 14.0, 1.0e6));

            let mut cloud_ports: Vec<(u64, Pos2, Rect)> = Vec::new();
            let mut ifc_ports: Vec<(u64, Pos2, Rect)> = Vec::new();

            // ---- left column: point clouds
            let mut lui = ui.new_child(egui::UiBuilder::new().max_rect(lrect).layout(egui::Layout::top_down(egui::Align::Min)));
            lui.label(RichText::new("☁  Point clouds").size(17.0).strong());
            lui.add_space(4.0);
            if self.clouds.is_empty() && !self.pending.iter().any(|p| !p.is_ifc) {
                drop_hint(&mut lui, "Drop LAS / LAZ / E57 / PLY / XYZ here");
            }
            for (ci, c) in self.clouds.iter_mut().enumerate() {
                let col = PALETTE[ci % PALETTE.len()];
                let id = c.id;
                let fr = egui::Frame::group(lui.style())
                    .inner_margin(egui::Margin::same(8))
                    .stroke(Stroke::new(2.0, Color32::from_rgb(col[0], col[1], col[2])))
                    .show(&mut lui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.checkbox(&mut c.enabled, "");
                            ui.label(RichText::new(&c.cloud.file_name).strong().size(14.0));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.small_button("✖").on_hover_text("Remove").clicked() {
                                    actions.push(Box::new(move |a: &mut App| {
                                        a.clouds.retain(|x| x.id != id);
                                        a.links.retain(|l| l.0 != id);
                                        a.results.retain(|k, _| k.0 != id);
                                    }));
                                }
                            });
                        });
                        let cl = &c.cloud;
                        ui.label(RichText::new(format!("{} points · {} · {:.1} MB", fmt_int(cl.points.len()), cl.attributes_label(), cl.file_size as f64 / 1e6)).small());
                        let s = cl.bbox.max - cl.bbox.min;
                        ui.label(RichText::new(format!("extent {:.2} × {:.2} × {:.2} m", s.x, s.y, s.z)).small().weak());
                        egui::CollapsingHeader::new(RichText::new(format!("offset [m]  ({:.3}, {:.3}, {:.3})", c.offset[0], c.offset[1], c.offset[2])).small())
                            .id_salt(("off", id))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    for (k, n) in ["X", "Y", "Z"].iter().enumerate() {
                                        ui.label(*n);
                                        ui.add(egui::DragValue::new(&mut c.offset[k]).speed(0.01).max_decimals(4));
                                    }
                                });
                                ui.horizontal(|ui| {
                                    if ui.small_button("Center on connected IFC (XY, min Z)").clicked() {
                                        actions.push(Box::new(move |a: &mut App| a.center_cloud_on_ifc(id)));
                                    }
                                    if ui.small_button("Reset").clicked() {
                                        c.offset = [0.0; 3];
                                    }
                                });
                            });
                    });
                let r = fr.response.rect;
                cloud_ports.push((id, pos2(r.right() + 9.0, r.center().y), r));
                lui.add_space(8.0);
            }
            for p in self.pending.iter().filter(|p| !p.is_ifc) {
                pending_card(&mut lui, &p.name);
            }
            let lh = lui.min_rect().height();

            // ---- right column: IFC
            let mut rui = ui.new_child(egui::UiBuilder::new().max_rect(rrect).layout(egui::Layout::top_down(egui::Align::Min)));
            rui.label(RichText::new("🏢  IFC models").size(17.0).strong());
            rui.add_space(4.0);
            if self.ifcs.is_empty() && !self.pending.iter().any(|p| p.is_ifc) {
                drop_hint(&mut rui, "Drop IFC files here");
            }
            let terrain_classes = ifc::TERRAIN_CLASSES;
            for e in self.ifcs.iter_mut() {
                let id = e.id;
                let fr = egui::Frame::group(rui.style())
                    .inner_margin(egui::Margin::same(8))
                    .stroke(Stroke::new(2.0, Color32::from_gray(110)))
                    .show(&mut rui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            if ui.checkbox(&mut e.enabled, "").changed() {
                                // nothing else needed, pairs are derived
                            }
                            ui.label(RichText::new(&e.model.file_name).strong().size(14.0));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.small_button("✖").on_hover_text("Remove").clicked() {
                                    actions.push(Box::new(move |a: &mut App| {
                                        a.ifcs.retain(|x| x.id != id);
                                        a.links.retain(|l| l.1 != id);
                                        a.results.retain(|k, _| !k.1.contains(&id));
                                        a.models.retain(|k, _| !k.contains(&id));
                                    }));
                                }
                            });
                        });
                        let m = &e.model;
                        ui.label(RichText::new(format!("{} · unit {} m · {} elements · {} triangles", m.schema, m.unit_scale, m.elements.len(), fmt_int(m.triangles.len()))).small());
                        let has_t = terrain_classes.iter().any(|t| m.class_stats.contains_key(*t));
                        let mut tags = Vec::new();
                        if has_t {
                            tags.push("contains terrain");
                        }
                        if m.map_conversion.is_some() {
                            tags.push("georeferenced");
                        }
                        if !tags.is_empty() {
                            ui.label(RichText::new(tags.join(" · ")).small().weak());
                        }
                        if !m.warnings.is_empty() {
                            egui::CollapsingHeader::new(RichText::new(format!("⚠ {} geometry warnings", m.warnings.len())).small())
                                .id_salt(("w", id))
                                .show(ui, |ui| {
                                    for w in &m.warnings {
                                        ui.label(RichText::new(w).small());
                                    }
                                });
                        }
                    });
                let r = fr.response.rect;
                ifc_ports.push((id, pos2(r.left() - 9.0, r.center().y), r));
                rui.add_space(8.0);
            }
            for p in self.pending.iter().filter(|p| p.is_ifc) {
                pending_card(&mut rui, &p.name);
            }
            let rh = rui.min_rect().height();
            ui.allocate_space(vec2(w, lh.max(rh) + 30.0));

            // ---- links
            let painter = ui.painter().clone();
            let pointer = ui.input(|i| i.pointer.interact_pos());
            let released = ui.input(|i| i.pointer.primary_released());
            let unit = self.unit;
            let dec = self.decimals;
            for (li, &(cid, iid)) in self.links.iter().enumerate() {
                let (Some(cp), Some(ip)) = (cloud_ports.iter().find(|p| p.0 == cid), ifc_ports.iter().find(|p| p.0 == iid)) else { continue };
                let ci = self.clouds.iter().position(|c| c.id == cid).unwrap_or(0);
                let col = PALETTE[ci % PALETTE.len()];
                let active = self.clouds[ci].enabled && self.ifcs.iter().any(|i| i.id == iid && i.enabled);
                let color = if active { Color32::from_rgb(col[0], col[1], col[2]) } else { Color32::from_gray(170) };
                let (a, b) = (cp.1, ip.1);
                let dx = ((b.x - a.x) * 0.45).max(40.0);
                let pts = [a, pos2(a.x + dx, a.y), pos2(b.x - dx, b.y), b];
                painter.add(egui::epaint::CubicBezierShape::from_points_stroke(pts, false, Color32::TRANSPARENT, Stroke::new(3.0, color)));
                // midpoint (t = 0.5)
                let mid = pos2((pts[0].x + 3.0 * pts[1].x + 3.0 * pts[2].x + pts[3].x) / 8.0, (pts[0].y + 3.0 * pts[1].y + 3.0 * pts[2].y + pts[3].y) / 8.0);
                let xr = Rect::from_center_size(mid, vec2(18.0, 18.0));
                let resp = ui.interact(xr, egui::Id::unique(("linkx", li, cid, iid)), egui::Sense::click());
                painter.circle_filled(mid, 9.0, if resp.hovered() { Color32::from_rgb(220, 60, 60) } else { Color32::WHITE });
                painter.circle_stroke(mid, 9.0, Stroke::new(1.5, color));
                painter.text(mid, egui::Align2::CENTER_CENTER, "×", egui::FontId::proportional(14.0), if resp.hovered() { Color32::WHITE } else { color });
                if resp.on_hover_text("Remove connection").clicked() {
                    actions.push(Box::new(move |a: &mut App| a.links.retain(|l| *l != (cid, iid))));
                }
                // result label
                let key: PairKey = if self.merge_per_cloud {
                    let mut ids: Vec<u64> = self.links.iter().filter(|l| l.0 == cid).map(|l| l.1).collect();
                    ids.sort();
                    (cid, ids)
                } else {
                    (cid, vec![iid])
                };
                if let Some(r) = self.results.get(&key) {
                    let rows = stats(&r.cmp, &[], unit);
                    let stale = r.sig != self.result_sig(&key);
                    let txt = format!("RMSE {:.dec$} {}{}", rows[0].rmse, unit.label(), if stale { " (outdated)" } else { "" });
                    painter.text(mid + vec2(0.0, -16.0), egui::Align2::CENTER_BOTTOM, txt, egui::FontId::proportional(12.5), if stale { Color32::from_rgb(200, 120, 0) } else { ui.visuals().text_color() });
                }
            }

            // ---- ports & interaction
            let mut hit: Option<Side> = None;
            for (side_is_cloud, ports) in [(true, &cloud_ports), (false, &ifc_ports)] {
                for &(id, p, card) in ports.iter() {
                    let side = if side_is_cloud { Side::Cloud(id) } else { Side::Ifc(id) };
                    let resp = ui.interact(Rect::from_center_size(p, vec2(22.0, 22.0)), egui::Id::unique(("port", side_is_cloud, id)), egui::Sense::click_and_drag());
                    let selected = self.link_click == Some(side) || self.link_drag == Some(side);
                    let fill = if selected { Color32::from_rgb(255, 170, 0) } else if resp.hovered() { Color32::from_rgb(90, 160, 255) } else { Color32::from_gray(90) };
                    painter.circle_filled(p, 8.0, fill);
                    painter.circle_stroke(p, 8.0, Stroke::new(2.0, Color32::WHITE));
                    if resp.drag_started() {
                        self.link_drag = Some(side);
                        self.link_click = None;
                    }
                    if resp.clicked() {
                        match (self.link_click, side) {
                            (Some(Side::Cloud(c)), Side::Ifc(i)) | (Some(Side::Ifc(i)), Side::Cloud(c)) => {
                                actions.push(Box::new(move |a: &mut App| a.toggle_link(c, i)));
                                self.link_click = None;
                            }
                            _ => self.link_click = Some(side),
                        }
                    }
                    if let Some(pp) = pointer {
                        if card.expand(6.0).contains(pp) || Rect::from_center_size(p, vec2(24.0, 24.0)).contains(pp) {
                            hit = Some(side);
                        }
                    }
                }
            }
            if let Some(from) = self.link_drag {
                let start = match from {
                    Side::Cloud(id) => cloud_ports.iter().find(|p| p.0 == id).map(|p| p.1),
                    Side::Ifc(id) => ifc_ports.iter().find(|p| p.0 == id).map(|p| p.1),
                };
                if let (Some(s), Some(pp)) = (start, pointer) {
                    let valid = matches!((from, hit), (Side::Cloud(_), Some(Side::Ifc(_))) | (Side::Ifc(_), Some(Side::Cloud(_))));
                    let color = if valid { Color32::from_rgb(40, 170, 60) } else { Color32::from_rgb(255, 170, 0) };
                    let dx = ((pp.x - s.x) * 0.45).abs().max(30.0) * if matches!(from, Side::Cloud(_)) { 1.0 } else { -1.0 };
                    let pts = [s, pos2(s.x + dx, s.y), pos2(pp.x - dx, pp.y), pp];
                    painter.add(egui::epaint::CubicBezierShape::from_points_stroke(pts, false, Color32::TRANSPARENT, Stroke::new(3.0, color)));
                }
                if released {
                    match (from, hit) {
                        (Side::Cloud(c), Some(Side::Ifc(i))) | (Side::Ifc(i), Some(Side::Cloud(c))) => {
                            actions.push(Box::new(move |a: &mut App| {
                                if !a.links.contains(&(c, i)) {
                                    a.links.push((c, i));
                                }
                            }));
                        }
                        _ => {}
                    }
                    self.link_drag = None;
                }
                ctx.request_repaint();
            }
        });
        for a in actions {
            a(self);
        }

        // pairs overview
        let pairs = self.pairs();
        if !pairs.is_empty() {
            ui.separator();
            ui.label(RichText::new(format!("{} comparison(s) will be computed", pairs.len())).strong());
        }
    }

    fn center_cloud_on_ifc(&mut self, cid: u64) {
        let ids: Vec<u64> = self.links.iter().filter(|l| l.0 == cid).map(|l| l.1).collect();
        if ids.is_empty() {
            self.log("Cloud is not connected to an IFC.");
            return;
        }
        let mut ids = ids;
        ids.sort();
        let Some((m, _)) = self.ensure_model(&ids) else {
            self.log("IFC model is still being prepared – try again in a moment.");
            return;
        };
        if let Some(c) = self.clouds.iter_mut().find(|c| c.id == cid) {
            let cc = c.cloud.bbox.center();
            let mc = m.bbox.center();
            c.offset = [mc.x - cc.x, mc.y - cc.y, m.bbox.min.z - c.cloud.bbox.min.z];
            self.need_fit = true;
        }
    }

    // ============================================================== left panel

    fn left_ui(&mut self, ui: &mut egui::Ui) {
        ui.heading("IFC options");
        let mut changed = false;
        if self.has_terrain() {
            let mut t = self.terrain_enabled();
            if ui.checkbox(&mut t, RichText::new("Include terrain (IfcSite / IfcGeographicElement)").strong()).changed() {
                for c in ifc::TERRAIN_CLASSES {
                    if let Some(v) = self.class_enabled.get_mut(*c) {
                        *v = t;
                    }
                }
                changed = true;
            }
        }
        if self.ifcs.iter().any(|e| e.model.map_conversion.is_some()) {
            changed |= ui
                .checkbox(&mut self.apply_map_conversion, "Apply IfcMapConversion (georeference)")
                .on_hover_text("Transforms the IFC geometry to map coordinates (Eastings/Northings/Height).")
                .changed();
        }
        if !self.class_enabled.is_empty() {
            egui::CollapsingHeader::new("IFC classes to include").default_open(false).show(ui, |ui| {
                ui.horizontal(|ui| {
                    if ui.small_button("All").clicked() {
                        self.class_enabled.values_mut().for_each(|v| *v = true);
                        changed = true;
                    }
                    if ui.small_button("None").clicked() {
                        self.class_enabled.values_mut().for_each(|v| *v = false);
                        changed = true;
                    }
                    if ui.small_button("Defaults").clicked() {
                        for (k, v) in self.class_enabled.iter_mut() {
                            *v = !ifc::DEFAULT_EXCLUDED.contains(&k.as_str());
                        }
                        changed = true;
                    }
                });
                let mut counts: BTreeMap<String, (usize, usize)> = BTreeMap::new();
                for e in &self.ifcs {
                    for (k, v) in &e.model.class_stats {
                        let c = counts.entry(k.clone()).or_default();
                        c.0 += v.0;
                        c.1 += v.1;
                    }
                }
                for (k, v) in self.class_enabled.iter_mut() {
                    let (n, t) = counts.get(k).copied().unwrap_or((0, 0));
                    changed |= ui.checkbox(v, format!("{k}  ({n} el., {} tri.)", fmt_int(t))).changed();
                }
            });
        } else {
            ui.label(RichText::new("Load an IFC file to see its classes.").small().weak());
        }
        ui.horizontal(|ui| {
            ui.label("Edge crease angle");
            changed |= ui.add(egui::DragValue::new(&mut self.crease_angle).range(1.0..=89.0).suffix("°")).changed();
        });
        if changed {
            self.model_settings_changed();
        }

        ui.separator();
        ui.heading("Crop point clouds");
        ui.checkbox(&mut self.crop.enabled, "Enable crop box (world coordinates, m)");
        ui.add_enabled_ui(self.crop.enabled, |ui| {
            egui::Grid::new("crop").num_columns(3).show(ui, |ui| {
                for (k, n) in ["X", "Y", "Z"].iter().enumerate() {
                    ui.checkbox(&mut self.crop.use_axis[k], *n);
                    ui.add(egui::DragValue::new(&mut self.crop.min[k]).speed(0.05).max_decimals(3).prefix("min "));
                    ui.add(egui::DragValue::new(&mut self.crop.max[k]).speed(0.05).max_decimals(3).prefix("max "));
                    ui.end_row();
                }
            });
            ui.horizontal(|ui| {
                if ui.button("= IFC bounds").on_hover_text("Bounds of the IFC model of the selected connection").clicked() {
                    if let Some(k) = self.selected_pair() {
                        if let Some((m, _)) = self.ensure_model(&k.1) {
                            let mg = self.crop_margin;
                            self.crop.min = [m.bbox.min.x - mg, m.bbox.min.y - mg, m.bbox.min.z - mg];
                            self.crop.max = [m.bbox.max.x + mg, m.bbox.max.y + mg, m.bbox.max.z + mg];
                            self.need_fit = true;
                        }
                    }
                }
                ui.label("margin");
                ui.add(egui::DragValue::new(&mut self.crop_margin).speed(0.05).suffix(" m").range(0.0..=1000.0));
            });
            ui.horizontal(|ui| {
                if ui.button("= cloud bounds").clicked() {
                    if let Some(k) = self.selected_pair() {
                        if let Some(c) = self.cloud(k.0) {
                            let o = c.offset;
                            let b = c.cloud.bbox;
                            self.crop.min = [b.min.x + o[0], b.min.y + o[1], b.min.z + o[2]];
                            self.crop.max = [b.max.x + o[0], b.max.y + o[1], b.max.z + o[2]];
                        }
                    }
                }
                if ui.button("Fit view").clicked() {
                    self.need_fit = true;
                }
            });
            ui.checkbox(&mut self.style.clip_model_to_crop, "Also clip IFC display to crop box");
        });

        ui.separator();
        ui.heading("Analysis");
        ui.horizontal(|ui| {
            ui.label("Unit");
            for u in [Unit::Mm, Unit::Cm, Unit::M] {
                ui.selectable_value(&mut self.unit, u, u.label());
            }
        });
        ui.horizontal(|ui| {
            ui.label("Thresholds d <");
            ui.add(egui::TextEdit::singleline(&mut self.thresholds_str).desired_width(130.0));
            ui.label(self.unit.label());
        });
        if ui.small_button("Reset thresholds to 5, 10, 20, 50, 100").clicked() {
            self.thresholds_str = "5, 10, 20, 50, 100".into();
        }
        ui.horizontal(|ui| {
            ui.label("Decimals");
            ui.add(egui::DragValue::new(&mut self.decimals).range(0..=6));
        });
        ui.add_space(6.0);
        let n = self.pairs().len();
        let ready = n > 0 && self.busy == 0;
        if ui
            .add_enabled(ready, egui::Button::new(RichText::new(format!("▶  Compute deviations ({n})")).strong().size(16.0)).min_size(egui::vec2(230.0, 34.0)))
            .clicked()
        {
            self.start_compare();
        }
        if n == 0 {
            ui.label(RichText::new("Connect point clouds with IFC files in the Files tab.").small().weak());
        }
        let stale = self.results.iter().any(|(k, r)| r.sig != self.result_sig(k));
        if stale {
            ui.colored_label(Color32::from_rgb(200, 120, 0), "Settings changed – recompute to update results.");
        }
    }

    // ============================================================== right panel

    fn right_ui(&mut self, ui: &mut egui::Ui) {
        ui.heading("Heatmap");
        let pairs = self.pairs();
        let sel = self.selected_pair();
        if !pairs.is_empty() {
            egui::ComboBox::from_id_salt("pairsel")
                .width(260.0)
                .selected_text(sel.as_ref().map(|k| self.pair_label(k)).unwrap_or_default())
                .show_ui(ui, |ui| {
                    for k in &pairs {
                        let lbl = format!("{}{}", self.pair_label(k), if self.results.contains_key(k) { "  ✔" } else { "" });
                        if ui.selectable_label(sel.as_ref() == Some(k), lbl).clicked() {
                            self.selected = Some(k.clone());
                            self.need_fit = true;
                        }
                    }
                });
        }
        ui.label("View");
        ui.horizontal_wrapped(|ui| {
            let presets = [("Top", 0.0, 90.0), ("Front", 0.0, 0.0), ("Back", 180.0, 0.0), ("Left", 270.0, 0.0), ("Right", 90.0, 0.0), ("Iso", 35.0, 30.0)];
            for (n, az, el) in presets {
                if ui.button(n).clicked() {
                    self.view.az = az;
                    self.view.el = el;
                    self.need_fit = true;
                }
            }
            if ui.button("Fit").clicked() {
                self.need_fit = true;
            }
        });
        ui.horizontal(|ui| {
            ui.label("Az");
            ui.add(egui::DragValue::new(&mut self.view.az).speed(1.0).suffix("°"));
            ui.label("El");
            ui.add(egui::DragValue::new(&mut self.view.el).speed(1.0).range(-90.0..=90.0).suffix("°"));
        });
        ui.label(RichText::new("Drag: rotate · Shift/right drag: pan · Wheel: zoom · Double-click: fit").small().weak());

        ui.separator();
        ui.label(RichText::new("Point colours").strong());
        let (has_rgb, has_int) = sel
            .as_ref()
            .and_then(|k| self.cloud(k.0))
            .map(|c| (c.cloud.rgb.is_some(), c.cloud.intensity.is_some()))
            .unwrap_or((false, false));
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.style.point_colors, PointColors::Deviation, "Deviation");
            ui.add_enabled_ui(has_rgb, |ui| {
                ui.selectable_value(&mut self.style.point_colors, PointColors::Rgb, "Original RGB")
                    .on_disabled_hover_text("This point cloud has no colour information");
            });
            ui.add_enabled_ui(has_int, |ui| {
                ui.selectable_value(&mut self.style.point_colors, PointColors::Intensity, "Intensity")
                    .on_disabled_hover_text("This point cloud has no intensity");
            });
        });
        ui.add_enabled_ui(self.style.point_colors == PointColors::Deviation, |ui| {
            egui::ComboBox::from_label("Colormap").selected_text(self.style.colormap.name()).show_ui(ui, |ui| {
                for c in Colormap::ALL {
                    ui.selectable_value(&mut self.style.colormap, c, c.name());
                }
            });
            ui.horizontal(|ui| {
                ui.label("Max value");
                ui.add(egui::DragValue::new(&mut self.max_val).speed(0.1).range(0.0001..=1e6));
                ui.label(self.unit.label());
            });
            ui.checkbox(&mut self.style.classes, "Discrete classes (from thresholds)");
            if ui
                .checkbox(&mut self.style.signed, "Signed distances (experimental)")
                .on_hover_text("Sign relative to the IFC face normals; requires consistently oriented geometry.")
                .changed()
                && self.style.signed
            {
                self.style.colormap = Colormap::BlueWhiteRed;
            }
        });
        egui::ComboBox::from_label("Points with d ≥ max")
            .selected_text(match self.style.beyond {
                Beyond::Clamp => "max colour",
                Beyond::Gray => "gray",
                Beyond::Hide => "hidden",
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut self.style.beyond, Beyond::Clamp, "max colour");
                ui.selectable_value(&mut self.style.beyond, Beyond::Gray, "gray");
                ui.selectable_value(&mut self.style.beyond, Beyond::Hide, "hidden");
            });

        ui.separator();
        ui.label(RichText::new("Density").strong());
        ui.add(egui::Slider::new(&mut self.style.point_radius, 0.0..=8.0).text("point radius"));
        ui.add(egui::Slider::new(&mut self.style.gap_fill, 0.0..=40.0).text("gap filling"));
        ui.label(RichText::new("(px at 1000 px image height – scaled for exports)").small().weak());

        ui.separator();
        ui.label(RichText::new("IFC overlay").strong());
        egui::ComboBox::from_label("Edges")
            .selected_text(match self.style.edge_mode {
                EdgeMode::Visible => "visible edges",
                EdgeMode::All => "all edges (x-ray)",
                EdgeMode::Off => "off",
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut self.style.edge_mode, EdgeMode::Visible, "visible edges");
                ui.selectable_value(&mut self.style.edge_mode, EdgeMode::All, "all edges (x-ray)");
                ui.selectable_value(&mut self.style.edge_mode, EdgeMode::Off, "off");
            });
        ui.add(egui::Slider::new(&mut self.style.edge_width, 0.5..=10.0).text("edge width"));
        ui.horizontal(|ui| {
            ui.label("edge colour");
            ui.color_edit_button_srgb(&mut self.style.edge_color);
            ui.checkbox(&mut self.style.halo, "white halo");
        });
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.style.faces, "surfaces");
            ui.color_edit_button_srgb(&mut self.style.face_color);
        });

        ui.separator();
        ui.label(RichText::new("Output").strong());
        ui.horizontal(|ui| {
            ui.label("Background");
            ui.selectable_value(&mut self.bg, Bg::White, "white");
            ui.selectable_value(&mut self.bg, Bg::Transparent, "transparent");
            ui.selectable_value(&mut self.bg, Bg::Black, "black");
        });
        ui.horizontal(|ui| {
            ui.label("Export size");
            ui.add(egui::DragValue::new(&mut self.export_w).range(200..=16000));
            ui.label("×");
            ui.add(egui::DragValue::new(&mut self.export_h).range(200..=16000));
            ui.label("px");
        });
        ui.checkbox(&mut self.annotate_preview, "Preview with labels");
        ui.checkbox(&mut self.show_scale_bar, "Scale bar");
        ui.horizontal(|ui| {
            ui.label("Preview points");
            ui.add(egui::DragValue::new(&mut self.preview_points).speed(10000).range(10000..=100_000_000));
        });
        ui.add_space(6.0);
        ui.add_enabled_ui(sel.is_some() && self.busy == 0, |ui| {
            if ui.button("💾 Export PNG – labelled").clicked() {
                self.export(true, false);
            }
            if ui.button("💾 Export PNG – clean (no text)").clicked() {
                self.export(false, true);
            }
            if ui.button("💾 Export PNG – both").clicked() {
                self.export(true, true);
            }
            if ui.button("📁 Batch: all connections × 6 views…").on_hover_text("Exports labelled + clean PNGs for Top/Front/Back/Left/Right/Iso into a folder").clicked() {
                self.batch_export();
            }
        });
    }

    fn export(&mut self, labelled: bool, clean: bool) {
        let Some(k) = self.selected_pair() else { return };
        let stem = self.file_stem(&k, &self.view);
        let Some(path) = rfd::FileDialog::new().add_filter("PNG", &["png"]).set_file_name(format!("{stem}.png")).save_file() else {
            return;
        };
        let base = path.with_extension("");
        let view = self.view;
        let mut msgs = Vec::new();
        if labelled {
            if let Some(img) = self.render_pair(&k, &view, self.export_w, self.export_h, usize::MAX, true) {
                let p = if clean { PathBuf::from(format!("{}_labelled.png", base.display())) } else { path.clone() };
                msgs.push(save_png(&img, &p));
            }
        }
        if clean {
            if let Some(img) = self.render_pair(&k, &view, self.export_w, self.export_h, usize::MAX, false) {
                let p = if labelled { PathBuf::from(format!("{}_clean.png", base.display())) } else { path.clone() };
                msgs.push(save_png(&img, &p));
            }
        }
        for m in msgs {
            self.log(m);
        }
    }

    fn batch_export(&mut self) {
        let Some(dir) = rfd::FileDialog::new().pick_folder() else { return };
        let presets = [(0.0, 90.0), (0.0, 0.0), (180.0, 0.0), (270.0, 0.0), (90.0, 0.0), (35.0, 30.0)];
        let aspect = self.export_w as f64 / self.export_h as f64;
        let mut n = 0;
        for k in self.pairs() {
            if self.results.get(&k).is_none() && self.ensure_model(&k.1).is_none() {
                self.log(format!("Skipped {} (model not ready)", self.pair_label(&k)));
                continue;
            }
            for (az, el) in presets {
                let mut view = View { az, el, ..self.view };
                let bb = self.scene_bbox(&k);
                fit_view(&mut view, &bb, aspect);
                let stem = self.file_stem(&k, &view);
                for (lab, suffix) in [(true, "labelled"), (false, "clean")] {
                    if let Some(img) = self.render_pair(&k, &view, self.export_w, self.export_h, usize::MAX, lab) {
                        let m = save_png(&img, &dir.join(format!("{stem}_{suffix}.png")));
                        self.log(m);
                        n += 1;
                    }
                }
            }
        }
        self.log(format!("Batch export finished: {n} images in {}", dir.display()));
    }

    // ============================================================== results tab

    fn results_ui(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let pairs: Vec<PairKey> = self.pairs().into_iter().filter(|k| self.results.contains_key(k)).collect();
        if pairs.is_empty() {
            ui.label("No results yet. Connect files in the Files tab and press “Compute deviations”.");
            return;
        }
        let th = self.thresholds();
        let unit = self.unit;
        let dec = self.decimals;
        let (mut all_plain, mut all_tsv, mut all_md, mut all_tex, mut all_csv) = (String::new(), String::new(), String::new(), String::new(), String::new());
        let mut copy_req: Option<String> = None;
        let mut msg: Option<String> = None;
        let mut show_hm: Option<PairKey> = None;
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            for (ri, k) in pairs.iter().enumerate() {
                let r = &self.results[k];
                let rows = stats(&r.cmp, &th, unit);
                let mut ifc_lbl = self.ifc_names(&k.1);
                match self.terrain_info(&k.1) {
                    Some(true) => ifc_lbl.push_str(" (incl. terrain)"),
                    Some(false) => ifc_lbl.push_str(" (terrain excluded)"),
                    None => {}
                }
                let title = format!("Point cloud: {}  |  IFC: {}", r.cmp.cloud_name, ifc_lbl);
                let plain = format_table(&title, &rows, unit, dec, TableFormat::Plain);
                let tsv = format_table(&title, &rows, unit, dec, TableFormat::Tsv);
                let md = format_table(&title, &rows, unit, dec, TableFormat::Markdown);
                let tex = format_table(&title, &rows, unit, dec, TableFormat::Latex);
                for (acc, s) in [(&mut all_plain, &plain), (&mut all_tsv, &tsv), (&mut all_md, &md), (&mut all_tex, &tex)] {
                    acc.push_str(s);
                    acc.push('\n');
                }
                all_csv.push_str(&format_table(&title, &rows, unit, dec, TableFormat::Csv));
                all_csv.push('\n');

                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new(&title).strong().size(15.0));
                    if r.sig != self.result_sig(k) {
                        ui.colored_label(Color32::from_rgb(200, 120, 0), "outdated – recompute");
                    }
                });
                ui.label(RichText::new(format!("{} of {} points used (after cropping)", fmt_int(r.cmp.idx.len()), fmt_int(r.cmp.total_points))).small().weak());
                egui::Grid::new(("tbl", ri)).striped(true).num_columns(8).spacing([18.0, 4.0]).show(ui, |ui| {
                    for h in headers_with_unit(unit) {
                        ui.label(RichText::new(h).strong());
                    }
                    ui.end_row();
                    for row in &rows {
                        for (i, s) in row_cells(row, dec).iter().enumerate() {
                            if i == 0 {
                                ui.label(s);
                            } else {
                                ui.allocate_ui_with_layout(vec2(86.0, 18.0), egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    ui.label(RichText::new(s).monospace());
                                });
                            }
                        }
                        ui.end_row();
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    if ui.button("📋 Copy text").clicked() {
                        copy_req = Some(plain.clone());
                    }
                    if ui.button("📋 Copy for Excel (TSV)").clicked() {
                        copy_req = Some(tsv.clone());
                    }
                    if ui.button("📋 Copy Markdown").clicked() {
                        copy_req = Some(md.clone());
                    }
                    if ui.button("📋 Copy LaTeX").clicked() {
                        copy_req = Some(tex.clone());
                    }
                    if ui.button("🗺 Show heatmap").clicked() {
                        show_hm = Some(k.clone());
                    }
                    if ui
                        .button("💾 Export PLY with distances…")
                        .on_hover_text("Cropped points with original colours/intensity and scalar field 'scalar_distance' [m] (e.g. for CloudCompare)")
                        .clicked()
                    {
                        if let Some(c) = self.cloud(k.0) {
                            let stem = sanitize(&format!("{}_vs_{}", strip_ext(&r.cmp.cloud_name), k.1.iter().filter_map(|i| self.ifc(*i)).map(|e| strip_ext(&e.model.file_name)).collect::<Vec<_>>().join("+")));
                            if let Some(p) = rfd::FileDialog::new().add_filter("PLY", &["ply"]).set_file_name(format!("{stem}_distances.ply")).save_file() {
                                let d: Vec<f32> = if self.style.signed { r.cmp.dist.iter().zip(&r.cmp.sign).map(|(d, s)| d * *s as f32).collect() } else { r.cmp.dist.clone() };
                                msg = Some(match pointcloud::write_ply_with_distances(&p, &c.cloud, &r.cmp.idx, &d) {
                                    Ok(_) => format!("Saved {}", p.display()),
                                    Err(e) => format!("ERROR: {e}"),
                                });
                            }
                        }
                    }
                });
                egui::CollapsingHeader::new("Plain text (select & copy)").id_salt(("pt", ri)).show(ui, |ui| {
                    let mut t = plain.clone();
                    ui.add(egui::TextEdit::multiline(&mut t).font(egui::TextStyle::Monospace).desired_width(f32::INFINITY));
                });
                ui.separator();
            }
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("All tables:").strong());
                if ui.button("📋 Copy all (text)").clicked() {
                    copy_req = Some(all_plain.clone());
                }
                if ui.button("📋 Copy all (TSV)").clicked() {
                    copy_req = Some(all_tsv.clone());
                }
                if ui.button("📋 Copy all (Markdown)").clicked() {
                    copy_req = Some(all_md.clone());
                }
                if ui.button("📋 Copy all (LaTeX)").clicked() {
                    copy_req = Some(all_tex.clone());
                }
                if ui.button("💾 Save CSV…").clicked() {
                    if let Some(p) = rfd::FileDialog::new().add_filter("CSV", &["csv"]).set_file_name("deviation_results.csv").save_file() {
                        msg = Some(match std::fs::write(&p, &all_csv) {
                            Ok(_) => format!("Saved {}", p.display()),
                            Err(e) => format!("ERROR: {e}"),
                        });
                    }
                }
                if ui.button("💾 Save TXT…").clicked() {
                    if let Some(p) = rfd::FileDialog::new().add_filter("Text", &["txt"]).set_file_name("deviation_results.txt").save_file() {
                        msg = Some(match std::fs::write(&p, &all_plain) {
                            Ok(_) => format!("Saved {}", p.display()),
                            Err(e) => format!("ERROR: {e}"),
                        });
                    }
                }
            });
        });
        if let Some(m) = msg {
            self.log(m);
        }
        if let Some(k) = show_hm {
            self.selected = Some(k);
            self.need_fit = true;
            self.tab = Tab::Heatmap;
        }
        if let Some(t) = copy_req {
            ctx.copy_text(t);
            self.log("Table copied to clipboard.");
        }
    }

    // ============================================================== heatmap tab

    fn heatmap_ui(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let Some(k) = self.selected_pair() else {
            ui.add_space(40.0);
            ui.vertical_centered(|ui| ui.label(RichText::new("Connect a point cloud with an IFC model in the Files tab.").size(16.0)));
            return;
        };
        if !self.results.contains_key(&k) {
            self.ensure_model(&k.1);
        }
        let avail = ui.available_size();
        if avail.x < 50.0 || avail.y < 50.0 {
            return;
        }
        let aspect = self.export_w as f32 / self.export_h as f32;
        let lab = self.annotate_preview;
        let extra_w = |h: f32| if lab { (h / 38.0).max(11.0) * (11.0 + 1.6) } else { 0.0 };
        let (mut pw, mut ph) = (avail.x, avail.x / aspect);
        if ph * (1.0 + if lab { 5.0 / 38.0 } else { 0.0 }) > avail.y {
            ph = avail.y / (1.0 + if lab { 5.0 / 38.0 } else { 0.0 });
            pw = ph * aspect;
        }
        if pw + extra_w(ph) > avail.x {
            pw = (avail.x - extra_w(ph)).max(50.0);
            ph = pw / aspect;
        }
        let (w, h) = (pw.max(50.0) as u32, ph.max(50.0) as u32);
        let ppp = ctx.pixels_per_point();
        let (rw, rh) = ((w as f32 * ppp) as u32, (h as f32 * ppp) as u32);
        self.preview_plot_h = h as f32;

        if self.need_fit {
            let bb = self.scene_bbox(&k);
            if bb.is_valid() {
                fit_view(&mut self.view, &bb, aspect as f64);
                self.need_fit = false;
            }
        }
        let off = self.cloud(k.0).map(|c| c.offset).unwrap_or_default();
        let key = format!(
            "{:?}|{:?}|{}|{}|{}|{:?}|{}|{:?}|{:?}|{}|{}|{}|{}|{}",
            self.view,
            self.effective_style(),
            rw,
            rh,
            self.results_gen,
            k,
            self.models_version,
            self.crop,
            off,
            self.annotate_preview,
            self.bg as u8,
            self.preview_points,
            self.show_scale_bar,
            self.decimals,
        ) + &format!("{}", self.model_settings_gen);
        if key != self.last_key {
            if let Some(img) = self.render_pair(&k, &self.view.clone(), rw, rh, self.preview_points, self.annotate_preview) {
                let ci = egui::ColorImage::from_rgba_unmultiplied([img.width() as usize, img.height() as usize], img.as_raw());
                match &mut self.tex {
                    Some(t) => t.set(ci, egui::TextureOptions::LINEAR),
                    None => self.tex = Some(ctx.load_texture("heatmap", ci, egui::TextureOptions::LINEAR)),
                }
            }
            self.last_key = key;
        }
        if !self.results.contains_key(&k) {
            ui.label(RichText::new("No deviations computed for this connection yet – showing the raw point cloud.").small().weak());
        }
        if let Some(tex) = &self.tex {
            let sz = tex.size_vec2() / ppp;
            let (rect, resp) = ui.allocate_exact_size(sz, egui::Sense::click_and_drag());
            if self.bg == Bg::Transparent {
                ui.painter().rect_filled(rect, 0.0, Color32::from_gray(200));
            }
            ui.painter().image(tex.id(), rect, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
            let shift = ui.input(|i| i.modifiers.shift);
            let mpp = self.view.view_h / self.preview_plot_h as f64;
            if resp.dragged_by(egui::PointerButton::Secondary) || resp.dragged_by(egui::PointerButton::Middle) || (shift && resp.dragged_by(egui::PointerButton::Primary)) {
                let d = resp.drag_delta();
                let (r, u, _) = self.view.basis();
                self.view.center = self.view.center - r * (d.x as f64 * mpp) + u * (d.y as f64 * mpp);
            } else if resp.dragged_by(egui::PointerButton::Primary) {
                let d = resp.drag_delta();
                self.view.az = (self.view.az - d.x as f64 * 0.4).rem_euclid(360.0);
                self.view.el = (self.view.el + d.y as f64 * 0.4).clamp(-90.0, 90.0);
            }
            if resp.hovered() {
                let s = ui.input(|i| i.smooth_scroll_delta.y);
                if s != 0.0 {
                    self.view.view_h *= (-s as f64 * 0.0025).exp();
                }
            }
            if resp.double_clicked() {
                self.need_fit = true;
            }
        }
    }
}

fn drop_hint(ui: &mut egui::Ui, text: &str) {
    egui::Frame::group(ui.style()).inner_margin(egui::Margin::same(18)).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.vertical_centered(|ui| {
            ui.label(RichText::new("⬇").size(26.0).weak());
            ui.label(RichText::new(text).weak());
        });
    });
    ui.add_space(8.0);
}

fn pending_card(ui: &mut egui::Ui, name: &str) {
    egui::Frame::group(ui.style()).inner_margin(egui::Margin::same(8)).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.spinner();
            ui.label(format!("loading {name} …"));
        });
    });
    ui.add_space(8.0);
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll();
        if !self.startup_files.is_empty() {
            let f = std::mem::take(&mut self.startup_files);
            self.load_files(f, &ctx);
        }
        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).collect());
        if !dropped.is_empty() {
            self.load_files(dropped, &ctx);
            self.tab = Tab::Files;
        }
        let hovering_files = ctx.input(|i| !i.raw.hovered_files.is_empty());
        if self.busy > 0 {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }

        egui::Panel::bottom("status").show(ui, |ui| {
            ui.horizontal(|ui| {
                if self.busy > 0 {
                    ui.spinner();
                    ui.label(format!("working… ({} task(s))", self.busy));
                }
                if let Some(l) = self.log.last() {
                    ui.label(RichText::new(l).small());
                }
            });
        });
        egui::Panel::left("left").default_size(330.0).resizable(true).show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| self.left_ui(ui));
        });
        if self.tab == Tab::Heatmap {
            egui::Panel::right("right").default_size(300.0).resizable(true).show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| self.right_ui(ui));
            });
        }
        egui::CentralPanel::default().show(ui, |ui| {
            ui.horizontal(|ui| {
                let n_res = self.results.len();
                ui.selectable_value(&mut self.tab, Tab::Files, RichText::new("📂 Files & connections").size(15.0));
                ui.selectable_value(&mut self.tab, Tab::Heatmap, RichText::new("🗺 Heatmap").size(15.0));
                ui.selectable_value(&mut self.tab, Tab::Results, RichText::new(format!("📊 Results ({n_res})")).size(15.0));
                ui.selectable_value(&mut self.tab, Tab::Log, RichText::new("📜 Log").size(15.0));
            });
            ui.separator();
            match self.tab {
                Tab::Files => self.files_ui(ui, &ctx),
                Tab::Heatmap => self.heatmap_ui(ui, &ctx),
                Tab::Results => self.results_ui(ui, &ctx),
                Tab::Log => {
                    egui::ScrollArea::vertical().stick_to_bottom(true).auto_shrink([false, false]).show(ui, |ui| {
                        for l in &self.log {
                            ui.label(RichText::new(l).monospace());
                        }
                    });
                }
            }
        });
        if hovering_files {
            let screen = ctx.content_rect();
            let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::unique("drop_overlay")));
            painter.rect_filled(screen, 0.0, Color32::from_black_alpha(120));
            painter.text(screen.center(), egui::Align2::CENTER_CENTER, "Drop files to load\n(IFC → right column, point clouds → left column)", egui::FontId::proportional(24.0), Color32::WHITE);
        }
    }
}

fn save_png(img: &image::RgbaImage, p: &std::path::Path) -> String {
    match img.save(p) {
        Ok(_) => format!("Saved {}", p.display()),
        Err(e) => format!("ERROR saving {}: {e}", p.display()),
    }
}

fn sanitize(s: &str) -> String {
    s.chars().map(|c| if c.is_alphanumeric() || c == '-' || c == '_' || c == '+' || c == '.' { c } else { '_' }).collect()
}
