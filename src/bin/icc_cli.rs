//! Command line interface for batch processing.
//!
//! icc_cli --ifc model.ifc --cloud scan.las [options]
//!
//! Options:
//!   --ifc FILE            IFC file (repeatable)
//!   --cloud FILE          point cloud (repeatable): las, laz, e57, ply, xyz/txt/csv/pts
//!   --unit mm|cm|m        unit for thresholds/results (default cm)
//!   --thresholds LIST     e.g. 5,10,20,50,100 (default)
//!   --no-terrain          exclude IfcSite / IfcGeographicElement
//!   --exclude CLASS       exclude an IFC class (repeatable, e.g. IfcFurnishingElement)
//!   --map-conversion      apply IfcMapConversion
//!   --offset X,Y,Z        shift added to point cloud coordinates [m]
//!   --crop X0,Y0,Z0,X1,Y1,Z1   crop box in world coordinates [m]
//!   --out DIR             write heatmap PNGs (labelled + clean) and results.txt/csv
//!   --views LIST          top,front,back,left,right,iso (default top,iso)
//!   --size WxH            image size (default 3000x2000)
//!   --max V               max colour value in unit (default 10)
//!   --classes             discrete colour classes from thresholds
//!   --synth N FILE NOISE  (testing) sample N points from the IFC surface, gaussian noise sigma NOISE [m], write XYZ

use icc_core::analysis::*;
use icc_core::colormap::Colormap;
use icc_core::ifc;
use icc_core::math::*;
use icc_core::pointcloud;
use icc_core::render::*;
use std::path::PathBuf;

fn main() {
    if let Err(e) = run() {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }
}

fn parse_list(s: &str) -> Vec<f64> {
    s.split([',', ';']).filter_map(|x| x.trim().parse().ok()).collect()
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{}", include_str!("icc_cli.rs").lines().take_while(|l| l.starts_with("//!")).map(|l| l.trim_start_matches("//!")).collect::<Vec<_>>().join("\n"));
        return Ok(());
    }
    let mut ifcs = Vec::new();
    let mut clouds = Vec::new();
    let mut unit = Unit::Cm;
    let mut thresholds = vec![5.0, 10.0, 20.0, 50.0, 100.0];
    let mut no_terrain = false;
    let mut excluded: Vec<String> = ifc::DEFAULT_EXCLUDED.iter().map(|s| s.to_string()).collect();
    let mut use_map = false;
    let mut offset = V3::default();
    let mut crop = CropBox::default();
    let mut out: Option<PathBuf> = None;
    let mut views = vec!["top".to_string(), "iso".to_string()];
    let (mut w, mut h) = (3000u32, 2000u32);
    let mut max_val = 10.0;
    let mut classes = false;
    let mut synth: Option<(usize, PathBuf, f64)> = None;
    let mut i = 0;
    let next = |i: &mut usize| -> Result<String, String> {
        *i += 1;
        args.get(*i).cloned().ok_or_else(|| format!("missing value for {}", args[*i - 1]))
    };
    while i < args.len() {
        match args[i].as_str() {
            "--ifc" => ifcs.push(PathBuf::from(next(&mut i)?)),
            "--cloud" => clouds.push(PathBuf::from(next(&mut i)?)),
            "--unit" => {
                unit = match next(&mut i)?.as_str() {
                    "mm" => Unit::Mm,
                    "m" => Unit::M,
                    _ => Unit::Cm,
                }
            }
            "--thresholds" => thresholds = parse_list(&next(&mut i)?),
            "--no-terrain" => no_terrain = true,
            "--exclude" => excluded.push(next(&mut i)?),
            "--map-conversion" => use_map = true,
            "--offset" => {
                let v = parse_list(&next(&mut i)?);
                if v.len() == 3 {
                    offset = v3(v[0], v[1], v[2]);
                }
            }
            "--crop" => {
                let v = parse_list(&next(&mut i)?);
                if v.len() == 6 {
                    crop = CropBox { enabled: true, min: [v[0], v[1], v[2]], max: [v[3], v[4], v[5]], use_axis: [true; 3] };
                }
            }
            "--out" => out = Some(PathBuf::from(next(&mut i)?)),
            "--views" => views = next(&mut i)?.split(',').map(|s| s.trim().to_lowercase()).collect(),
            "--size" => {
                let s = next(&mut i)?;
                if let Some((a, b)) = s.split_once('x') {
                    w = a.parse().unwrap_or(w);
                    h = b.parse().unwrap_or(h);
                }
            }
            "--max" => max_val = next(&mut i)?.parse().unwrap_or(max_val),
            "--classes" => classes = true,
            "--synth" => {
                let n: usize = next(&mut i)?.parse().map_err(|_| "bad N")?;
                let f = PathBuf::from(next(&mut i)?);
                let noise: f64 = next(&mut i)?.parse().map_err(|_| "bad noise")?;
                synth = Some((n, f, noise));
            }
            other => return Err(format!("unknown argument {other}")),
        }
        i += 1;
    }
    if no_terrain {
        excluded.extend(ifc::TERRAIN_CLASSES.iter().map(|s| s.to_string()));
    }

    // ---- IFC
    let t0 = std::time::Instant::now();
    let mut verts: Vec<V3> = Vec::new();
    let mut tris: Vec<[u32; 3]> = Vec::new();
    let mut names = Vec::new();
    for p in &ifcs {
        let m = ifc::load_ifc(p)?;
        eprintln!(
            "IFC {}: schema {}, unit {} m, {} elements, {} triangles",
            m.file_name,
            m.schema,
            m.unit_scale,
            m.elements.len(),
            m.triangles.len()
        );
        for (c, (n, t)) in &m.class_stats {
            eprintln!("   {:<32} {:>6} elements {:>9} triangles{}", c, n, t, if excluded.contains(c) { "  (excluded)" } else { "" });
        }
        for wmsg in &m.warnings {
            eprintln!("   warning: {wmsg}");
        }
        let base = verts.len() as u32;
        match (use_map, m.map_conversion) {
            (true, Some(mc)) => verts.extend(m.vertices.iter().map(|p| mc.apply(*p))),
            _ => verts.extend(m.vertices.iter().copied()),
        }
        for el in &m.elements {
            if excluded.contains(&el.class) {
                continue;
            }
            for t in &m.triangles[el.tri_start..el.tri_start + el.tri_count] {
                tris.push([t[0] + base, t[1] + base, t[2] + base]);
            }
        }
        names.push(m.file_name.clone());
    }
    let mut label = names.join(" + ");
    if no_terrain {
        label.push_str(" (terrain excluded)");
    }
    let model = ModelMesh::build(&verts, tris, names.join(" + "));
    eprintln!("Model: {} triangles, bbox {:?} .. {:?} ({:.2} s)", model.tris.len(), model.bbox.min, model.bbox.max, t0.elapsed().as_secs_f64());

    if let Some((n, f, noise)) = synth {
        return synth_cloud(&model, n, &f, noise);
    }

    let edges = feature_edges(&model, 30.0);
    let font = load_font();
    let mut all_txt = String::new();
    let mut all_csv = String::new();
    for cp in &clouds {
        let t1 = std::time::Instant::now();
        let cloud = pointcloud::load_point_cloud(cp)?;
        eprintln!("Cloud {}: {} points ({:.2} s)", cloud.file_name, cloud.points.len(), t1.elapsed().as_secs_f64());
        let t2 = std::time::Instant::now();
        let cmp = compare(&cloud, &model, &crop, offset);
        eprintln!("Distances computed in {:.2} s", t2.elapsed().as_secs_f64());
        let rows = stats(&cmp, &thresholds, unit);
        let title = format!("Point cloud: {}  |  IFC: {}", cloud.file_name, label);
        let txt = format_table(&title, &rows, unit, 2, TableFormat::Plain);
        println!("{txt}");
        all_txt.push_str(&txt);
        all_txt.push('\n');
        all_csv.push_str(&format_table(&title, &rows, unit, 4, TableFormat::Csv));
        all_csv.push('\n');

        if let Some(dir) = &out {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
            let style = Style {
                colormap: Colormap::Turbo,
                signed: false,
                max_m: max_val * unit.to_m(),
                classes,
                class_thresholds_m: thresholds.iter().map(|t| t * unit.to_m()).collect(),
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
                unit,
                raw_color: [90, 110, 160],
                point_colors: PointColors::Deviation,
            };
            let scene = Scene { cloud: Some(&cloud), cmp: Some(&cmp), offset, crop, model: Some(&model), edges: &edges };
            let mut bb = Aabb { min: cloud.bbox.min + offset, max: cloud.bbox.max + offset };
            if crop.enabled {
                bb.min = bb.min.max(v3(crop.min[0], crop.min[1], crop.min[2]));
                bb.max = bb.max.min(v3(crop.max[0], crop.max[1], crop.max[2]));
            }
            let stem = |s: &str| s.rsplit_once('.').map(|x| x.0.to_string()).unwrap_or(s.to_string());
            for vname in &views {
                let (az, el) = match vname.as_str() {
                    "top" => (0.0, 90.0),
                    "front" => (0.0, 0.0),
                    "back" => (180.0, 0.0),
                    "left" => (270.0, 0.0),
                    "right" => (90.0, 0.0),
                    _ => (35.0, 30.0),
                };
                let mut view = View { az, el, center: V3::default(), view_h: 1.0 };
                fit_view(&mut view, &bb, w as f64 / h as f64);
                let t3 = std::time::Instant::now();
                let img = render(&scene, &view, &style, w, h, usize::MAX).image;
                let base = format!("{}_vs_{}_{}", stem(&cloud.file_name), names.iter().map(|n| stem(n)).collect::<Vec<_>>().join("+"), vname);
                img.save(dir.join(format!("{base}_clean.png"))).map_err(|e| e.to_string())?;
                let rmse = rows[0].rmse;
                let ann = Annotation {
                    cloud_name: cloud.file_name.clone(),
                    ifc_name: label.clone(),
                    view_name: view.name(),
                    extra: format!("n = {} points   ·   RMSE (all points) = {:.2} {}", fmt_int(cmp.idx.len()), rmse, unit.label()),
                    show_scale_bar: true,
                    has_values: true,
                    color_note: None,
                };
                let lab = annotate(&img, &font, &ann, &style, &view);
                lab.save(dir.join(format!("{base}_labelled.png"))).map_err(|e| e.to_string())?;
                eprintln!("Rendered {vname} in {:.2} s", t3.elapsed().as_secs_f64());
            }
        }
    }
    if let Some(dir) = &out {
        std::fs::write(dir.join("results.txt"), all_txt).map_err(|e| e.to_string())?;
        std::fs::write(dir.join("results.csv"), all_csv).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn synth_cloud(model: &ModelMesh, n: usize, f: &PathBuf, noise: f64) -> Result<(), String> {
    use std::io::Write;
    let mut rng: u64 = 0x9E3779B97F4A7C15;
    let mut rnd = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng >> 11) as f64 / (1u64 << 53) as f64
    };
    let areas: Vec<f64> = model
        .tris
        .iter()
        .map(|t| {
            let p = |i: u32| { let v = model.verts[i as usize]; v3(v[0] as f64, v[1] as f64, v[2] as f64) };
            (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0])).len() * 0.5
        })
        .collect();
    let mut cdf = Vec::with_capacity(areas.len());
    let mut acc = 0.0;
    for a in &areas {
        acc += a;
        cdf.push(acc);
    }
    let mut w = std::io::BufWriter::new(std::fs::File::create(f).map_err(|e| e.to_string())?);
    for k in 0..n {
        let r = rnd() * acc;
        let ti = cdf.partition_point(|&c| c < r).min(cdf.len() - 1);
        let t = model.tris[ti];
        let p = |i: u32| { let v = model.verts[i as usize]; v3(v[0] as f64, v[1] as f64, v[2] as f64) };
        let (mut a, mut b) = (rnd(), rnd());
        if a + b > 1.0 {
            a = 1.0 - a;
            b = 1.0 - b;
        }
        let q = p(t[0]) + (p(t[1]) - p(t[0])) * a + (p(t[2]) - p(t[0])) * b;
        // gaussian noise (Box-Muller); 3% outliers with up to 1.5 m offset
        let g = |u1: f64, u2: f64| (-2.0 * u1.max(1e-12).ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
        let mut d = v3(g(rnd(), rnd()), g(rnd(), rnd()), g(rnd(), rnd())) * noise;
        if k % 33 == 0 {
            d = d + v3(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5) * 3.0;
        }
        let wp = model.origin + q + d;
        writeln!(w, "{:.4} {:.4} {:.4}", wp.x, wp.y, wp.z).map_err(|e| e.to_string())?;
    }
    eprintln!("Wrote {n} synthetic points to {}", f.display());
    Ok(())
}
