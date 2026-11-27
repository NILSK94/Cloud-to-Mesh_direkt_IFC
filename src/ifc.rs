//! IFC geometry extraction: turns the most common IFC representation items
//! into triangle meshes (in metres, world coordinates of the IFC file).

use crate::math::*;
use crate::step::{parse_step, Entity, StepFile, Value};
use std::collections::{BTreeMap, HashMap};
use std::f64::consts::PI;

#[derive(Clone)]
pub struct IfcElement {
    pub class: String, // e.g. "IfcWall"
    pub name: String,
    pub global_id: String,
    pub tri_start: usize,
    pub tri_count: usize,
}

pub struct IfcModel {
    pub file_name: String,
    pub schema: String,
    pub unit_scale: f64,
    pub vertices: Vec<V3>,
    pub triangles: Vec<[u32; 3]>,
    pub tri_element: Vec<u32>,
    pub elements: Vec<IfcElement>,
    /// class -> (element count, triangle count)
    pub class_stats: BTreeMap<String, (usize, usize)>,
    pub map_conversion: Option<MapConversion>,
    pub warnings: Vec<String>,
    pub bbox: Aabb,
}

#[derive(Clone, Copy, Debug)]
pub struct MapConversion {
    pub eastings: f64,
    pub northings: f64,
    pub height: f64,
    pub x_abs: f64,
    pub x_ord: f64,
    pub scale: f64,
}

impl MapConversion {
    /// Transform a local (engineering) point in metres to map coordinates.
    pub fn apply(&self, p: V3) -> V3 {
        let l = (self.x_abs * self.x_abs + self.x_ord * self.x_ord).sqrt().max(1e-12);
        let (c, s) = (self.x_abs / l, self.x_ord / l);
        let k = self.scale;
        v3(
            self.eastings + k * (c * p.x - s * p.y),
            self.northings + k * (s * p.x + c * p.y),
            self.height + k * p.z,
        )
    }
}

/// Classes that are excluded by default (virtual / non-physical geometry).
pub const DEFAULT_EXCLUDED: &[&str] = &[
    "IfcSpace",
    "IfcOpeningElement",
    "IfcOpeningStandardCase",
    "IfcVirtualElement",
    "IfcAnnotation",
    "IfcGrid",
    "IfcSpatialZone",
    "IfcExternalSpatialElement",
];

/// Classes regarded as terrain.
pub const TERRAIN_CLASSES: &[&str] = &["IfcSite", "IfcGeographicElement"];

struct Ctx<'a> {
    f: &'a StepFile,
    scale: f64,
    placement_cache: HashMap<u32, Xf>,
    warnings: BTreeMap<String, usize>,
    circle_segments: usize,
}

type Mesh = (Vec<V3>, Vec<[u32; 3]>);

pub fn load_ifc(path: &std::path::Path) -> Result<IfcModel, String> {
    let data = std::fs::read(path).map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
    let f = parse_step(&data)?;
    let file_name = path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();

    let scale = detect_length_unit(&f);
    let mut ctx = Ctx { f: &f, scale, placement_cache: HashMap::new(), warnings: BTreeMap::new(), circle_segments: 32 };

    // Map conversion (IFC4)
    let map_conversion = f.entities.values().find(|e| e.ty == "IFCMAPCONVERSION").map(|e| MapConversion {
        eastings: e.arg(2).as_f64().unwrap_or(0.0) * scale,
        northings: e.arg(3).as_f64().unwrap_or(0.0) * scale,
        height: e.arg(4).as_f64().unwrap_or(0.0) * scale,
        x_abs: e.arg(5).as_f64().unwrap_or(1.0),
        x_ord: e.arg(6).as_f64().unwrap_or(0.0),
        scale: e.arg(7).as_f64().unwrap_or(1.0),
    });

    // Collect products: entities with ObjectPlacement (arg 5) and Representation (arg 6)
    let mut ids: Vec<u32> = f
        .entities
        .iter()
        .filter(|(_, e)| {
            e.args.len() >= 7
                && matches!(f.get_ref(e.arg(6)), Some((_, r)) if r.ty == "IFCPRODUCTDEFINITIONSHAPE")
        })
        .map(|(id, _)| *id)
        .collect();
    ids.sort();

    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    let mut tri_element = Vec::new();
    let mut elements = Vec::new();
    let mut class_stats: BTreeMap<String, (usize, usize)> = BTreeMap::new();

    for id in ids {
        let e = f.get(id).unwrap();
        let class = pretty_class(&e.ty);
        let placement = match f.get_ref(e.arg(5)) {
            Some((pid, _)) => ctx.placement(pid),
            None => Xf::IDENTITY,
        };
        let mut mesh: Mesh = (Vec::new(), Vec::new());
        if let Some((_, pds)) = f.get_ref(e.arg(6)) {
            let reps: Vec<&Entity> = pds
                .arg(2)
                .as_list()
                .unwrap_or(&[])
                .iter()
                .filter_map(|r| f.get_ref(r).map(|x| x.1))
                .collect();
            if let Some(rep) = choose_body_rep(&reps) {
                for item in rep.arg(3).as_list().unwrap_or(&[]) {
                    if let Some(iid) = item.as_ref_id() {
                        let m = ctx.item_mesh(iid, 0);
                        append(&mut mesh, &m, &placement);
                    }
                }
            }
        }
        let tri_start = triangles.len();
        let base = vertices.len() as u32;
        let ntri = mesh.1.len();
        if ntri == 0 {
            continue;
        }
        vertices.extend(mesh.0.iter().copied());
        for t in &mesh.1 {
            triangles.push([t[0] + base, t[1] + base, t[2] + base]);
            tri_element.push(elements.len() as u32);
        }
        let st = class_stats.entry(class.clone()).or_insert((0, 0));
        st.0 += 1;
        st.1 += ntri;
        elements.push(IfcElement {
            class,
            name: e.arg(2).as_str().unwrap_or("").to_string(),
            global_id: e.arg(0).as_str().unwrap_or("").to_string(),
            tri_start,
            tri_count: ntri,
        });
    }

    let mut bbox = Aabb::EMPTY;
    for v in &vertices {
        bbox.add(*v);
    }

    let mut warnings: Vec<String> = ctx
        .warnings
        .iter()
        .map(|(k, n)| format!("{k} ({n}x)"))
        .collect();
    if vertices.is_empty() {
        warnings.push("No geometry could be extracted from this file.".into());
    }
    Ok(IfcModel {
        file_name,
        schema: f.schema.clone(),
        unit_scale: scale,
        vertices,
        triangles,
        tri_element,
        elements,
        class_stats,
        map_conversion,
        warnings,
        bbox,
    })
}

fn choose_body_rep<'a>(reps: &[&'a Entity]) -> Option<&'a Entity> {
    let ident = |e: &Entity| e.arg(1).as_str().unwrap_or("").to_ascii_lowercase();
    let typ = |e: &Entity| e.arg(2).as_str().unwrap_or("").to_ascii_lowercase();
    let skip = |e: &Entity| {
        let i = ident(e);
        let t = typ(e);
        matches!(i.as_str(), "axis" | "box" | "footprint" | "annotation" | "profile" | "reference" | "lighting")
            || matches!(t.as_str(), "curve2d" | "curve3d" | "boundingbox" | "annotation2d" | "geometricset" | "geometriccurveset" | "point" | "pointcloud")
    };
    reps.iter()
        .find(|r| ident(r) == "body" && !skip(r))
        .or_else(|| reps.iter().find(|r| ident(r) == "facetation"))
        .or_else(|| reps.iter().find(|r| !skip(r)))
        .copied()
}

fn pretty_class(ty: &str) -> String {
    // IFCWALLSTANDARDCASE -> IfcWallStandardCase using a list of known words; fallback Ifc + lowercase
    const KNOWN: &[&str] = &[
        "IfcWallStandardCase", "IfcWallElementedCase", "IfcWall", "IfcSlabStandardCase", "IfcSlabElementedCase", "IfcSlab",
        "IfcRoof", "IfcBeamStandardCase", "IfcBeam", "IfcColumnStandardCase", "IfcColumn", "IfcDoorStandardCase", "IfcDoor",
        "IfcWindowStandardCase", "IfcWindow", "IfcStairFlight", "IfcStair", "IfcRampFlight", "IfcRamp", "IfcRailing",
        "IfcCovering", "IfcCurtainWall", "IfcPlate", "IfcMember", "IfcFooting", "IfcPile", "IfcBuildingElementProxy",
        "IfcBuildingElementPart", "IfcFurnishingElement", "IfcFurniture", "IfcSystemFurnitureElement", "IfcFlowTerminal",
        "IfcFlowSegment", "IfcFlowFitting", "IfcFlowController", "IfcDistributionElement", "IfcSite", "IfcBuilding",
        "IfcBuildingStorey", "IfcSpace", "IfcOpeningElement", "IfcOpeningStandardCase", "IfcGeographicElement",
        "IfcVirtualElement", "IfcAnnotation", "IfcGrid", "IfcChimney", "IfcShadingDevice", "IfcElementAssembly",
        "IfcReinforcingBar", "IfcReinforcingMesh", "IfcTendon", "IfcDiscreteAccessory", "IfcFastener", "IfcMechanicalFastener",
        "IfcTransportElement", "IfcCivilElement", "IfcPipeSegment", "IfcPipeFitting", "IfcDuctSegment", "IfcDuctFitting",
        "IfcCableCarrierSegment", "IfcCableSegment", "IfcLightFixture", "IfcSanitaryTerminal", "IfcAirTerminal",
        "IfcSpatialZone", "IfcExternalSpatialElement", "IfcEarthworksCut", "IfcEarthworksFill", "IfcCourse", "IfcPavement",
        "IfcKerb", "IfcBearing", "IfcRail", "IfcTrackElement", "IfcSign", "IfcSignal", "IfcBridge", "IfcBridgePart", "IfcRoad",
        "IfcRoadPart", "IfcFacility", "IfcFacilityPart", "IfcAlignment", "IfcGeotechnicalStratum", "IfcBorehole",
        "IfcStructuralSurfaceMember", "IfcStructuralCurveMember", "IfcProxy", "IfcFlowTerminal", "IfcEnergyConversionDevice",
        "IfcFlowStorageDevice", "IfcFlowMovingDevice", "IfcFlowTreatmentDevice", "IfcDistributionControlElement",
    ];
    for k in KNOWN {
        if k.eq_ignore_ascii_case(ty) {
            return k.to_string();
        }
    }
    let lower = ty.to_ascii_lowercase();
    if let Some(rest) = lower.strip_prefix("ifc") {
        let mut c = rest.chars();
        match c.next() {
            Some(f) => format!("Ifc{}{}", f.to_ascii_uppercase(), c.as_str()),
            None => ty.to_string(),
        }
    } else {
        ty.to_string()
    }
}

fn detect_length_unit(f: &StepFile) -> f64 {
    // Find IfcUnitAssignment referenced from IfcProject (arg 8)
    let project = f.entities.values().find(|e| e.ty == "IFCPROJECT");
    let units: Vec<&Value> = project
        .and_then(|p| f.get_ref(p.arg(8)))
        .and_then(|(_, ua)| ua.arg(0).as_list())
        .map(|l| l.iter().collect())
        .unwrap_or_default();
    for u in units {
        let Some((_, ue)) = f.get_ref(u) else { continue };
        if ue.ty == "IFCSIUNIT" && ue.arg(1).as_enum() == Some("LENGTHUNIT") {
            return match ue.arg(2).as_enum() {
                Some("MILLI") => 0.001,
                Some("CENTI") => 0.01,
                Some("DECI") => 0.1,
                Some("KILO") => 1000.0,
                _ => 1.0,
            };
        }
        if ue.ty == "IFCCONVERSIONBASEDUNIT" && ue.arg(1).as_enum() == Some("LENGTHUNIT") {
            let name = ue.arg(2).as_str().unwrap_or("").to_ascii_lowercase();
            // ConversionFactor: IfcMeasureWithUnit(ValueComponent, UnitComponent)
            if let Some((_, mwu)) = f.get_ref(ue.arg(3)) {
                if let Some(v) = mwu.arg(0).as_f64() {
                    let mut base = 1.0;
                    if let Some((_, bu)) = f.get_ref(mwu.arg(1)) {
                        if bu.ty == "IFCSIUNIT" {
                            base = match bu.arg(2).as_enum() {
                                Some("MILLI") => 0.001,
                                Some("CENTI") => 0.01,
                                _ => 1.0,
                            };
                        }
                    }
                    return v * base;
                }
            }
            if name.contains("foot") || name.contains("feet") {
                return 0.3048;
            }
            if name.contains("inch") {
                return 0.0254;
            }
        }
    }
    1.0
}

fn append(dst: &mut Mesh, src: &Mesh, xf: &Xf) {
    let base = dst.0.len() as u32;
    dst.0.extend(src.0.iter().map(|p| xf.apply(*p)));
    let flip = xf.det() < 0.0;
    for t in &src.1 {
        if flip {
            dst.1.push([t[0] + base, t[2] + base, t[1] + base]);
        } else {
            dst.1.push([t[0] + base, t[1] + base, t[2] + base]);
        }
    }
}

impl<'a> Ctx<'a> {
    fn warn(&mut self, msg: impl Into<String>) {
        *self.warnings.entry(msg.into()).or_insert(0) += 1;
    }

    fn ent(&self, v: &Value) -> Option<(u32, &'a Entity)> {
        self.f.get_ref(v)
    }

    fn point3(&self, v: &Value) -> Option<V3> {
        let (_, e) = self.ent(v)?;
        let c = e.arg(0).as_list()?;
        let g = |i: usize| c.get(i).and_then(|x| x.as_f64()).unwrap_or(0.0);
        Some(v3(g(0), g(1), g(2)) * self.scale)
    }

    fn dir3(&self, v: &Value) -> Option<V3> {
        let (_, e) = self.ent(v)?;
        let c = e.arg(0).as_list()?;
        let g = |i: usize| c.get(i).and_then(|x| x.as_f64()).unwrap_or(0.0);
        let d = v3(g(0), g(1), g(2));
        if d.len() < 1e-12 {
            None
        } else {
            Some(d.norm())
        }
    }

    fn axis2placement(&self, v: &Value) -> Xf {
        let Some((_, e)) = self.ent(v) else { return Xf::IDENTITY };
        match e.ty.as_str() {
            "IFCAXIS2PLACEMENT3D" => {
                let loc = self.point3(e.arg(0)).unwrap_or_default();
                let z = self.dir3(e.arg(1)).unwrap_or(v3(0.0, 0.0, 1.0));
                let xr = self.dir3(e.arg(2)).unwrap_or(v3(1.0, 0.0, 0.0));
                // Gram-Schmidt
                let mut x = (xr - z * xr.dot(z)).norm();
                if x.len() < 0.5 {
                    x = if z.x.abs() < 0.9 { v3(1.0, 0.0, 0.0) } else { v3(0.0, 1.0, 0.0) };
                    x = (x - z * x.dot(z)).norm();
                }
                let y = z.cross(x);
                Xf { x, y, z, t: loc }
            }
            "IFCAXIS2PLACEMENT2D" => {
                let loc = self.point3(e.arg(0)).unwrap_or_default();
                let xr = self.dir3(e.arg(1)).unwrap_or(v3(1.0, 0.0, 0.0));
                let x = v3(xr.x, xr.y, 0.0).norm();
                let z = v3(0.0, 0.0, 1.0);
                Xf { x, y: z.cross(x), z, t: loc }
            }
            _ => Xf::IDENTITY,
        }
    }

    fn placement(&mut self, id: u32) -> Xf {
        if let Some(x) = self.placement_cache.get(&id) {
            return *x;
        }
        let e = match self.f.get(id) {
            Some(e) => e,
            None => return Xf::IDENTITY,
        };
        let xf = match e.ty.as_str() {
            "IFCLOCALPLACEMENT" => {
                let rel = self.axis2placement(e.arg(1));
                match e.arg(0).as_ref_id() {
                    Some(pid) if pid != id => self.placement(pid).mul(&rel),
                    _ => rel,
                }
            }
            _ => {
                self.warn(format!("Unsupported placement {}", e.ty));
                Xf::IDENTITY
            }
        };
        self.placement_cache.insert(id, xf);
        xf
    }

    fn transform_operator(&self, v: &Value) -> Xf {
        // IfcCartesianTransformationOperator3D(Axis1, Axis2, LocalOrigin, Scale, Axis3 [, Scale2, Scale3])
        let Some((_, e)) = self.ent(v) else { return Xf::IDENTITY };
        let a1 = self.dir3(e.arg(0));
        let a2 = self.dir3(e.arg(1));
        let o = self.point3(e.arg(2)).unwrap_or_default();
        let s = e.arg(3).as_f64().unwrap_or(1.0);
        let is2d = e.ty.contains("2D");
        let a3 = if is2d { None } else { self.dir3(e.arg(4)) };
        let s2 = e.arg(5).as_f64().unwrap_or(s);
        let s3 = e.arg(6).as_f64().unwrap_or(s);
        let z = a3.unwrap_or(v3(0.0, 0.0, 1.0)).norm();
        let mut x = a1.unwrap_or(v3(1.0, 0.0, 0.0));
        x = (x - z * x.dot(z)).norm();
        if x.len() < 0.5 {
            x = if z.x.abs() < 0.9 { v3(1.0, 0.0, 0.0) } else { v3(0.0, 1.0, 0.0) };
            x = (x - z * x.dot(z)).norm();
        }
        let mut y = a2.unwrap_or(z.cross(x));
        y = (y - z * y.dot(z) - x * y.dot(x)).norm();
        if y.len() < 0.5 {
            y = z.cross(x);
        }
        let (sy, sz) = if e.ty.contains("NONUNIFORM") { (s2, s3) } else { (s, s) };
        Xf { x: x * s, y: y * sy, z: z * sz, t: o }
    }

    // ---------------------------------------------------------------- items

    fn item_mesh(&mut self, id: u32, depth: usize) -> Mesh {
        let empty = (Vec::new(), Vec::new());
        if depth > 32 {
            return empty;
        }
        let Some(e) = self.f.get(id) else { return empty };
        match e.ty.as_str() {
            "IFCEXTRUDEDAREASOLID" | "IFCEXTRUDEDAREASOLIDTAPERED" => self.extruded(e),
            "IFCREVOLVEDAREASOLID" | "IFCREVOLVEDAREASOLIDTAPERED" => self.revolved(e),
            "IFCFACETEDBREP" | "IFCFACETEDBREPWITHVOIDS" | "IFCADVANCEDBREP" | "IFCADVANCEDBREPWITHVOIDS" => {
                if e.ty.starts_with("IFCADVANCED") {
                    self.warn("IfcAdvancedBrep: only planar/polyline faces approximated");
                }
                let mut m = self.shell(e.arg(0));
                if let Some(voids) = e.arg(1).as_list() {
                    for v in voids {
                        let vm = self.shell(v);
                        append(&mut m, &vm, &Xf::IDENTITY);
                    }
                }
                m
            }
            "IFCSHELLBASEDSURFACEMODEL" | "IFCFACEBASEDSURFACEMODEL" => {
                let mut m = empty;
                for s in e.arg(0).as_list().unwrap_or(&[]) {
                    let sm = self.shell(s);
                    append(&mut m, &sm, &Xf::IDENTITY);
                }
                m
            }
            "IFCCLOSEDSHELL" | "IFCOPENSHELL" | "IFCCONNECTEDFACESET" => self.shell(&Value::Ref(id)),
            "IFCTRIANGULATEDFACESET" | "IFCTRIANGULATEDIRREGULARNETWORK" => self.tri_face_set(e),
            "IFCPOLYGONALFACESET" => self.poly_face_set(e),
            "IFCMAPPEDITEM" => {
                let Some((_, map)) = self.ent(e.arg(0)) else { return empty };
                let origin = self.axis2placement(map.arg(0));
                let target = self.transform_operator(e.arg(1));
                let xf = target.mul(&origin);
                let Some((_, rep)) = self.ent(map.arg(1)) else { return empty };
                let mut m = empty;
                let items: Vec<u32> = rep.arg(3).as_list().unwrap_or(&[]).iter().filter_map(|v| v.as_ref_id()).collect();
                for iid in items {
                    let sm = self.item_mesh(iid, depth + 1);
                    append(&mut m, &sm, &xf);
                }
                m
            }
            "IFCBOOLEANRESULT" | "IFCBOOLEANCLIPPINGRESULT" => self.boolean(e, depth),
            "IFCCSGSOLID" => match e.arg(0).as_ref_id() {
                Some(r) => self.item_mesh(r, depth + 1),
                None => empty,
            },
            "IFCBLOCK" => {
                let xf = self.axis2placement(e.arg(0));
                let (x, y, z) = (
                    e.arg(1).as_f64().unwrap_or(0.0) * self.scale,
                    e.arg(2).as_f64().unwrap_or(0.0) * self.scale,
                    e.arg(3).as_f64().unwrap_or(0.0) * self.scale,
                );
                let poly = vec![(0.0, 0.0), (x, 0.0), (x, y), (0.0, y)];
                let mut m = extrude_profile(&[poly], v3(0.0, 0.0, 1.0), z);
                for p in &mut m.0 {
                    *p = xf.apply(*p);
                }
                m
            }
            "IFCRIGHTCIRCULARCYLINDER" => {
                let xf = self.axis2placement(e.arg(0));
                let h = e.arg(1).as_f64().unwrap_or(0.0) * self.scale;
                let r = e.arg(2).as_f64().unwrap_or(0.0) * self.scale;
                let mut m = extrude_profile(&[circle_pts(r, self.circle_segments)], v3(0.0, 0.0, 1.0), h);
                for p in &mut m.0 {
                    *p = xf.apply(*p);
                }
                m
            }
            "IFCSWEPTDISKSOLID" | "IFCSWEPTDISKSOLIDPOLYGONAL" => self.swept_disk(e),
            "IFCSTYLEDITEM" => empty,
            "IFCHALFSPACESOLID" | "IFCPOLYGONALBOUNDEDHALFSPACE" | "IFCBOXEDHALFSPACE" => empty,
            other => {
                self.warn(format!("Unsupported geometry {}", pretty_class(other)));
                empty
            }
        }
    }

    fn shell(&mut self, v: &Value) -> Mesh {
        let mut m: Mesh = (Vec::new(), Vec::new());
        let Some((_, sh)) = self.ent(v) else { return m };
        let faces: Vec<u32> = sh.arg(0).as_list().unwrap_or(&[]).iter().filter_map(|x| x.as_ref_id()).collect();
        for fid in faces {
            let Some(face) = self.f.get(fid) else { continue };
            let mut outer: Option<Vec<V3>> = None;
            let mut inners: Vec<Vec<V3>> = Vec::new();
            for b in face.arg(0).as_list().unwrap_or(&[]) {
                let Some((_, bound)) = self.ent(b) else { continue };
                let orient = bound.arg(1).as_bool().unwrap_or(true);
                let Some((_, lp)) = self.ent(bound.arg(0)) else { continue };
                let mut pts: Vec<V3> = match lp.ty.as_str() {
                    "IFCPOLYLOOP" => lp.arg(0).as_list().unwrap_or(&[]).iter().filter_map(|p| self.point3(p)).collect(),
                    "IFCEDGELOOP" => {
                        let mut pts = Vec::new();
                        for oe in lp.arg(0).as_list().unwrap_or(&[]) {
                            // IfcOrientedEdge(EdgeStart*, EdgeEnd*, EdgeElement, Orientation)
                            let Some((_, oe)) = self.ent(oe) else { continue };
                            let Some((_, edge)) = self.ent(oe.arg(2)) else { continue };
                            let o = oe.arg(3).as_bool().unwrap_or(true);
                            let vs = if o { edge.arg(0) } else { edge.arg(1) };
                            if let Some((_, vp)) = self.ent(vs) {
                                if let Some(p) = self.point3(vp.arg(0)) {
                                    pts.push(p);
                                }
                            }
                        }
                        pts
                    }
                    _ => {
                        self.warn(format!("Unsupported face loop {}", pretty_class(&lp.ty)));
                        continue;
                    }
                };
                if !orient {
                    pts.reverse();
                }
                if bound.ty == "IFCFACEOUTERBOUND" && outer.is_none() {
                    outer = Some(pts);
                } else {
                    inners.push(pts);
                }
            }
            let outer = match outer {
                Some(o) => o,
                None => {
                    if inners.is_empty() {
                        continue;
                    }
                    inners.remove(0)
                }
            };
            triangulate_3d(&outer, &inners, &mut m);
        }
        m
    }

    fn coord_list(&self, v: &Value) -> Vec<V3> {
        let Some((_, e)) = self.ent(v) else { return Vec::new() };
        e.arg(0)
            .as_list()
            .unwrap_or(&[])
            .iter()
            .map(|c| {
                let l = c.as_list().unwrap_or(&[]);
                let g = |i: usize| l.get(i).and_then(|x| x.as_f64()).unwrap_or(0.0);
                v3(g(0), g(1), g(2)) * self.scale
            })
            .collect()
    }

    fn tri_face_set(&mut self, e: &Entity) -> Mesh {
        // IFC4: (Coordinates, Normals, Closed, CoordIndex, PnIndex)
        let coords = self.coord_list(e.arg(0));
        let pn: Vec<usize> = e.arg(4).as_list().unwrap_or(&[]).iter().filter_map(|x| x.as_f64()).map(|x| x as usize).collect();
        let map = |i: usize| -> Option<u32> {
            let j = if pn.is_empty() { i } else { *pn.get(i.checked_sub(1)?)? };
            let j = j.checked_sub(1)?;
            (j < coords.len()).then_some(j as u32)
        };
        let mut tris = Vec::new();
        for t in e.arg(3).as_list().unwrap_or(&[]) {
            let l = t.as_list().unwrap_or(&[]);
            if l.len() < 3 {
                continue;
            }
            let ix: Vec<Option<u32>> = l.iter().take(3).map(|x| x.as_f64().and_then(|f| map(f as usize))).collect();
            if let (Some(a), Some(b), Some(c)) = (ix[0], ix[1], ix[2]) {
                tris.push([a, b, c]);
            }
        }
        (coords, tris)
    }

    fn poly_face_set(&mut self, e: &Entity) -> Mesh {
        // (Coordinates, Closed, Faces, PnIndex)
        let coords = self.coord_list(e.arg(0));
        let pn: Vec<usize> = e.arg(3).as_list().unwrap_or(&[]).iter().filter_map(|x| x.as_f64()).map(|x| x as usize).collect();
        let get = |i: usize| -> Option<V3> {
            let j = if pn.is_empty() { i } else { *pn.get(i.checked_sub(1)?)? };
            coords.get(j.checked_sub(1)?).copied()
        };
        let idx_list = |v: &Value| -> Vec<V3> {
            v.as_list().unwrap_or(&[]).iter().filter_map(|x| x.as_f64()).filter_map(|f| get(f as usize)).collect()
        };
        let mut m: Mesh = (Vec::new(), Vec::new());
        let faces: Vec<u32> = e.arg(2).as_list().unwrap_or(&[]).iter().filter_map(|x| x.as_ref_id()).collect();
        for fid in faces {
            let Some(face) = self.f.get(fid) else { continue };
            let outer = idx_list(face.arg(0));
            let inners: Vec<Vec<V3>> = if face.ty == "IFCINDEXEDPOLYGONALFACEWITHVOIDS" {
                face.arg(1).as_list().unwrap_or(&[]).iter().map(idx_list).collect()
            } else {
                Vec::new()
            };
            triangulate_3d(&outer, &inners, &mut m);
        }
        m
    }

    // ------------------------------------------------------------ profiles

    /// Returns list of polygons: first outer, rest holes (2D, metres, profile position applied)
    fn profile(&mut self, v: &Value) -> Vec<Vec<(f64, f64)>> {
        let Some((_, e)) = self.ent(v) else { return Vec::new() };
        let s = self.scale;
        let num = |i: usize| e.arg(i).as_f64().unwrap_or(0.0) * s;
        let pos = |ctx: &Self| -> Xf {
            if e.arg(2).is_null() {
                Xf::IDENTITY
            } else {
                ctx.axis2placement(e.arg(2))
            }
        };
        let n = self.circle_segments;
        let mut polys: Vec<Vec<(f64, f64)>> = match e.ty.as_str() {
            "IFCRECTANGLEPROFILEDEF" | "IFCROUNDEDRECTANGLEPROFILEDEF" => {
                let (x, y) = (num(3) / 2.0, num(4) / 2.0);
                vec![vec![(-x, -y), (x, -y), (x, y), (-x, y)]]
            }
            "IFCRECTANGLEHOLLOWPROFILEDEF" => {
                let (x, y, t) = (num(3) / 2.0, num(4) / 2.0, num(5));
                vec![
                    vec![(-x, -y), (x, -y), (x, y), (-x, y)],
                    vec![(-x + t, -y + t), (-x + t, y - t), (x - t, y - t), (x - t, -y + t)],
                ]
            }
            "IFCCIRCLEPROFILEDEF" => vec![circle_pts2(num(3), n)],
            "IFCCIRCLEHOLLOWPROFILEDEF" => {
                let r = num(3);
                let t = num(4);
                let mut inner = circle_pts2(r - t, n);
                inner.reverse();
                vec![circle_pts2(r, n), inner]
            }
            "IFCELLIPSEPROFILEDEF" => {
                let (a, b) = (num(3), num(4));
                vec![(0..n).map(|i| {
                    let t = 2.0 * PI * i as f64 / n as f64;
                    (a * t.cos(), b * t.sin())
                }).collect()]
            }
            "IFCISHAPEPROFILEDEF" | "IFCASYMMETRICISHAPEPROFILEDEF" => {
                let (w, d, tw, tf) = (num(3) / 2.0, num(4) / 2.0, num(5) / 2.0, num(6));
                vec![vec![
                    (-w, -d), (w, -d), (w, -d + tf), (tw, -d + tf), (tw, d - tf), (w, d - tf), (w, d),
                    (-w, d), (-w, d - tf), (-tw, d - tf), (-tw, -d + tf), (-w, -d + tf),
                ]]
            }
            "IFCLSHAPEPROFILEDEF" => {
                let (d, w, t) = (num(3), if e.arg(4).is_null() { num(3) } else { num(4) }, num(5));
                let (cx, cy) = (w / 2.0, d / 2.0);
                vec![vec![(0.0, 0.0), (w, 0.0), (w, t), (t, t), (t, d), (0.0, d)]
                    .into_iter()
                    .map(|(x, y)| (x - cx, y - cy))
                    .collect()]
            }
            "IFCUSHAPEPROFILEDEF" => {
                let (d, w, tw, tf) = (num(3) / 2.0, num(4) / 2.0, num(5), num(6));
                vec![vec![(-w, -d), (w, -d), (w, -d + tf), (-w + tw, -d + tf), (-w + tw, d - tf), (w, d - tf), (w, d), (-w, d)]]
            }
            "IFCCSHAPEPROFILEDEF" => {
                let (d, w, t) = (num(3) / 2.0, num(4) / 2.0, num(5));
                vec![vec![(-w, -d), (w, -d), (w, -d + t), (-w + t, -d + t), (-w + t, d - t), (w, d - t), (w, d), (-w, d)]]
            }
            "IFCTSHAPEPROFILEDEF" => {
                let (d, w, tw, tf) = (num(3) / 2.0, num(4) / 2.0, num(5) / 2.0, num(6));
                vec![vec![(-tw, -d), (tw, -d), (tw, d - tf), (w, d - tf), (w, d), (-w, d), (-w, d - tf), (-tw, d - tf)]]
            }
            "IFCZSHAPEPROFILEDEF" => {
                let (d, w, tw, tf) = (num(3) / 2.0, num(4), num(5) / 2.0, num(6));
                vec![vec![(-w + tw, -d), (tw, -d), (tw, d - tf), (w - tw, d - tf), (w - tw, d), (-tw, d), (-tw, -d + tf), (-w + tw, -d + tf)]]
            }
            "IFCARBITRARYCLOSEDPROFILEDEF" | "IFCARBITRARYPROFILEDEFWITHVOIDS" => {
                let mut v = vec![self.curve2d(e.arg(2))];
                if e.ty == "IFCARBITRARYPROFILEDEFWITHVOIDS" {
                    for c in e.arg(3).as_list().unwrap_or(&[]) {
                        v.push(self.curve2d(c));
                    }
                }
                return v.into_iter().filter(|p| p.len() >= 3).collect();
            }
            "IFCDERIVEDPROFILEDEF" => {
                // (ProfileType, ProfileName, ParentProfile, Operator, Label)
                let parent = self.profile(e.arg(2));
                let op = self.transform_operator(e.arg(3));
                return parent
                    .into_iter()
                    .map(|p| p.into_iter().map(|(x, y)| { let q = op.apply(v3(x, y, 0.0)); (q.x, q.y) }).collect())
                    .collect();
            }
            "IFCCOMPOSITEPROFILEDEF" => {
                let mut v = Vec::new();
                for p in e.arg(2).as_list().unwrap_or(&[]) {
                    v.extend(self.profile(p));
                }
                return v;
            }
            other => {
                self.warn(format!("Unsupported profile {}", pretty_class(other)));
                return Vec::new();
            }
        };
        let xf = pos(self);
        for p in &mut polys {
            for q in p.iter_mut() {
                let r = xf.apply(v3(q.0, q.1, 0.0));
                *q = (r.x, r.y);
            }
        }
        polys
    }

    fn curve2d(&mut self, v: &Value) -> Vec<(f64, f64)> {
        self.curve3d(v, 0).into_iter().map(|p| (p.x, p.y)).collect()
    }

    fn curve3d(&mut self, v: &Value, depth: usize) -> Vec<V3> {
        let Some((_, e)) = self.ent(v) else { return Vec::new() };
        if depth > 16 {
            return Vec::new();
        }
        match e.ty.as_str() {
            "IFCPOLYLINE" => e.arg(0).as_list().unwrap_or(&[]).iter().filter_map(|p| self.point3(p)).collect(),
            "IFCINDEXEDPOLYCURVE" => {
                let pts = self.coord_list(e.arg(0));
                let segs = e.arg(1).as_list();
                let mut out: Vec<V3> = Vec::new();
                match segs {
                    None | Some([]) => out = pts.clone(),
                    Some(segs) => {
                        for s in segs {
                            let (name, inner) = match s {
                                Value::Typed(n, i) => (n.as_str(), i.as_ref()),
                                _ => continue,
                            };
                            let idx: Vec<usize> = inner.as_list().unwrap_or(&[]).iter().filter_map(|x| x.as_f64()).map(|x| x as usize).collect();
                            let get = |i: usize| pts.get(i.wrapping_sub(1)).copied();
                            if name == "IFCARCINDEX" && idx.len() == 3 {
                                if let (Some(a), Some(b), Some(c)) = (get(idx[0]), get(idx[1]), get(idx[2])) {
                                    out.extend(arc3(a, b, c, self.circle_segments));
                                }
                            } else {
                                out.extend(idx.iter().filter_map(|&i| get(i)));
                            }
                        }
                    }
                }
                out
            }
            "IFCCOMPOSITECURVE" | "IFCCOMPOSITECURVEONSURFACE" | "IFCGRADIENTCURVE" | "IFCSEGMENTEDREFERENCECURVE" => {
                let mut out: Vec<V3> = Vec::new();
                let segs: Vec<Value> = e.arg(0).as_list().unwrap_or(&[]).to_vec();
                for s in segs {
                    let Some((_, seg)) = self.ent(&s) else { continue };
                    if seg.ty == "IFCCOMPOSITECURVESEGMENT" || seg.ty == "IFCREPARAMETRISEDCOMPOSITECURVESEGMENT" {
                        let same = seg.arg(1).as_bool().unwrap_or(true);
                        let mut c = self.curve3d(seg.arg(2), depth + 1);
                        if !same {
                            c.reverse();
                        }
                        out.extend(c);
                    } else {
                        self.warn("Unsupported curve segment type");
                    }
                }
                out
            }
            "IFCTRIMMEDCURVE" => {
                let Some((_, basis)) = self.ent(e.arg(0)) else { return Vec::new() };
                let sense = e.arg(3).as_bool().unwrap_or(true);
                if basis.ty == "IFCCIRCLE" || basis.ty == "IFCELLIPSE" {
                    let xf = self.axis2placement(basis.arg(0));
                    let (ra, rb) = if basis.ty == "IFCCIRCLE" {
                        let r = basis.arg(1).as_f64().unwrap_or(0.0) * self.scale;
                        (r, r)
                    } else {
                        (basis.arg(1).as_f64().unwrap_or(0.0) * self.scale, basis.arg(2).as_f64().unwrap_or(0.0) * self.scale)
                    };
                    let param = |trim: &Value, ctx: &Self| -> Option<f64> {
                        let l = trim.as_list()?;
                        // prefer parameter value
                        for t in l {
                            if let Value::Typed(n, inner) = t {
                                if n == "IFCPARAMETERVALUE" {
                                    let deg = inner.as_f64()?;
                                    // IFC2x3 often degrees; heuristic: |value| > 2pi+eps => degrees
                                    return Some(if deg.abs() > 2.0 * PI + 1e-6 || ctx.f.schema.contains("2X3") { deg.to_radians() } else { deg });
                                }
                            }
                        }
                        for t in l {
                            if let Some(p) = ctx.point3(t) {
                                let inv = p - xf.t;
                                let lx = inv.dot(xf.x) / ra.max(1e-12);
                                let ly = inv.dot(xf.y) / rb.max(1e-12);
                                return Some(ly.atan2(lx));
                            }
                        }
                        None
                    };
                    let (Some(mut t1), Some(mut t2)) = (param(e.arg(1), self), param(e.arg(2), self)) else {
                        return Vec::new();
                    };
                    if !sense {
                        std::mem::swap(&mut t1, &mut t2);
                    }
                    while t2 <= t1 {
                        t2 += 2.0 * PI;
                    }
                    let nseg = ((t2 - t1) / (2.0 * PI) * self.circle_segments as f64).ceil().max(2.0) as usize;
                    let mut pts: Vec<V3> = (0..=nseg)
                        .map(|i| {
                            let t = t1 + (t2 - t1) * i as f64 / nseg as f64;
                            xf.apply(v3(ra * t.cos(), rb * t.sin(), 0.0))
                        })
                        .collect();
                    if !sense {
                        pts.reverse();
                    }
                    pts
                } else if basis.ty == "IFCLINE" {
                    let mut pts = Vec::new();
                    for t in [e.arg(1), e.arg(2)] {
                        if let Some(l) = t.as_list() {
                            if let Some(p) = l.iter().find_map(|x| self.point3(x)) {
                                pts.push(p);
                            }
                        }
                    }
                    if !sense {
                        pts.reverse();
                    }
                    pts
                } else {
                    let mut c = self.curve3d(e.arg(0), depth + 1);
                    if !sense {
                        c.reverse();
                    }
                    c
                }
            }
            "IFCCIRCLE" => {
                let xf = self.axis2placement(e.arg(0));
                let r = e.arg(1).as_f64().unwrap_or(0.0) * self.scale;
                circle_pts(r, self.circle_segments).into_iter().map(|(x, y)| xf.apply(v3(x, y, 0.0))).collect()
            }
            "IFCELLIPSE" => {
                let xf = self.axis2placement(e.arg(0));
                let a = e.arg(1).as_f64().unwrap_or(0.0) * self.scale;
                let b = e.arg(2).as_f64().unwrap_or(0.0) * self.scale;
                let n = self.circle_segments;
                (0..n).map(|i| { let t = 2.0 * PI * i as f64 / n as f64; xf.apply(v3(a * t.cos(), b * t.sin(), 0.0)) }).collect()
            }
            other => {
                self.warn(format!("Unsupported curve {}", pretty_class(other)));
                Vec::new()
            }
        }
    }

    // ------------------------------------------------------------- solids

    fn extruded(&mut self, e: &Entity) -> Mesh {
        // (SweptArea, Position, ExtrudedDirection, Depth)
        let mut polys = self.profile(e.arg(0));
        let pos = if e.arg(1).is_null() { Xf::IDENTITY } else { self.axis2placement(e.arg(1)) };
        let dir = self.dir3(e.arg(2)).unwrap_or(v3(0.0, 0.0, 1.0));
        let depth = e.arg(3).as_f64().unwrap_or(0.0) * self.scale;
        for p in &mut polys {
            dedup_closed(p);
        }
        polys.retain(|p| p.len() >= 3);
        if polys.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let mut m = extrude_profile(&polys, dir, depth);
        for p in &mut m.0 {
            *p = pos.apply(*p);
        }
        m
    }

    fn revolved(&mut self, e: &Entity) -> Mesh {
        // (SweptArea, Position, Axis(IfcAxis1Placement), Angle)
        let polys = self.profile(e.arg(0));
        let pos = if e.arg(1).is_null() { Xf::IDENTITY } else { self.axis2placement(e.arg(1)) };
        let Some((_, ax)) = self.ent(e.arg(2)) else { return (Vec::new(), Vec::new()) };
        let ao = self.point3(ax.arg(0)).unwrap_or_default();
        let ad = self.dir3(ax.arg(1)).unwrap_or(v3(0.0, 0.0, 1.0));
        let mut ang = e.arg(3).as_f64().unwrap_or(2.0 * PI);
        if ang.abs() > 2.0 * PI + 1e-6 || self.f.schema.contains("2X3") {
            ang = ang.to_radians();
        }
        let nseg = ((ang.abs() / (2.0 * PI)) * self.circle_segments as f64).ceil().max(4.0) as usize;
        let mut m: Mesh = (Vec::new(), Vec::new());
        let rot = |p: V3, a: f64| -> V3 {
            // Rodrigues around axis through ao with direction ad
            let v = p - ao;
            let (c, s) = (a.cos(), a.sin());
            ao + v * c + ad.cross(v) * s + ad * (ad.dot(v) * (1.0 - c))
        };
        for poly in &polys {
            let pts: Vec<V3> = poly.iter().map(|&(x, y)| v3(x, y, 0.0)).collect();
            let n = pts.len();
            for k in 0..nseg {
                let a0 = ang * k as f64 / nseg as f64;
                let a1 = ang * (k + 1) as f64 / nseg as f64;
                for i in 0..n {
                    let p = pts[i];
                    let q = pts[(i + 1) % n];
                    let base = m.0.len() as u32;
                    m.0.extend([rot(p, a0), rot(q, a0), rot(q, a1), rot(p, a1)]);
                    m.1.push([base, base + 1, base + 2]);
                    m.1.push([base, base + 2, base + 3]);
                }
            }
        }
        if ang.abs() < 2.0 * PI - 1e-6 {
            // caps
            let cap0 = triangulate_2d(&polys);
            let base = m.0.len() as u32;
            let flat: Vec<V3> = polys.iter().flatten().map(|&(x, y)| v3(x, y, 0.0)).collect();
            m.0.extend(flat.iter().copied());
            for t in &cap0 {
                m.1.push([t[0] + base, t[2] + base, t[1] + base]);
            }
            let base = m.0.len() as u32;
            m.0.extend(flat.iter().map(|p| rot(*p, ang)));
            for t in &cap0 {
                m.1.push([t[0] + base, t[1] + base, t[2] + base]);
            }
        }
        for p in &mut m.0 {
            *p = pos.apply(*p);
        }
        m
    }

    fn swept_disk(&mut self, e: &Entity) -> Mesh {
        let path = self.curve3d(e.arg(0), 0);
        let r = e.arg(1).as_f64().unwrap_or(0.0) * self.scale;
        let mut m: Mesh = (Vec::new(), Vec::new());
        if path.len() < 2 || r <= 0.0 {
            return m;
        }
        let n = 12usize;
        for w in path.windows(2) {
            let (a, b) = (w[0], w[1]);
            let d = (b - a).norm();
            if (b - a).len() < 1e-9 {
                continue;
            }
            let up = if d.z.abs() < 0.9 { v3(0.0, 0.0, 1.0) } else { v3(1.0, 0.0, 0.0) };
            let u = d.cross(up).norm();
            let v = d.cross(u);
            let base = m.0.len() as u32;
            for i in 0..n {
                let t = 2.0 * PI * i as f64 / n as f64;
                let o = u * (r * t.cos()) + v * (r * t.sin());
                m.0.push(a + o);
                m.0.push(b + o);
            }
            for i in 0..n as u32 {
                let j = (i + 1) % n as u32;
                m.1.push([base + 2 * i, base + 2 * j, base + 2 * j + 1]);
                m.1.push([base + 2 * i, base + 2 * j + 1, base + 2 * i + 1]);
            }
        }
        m
    }

    fn boolean(&mut self, e: &Entity, depth: usize) -> Mesh {
        // (Operator, FirstOperand, SecondOperand)
        let op = e.arg(0).as_enum().unwrap_or("DIFFERENCE").to_string();
        let first = match e.arg(1).as_ref_id() {
            Some(r) => self.item_mesh(r, depth + 1),
            None => return (Vec::new(), Vec::new()),
        };
        let Some((sid, second)) = self.ent(e.arg(2)) else { return first };
        match op.as_str() {
            "UNION" => {
                let mut m = first;
                let s = self.item_mesh(sid, depth + 1);
                append(&mut m, &s, &Xf::IDENTITY);
                m
            }
            "DIFFERENCE" => {
                if second.ty == "IFCHALFSPACESOLID" || second.ty == "IFCPOLYGONALBOUNDEDHALFSPACE" || second.ty == "IFCBOXEDHALFSPACE" {
                    self.clip_halfspace(first, second)
                } else {
                    self.warn("Boolean difference with solids ignored (e.g. openings)");
                    first
                }
            }
            _ => {
                self.warn("Boolean intersection ignored");
                first
            }
        }
    }

    fn clip_halfspace(&mut self, mesh: Mesh, hs: &Entity) -> Mesh {
        // BaseSurface IfcPlane(Position), AgreementFlag
        let Some((_, plane)) = self.ent(hs.arg(0)) else { return mesh };
        if plane.ty != "IFCPLANE" {
            self.warn("Half space with non-planar base surface ignored");
            return mesh;
        }
        let pxf = self.axis2placement(plane.arg(0));
        let agreement = hs.arg(1).as_bool().unwrap_or(true);
        // Material of half space lies opposite to the normal if agreement = true.
        // Difference removes half-space material, so we keep the side where s > 0 (agreement) or s < 0.
        let n = if agreement { pxf.z } else { -pxf.z };
        let o = pxf.t;
        // Polygonal boundary (prism along the boundary placement's z)
        let boundary: Option<(Xf, Vec<(f64, f64)>)> = if hs.ty == "IFCPOLYGONALBOUNDEDHALFSPACE" {
            let bxf = self.axis2placement(hs.arg(2));
            let poly = self.curve2d(hs.arg(3));
            if poly.len() >= 3 { Some((bxf, poly)) } else { None }
        } else {
            None
        };
        let inside_boundary = |p: V3| -> bool {
            match &boundary {
                None => true,
                Some((bxf, poly)) => {
                    let d = p - bxf.t;
                    point_in_poly((d.dot(bxf.x), d.dot(bxf.y)), poly)
                }
            }
        };
        let (verts, tris) = mesh;
        let mut out: Mesh = (Vec::new(), Vec::new());
        let sd = |p: V3| (p - o).dot(n);
        for t in &tris {
            let p = [verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize]];
            let d = [sd(p[0]), sd(p[1]), sd(p[2])];
            // split triangle by plane into keep (d >= 0) and remove parts
            let (keep, remove) = split_tri(p, d);
            for poly in keep {
                push_fan(&mut out, &poly);
            }
            if boundary.is_some() {
                for poly in remove {
                    let c = poly.iter().fold(V3::default(), |a, b| a + *b) * (1.0 / poly.len() as f64);
                    if !inside_boundary(c) {
                        push_fan(&mut out, &poly);
                    }
                }
            }
        }
        out
    }
}

fn split_tri(p: [V3; 3], d: [f64; 3]) -> (Vec<Vec<V3>>, Vec<Vec<V3>>) {
    let mut pos = Vec::new();
    let mut neg = Vec::new();
    for i in 0..3 {
        let j = (i + 1) % 3;
        let (a, b, da, db) = (p[i], p[j], d[i], d[j]);
        if da >= 0.0 {
            pos.push(a);
        } else {
            neg.push(a);
        }
        if (da >= 0.0) != (db >= 0.0) {
            let t = da / (da - db);
            let x = a + (b - a) * t;
            pos.push(x);
            neg.push(x);
        }
    }
    let k = if pos.len() >= 3 { vec![pos] } else { vec![] };
    let r = if neg.len() >= 3 { vec![neg] } else { vec![] };
    (k, r)
}

fn push_fan(m: &mut Mesh, poly: &[V3]) {
    let base = m.0.len() as u32;
    m.0.extend_from_slice(poly);
    for i in 1..poly.len() as u32 - 1 {
        m.1.push([base, base + i, base + i + 1]);
    }
}

pub fn point_in_poly(p: (f64, f64), poly: &[(f64, f64)]) -> bool {
    let mut inside = false;
    let n = poly.len();
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = poly[i];
        let (xj, yj) = poly[j];
        if (yi > p.1) != (yj > p.1) && p.0 < (xj - xi) * (p.1 - yi) / (yj - yi) + xi {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn circle_pts(r: f64, n: usize) -> Vec<(f64, f64)> {
    circle_pts2(r, n)
}

fn circle_pts2(r: f64, n: usize) -> Vec<(f64, f64)> {
    (0..n)
        .map(|i| {
            let t = 2.0 * PI * i as f64 / n as f64;
            (r * t.cos(), r * t.sin())
        })
        .collect()
}

fn arc3(a: V3, b: V3, c: V3, segs: usize) -> Vec<V3> {
    // circle through 3 points in the XY plane (2D index curves) - general 3D via plane
    let ab = b - a;
    let ac = c - a;
    let n = ab.cross(ac);
    let nl2 = n.dot(n);
    if nl2 < 1e-20 {
        return vec![a, b, c];
    }
    let center = a + (n.cross(ab) * ac.dot(ac) + ac.cross(n) * ab.dot(ab)) * (1.0 / (2.0 * nl2));
    let r = (a - center).len();
    let u = (a - center).norm();
    let w = n.norm();
    let v = w.cross(u);
    let ang = |p: V3| {
        let d = p - center;
        let mut t = d.dot(v).atan2(d.dot(u));
        if t < 0.0 {
            t += 2.0 * PI;
        }
        t
    };
    let tb = ang(b);
    let tc = ang(c);
    let _ = tb;
    let total = tc; // since orientation by n goes a->b->c counterclockwise
    let k = ((total / (2.0 * PI)) * segs as f64).ceil().max(2.0) as usize;
    (0..=k)
        .map(|i| {
            let t = total * i as f64 / k as f64;
            center + u * (r * t.cos()) + v * (r * t.sin())
        })
        .collect()
}

fn dedup_closed(p: &mut Vec<(f64, f64)>) {
    p.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-9);
    while p.len() > 1 {
        let (f, l) = (p[0], p[p.len() - 1]);
        if (f.0 - l.0).abs() < 1e-9 && (f.1 - l.1).abs() < 1e-9 {
            p.pop();
        } else {
            break;
        }
    }
}

fn signed_area(p: &[(f64, f64)]) -> f64 {
    let n = p.len();
    (0..n).map(|i| {
        let (a, b) = (p[i], p[(i + 1) % n]);
        a.0 * b.1 - b.0 * a.1
    }).sum::<f64>() * 0.5
}

/// Triangulate polygons (outer + holes). Indices refer to the flattened point list.
fn triangulate_2d(polys: &[Vec<(f64, f64)>]) -> Vec<[u32; 3]> {
    if polys.is_empty() {
        return Vec::new();
    }
    let mut data: Vec<f64> = Vec::new();
    let mut holes: Vec<usize> = Vec::new();
    for (i, p) in polys.iter().enumerate() {
        if i > 0 {
            holes.push(data.len() / 2);
        }
        for q in p {
            data.push(q.0);
            data.push(q.1);
        }
    }
    let idx = earcutr::earcut(&data, &holes, 2).unwrap_or_default();
    let outer_ccw = signed_area(&polys[0]) >= 0.0;
    let mut out = Vec::with_capacity(idx.len() / 3);
    for t in idx.chunks_exact(3) {
        let (a, b, c) = (t[0] as u32, t[1] as u32, t[2] as u32);
        // ensure CCW orientation (normal +Z)
        let pa = (data[2 * t[0]], data[2 * t[0] + 1]);
        let pb = (data[2 * t[1]], data[2 * t[1] + 1]);
        let pc = (data[2 * t[2]], data[2 * t[2] + 1]);
        let cr = (pb.0 - pa.0) * (pc.1 - pa.1) - (pb.1 - pa.1) * (pc.0 - pa.0);
        let _ = outer_ccw;
        if cr >= 0.0 {
            out.push([a, b, c]);
        } else {
            out.push([a, c, b]);
        }
    }
    out
}

fn extrude_profile(polys: &[Vec<(f64, f64)>], dir: V3, depth: f64) -> Mesh {
    let mut m: Mesh = (Vec::new(), Vec::new());
    let off = dir * depth;
    let flip = depth * dir.z < 0.0; // keep outward normals
    // side walls
    for (pi, p) in polys.iter().enumerate() {
        let area = signed_area(p);
        // outer should be CCW, holes CW for outward walls
        let ccw = area >= 0.0;
        let want_ccw = pi == 0;
        let n = p.len();
        for i in 0..n {
            let (mut a, mut b) = (p[i], p[(i + 1) % n]);
            if ccw != want_ccw {
                std::mem::swap(&mut a, &mut b);
            }
            let a0 = v3(a.0, a.1, 0.0);
            let b0 = v3(b.0, b.1, 0.0);
            let base = m.0.len() as u32;
            m.0.extend([a0, b0, b0 + off, a0 + off]);
            if flip {
                m.1.push([base, base + 2, base + 1]);
                m.1.push([base, base + 3, base + 2]);
            } else {
                m.1.push([base, base + 1, base + 2]);
                m.1.push([base, base + 2, base + 3]);
            }
        }
    }
    // caps
    let tris = triangulate_2d(polys);
    let flat: Vec<V3> = polys.iter().flatten().map(|&(x, y)| v3(x, y, 0.0)).collect();
    let base = m.0.len() as u32;
    m.0.extend(flat.iter().copied());
    for t in &tris {
        if flip {
            m.1.push([t[0] + base, t[1] + base, t[2] + base]);
        } else {
            m.1.push([t[0] + base, t[2] + base, t[1] + base]);
        }
    }
    let base = m.0.len() as u32;
    m.0.extend(flat.iter().map(|p| *p + off));
    for t in &tris {
        if flip {
            m.1.push([t[0] + base, t[2] + base, t[1] + base]);
        } else {
            m.1.push([t[0] + base, t[1] + base, t[2] + base]);
        }
    }
    m
}

/// Triangulate a planar 3D polygon with holes by projecting onto its best-fit plane.
fn triangulate_3d(outer: &[V3], inners: &[Vec<V3>], m: &mut Mesh) {
    let mut outer: Vec<V3> = outer.to_vec();
    outer.dedup_by(|a, b| (*a - *b).len() < 1e-9);
    if outer.len() > 1 && (outer[0] - outer[outer.len() - 1]).len() < 1e-9 {
        outer.pop();
    }
    if outer.len() < 3 {
        return;
    }
    if outer.len() == 3 && inners.is_empty() {
        let base = m.0.len() as u32;
        m.0.extend_from_slice(&outer);
        m.1.push([base, base + 1, base + 2]);
        return;
    }
    // Newell normal
    let mut n = V3::default();
    for i in 0..outer.len() {
        let (a, b) = (outer[i], outer[(i + 1) % outer.len()]);
        n.x += (a.y - b.y) * (a.z + b.z);
        n.y += (a.z - b.z) * (a.x + b.x);
        n.z += (a.x - b.x) * (a.y + b.y);
    }
    if n.len() < 1e-15 {
        return;
    }
    let n = n.norm();
    let u = if n.x.abs() < 0.9 { v3(1.0, 0.0, 0.0) } else { v3(0.0, 1.0, 0.0) };
    let u = (u - n * u.dot(n)).norm();
    let v = n.cross(u);
    let o = outer[0];
    let proj = |p: &V3| ((*p - o).dot(u), (*p - o).dot(v));
    let mut polys2: Vec<Vec<(f64, f64)>> = vec![outer.iter().map(proj).collect()];
    let mut all3: Vec<V3> = outer.clone();
    for h in inners {
        if h.len() >= 3 {
            polys2.push(h.iter().map(proj).collect());
            all3.extend_from_slice(h);
        }
    }
    let data: Vec<f64> = polys2.iter().flatten().flat_map(|p| [p.0, p.1]).collect();
    let mut holes = Vec::new();
    let mut c = 0;
    for (i, p) in polys2.iter().enumerate() {
        if i > 0 {
            holes.push(c);
        }
        c += p.len();
    }
    let idx = earcutr::earcut(&data, &holes, 2).unwrap_or_default();
    let base = m.0.len() as u32;
    m.0.extend_from_slice(&all3);
    for t in idx.chunks_exact(3) {
        // orient consistent with Newell normal (CCW in (u,v) == normal n)
        let (pa, pb, pc) = (polys_idx(&data, t[0]), polys_idx(&data, t[1]), polys_idx(&data, t[2]));
        let cr = (pb.0 - pa.0) * (pc.1 - pa.1) - (pb.1 - pa.1) * (pc.0 - pa.0);
        if cr >= 0.0 {
            m.1.push([base + t[0] as u32, base + t[1] as u32, base + t[2] as u32]);
        } else {
            m.1.push([base + t[0] as u32, base + t[2] as u32, base + t[1] as u32]);
        }
    }
}

fn polys_idx(data: &[f64], i: usize) -> (f64, f64) {
    (data[2 * i], data[2 * i + 1])
}
