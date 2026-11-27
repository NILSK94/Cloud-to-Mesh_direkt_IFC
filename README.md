# Cloud-to-Mesh direkt IFC

[English](#english) | [Deutsch](#deutsch)

## English

Compares IFC building models directly with point clouds (LAS/LAZ/E57/PLY/XYZ): point-to-surface distances, RMSE per threshold, deviation heatmaps.

### Build & run
Requires [Rust](https://rustup.rs)
```
cargo build --release
target/release/ifc_cloud_compare      # GUI
target/release/icc_cli --help         # command line / batch
```

CLI example:
```
icc_cli --ifc model.ifc --cloud scan.laz --unit cm --out results
```

### Limitations
Openings (windows/doors) are not cut out of walls; NURBS geometry is not supported.

## Deutsch

Vergleicht IFC-Gebäudemodelle direkt mit Punktwolken (LAS/LAZ/E57/PLY/XYZ): Punkt-zu-Fläche-Abstände, RMSE je Schwellwert, Abweichungs-Heatmaps.

### Build & Start
Voraussetzung: [Rust](https://rustup.rs)
```
cargo build --release
target/release/ifc_cloud_compare      # GUI
target/release/icc_cli --help         # Kommandozeile / Batch
```

Beispiel CLI:
```
icc_cli --ifc modell.ifc --cloud scan.laz --unit cm --out ergebnisse
```

### Einschränkungen
Öffnungen (Fenster/Türen) werden nicht aus Wänden geschnitten, NURBS-Geometrie wird nicht unterstützt.
