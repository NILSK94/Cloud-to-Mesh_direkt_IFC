#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Colormap {
    Turbo,
    Jet,
    Viridis,
    GreenYellowRed,
    BlueWhiteRed,
}

impl Colormap {
    pub const ALL: [Colormap; 5] = [Colormap::Turbo, Colormap::Jet, Colormap::Viridis, Colormap::GreenYellowRed, Colormap::BlueWhiteRed];
    pub fn name(self) -> &'static str {
        match self {
            Colormap::Turbo => "Turbo",
            Colormap::Jet => "Jet (rainbow)",
            Colormap::Viridis => "Viridis",
            Colormap::GreenYellowRed => "Green-Yellow-Red",
            Colormap::BlueWhiteRed => "Blue-White-Red (diverging)",
        }
    }

    /// t in [0,1]
    pub fn eval(self, t: f32) -> [u8; 3] {
        let t = t.clamp(0.0, 1.0);
        match self {
            Colormap::Turbo => turbo(t),
            Colormap::Jet => {
                let r = (1.5 - (4.0 * t - 3.0).abs()).clamp(0.0, 1.0);
                let g = (1.5 - (4.0 * t - 2.0).abs()).clamp(0.0, 1.0);
                let b = (1.5 - (4.0 * t - 1.0).abs()).clamp(0.0, 1.0);
                [(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8]
            }
            Colormap::Viridis => lerp_table(&VIRIDIS, t),
            Colormap::GreenYellowRed => lerp_table(&[[26, 150, 65], [166, 217, 106], [255, 255, 191], [253, 174, 97], [215, 25, 28]], t),
            Colormap::BlueWhiteRed => lerp_table(&[[33, 102, 172], [103, 169, 207], [247, 247, 247], [239, 138, 98], [178, 24, 43]], t),
        }
    }
}

fn lerp_table(tab: &[[u8; 3]], t: f32) -> [u8; 3] {
    let n = tab.len() - 1;
    let x = t * n as f32;
    let i = (x.floor() as usize).min(n - 1);
    let f = x - i as f32;
    let a = tab[i];
    let b = tab[i + 1];
    [
        (a[0] as f32 + (b[0] as f32 - a[0] as f32) * f) as u8,
        (a[1] as f32 + (b[1] as f32 - a[1] as f32) * f) as u8,
        (a[2] as f32 + (b[2] as f32 - a[2] as f32) * f) as u8,
    ]
}

const VIRIDIS: [[u8; 3]; 9] = [
    [68, 1, 84],
    [71, 44, 122],
    [59, 81, 139],
    [44, 113, 142],
    [33, 144, 141],
    [39, 173, 129],
    [92, 200, 99],
    [170, 220, 50],
    [253, 231, 37],
];

fn turbo(x: f32) -> [u8; 3] {
    // Polynomial approximation of Google's Turbo colormap
    let x = x as f64;
    let r = 0.13572138 + x * (4.61539260 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))));
    let g = 0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))));
    let b = 0.10667330 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))));
    [(r.clamp(0.0, 1.0) * 255.0) as u8, (g.clamp(0.0, 1.0) * 255.0) as u8, (b.clamp(0.0, 1.0) * 255.0) as u8]
}
