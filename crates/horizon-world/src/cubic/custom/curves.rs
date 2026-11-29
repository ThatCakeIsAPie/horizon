//! The terrain's shaping curves (Horizon extension: `terrainHeightCurve`,
//! `terrainRoughnessCurve`, `terrainHillsCurve`), drag curves over the
//! blended biome terrain, the way modern Minecraft shapes its terrain with
//! splines.
//!
//! The height and roughness curves read the blended biome height in the
//! biome table's units (deep ocean -1.8, ocean -1, river -0.5, plains 0.125,
//! hills 0.45, mountains 1 and up): an ocean to coast to inland to mountain
//! scale. The hills curve reads the blended height variation (0 flat to 1.225
//! rugged). Each curve is piecewise linear and held flat past its first and
//! last points ([`UserFunction::get_clamped`]).
//!
//! * height: the terrain's base height in blocks (in place of
//!   `heightFactor * h + heightOffset`);
//! * roughness: a multiplier on the height variation;
//! * hills: the height variation in blocks (in place of
//!   `heightVariationFactor * v + heightVariationOffset`).
//!
//! A curve left out is today's formula exactly, so a world without curves
//! generates as before. The curves apply at the blend's corners, in the CPU
//! blend ([`super::biomes::BiomeBlend`]) and in the far view's GPU biome pass
//! and its CPU twin ([`TerrainCurves::gpu_words`], [`eval_words`]), so the
//! terrain near and far and the density bounds see the same columns.

use super::biomes::{convert_height, convert_variation};
use super::settings::{CustomGeneratorSettings, UserFunction};

/// The blended biome height's range: the table's lowest and highest base
/// height (a blend is a positive-weighted mean of them).
pub const BIOME_HEIGHT_RANGE: [f64; 2] = [-1.8, 1.5];
/// The blended biome height variation's range.
pub const BIOME_VARIATION_RANGE: [f64; 2] = [0.0, 1.225];
/// The most points a terrain curve may have.
pub const MAX_CURVE_POINTS: usize = 32;
/// The words before the curves' points in [`TerrainCurves::gpu_words`].
pub const GPU_HEADER_WORDS: usize = 8;

/// Where the editor puts the height and roughness curves' points: the biome
/// table's landmarks (deep ocean, ocean, river, plains, hills, mountains, the
/// top).
pub const HEIGHT_POINTS: [f64; 7] = [-1.8, -1.0, -0.5, 0.125, 0.45, 1.0, 1.5];
/// Where the editor puts the hills curve's points.
pub const HILLS_POINTS: [f64; 5] = [0.0, 0.3, 0.6, 0.9, 1.225];

/// The compiled curves of one generator.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TerrainCurves {
    height: Option<UserFunction>,
    roughness: Option<UserFunction>,
    hills: Option<UserFunction>,
    /// `heightFactor`, `heightOffset`, `heightVariationFactor`,
    /// `heightVariationOffset`: the curves' blocks go back into the density's
    /// units through them.
    hf: f64,
    ho: f64,
    vf: f64,
    vo: f64,
}

fn set(c: &Option<UserFunction>) -> Option<UserFunction> {
    c.as_ref().filter(|f| !f.0.is_empty()).cloned()
}

impl TerrainCurves {
    pub fn new(s: &CustomGeneratorSettings) -> Self {
        Self {
            height: set(&s.terrain_height_curve).filter(|_| s.height_factor != 0.0),
            roughness: set(&s.terrain_roughness_curve),
            hills: set(&s.terrain_hills_curve).filter(|_| s.height_variation_factor != 0.0),
            hf: s.height_factor,
            ho: s.height_offset,
            vf: s.height_variation_factor,
            vo: s.height_variation_offset,
        }
    }

    /// No curve: the columns are today's.
    pub fn is_identity(&self) -> bool {
        self.height.is_none() && self.roughness.is_none() && self.hills.is_none()
    }

    /// The column's `(height, volatility)` in the density's units (before
    /// `heightFactor` and `heightVariationFactor`) for a blend of raw biome
    /// height `h` and variation `v`.
    pub fn column(&self, h: f64, v: f64) -> (f64, f64) {
        let mut height = convert_height(h);
        let mut vol = convert_variation(v);
        if let Some(c) = &self.height {
            height = (c.get_clamped(h) - self.ho) / self.hf;
        }
        if let Some(c) = &self.hills {
            vol = (c.get_clamped(v) - self.vo) / self.vf;
        }
        if let Some(c) = &self.roughness {
            vol *= c.get_clamped(h).max(0.0);
        }
        (height, vol)
    }

    /// The range of [`Self::column`]'s height over every blend.
    pub fn height_range(&self) -> [f64; 2] {
        let [a, b] = BIOME_HEIGHT_RANGE;
        match &self.height {
            None => [convert_height(a), convert_height(b)],
            Some(c) => {
                let (lo, hi) = c.range_clamped(a, b);
                let (x, y) = ((lo - self.ho) / self.hf, (hi - self.ho) / self.hf);
                [x.min(y), x.max(y)]
            }
        }
    }

    /// The range of [`Self::column`]'s volatility over every blend.
    pub fn volatility_range(&self) -> [f64; 2] {
        let [a, b] = BIOME_VARIATION_RANGE;
        let (p0, p1) = match &self.hills {
            None => (convert_variation(a), convert_variation(b)),
            Some(c) => {
                let (lo, hi) = c.range_clamped(a, b);
                let (x, y) = ((lo - self.vo) / self.vf, (hi - self.vo) / self.vf);
                (x.min(y), x.max(y))
            }
        };
        let Some(c) = &self.roughness else {
            return [p0, p1];
        };
        let [ha, hb] = BIOME_HEIGHT_RANGE;
        let (lo, hi) = c.range_clamped(ha, hb);
        let (r0, r1) = (lo.max(0.0), hi.max(0.0));
        let products = [p0 * r0, p0 * r1, p1 * r0, p1 * r1];
        [
            products.iter().copied().fold(f64::INFINITY, f64::min),
            products.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        ]
    }

    /// The curves for the far view's GPU biome pass as `f32` values: a header
    /// of [`GPU_HEADER_WORDS`] (the height, roughness and hills curves' point
    /// counts, 0 for one not set, then `heightFactor`, `heightOffset`,
    /// `heightVariationFactor`, `heightVariationOffset`, 0), then each set
    /// curve's points as `x, y` pairs, in that order. Empty with no curve.
    pub fn gpu_words(&self) -> Vec<f32> {
        if self.is_identity() {
            return Vec::new();
        }
        let curves = [&self.height, &self.roughness, &self.hills];
        let count = |c: &Option<UserFunction>| {
            c.as_ref().map_or(0, |f| f.0.len().min(MAX_CURVE_POINTS)) as f32
        };
        let mut out = vec![
            count(curves[0]),
            count(curves[1]),
            count(curves[2]),
            self.hf as f32,
            self.ho as f32,
            self.vf as f32,
            self.vo as f32,
            0.0,
        ];
        for c in curves.into_iter().flatten() {
            for p in c.0.iter().take(MAX_CURVE_POINTS) {
                out.push(p.y as f32);
                out.push(p.v as f32);
            }
        }
        out
    }
}

/// One curve of [`TerrainCurves::gpu_words`] at `x`, in `f32` as the GPU pass
/// computes it (`biome_gen.wgsl`'s `curve_at`): `n` points from `start`.
fn curve_words(w: &[f32], start: usize, n: usize, x: f32) -> f32 {
    let px = |i: usize| w[start + 2 * i];
    let py = |i: usize| w[start + 2 * i + 1];
    if n == 1 {
        return py(0);
    }
    let x = x.clamp(px(0), px(n - 1));
    let mut i = 1;
    while i < n - 1 && x > px(i) {
        i += 1;
    }
    let d = px(i) - px(i - 1);
    let t = if d == 0.0 { 0.0 } else { (x - px(i - 1)) / d };
    py(i - 1) + t * (py(i) - py(i - 1))
}

/// [`TerrainCurves::column`] from its [`TerrainCurves::gpu_words`] in `f32`,
/// the GPU pass's arithmetic: `(height, volatility)` for raw `h`, `v`.
pub fn eval_words(w: &[f32], h: f32, v: f32) -> (f32, f32) {
    let mut height = h * (17.0 / 64.0) - 1.0 / 256.0;
    let mut vol = v * 2.4 + 4.0 / 15.0;
    if w.len() < GPU_HEADER_WORDS {
        return (height, vol);
    }
    let (nh, nr, nv) = (w[0] as usize, w[1] as usize, w[2] as usize);
    let (hf, ho, vf, vo) = (w[3], w[4], w[5], w[6]);
    let mut at = GPU_HEADER_WORDS;
    if nh > 0 {
        height = (curve_words(w, at, nh, h) - ho) / hf;
        at += 2 * nh;
    }
    let mut r = 1.0f32;
    if nr > 0 {
        r = curve_words(w, at, nr, h).max(0.0);
        at += 2 * nr;
    }
    if nv > 0 {
        vol = (curve_words(w, at, nv, v) - vo) / vf;
    }
    if nr > 0 {
        vol *= r;
    }
    (height, vol)
}

/// The height curve the editor starts from: today's formula as points at
/// [`HEIGHT_POINTS`] (on its line, so the same terrain).
pub fn default_height_curve(s: &CustomGeneratorSettings) -> UserFunction {
    let y = |h: f64| convert_height(h) * s.height_factor + s.height_offset;
    let pts: Vec<_> = HEIGHT_POINTS.iter().map(|&h| (h, y(h))).collect();
    UserFunction::new(&pts)
}

/// The roughness curve the editor starts from: 1 everywhere.
pub fn default_roughness_curve() -> UserFunction {
    let pts: Vec<_> = HEIGHT_POINTS.iter().map(|&h| (h, 1.0)).collect();
    UserFunction::new(&pts)
}

/// The hills curve the editor starts from: today's formula as points at
/// [`HILLS_POINTS`].
pub fn default_hills_curve(s: &CustomGeneratorSettings) -> UserFunction {
    let y = |v: f64| convert_variation(v) * s.height_variation_factor + s.height_variation_offset;
    let pts: Vec<_> = HILLS_POINTS.iter().map(|&v| (v, y(v))).collect();
    UserFunction::new(&pts)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with_defaults() -> (CustomGeneratorSettings, TerrainCurves, TerrainCurves) {
        let mut s = CustomGeneratorSettings::defaults();
        let plain = TerrainCurves::new(&s);
        s.terrain_height_curve = Some(default_height_curve(&s));
        s.terrain_roughness_curve = Some(default_roughness_curve());
        s.terrain_hills_curve = Some(default_hills_curve(&s));
        let curved = TerrainCurves::new(&s);
        (s, plain, curved)
    }

    #[test]
    fn no_curve_is_the_old_formula() {
        let (_, plain, _) = with_defaults();
        assert!(plain.is_identity());
        assert!(plain.gpu_words().is_empty());
        for i in 0..=40 {
            let h = -1.8 + 3.3 * f64::from(i) / 40.0;
            let v = 1.225 * f64::from(i) / 40.0;
            assert_eq!(plain.column(h, v), (convert_height(h), convert_variation(v)));
        }
    }

    #[test]
    fn default_curves_match_the_old_formula_by_sample() {
        let (_, plain, curved) = with_defaults();
        assert!(!curved.is_identity());
        for i in 0..=200 {
            let h = -1.8 + 3.3 * f64::from(i) / 200.0;
            let v = 1.225 * f64::from(i) / 200.0;
            let (a, b) = (plain.column(h, v), curved.column(h, v));
            assert!((a.0 - b.0).abs() < 1e-12, "height at {h}: {a:?} vs {b:?}");
            assert!((a.1 - b.1).abs() < 1e-12, "volatility at {v}: {a:?} vs {b:?}");
        }
        let (r0, r1) = (plain.height_range(), curved.height_range());
        assert!((r0[0] - r1[0]).abs() < 1e-12 && (r0[1] - r1[1]).abs() < 1e-12);
    }

    #[test]
    fn gpu_words_agree_with_the_f64_curves() {
        let (mut s, _, _) = with_defaults();
        s.terrain_height_curve = Some(UserFunction::new(&[
            (-1.8, 20.0),
            (-0.5, 50.0),
            (0.125, 66.0),
            (1.0, 160.0),
            (1.5, 200.0),
        ]));
        s.terrain_roughness_curve = Some(UserFunction::new(&[(-1.8, 0.5), (1.5, 2.0)]));
        let c = TerrainCurves::new(&s);
        let w = c.gpu_words();
        for i in 0..=100 {
            let h = -1.8 + 3.3 * f64::from(i) / 100.0;
            let v = 1.225 * f64::from(i) / 100.0;
            let (a, b) = (c.column(h, v), eval_words(&w, h as f32, v as f32));
            assert!((a.0 as f32 - b.0).abs() < 1e-4, "{a:?} {b:?}");
            assert!((a.1 as f32 - b.1).abs() < 1e-4, "{a:?} {b:?}");
        }
        // No curve: the shader's plain conversion.
        assert_eq!(eval_words(&[], 0.5, 0.25), (0.5 * (17.0 / 64.0) - 1.0 / 256.0, 0.25 * 2.4 + 4.0 / 15.0));
    }

    #[test]
    fn a_dragged_height_curve_moves_the_columns_and_the_bounds() {
        let (mut s, plain, _) = with_defaults();
        s.terrain_roughness_curve = None;
        s.terrain_hills_curve = None;
        let mut f = default_height_curve(&s);
        f.0[5].v += 100.0; // mountains 100 blocks higher
        s.terrain_height_curve = Some(f);
        let c = TerrainCurves::new(&s);
        let (h0, _) = plain.column(1.0, 0.5);
        let (h1, _) = c.column(1.0, 0.5);
        assert!(((h1 - h0) * s.height_factor - 100.0).abs() < 1e-9);
        assert!(c.height_range()[1] > plain.height_range()[1]);
        // Plains stay where they were.
        assert!((plain.column(0.125, 0.0).0 - c.column(0.125, 0.0).0).abs() < 1e-12);
    }

    #[test]
    fn curves_survive_the_settings_json_and_old_saves_have_none() {
        let (s, _, _) = with_defaults();
        let json = serde_json::to_string(&s).unwrap();
        for k in ["terrainHeightCurve", "terrainRoughnessCurve", "terrainHillsCurve"] {
            assert!(json.contains(k), "{k}");
        }
        let back: CustomGeneratorSettings = serde_json::from_str(&json).unwrap();
        assert_eq!(back.terrain_height_curve, s.terrain_height_curve);
        assert_eq!(back.terrain_hills_curve, s.terrain_hills_curve);
        let plain = serde_json::to_string(&CustomGeneratorSettings::defaults()).unwrap();
        assert!(!plain.contains("terrainHeightCurve"));
        let back: CustomGeneratorSettings = serde_json::from_str(&plain).unwrap();
        assert!(back.terrain_height_curve.is_none() && back.terrain_roughness_curve.is_none());
    }
}
