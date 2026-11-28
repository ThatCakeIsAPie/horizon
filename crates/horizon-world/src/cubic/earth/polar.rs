//! The poles of the world map ([`horizon_earth::WorldMap`]): its north and south edges.
//!
//! The elevation data (Web Mercator) ends at [`MAX_LATITUDE`] (85.0511 degrees); the reads past it give the last
//! data row. From there to the pole line (`z = -+period / 4`) is the **polar ice band**, generalised from that
//! last row and nothing else:
//!
//! * a column whose last-row ground is under the sea level is **sea ice**: the sea as usual, with its top
//!   [`POLAR_SEA_ICE_DEPTH`] blocks frozen ([`POLAR_SEA_ICE_TOP`] of ice over packed ice), biome
//!   `frozen_ocean` (`deep_frozen_ocean` under [`POLAR_DEEP_SEA_M`]);
//! * any other column is an **ice sheet** continuing the last row's height: a snow block over packed ice
//!   ([`SurfaceKind::Glacier`]) over stone, biome by height as the snowy rules have it (`frozen_peaks`,
//!   `snowy_slopes`, `snowy_plains`).
//!
//! Land cover, climate and the water atlas have no data there and are never asked for.
//!
//! **The border**: one row past each pole line ([`pole_wall_rows`]) stands a wall of barrier the whole height
//! of the world, so nothing walks or flies off the map's edges (the vanilla border stays at +-30 M east-west,
//! and the wrap moves a player first).
//!
//! **Past the pole line nothing is generated**: every block (but the wall) is air ([`SurfaceKind::Void`], surface
//! [`VOID_SURFACE_Y`]), nothing is read or fetched, and far nodes there are known to be empty at once.
//!
//! A local map has no poles: none of this applies to it.

use horizon_earth::projection::MAX_LATITUDE;

use horizon_earth::LandClass;

use super::biome::Biome;
use super::generator::{Access, EarthBlocks, EarthGenerator, Fill, Gap, Rect};
use super::surface::{GLACIER_ICE_DEPTH, SurfaceKind};

/// The latitude (absolute, degrees) past which a column is in the polar ice band: where the elevation data ends.
pub const POLAR_ICE_FROM_LATITUDE: f64 = MAX_LATITUDE;
/// Blocks of the polar sea frozen at its top (a shallower sea freezes to its bed).
pub const POLAR_SEA_ICE_DEPTH: i64 = 3;
/// Of those, the blocks of plain ice at the very top; the rest is packed ice.
pub const POLAR_SEA_ICE_TOP: i64 = 1;
/// Polar sea deeper than this (metres under sea level) is `deep_frozen_ocean`, as the ocean rule has it.
pub const POLAR_DEEP_SEA_M: f64 = 200.0;
/// The ice sheet's biome is `frozen_peaks` from this height (metres), as the snowy rule has it.
pub const POLAR_PEAKS_FROM_M: f64 = 3000.0;
/// The ice sheet's biome is `snowy_slopes` from this height (metres), else `snowy_plains`.
pub const POLAR_SLOPES_FROM_M: f64 = 1500.0;
/// The surface block height of a column past the pole line: far under any ground, so every block a world can
/// hold is over it (air), and still far from `i32::MIN` so arithmetic on it never overflows.
pub const VOID_SURFACE_Y: i32 = i32::MIN / 2;

/// Where a block row lies on the map.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolarRow {
    /// Inside the data (or a local map): the usual rules.
    Map,
    /// Between the end of the data and the pole line: polar ice.
    Ice,
    /// Past the pole line: nothing.
    Past,
}

/// What a run of rows holds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PolarRows {
    /// Some row is ice or past the pole.
    pub any: bool,
    /// Every row is ice or past the pole.
    pub all: bool,
    /// Every row is past the pole.
    pub all_past: bool,
    /// Some row is past the pole.
    pub any_past: bool,
}

/// The block rows of the world map's pole walls: the first row past the north pole line (`-pole - 1`) and the
/// first past the south one (`pole`), where the generator puts a barrier the whole height of the world so
/// nothing (players, mobs, items) walks or flies past the map's edges. `None` on a local map.
pub fn pole_wall_rows(projection: &horizon_earth::Projection) -> Option<[i32; 2]> {
    let map = projection.as_world_map()?;
    let pole = map.pole_block_z();
    Some([(-pole - 1) as i32, pole as i32])
}

/// The biome of a polar ice column whose last-row elevation is `elevation_m`, sea when `sea`.
pub fn polar_biome(elevation_m: f64, sea: bool) -> Biome {
    if sea {
        if elevation_m < -POLAR_DEEP_SEA_M {
            Biome::DeepFrozenOcean
        } else {
            Biome::FrozenOcean
        }
    } else if elevation_m >= POLAR_PEAKS_FROM_M {
        Biome::FrozenPeaks
    } else if elevation_m >= POLAR_SLOPES_FROM_M {
        Biome::SnowySlopes
    } else {
        Biome::SnowyPlains
    }
}

impl EarthGenerator {
    /// Where block row `z` lies ([`PolarRow`]); always [`PolarRow::Map`] on a local map.
    pub fn polar_row(&self, z: i32) -> PolarRow {
        let projection = self.field().projection();
        if projection.as_world_map().is_none() {
            return PolarRow::Map;
        }
        if projection.is_past_pole(i64::from(z)) {
            return PolarRow::Past;
        }
        let lat = projection.to_lat_lon(0.5, f64::from(z) + 0.5).lat;
        if lat.abs() > POLAR_ICE_FROM_LATITUDE {
            PolarRow::Ice
        } else {
            PolarRow::Map
        }
    }

    /// What the rows `z0, z0 + stride, ...` (`depth` of them) hold.
    pub fn polar_rows(&self, z0: i32, depth: usize, stride: i32) -> PolarRows {
        if self.field().projection().as_world_map().is_none() || depth == 0 {
            return PolarRows::default();
        }
        let mut out = PolarRows {
            any: false,
            all: true,
            all_past: true,
            any_past: false,
        };
        for j in 0..depth {
            let z = (i64::from(z0) + j as i64 * i64::from(stride.max(1)))
                .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            match self.polar_row(z) {
                PolarRow::Map => {
                    out.all = false;
                    out.all_past = false;
                }
                PolarRow::Ice => {
                    out.any = true;
                    out.all_past = false;
                }
                PolarRow::Past => {
                    out.any = true;
                    out.any_past = true;
                }
            }
        }
        out
    }

    /// What the block rows `z0..=z1` (either order) hold.
    pub fn polar_span(&self, z0: i32, z1: i32) -> PolarRows {
        let (a, b) = (z0.min(z1), z0.max(z1));
        if self.field().projection().as_world_map().is_none() {
            return PolarRows::default();
        }
        // The kind of row changes at most four times across the map: the ends and the rows next to the two
        // lines on each side decide it.
        let mut zs = vec![a, b];
        let pole = self
            .field()
            .projection()
            .as_world_map()
            .map_or(0, |m| m.pole_block_z())
            .clamp(0, i64::from(i32::MAX)) as i32;
        let edge = self.ice_edge_row();
        // Around the band's edge a row either side as well, against rounding in the latitude of a row.
        let edges = (-2..=1).flat_map(|d| [edge.saturating_add(d), (-edge).saturating_add(d - 1)]);
        for z in [-pole - 1, -pole, pole - 1, pole].into_iter().chain(edges) {
            if (a..=b).contains(&z) {
                zs.push(z);
            }
        }
        let mut out = PolarRows {
            any: false,
            all: true,
            all_past: true,
            any_past: false,
        };
        for z in zs {
            match self.polar_row(z) {
                PolarRow::Map => {
                    out.all = false;
                    out.all_past = false;
                }
                PolarRow::Ice => {
                    out.any = true;
                    out.all_past = false;
                }
                PolarRow::Past => {
                    out.any = true;
                    out.any_past = true;
                }
            }
        }
        out
    }

    /// The first block row south of the equator whose middle is past [`POLAR_ICE_FROM_LATITUDE`] (the band
    /// starts there in the south and at `-edge - 1` and north of it in the north); 0 on a local map.
    fn ice_edge_row(&self) -> i32 {
        let Some(m) = self.field().projection().as_world_map() else {
            return 0;
        };
        let rows = POLAR_ICE_FROM_LATITUDE / m.degrees_per_block();
        // Row z's middle is at latitude -(z + 0.5) d: past the edge once z + 0.5 > rows.
        (rows - 0.5).floor().clamp(0.0, f64::from(i32::MAX)) as i32 + 1
    }

    /// The column `(s, kind)` of row `z` from its elevation surface `s0` when the row is polar: sea ice under
    /// the sea level, else an ice sheet on `s0`; nothing past the pole. `None` for a row of the map.
    pub fn polar_column(&self, z: i32, s0: i32) -> Option<(i32, SurfaceKind)> {
        match self.polar_row(z) {
            PolarRow::Map => None,
            PolarRow::Past => Some((VOID_SURFACE_Y, SurfaceKind::Void)),
            PolarRow::Ice => Some(if s0 < self.sea_level() {
                let (s, kind) = SurfaceKind::sea_column(s0, self.sea_level());
                (
                    s,
                    SurfaceKind::SeaIce {
                        depth: match kind {
                            SurfaceKind::Water { depth, .. } => depth,
                            _ => 1,
                        },
                    },
                )
            } else {
                (s0, SurfaceKind::Glacier)
            }),
        }
    }
}

/// How far under the lowest elevation surface of a polar rectangle stone is proven: below the ice sheet's
/// packed ice ([`GLACIER_ICE_DEPTH`] under its snow) and the sea ice's sand bed, with a block of slack for a sea
/// bed lowered under the sea's top.
pub const POLAR_ROCK_DEPTH: i64 = GLACIER_ICE_DEPTH + 1;

/// The block of polar sea ice `below_top` blocks under its top water block: ice, then packed ice, then water.
pub(super) fn sea_ice_block(b: &EarthBlocks, below_top: i64) -> u32 {
    if below_top < POLAR_SEA_ICE_TOP {
        b.far.ice
    } else if below_top < POLAR_SEA_ICE_DEPTH {
        b.packed_ice
    } else {
        b.water
    }
}

/// The land class a polar column stands for: water under sea ice, snow and ice on an ice sheet, no data past
/// the pole.
pub(super) fn polar_class(kind: SurfaceKind) -> LandClass {
    match kind {
        SurfaceKind::SeaIce { .. } => LandClass::Water,
        SurfaceKind::Void => LandClass::NoData,
        _ => LandClass::SnowIce,
    }
}

impl EarthGenerator {
    /// The part of `r` inside the map (its rows clamped to the pole lines) and what its rows hold; `None` for a
    /// rectangle wholly past a pole. A local map's rectangle is itself.
    pub(super) fn map_part(&self, r: Rect) -> (Option<Rect>, PolarRows) {
        let polar = self.polar_span(r.z0, r.z1);
        if polar.all_past {
            return (None, polar);
        }
        if !polar.any_past {
            return (Some(r), polar);
        }
        let pole = self
            .field()
            .projection()
            .as_world_map()
            .map_or(i64::from(i32::MAX), |m| m.pole_block_z())
            .clamp(1, i64::from(i32::MAX)) as i32;
        let clamp = |z: i32| z.clamp(-pole, pole - 1);
        (
            Some(Rect {
                z0: clamp(r.z0),
                z1: clamp(r.z1),
                ..r
            }),
            polar,
        )
    }

    /// `fill` (what the heights prove of blocks up to `ymax` over a rectangle whose lowest drawn surface is
    /// `s_lo`) where the rectangle's rows hold `polar`: sea ice is not open water, and stone is proven only under
    /// the ice ([`POLAR_ROCK_DEPTH`]).
    pub(super) fn polar_fill(&self, fill: Fill, polar: PolarRows, ymax: i32, s_lo: i32) -> Fill {
        if !polar.any {
            return fill;
        }
        match fill {
            Fill::Water => Fill::Mixed,
            Fill::Stone if i64::from(ymax) >= i64::from(s_lo) - POLAR_ROCK_DEPTH => Fill::Mixed,
            other => other,
        }
    }

    /// [`EarthGenerator::kinds_classes_core`] for a window some of whose rows are polar: the rows of the map
    /// by the usual rules (each run of them as a window of its own), the polar rows by
    /// [`EarthGenerator::polar_column`] without reading land cover, climate or the water atlas. With land cover
    /// the polar rows read their own elevation (`surfaces` may be only a buffer then).
    pub(super) fn polar_kinds_classes(
        &self,
        a: Access,
        [x0, z0]: [i32; 2],
        [width, depth]: [usize; 2],
        stride: i32,
        zoom_step: i32,
        surfaces: &mut [i32],
    ) -> Result<(Vec<SurfaceKind>, Option<Vec<LandClass>>), Gap> {
        let row_z = |j: usize| z0.saturating_add((j as i32).saturating_mul(stride));
        let col_x = |i: usize| x0.saturating_add((i as i32).saturating_mul(stride));
        let mut out = surfaces.to_vec();
        let mut kinds = vec![SurfaceKind::Void; width * depth];
        let mut classes = self
            .land_source()
            .is_some()
            .then(|| vec![LandClass::NoData; width * depth]);
        let mut j = 0;
        while j < depth {
            let z = row_z(j);
            let row = self.polar_row(z);
            if row == PolarRow::Map {
                let mut end = j + 1;
                while end < depth && self.polar_row(row_z(end)) == PolarRow::Map {
                    end += 1;
                }
                let part = j * width..end * width;
                let (k, c) = self.kinds_classes_core(
                    a,
                    [x0, z],
                    [width, end - j],
                    stride,
                    zoom_step,
                    &mut out[part.clone()],
                )?;
                kinds[part.clone()].copy_from_slice(&k);
                if let (Some(all), Some(c)) = (classes.as_mut(), c) {
                    all[part].copy_from_slice(&c);
                }
                j = end;
                continue;
            }
            for i in 0..width {
                let at = j * width + i;
                let s0 = if row == PolarRow::Ice && self.land_source().is_some() {
                    self.surface_core(a, col_x(i), z, zoom_step)?
                } else {
                    out[at]
                };
                let (s, kind) = self
                    .polar_column(z, s0)
                    .unwrap_or((VOID_SURFACE_Y, SurfaceKind::Void));
                out[at] = s;
                kinds[at] = kind;
                if let Some(c) = classes.as_mut() {
                    c[at] = polar_class(kind);
                }
            }
            j += 1;
        }
        surfaces.copy_from_slice(&out);
        Ok((kinds, classes))
    }

    /// The biome of the polar 4 by 4 column `(qx, qz)` (whose middle row is polar): by its height and whether it
    /// is sea ([`polar_biome`]); past the pole `frozen_ocean` (nothing is there to show it). `None` for a column
    /// of the map.
    pub(super) fn polar_biome_at(&self, a: Access, qx: i32, qz: i32) -> Option<Result<Biome, Gap>> {
        let (x, z) = (
            qx.saturating_mul(4).saturating_add(2),
            qz.saturating_mul(4).saturating_add(2),
        );
        match self.polar_row(z) {
            PolarRow::Map => None,
            PolarRow::Past => Some(Ok(Biome::FrozenOcean)),
            PolarRow::Ice => Some(self.surface_core(a, x, z, 1).map(|s0| {
                let elevation = self.field().vertical().elevation_for_y(f64::from(s0));
                polar_biome(elevation, s0 < self.sea_level())
            })),
        }
    }
}
