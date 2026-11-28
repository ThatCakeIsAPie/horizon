//! The fixed world map (branch `earth/worldmap`): ONE Earth map for every world, latitude and longitude laid
//! straight onto block coordinates (equirectangular, plate carree): `x = R lon`, `z = -R lat`, with `R` the
//! map's radius in blocks. Choosing a place for a world only sets its spawn; the map itself never moves.
//!
//! - **East-west wraps.** The map is periodic in `x` with a period of [`WorldMap::period`] blocks, the
//!   equator's length rounded to a whole multiple of a power of two (up to 2^18 blocks, see [`map_period`]),
//!   so far-view nodes up to level 14 (2^18 blocks) tile it exactly. The canonical strip is
//!   `[-period / 2, period / 2)`; `x` and `x + period` are the same ground.
//! - **North-south ends.** The poles are the map's edges, at `z = -+period / 4` (north is -z). Elevation data
//!   (Web Mercator) ends at +-85.05 degrees; past it the generator continues the last data row as polar ice.
//! - **Stretch.** Away from the equator a block spans `cos(lat)` of its nominal width of real ground east-west:
//!   the map stretches east-west by `1 / cos(lat)` (about 1.24x at 36 N, 1.42x at Monaco, 2x at 60). Heights
//!   stay true metres and north-south stays true; only east-west stretches.

use std::f64::consts::PI;

use crate::projection::{EARTH_RADIUS_M, LatLon, wrap_longitude};

/// The coarsest power of two the period is rounded to: far-view nodes up to `16 << 14` blocks tile the map.
pub const MAX_PERIOD_GRANULE: i64 = 1 << 18;
/// The finest: a whole number of chunks.
pub const MIN_PERIOD_GRANULE: i64 = 16;
/// How far the rounded period may differ from the true equator length (0.1 %).
pub const PERIOD_TOLERANCE: f64 = 1e-3;

/// The east-west period in blocks of a world map at `metres_per_block`: the equator's length in blocks
/// (`2 pi 6,378,137 m / metres_per_block`) rounded to a multiple of the largest power of two from
/// [`MAX_PERIOD_GRANULE`] down to [`MIN_PERIOD_GRANULE`] that keeps it within [`PERIOD_TOLERANCE`]; failing all,
/// a multiple of 16. At 1 block = 1 m it is 153 x 2^18 = 40,108,032 blocks (the true length is 40,075,017; 0.08 %
/// more).
pub fn map_period(metres_per_block: f64) -> i64 {
    let exact = 2.0 * PI * EARTH_RADIUS_M / metres_per_block;
    let mut granule = MAX_PERIOD_GRANULE;
    while granule >= MIN_PERIOD_GRANULE {
        let g = granule as f64;
        let rounded = (exact / g).round() * g;
        if rounded > 0.0 && ((rounded - exact) / exact).abs() <= PERIOD_TOLERANCE {
            return rounded as i64;
        }
        granule /= 2;
    }
    (((exact / 16.0).round() as i64).max(1)) * 16
}

/// The fixed equirectangular map; see the module docs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldMap {
    metres_per_block: f64,
    period: i64,
}

impl WorldMap {
    /// The map at `metres_per_block` (positive and finite; [`crate::Projection::world_map`] checks it).
    pub fn new(metres_per_block: f64) -> Self {
        Self {
            metres_per_block,
            period: map_period(metres_per_block),
        }
    }

    /// The east-west period in blocks (a multiple of 16).
    pub fn period(&self) -> i64 {
        self.period
    }

    /// The map's radius in blocks: `period / 2 pi` (6,383,350 at 1 block = 1 m).
    pub fn radius_blocks(&self) -> f64 {
        self.period as f64 / (2.0 * PI)
    }

    /// Degrees of latitude or longitude one block spans: `360 / period`.
    pub fn degrees_per_block(&self) -> f64 {
        360.0 / self.period as f64
    }

    /// The z of the north pole (negative) and of the south pole (positive) are `-+pole_z()`: `period / 4`.
    pub fn pole_z(&self) -> f64 {
        self.period as f64 / 4.0
    }

    /// Nominal metres per block (true north-south, and east-west on the equator).
    pub fn metres_per_block(&self) -> f64 {
        self.metres_per_block
    }

    /// The world point to latitude and longitude, the longitude counting on past +-180 (laps of the map add
    /// 360 each) and the latitude unclamped (past +-90 beyond the poles).
    pub fn to_lat_lon_unwrapped(&self, x: f64, z: f64) -> LatLon {
        let d = self.degrees_per_block();
        LatLon {
            lat: -z * d,
            lon: x * d,
        }
    }

    /// The world point to latitude and longitude for per-point reads: the longitude from the canonical copy of
    /// `x` (in `[-180, 180)`, bit-identical for `x` and `x + k * period` at whole and half blocks) and the
    /// latitude clamped to +-90 (past the poles it stays at the pole).
    pub fn to_lat_lon(&self, x: f64, z: f64) -> LatLon {
        let at = self.to_lat_lon_unwrapped(self.wrap_x(x), z);
        LatLon {
            lat: at.lat.clamp(-90.0, 90.0),
            lon: at.lon,
        }
    }

    /// The block row of the south pole line, `period / 4` (a whole block: the period is a multiple of 16); the
    /// north pole line is at `-pole_block_z()`. Rows `-pole_block_z()..pole_block_z()` are the map.
    pub fn pole_block_z(&self) -> i64 {
        self.period / 4
    }

    /// Whether block row `z` is past a pole: `z < -pole_block_z()` or `z >= pole_block_z()`.
    pub fn is_past_pole(&self, z: i64) -> bool {
        let p = self.pole_block_z();
        z < -p || z >= p
    }

    /// The canonical block point of a latitude and longitude: `x` in `[-period / 2, period / 2)`.
    pub fn from_lat_lon(&self, lat: f64, lon: f64) -> (f64, f64) {
        let d = self.degrees_per_block();
        (wrap_longitude(lon) / d, -lat / d)
    }

    /// Like [`WorldMap::from_lat_lon`] but the copy of the point nearest `near_x`, so a feature (a river) read
    /// for a place next to the seam lands on the same side as the place.
    pub fn from_lat_lon_near(&self, lat: f64, lon: f64, near_x: f64) -> (f64, f64) {
        let (x, z) = self.from_lat_lon(lat, lon);
        (
            x + self.laps_between(x, near_x) as f64 * self.period as f64,
            z,
        )
    }

    /// How many whole periods to add to `x` to bring it nearest `near_x`.
    pub fn laps_between(&self, x: f64, near_x: f64) -> i64 {
        ((near_x - x) / self.period as f64).round() as i64
    }

    /// The canonical copy of a block column x: `x` in `[-period / 2, period / 2)`.
    pub fn wrap_block_x(&self, x: i64) -> i64 {
        let half = self.period / 2;
        (x + half).rem_euclid(self.period) - half
    }

    /// The canonical copy of a fractional x.
    pub fn wrap_x(&self, x: f64) -> f64 {
        let p = self.period as f64;
        let half = p / 2.0;
        (x + half).rem_euclid(p) - half
    }

    /// How much real ground one block spans east-west at `lat`, as a share of its nominal width: `cos(lat)`.
    /// The map's east-west stretch is its inverse.
    pub fn east_west_ground_share(lat: f64) -> f64 {
        lat.clamp(-90.0, 90.0).to_radians().cos()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_period_at_one_metre_is_the_equator_rounded_to_whole_far_nodes() {
        let p = map_period(1.0);
        assert_eq!(p, 153 << 18);
        assert_eq!(p % (1 << 18), 0);
        let exact = 2.0 * PI * EARTH_RADIUS_M;
        assert!(((p as f64 - exact) / exact).abs() < 1e-3);
        // Inside vanilla's +-30,000,000 border.
        assert!(p / 2 < 30_000_000);
    }

    #[test]
    fn every_scale_gets_a_period_of_whole_chunks_close_to_the_equator() {
        for scale in [0.5, 1.0, 2.0, 2.5, 7.0, 10.0, 100.0, 1000.0, 5000.0] {
            let p = map_period(scale);
            assert!(p > 0 && p % 16 == 0, "{scale}: {p}");
            let exact = 2.0 * PI * EARTH_RADIUS_M / scale;
            let err = ((p as f64 - exact) / exact).abs();
            assert!(
                err < 0.01 || (p as f64 - exact).abs() <= 8.0,
                "{scale}: {p} vs {exact}"
            );
        }
    }

    #[test]
    fn a_map_wraps_x_into_the_canonical_strip() {
        let m = WorldMap::new(1.0);
        let half = m.period() / 2;
        assert_eq!(m.wrap_block_x(half), -half);
        assert_eq!(m.wrap_block_x(half - 1), half - 1);
        assert_eq!(m.wrap_block_x(-half), -half);
        assert_eq!(m.wrap_block_x(-half - 1), half - 1);
        assert_eq!(m.wrap_block_x(5 + 3 * m.period()), 5);
        assert!((m.wrap_x(half as f64 + 0.25) - (-(half as f64) + 0.25)).abs() < 1e-9);
    }

    #[test]
    fn per_point_lat_lon_is_the_same_on_every_lap_and_stops_at_the_poles() {
        let m = WorldMap::new(1000.0);
        let p = m.period() as f64;
        for x in [0.5, 1234.5, p / 2.0 - 0.5, -p / 2.0 + 0.5, p / 2.0 + 3.5] {
            let a = m.to_lat_lon(x, -77.5);
            for k in [-1.0, 1.0, 3.0, 17.0] {
                let b = m.to_lat_lon(x + k * p, -77.5);
                assert_eq!(a.lon.to_bits(), b.lon.to_bits(), "{x} lap {k}");
                assert_eq!(a.lat.to_bits(), b.lat.to_bits());
            }
            assert!((-180.0..180.0).contains(&a.lon));
        }
        let pole = m.pole_block_z();
        assert_eq!(pole * 4, m.period());
        assert_eq!(m.to_lat_lon(0.5, -(pole as f64) - 500.0).lat, 90.0);
        assert_eq!(m.to_lat_lon(0.5, pole as f64 + 500.0).lat, -90.0);
        assert!(!m.is_past_pole(-pole) && !m.is_past_pole(pole - 1));
        assert!(m.is_past_pole(-pole - 1) && m.is_past_pole(pole));
    }

    #[test]
    fn the_nearest_copy_of_a_place_is_on_the_side_asked_for() {
        let m = WorldMap::new(1.0);
        let half = (m.period() / 2) as f64;
        // 179.99 W is just past the seam when standing at 179.99 E.
        let (x, _) = m.from_lat_lon_near(0.0, -179.99, half - 100.0);
        assert!(x > half && x < half + 2000.0, "{x}");
        let (x, _) = m.from_lat_lon_near(0.0, -179.99, -half + 10.0);
        assert!(x < -half + 2000.0 && x >= -half, "{x}");
    }
}
