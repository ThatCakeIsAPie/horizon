//! Elevation over world blocks: bilinear heights, conservative height ranges and the tiles a region needs.
//!
//! Every query comes in a form that only reads tiles the store already holds and says `None` when one is missing,
//! so a caller never gets a made-up height; `*_blocking` forms load missing tiles through the store's fetcher.

use std::collections::HashMap;
use std::sync::Arc;

use crate::projection::{
    LatLon, MAX_LATITUDE, POLE_LATITUDE, Projection, VerticalMap, fold_latitude, pixel_x, pixel_y,
    world_pixels,
};
use crate::source::{LoadError, TileStore};
use crate::tile::{MAX_ZOOM, TILE_SIZE, Tile, TileId};

/// Metres per pixel at zoom 0 on the equator: Web Mercator's circumference over 256 pixels.
pub const EQUATOR_METRES_PER_PIXEL: f64 = 156_543.033_92;

/// The tile every polar cap read needs: the whole world at zoom 0, whose edge rows' means are the poles' heights.
pub const POLE_TILE: TileId = TileId { z: 0, x: 0, y: 0 };

/// How far the polar cap blend has gone at a latitude (folded onto `[-90, 90]`): 0 up to the Mercator limit (the
/// terrain is the data's edge row there), 1 at the pole (the terrain is the pole's mean height), linear in latitude
/// between.
pub fn polar_cap_weight(lat: f64) -> f64 {
    ((lat.abs() - MAX_LATITUDE) / (POLE_LATITUDE - MAX_LATITUDE)).clamp(0.0, 1.0)
}

/// The pixels of a block rectangle that one latitude band of it reads: each x interval and the y interval are
/// inclusive pixel indices over the whole world.
struct Part {
    xs: Vec<(i64, i64)>,
    y: (i64, i64),
}

/// Pixel rectangle of a block rectangle, in as many parts as its latitude folds over poles (at most three; the
/// whole world when it is a lap or more tall), each split where it crosses the antimeridian, and which poles'
/// caps it touches.
struct Span {
    parts: Vec<Part>,
    north: bool,
    south: bool,
}

/// The terrain's height at any world block, read from a [`TileStore`] through a [`Projection`].
#[derive(Clone)]
pub struct ElevationField {
    store: Arc<TileStore>,
    projection: Projection,
    vertical: VerticalMap,
    max_zoom: u8,
}

impl ElevationField {
    /// A field over `store`, placed by `projection` and scaled in height by `vertical`. The finest zoom is 15.
    pub fn new(store: Arc<TileStore>, projection: Projection, vertical: VerticalMap) -> Self {
        Self {
            store,
            projection,
            vertical,
            max_zoom: MAX_ZOOM,
        }
    }

    /// The same field that never uses a zoom above `max_zoom` (at most 15).
    pub fn with_max_zoom(mut self, max_zoom: u8) -> Self {
        self.max_zoom = max_zoom.min(MAX_ZOOM);
        self
    }

    pub fn store(&self) -> &Arc<TileStore> {
        &self.store
    }

    pub fn projection(&self) -> &Projection {
        &self.projection
    }

    pub fn vertical(&self) -> &VerticalMap {
        &self.vertical
    }

    pub fn max_zoom(&self) -> u8 {
        self.max_zoom
    }

    /// The coarsest zoom whose pixels, at the origin's latitude, are no bigger than `metres_per_sample`, from 0 to
    /// the maximum zoom. A spacing that is not a positive number gets the finest zoom.
    pub fn zoom_for(&self, metres_per_sample: f64) -> u8 {
        if metres_per_sample.is_nan() || metres_per_sample <= 0.0 {
            return self.max_zoom;
        }
        let at_zoom_0 =
            EQUATOR_METRES_PER_PIXEL * self.projection.reference_latitude().to_radians().cos();
        let zoom = (at_zoom_0 / metres_per_sample).log2().ceil();
        // `as` saturates, and the clamp does the rest.
        (zoom.max(0.0) as u32).min(u32::from(self.max_zoom)) as u8
    }

    /// The elevation in metres at the world point `(x, z)` (fractional blocks; add 0.5 for a block's centre),
    /// interpolated bilinearly between the four nearest pixel centres at `zoom`, across tile seams and the
    /// antimeridian alike. `None` when any tile it needs is not in the store or the point is not finite.
    pub fn height_m(&self, x: f64, z: f64, zoom: u8) -> Option<f32> {
        self.sample(x, z, zoom, &mut |id| {
            Ok::<_, std::convert::Infallible>(self.store.cached(id))
        })
        .unwrap_or(None)
    }

    /// [`ElevationField::height_m`] that fetches the tiles it lacks, blocking.
    pub fn height_m_blocking(&self, x: f64, z: f64, zoom: u8) -> Result<Option<f32>, LoadError> {
        self.sample(x, z, zoom, &mut |id| self.store.load_or_sea(id).map(Some))
    }

    /// The block height of the surface at block `(x, z)`: the elevation at the block's centre, mapped by the
    /// vertical scale and rounded down. `None` as for [`ElevationField::height_m`].
    pub fn surface_y(&self, x: i32, z: i32, zoom: u8) -> Option<i32> {
        let h = self.height_m(f64::from(x) + 0.5, f64::from(z) + 0.5, zoom)?;
        Some(self.vertical.block_y(f64::from(h)))
    }

    /// [`ElevationField::surface_y`] that fetches the tiles it lacks, blocking.
    pub fn surface_y_blocking(&self, x: i32, z: i32, zoom: u8) -> Result<Option<i32>, LoadError> {
        let h = self.height_m_blocking(f64::from(x) + 0.5, f64::from(z) + 0.5, zoom)?;
        Ok(h.map(|h| self.vertical.block_y(f64::from(h))))
    }

    /// The elevations in metres at the centres of the blocks `x0..x0 + width` by `z0..z0 + depth`, row by row
    /// (index `dz * width + dx`), each exactly what [`ElevationField::height_m`] gives at `(x + 0.5, z + 0.5)`.
    /// It resolves every tile once for the whole rectangle, so it takes the store's lock once per tile rather
    /// than once per block. `None` when any tile the rectangle needs is not in the store (nothing is fetched),
    /// or a point is not finite. An empty rectangle gives an empty list.
    pub fn heights_m(
        &self,
        x0: i32,
        z0: i32,
        width: usize,
        depth: usize,
        zoom: u8,
    ) -> Option<Vec<f32>> {
        self.window_heights(x0, z0, width, depth, 1, zoom)
    }

    /// [`ElevationField::heights_m`] that fetches the tiles it lacks, blocking.
    pub fn heights_m_blocking(
        &self,
        x0: i32,
        z0: i32,
        width: usize,
        depth: usize,
        zoom: u8,
    ) -> Result<Option<Vec<f32>>, LoadError> {
        self.grid_with(x0, z0, width, depth, 1.0, zoom, &mut |id| {
            self.store.load_or_sea(id).map(Some)
        })
    }

    /// The surface block heights of the same rectangle as [`ElevationField::heights_m`], each exactly what
    /// [`ElevationField::surface_y`] gives.
    pub fn surface_ys(
        &self,
        x0: i32,
        z0: i32,
        width: usize,
        depth: usize,
        zoom: u8,
    ) -> Option<Vec<i32>> {
        let heights = self.heights_m(x0, z0, width, depth, zoom)?;
        Some(heights.into_iter().map(|h| self.block_y_of(h)).collect())
    }

    /// [`ElevationField::surface_ys`] that fetches the tiles it lacks, blocking.
    pub fn surface_ys_blocking(
        &self,
        x0: i32,
        z0: i32,
        width: usize,
        depth: usize,
        zoom: u8,
    ) -> Result<Option<Vec<i32>>, LoadError> {
        let heights = self.heights_m_blocking(x0, z0, width, depth, zoom)?;
        Ok(heights.map(|hs| hs.into_iter().map(|h| self.block_y_of(h)).collect()))
    }

    /// [`ElevationField::surface_ys`] for samples `stride` blocks apart: `width` by `depth` of them, the one at
    /// `(i, j)` exactly what [`ElevationField::surface_y`] gives at block `(x0 + i * stride, z0 + j * stride)`.
    /// This is how a far node of the octree reads its 16 by 16 columns in one go. `None` when a tile is not in the
    /// store (nothing is fetched).
    pub fn surface_ys_strided(
        &self,
        x0: i32,
        z0: i32,
        width: usize,
        depth: usize,
        stride: i32,
        zoom: u8,
    ) -> Option<Vec<i32>> {
        let heights = self.window_heights(x0, z0, width, depth, stride, zoom)?;
        Some(heights.into_iter().map(|h| self.block_y_of(h)).collect())
    }

    /// [`ElevationField::surface_ys_strided`] the old way, one point at a time through [`ElevationField::sample`]
    /// with the tiles resolved per window. Kept as the reference the separable window plan
    /// ([`ElevationField::window_plan`]) must equal bit for bit, and for the profiler's "old" timing.
    #[doc(hidden)]
    pub fn surface_ys_strided_reference(
        &self,
        x0: i32,
        z0: i32,
        width: usize,
        depth: usize,
        stride: i32,
        zoom: u8,
    ) -> Option<Vec<i32>> {
        let heights = self.heights_strided_reference(x0, z0, width, depth, stride, zoom)?;
        Some(heights.into_iter().map(|h| self.block_y_of(h)).collect())
    }

    /// The heights in metres of [`ElevationField::surface_ys_strided_reference`].
    #[doc(hidden)]
    pub fn heights_strided_reference(
        &self,
        x0: i32,
        z0: i32,
        width: usize,
        depth: usize,
        stride: i32,
        zoom: u8,
    ) -> Option<Vec<f32>> {
        self.grid_with(x0, z0, width, depth, f64::from(stride), zoom, &mut |id| {
            Ok::<_, std::convert::Infallible>(self.store.cached(id))
        })
        .unwrap_or(None)
    }

    /// The heights in metres of the local window through the separable plan; `None` as the point-by-point read
    /// says it (a tile not local, a point not finite).
    fn window_heights(
        &self,
        x0: i32,
        z0: i32,
        width: usize,
        depth: usize,
        stride: i32,
        zoom: u8,
    ) -> Option<Vec<f32>> {
        match self.window_plan(x0, z0, width, depth, stride, zoom) {
            Ok(plan) => Some(plan.heights_m()),
            // A window with more tiles along an axis than the plan can number: the point-by-point read.
            Err(crate::window::WindowPlanError::TooManyTiles) => {
                self.heights_strided_reference(x0, z0, width, depth, stride, zoom)
            }
            Err(_) => None,
        }
    }

    /// The block height of an elevation in metres from this field's vertical scale, as the surfaces use it.
    pub fn block_y_of(&self, height_m: f32) -> i32 {
        self.vertical.block_y(f64::from(height_m))
    }

    /// A lowest and highest elevation, in metres, that bound [`ElevationField::height_m`] at every point of the
    /// block rectangle `x0..=x1` by `z0..=z1` (corners in either order, so the area is `[x0, x1 + 1]` by
    /// `[z0, z1 + 1]` in world coordinates). It covers every pixel the rectangle touches and one more around it, and
    /// reads whole grid cells where it can, so a large rectangle is cheap. `None` when any tile it covers is
    /// not in the store.
    pub fn range(&self, x0: i32, z0: i32, x1: i32, z1: i32, zoom: u8) -> Option<(f32, f32)> {
        self.range_with(x0, z0, x1, z1, zoom, &mut |id| {
            Ok::<_, std::convert::Infallible>(self.store.cached(id))
        })
        .unwrap_or(None)
    }

    /// [`ElevationField::range`] that fetches the tiles it lacks, blocking.
    pub fn range_blocking(
        &self,
        x0: i32,
        z0: i32,
        x1: i32,
        z1: i32,
        zoom: u8,
    ) -> Result<Option<(f32, f32)>, LoadError> {
        self.range_with(x0, z0, x1, z1, zoom, &mut |id| {
            self.store.load_or_sea(id).map(Some)
        })
    }

    /// The tiles [`ElevationField::range`] reads for this rectangle, in order, for prefetching. Every tile
    /// [`ElevationField::height_m`] needs inside the rectangle is among them: a rectangle that spans the
    /// antimeridian lists both sides, one wider than a lap of longitude or taller than a lap of latitude lists each
    /// tile of the zoom once (never more than the world has), and one that reaches a polar cap (past the Mercator
    /// limit, or folded over a pole) also lists [`POLE_TILE`], whose edge rows give the pole's height.
    pub fn tiles_for(&self, x0: i32, z0: i32, x1: i32, z1: i32, zoom: u8) -> Vec<TileId> {
        let zoom = zoom.min(self.max_zoom);
        let Some(span) = self.span(x0, z0, x1, z1, zoom) else {
            return Vec::new();
        };
        let side = i64::from(TILE_SIZE);
        let mut ids = Vec::new();
        for part in &span.parts {
            for &(xa, xb) in &part.xs {
                for ty in part.y.0 / side..=part.y.1 / side {
                    for tx in xa / side..=xb / side {
                        ids.push(TileId {
                            z: zoom,
                            x: tx as u32,
                            y: ty as u32,
                        });
                    }
                }
            }
        }
        if span.north || span.south {
            ids.push(POLE_TILE);
        }
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    /// The point's latitude folded over the poles and its longitude unwrapped (counting past 180 degrees, moved
    /// half a lap when the fold put it on the far side of a pole), exactly what the pixel maths below reads.
    fn folded_at(&self, x: f64, z: f64) -> LatLon {
        // The canonical copy of x on the world map, so every lap reads bit-identical heights.
        let at = self
            .projection
            .to_lat_lon_unwrapped(self.projection.canonical_x(x), z);
        let (lat, far_side) = fold_latitude(at.lat);
        LatLon {
            lat,
            lon: if far_side { at.lon + 180.0 } else { at.lon },
        }
    }

    fn sample<E>(
        &self,
        x: f64,
        z: f64,
        zoom: u8,
        get: &mut dyn FnMut(TileId) -> Result<Option<Arc<Tile>>, E>,
    ) -> Result<Option<f32>, E> {
        let zoom = zoom.min(self.max_zoom);
        let at = self.folded_at(x, z);
        let (px, py) = (pixel_x(at.lon, zoom), pixel_y(at.lat, zoom));
        if !(px.is_finite() && py.is_finite()) {
            return Ok(None);
        }
        let size = world_pixels(zoom) as i64;
        // Pixel `i` is centred at `i + 0.5`, so the point sits between pixels `floor(p - 0.5)` and the next.
        let (fx, fy) = (px - 0.5, py - 0.5);
        let (x_floor, y_floor) = (fx.floor(), fy.floor());
        let (tx, ty) = (fx - x_floor, fy - y_floor);
        let (x_floor, y_floor) = (x_floor as i64, y_floor as i64);
        let xs = [
            x_floor.rem_euclid(size),
            x_floor.saturating_add(1).rem_euclid(size),
        ];
        let ys = [
            y_floor.clamp(0, size - 1),
            y_floor.saturating_add(1).clamp(0, size - 1),
        ];

        let mut held: Vec<(TileId, Arc<Tile>)> = Vec::with_capacity(5);
        let mut tile_of = |id: TileId| -> Result<Option<Arc<Tile>>, E> {
            if let Some((_, tile)) = held.iter().find(|(held_id, _)| *held_id == id) {
                return Ok(Some(Arc::clone(tile)));
            }
            let Some(tile) = get(id)? else {
                return Ok(None);
            };
            held.push((id, Arc::clone(&tile)));
            Ok(Some(tile))
        };
        let mut corner = |gx: i64, gy: i64| -> Result<Option<f64>, E> {
            let side = i64::from(TILE_SIZE);
            let id = TileId {
                z: zoom,
                x: (gx / side) as u32,
                y: (gy / side) as u32,
            };
            let Some(tile) = tile_of(id)? else {
                return Ok(None);
            };
            Ok(Some(f64::from(
                tile.height((gx % side) as usize, (gy % side) as usize),
            )))
        };
        let (Some(h00), Some(h10), Some(h01), Some(h11)) = (
            corner(xs[0], ys[0])?,
            corner(xs[1], ys[0])?,
            corner(xs[0], ys[1])?,
            corner(xs[1], ys[1])?,
        ) else {
            return Ok(None);
        };
        let top = h00 + (h10 - h00) * tx;
        let bottom = h01 + (h11 - h01) * tx;
        let edge = top + (bottom - top) * ty;
        // The world map (earth/worldmap) has no cap: past the Mercator limit its polar band continues the data's
        // last row (`horizon-world` cubic/earth/polar.rs), and past the pole lines nothing is read.
        if at.lat.abs() <= MAX_LATITUDE || self.projection.as_world_map().is_some() {
            return Ok(Some(edge as f32));
        }
        // The polar cap: the data's edge row at this longitude (the rows clamp at the limit) blends to the pole's
        // mean height, linearly in latitude, so the surface is continuous at the pole and at the fold.
        let Some(pole_tile) = tile_of(POLE_TILE)? else {
            return Ok(None);
        };
        let pole = f64::from(if at.lat > 0.0 {
            pole_tile.north_edge_mean()
        } else {
            pole_tile.south_edge_mean()
        });
        let blended = edge + (pole - edge) * polar_cap_weight(at.lat);
        Ok(Some(blended.clamp(edge.min(pole), edge.max(pole)) as f32))
    }

    fn grid_with<E>(
        &self,
        x0: i32,
        z0: i32,
        width: usize,
        depth: usize,
        stride: f64,
        zoom: u8,
        get: &mut dyn FnMut(TileId) -> Result<Option<Arc<Tile>>, E>,
    ) -> Result<Option<Vec<f32>>, E> {
        // Tiles already resolved for this rectangle, so the store is asked once for each.
        let mut resolved: HashMap<TileId, Arc<Tile>> = HashMap::new();
        let mut cached_get = |id: TileId| -> Result<Option<Arc<Tile>>, E> {
            if let Some(tile) = resolved.get(&id) {
                return Ok(Some(Arc::clone(tile)));
            }
            let tile = get(id)?;
            if let Some(tile) = &tile {
                resolved.insert(id, Arc::clone(tile));
            }
            Ok(tile)
        };
        let mut out = Vec::with_capacity(width.saturating_mul(depth));
        for dz in 0..depth {
            for dx in 0..width {
                let x = f64::from(x0) + (dx as f64) * stride + 0.5;
                let z = f64::from(z0) + (dz as f64) * stride + 0.5;
                match self.sample(x, z, zoom, &mut cached_get)? {
                    Some(h) => out.push(h),
                    None => return Ok(None),
                }
            }
        }
        Ok(Some(out))
    }

    fn range_with<E>(
        &self,
        x0: i32,
        z0: i32,
        x1: i32,
        z1: i32,
        zoom: u8,
        get: &mut dyn FnMut(TileId) -> Result<Option<Arc<Tile>>, E>,
    ) -> Result<Option<(f32, f32)>, E> {
        let zoom = zoom.min(self.max_zoom);
        let Some(span) = self.span(x0, z0, x1, z1, zoom) else {
            return Ok(None);
        };
        let side = i64::from(TILE_SIZE);
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        for part in &span.parts {
            for &(xa, xb) in &part.xs {
                for ty in part.y.0 / side..=part.y.1 / side {
                    for tx in xa / side..=xb / side {
                        let id = TileId {
                            z: zoom,
                            x: tx as u32,
                            y: ty as u32,
                        };
                        let Some(tile) = get(id)? else {
                            return Ok(None);
                        };
                        // The part of the span inside this tile, in the tile's own pixels.
                        let local = |from: i64, to: i64, origin: i64| {
                            (
                                (from.max(origin) - origin) as usize,
                                (to.min(origin + side - 1) - origin) as usize,
                            )
                        };
                        let (px0, px1) = local(xa, xb, tx * side);
                        let (py0, py1) = local(part.y.0, part.y.1, ty * side);
                        if let Some((a, b)) = tile.range(px0, py0, px1, py1) {
                            lo = lo.min(a);
                            hi = hi.max(b);
                        }
                    }
                }
            }
        }
        if span.north || span.south {
            // The cap blends the edge rows (read above) to the pole's mean height.
            let Some(pole_tile) = get(POLE_TILE)? else {
                return Ok(None);
            };
            for (touched, mean) in [
                (span.north, pole_tile.north_edge_mean()),
                (span.south, pole_tile.south_edge_mean()),
            ] {
                if touched {
                    lo = lo.min(mean);
                    hi = hi.max(mean);
                }
            }
        }
        Ok((lo <= hi).then_some((lo, hi)))
    }

    /// The pixels a block rectangle's samples can blend, plus one pixel all round, in the parts its latitude folds
    /// into: the rectangle's raw latitude band is cut at the poles (latitudes 90 + 180 k), each piece is the
    /// folded band of latitudes (and the longitudes moved half a lap where the fold puts it on the far side), and a
    /// band a lap or more tall is the whole world.
    fn span(&self, x0: i32, z0: i32, x1: i32, z1: i32, zoom: u8) -> Option<Span> {
        let (xa, xb) = (f64::from(x0.min(x1)), f64::from(x0.max(x1)) + 1.0);
        let (za, zb) = (f64::from(z0.min(z1)), f64::from(z0.max(z1)) + 1.0);
        // The mapping keeps each axis to its own geographic axis: longitude from x alone, latitude from z alone
        // (falling with z), so two opposite corners bound the rectangle.
        let lon_a = self.projection.to_lat_lon_unwrapped(xa, za).lon;
        let lon_b = self.projection.to_lat_lon_unwrapped(xb, za).lon;
        let lat_a = self.projection.to_lat_lon_unwrapped(xa, za).lat;
        let lat_b = self.projection.to_lat_lon_unwrapped(xa, zb).lat;
        if !(lon_a.is_finite() && lon_b.is_finite() && lat_a.is_finite() && lat_b.is_finite()) {
            return None;
        }
        let (lon_lo, lon_hi) = (lon_a.min(lon_b), lon_a.max(lon_b));
        let (lat_lo, lat_hi) = (lat_a.min(lat_b), lat_a.max(lat_b));
        let size = world_pixels(zoom) as i64;
        // A sample at pixel position `p` blends pixels `floor(p - 0.5)` and the next; one more pixel of margin.
        let first = |p: f64| ((p - 0.5).floor() as i64).saturating_sub(1);
        let last = |p: f64| ((p - 0.5).floor() as i64).saturating_add(2);
        let x_intervals = |shift: f64| {
            let (pa, pb) = (pixel_x(lon_lo + shift, zoom), pixel_x(lon_hi + shift, zoom));
            let (west, east) = (first(pa.min(pb)), last(pa.max(pb)));
            if east.saturating_sub(west).saturating_add(1) >= size {
                vec![(0, size - 1)]
            } else {
                let start = west.rem_euclid(size);
                let end = start + (east - west);
                if end < size {
                    vec![(start, end)]
                } else {
                    vec![(start, size - 1), (0, end - size)]
                }
            }
        };
        if lat_hi - lat_lo >= 2.0 * 180.0 {
            return Some(Span {
                parts: vec![Part {
                    xs: vec![(0, size - 1)],
                    y: (0, size - 1),
                }],
                north: true,
                south: true,
            });
        }
        // Cut the latitude band at the poles: latitudes 90 + 180 k inside it (at most two, as it is under a lap).
        let mut cuts = vec![lat_lo];
        let mut pole = 90.0 + 180.0 * (((lat_lo - 90.0) / 180.0).floor() + 1.0);
        while pole < lat_hi {
            cuts.push(pole);
            pole += 180.0;
        }
        cuts.push(lat_hi);
        let mut span = Span {
            parts: Vec::new(),
            north: false,
            south: false,
        };
        for cut in cuts.windows(2) {
            let (low, high) = (cut[0], cut[1]);
            // Which band between the poles this piece is in: 0 is the globe itself, odd bands are folded.
            let band = (((low + high) / 2.0 + 90.0) / 180.0).floor();
            let folded = band != 0.0;
            let far_side = band.rem_euclid(2.0) == 1.0;
            let fold = |lat: f64| {
                if !folded {
                    return lat;
                }
                let r = (lat + 90.0 - band * 180.0).clamp(0.0, 180.0);
                if far_side { 90.0 - r } else { r - 90.0 }
            };
            let (la, lb) = (fold(low), fold(high));
            let (pya, pyb) = (pixel_y(la, zoom), pixel_y(lb, zoom));
            if !(pya.is_finite() && pyb.is_finite()) {
                return None;
            }
            span.north |= la > MAX_LATITUDE || lb > MAX_LATITUDE;
            span.south |= la < -MAX_LATITUDE || lb < -MAX_LATITUDE;
            span.parts.push(Part {
                xs: x_intervals(if far_side { 180.0 } else { 0.0 }),
                y: (
                    first(pya.min(pyb)).clamp(0, size - 1),
                    last(pya.max(pyb)).clamp(0, size - 1),
                ),
            });
        }
        Some(span)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{MemoryFetcher, TempDir};

    /// Smooth and periodic in longitude, so it has no jump at the antimeridian.
    fn smooth(lat: f64, lon: f64) -> f64 {
        1000.0 + 400.0 * lat.to_radians().sin() + 300.0 * lon.to_radians().sin()
    }

    /// Changes sharply from one pixel to the next at the zooms the tests use.
    fn rough(lat: f64, lon: f64) -> f64 {
        1500.0 * (lat * 211.0).to_radians().sin() * (lon * 173.0).to_radians().cos()
            + 300.0 * (lat * 1000.0 + lon * 777.0).to_radians().sin()
    }

    struct Rig {
        fetcher: Arc<MemoryFetcher>,
        field: ElevationField,
        _dir: TempDir,
    }

    fn build(lat0: f64, lon0: f64, scale: f64, height: fn(f64, f64) -> f64) -> Rig {
        let dir = TempDir::new();
        let fetcher = Arc::new(MemoryFetcher::new(height));
        let store = Arc::new(TileStore::new(dir.path(), fetcher.clone(), 64));
        let field = ElevationField::new(
            store,
            Projection::local(lat0, lon0, scale).unwrap(),
            VerticalMap::new(63, scale),
        );
        Rig {
            fetcher,
            field,
            _dir: dir,
        }
    }

    /// A tiny deterministic generator for sample positions.
    fn unit(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 11) as f64 / (1u64 << 53) as f64
    }

    #[test]
    fn interpolation_across_a_tile_seam_matches_the_surface() {
        // The origin is the corner four tiles meet at, at zoom 8.
        let rig = build(0.0, 0.0, 100.0, smooth);
        let (mut x, mut worst) = (-60.0, 0.0f64);
        while x < 60.0 {
            for z in [-55.5, -3.2, 0.0, 4.4, 51.0] {
                let got = rig.field.height_m_blocking(x, z, 8).unwrap().unwrap();
                let at = rig.field.projection().to_lat_lon(x, z);
                worst = worst.max((f64::from(got) - smooth(at.lat, at.lon)).abs());
            }
            x += 3.7;
        }
        assert!(worst < 0.02, "worst error {worst} m");
        for (tx, ty) in [(127, 127), (128, 127), (127, 128), (128, 128)] {
            assert_eq!(
                rig.fetcher.fetches_of(TileId { z: 8, x: tx, y: ty }),
                1,
                "tile {tx},{ty}"
            );
        }
        assert_eq!(rig.fetcher.fetch_count(), 4);
        // Now everything is local, the non-blocking form gives the same answer.
        let a = rig.field.height_m(2.5, -1.5, 8).unwrap();
        assert_eq!(Some(a), rig.field.height_m_blocking(2.5, -1.5, 8).unwrap());
    }

    #[test]
    fn interpolation_across_the_antimeridian_matches_the_surface() {
        // 0.01° west of the antimeridian; 100 km east is about 0.9° past it.
        let rig = build(10.0, 179.99, 50.0, smooth);
        let mut worst = 0.0f64;
        for i in 0..=80 {
            let x = -500.0 + f64::from(i) * 50.0;
            let got = rig.field.height_m_blocking(x, 12.0, 10).unwrap().unwrap();
            let at = rig.field.projection().to_lat_lon(x, 12.0);
            worst = worst.max((f64::from(got) - smooth(at.lat, at.lon)).abs());
        }
        assert!(worst < 0.02, "worst error {worst} m");
        let columns: Vec<u32> = rig
            .field
            .tiles_for(-500, 12, 3500, 12, 10)
            .iter()
            .map(|t| t.x)
            .collect();
        assert!(
            columns.contains(&1023) && columns.contains(&0),
            "wrapped tile columns: {columns:?}"
        );
    }

    #[test]
    fn a_batched_read_matches_the_single_reads_point_for_point_across_a_seam() {
        // The origin is the corner four tiles meet at, so the rectangle reads all four.
        let rig = build(0.0, 0.0, 100.0, smooth);
        let (x0, z0, width, depth) = (-9, -6, 20, 13);
        let heights = rig
            .field
            .heights_m_blocking(x0, z0, width, depth, 8)
            .unwrap()
            .unwrap();
        let ys = rig.field.surface_ys(x0, z0, width, depth, 8).unwrap();
        assert_eq!((heights.len(), ys.len()), (width * depth, width * depth));
        for dz in 0..depth {
            for dx in 0..width {
                let (x, z) = (x0 + dx as i32, z0 + dz as i32);
                let single = rig
                    .field
                    .height_m(f64::from(x) + 0.5, f64::from(z) + 0.5, 8)
                    .unwrap();
                assert_eq!(heights[dz * width + dx], single, "height at {x},{z}");
                assert_eq!(
                    Some(ys[dz * width + dx]),
                    rig.field.surface_y(x, z, 8),
                    "surface at {x},{z}"
                );
            }
        }
        // The rectangle really crossed the seam: all four tiles were needed, one fetch each.
        assert_eq!(rig.fetcher.fetch_count(), 4);
        assert_eq!(
            rig.field
                .surface_ys_blocking(x0, z0, width, depth, 8)
                .unwrap(),
            Some(ys)
        );
    }

    #[test]
    fn a_strided_read_matches_the_single_reads_and_needs_every_tile() {
        let rig = build(0.0, 0.0, 100.0, smooth);
        let (x0, z0, n, stride) = (-70, -50, 16, 9);
        // Nothing local yet: no answer, and nothing fetched.
        assert_eq!(rig.field.surface_ys_strided(x0, z0, n, n, stride, 8), None);
        assert_eq!(rig.fetcher.fetch_count(), 0);
        for id in rig
            .field
            .tiles_for(x0, z0, x0 + stride * n as i32, z0 + stride * n as i32, 8)
        {
            rig.field.store().load(id).unwrap();
        }
        let ys = rig
            .field
            .surface_ys_strided(x0, z0, n, n, stride, 8)
            .unwrap();
        assert_eq!(ys.len(), n * n);
        for j in 0..n {
            for i in 0..n {
                let (x, z) = (x0 + i as i32 * stride, z0 + j as i32 * stride);
                assert_eq!(Some(ys[j * n + i]), rig.field.surface_y(x, z, 8), "{x},{z}");
            }
        }
        // A stride of one is the plain batch.
        assert_eq!(
            rig.field.surface_ys_strided(x0, z0, 5, 4, 1, 8),
            rig.field.surface_ys(x0, z0, 5, 4, 8)
        );
    }

    /// The separable plan against the point-by-point reference: every window must give the same heights bit for bit
    /// and the same block ys, and the same `None` while a tile is missing.
    #[test]
    fn the_window_plan_equals_the_per_point_reference_bit_for_bit() {
        use crate::window::WindowPlanError;
        // Origins: a tile corner, either side of the antimeridian, high latitudes, a mid latitude, fine blocks.
        let rigs: [(f64, f64, f64); 7] = [
            (0.0, 0.0, 100.0),
            (10.0, 179.99, 50.0),
            (-33.0, -179.995, 30.0),
            (84.9, 10.0, 100.0),
            (-84.0, 120.0, 20.0),
            (60.0, -170.0, 5.0),
            (45.0, 7.0, 1.0),
        ];
        let strides = [1, 2, 3, 7, 16, 64, 256];
        let mut seed = 0x5eed_u64;
        let (mut compared, mut skipped, mut missing_checked, mut polar_windows) = (0, 0, 0, 0);
        let mut zooms_seen = [false; 16];
        let mut crossed_seam = 0;
        for (rig_no, &(lat0, lon0, scale)) in rigs.iter().enumerate() {
            let rig = build(lat0, lon0, scale, rough);
            // One rig also has a lower zoom ceiling than the zooms asked for.
            let field = if rig_no == 3 {
                rig.field.clone().with_max_zoom(9)
            } else {
                rig.field.clone()
            };
            for n in 0..90 {
                let stride = strides[(unit(&mut seed) * strides.len() as f64) as usize];
                let width = 1 + (unit(&mut seed) * 40.0) as usize;
                let depth = 1 + (unit(&mut seed) * 40.0) as usize;
                let reach = i32::try_from(width.max(depth) as i64 * i64::from(stride)).unwrap();
                // Mostly around the origin (so seams and the antimeridian are crossed), sometimes far away.
                let spread = if n % 9 == 0 {
                    400_000.0
                } else {
                    f64::from(reach) * 1.5
                };
                let x0 = ((unit(&mut seed) - 0.5) * 2.0 * spread) as i32;
                let z0 = ((unit(&mut seed) - 0.5) * 2.0 * spread) as i32;
                let fine = field.zoom_for(scale * f64::from(stride));
                let zoom = match n % 3 {
                    0 => (unit(&mut seed) * 16.0) as u8,
                    _ => (i32::from(fine) + (unit(&mut seed) * 4.0) as i32 - 2).clamp(0, 15) as u8,
                };
                let plan = field.window_plan(x0, z0, width, depth, stride, zoom);
                let reference =
                    field.surface_ys_strided_reference(x0, z0, width, depth, stride, zoom);
                let plan = match plan {
                    Ok(plan) => plan,
                    Err(WindowPlanError::TooManyTiles) => {
                        // A window that reaches the polar cap has no separable plan: the per-point read answers it.
                        let reaches_cap = (0..depth).any(|j| {
                            let z = f64::from(z0) + j as f64 * f64::from(stride) + 0.5;
                            let lat = field.projection().to_lat_lon_unwrapped(0.0, z).lat;
                            lat.abs() > crate::projection::MAX_LATITUDE
                        });
                        assert!(
                            reaches_cap,
                            "rig {rig_no} window {n}: no plan away from the poles"
                        );
                        polar_windows += 1;
                        continue;
                    }
                    Err(WindowPlanError::Missing(ids)) => {
                        // The reference agrees that something is missing; then load it, if it is not too much.
                        assert_eq!(reference, None, "rig {rig_no} window {n}");
                        assert_eq!(
                            field.surface_ys_strided(x0, z0, width, depth, stride, zoom),
                            None
                        );
                        missing_checked += 1;
                        if ids.len() > 9 {
                            skipped += 1;
                            continue;
                        }
                        for id in ids {
                            field.store().load(id).unwrap();
                        }
                        field
                            .window_plan(x0, z0, width, depth, stride, zoom)
                            .unwrap_or_else(|e| panic!("rig {rig_no} window {n}: {e:?}"))
                    }
                    Err(e) => panic!("rig {rig_no} window {n}: {e:?}"),
                };
                assert_eq!((plan.width, plan.depth), (width, depth));
                assert_eq!(plan.tiles.len(), plan.tile_xs.len() * plan.tile_ys.len());
                assert_eq!(plan.zoom, zoom.min(field.max_zoom()));
                zooms_seen[usize::from(plan.zoom)] = true;
                crossed_seam += usize::from(plan.tiles.len() > 1);
                let reference_h = field
                    .heights_strided_reference(x0, z0, width, depth, stride, zoom)
                    .unwrap();
                let got_h = plan.heights_m();
                assert_eq!(got_h.len(), reference_h.len());
                for (k, (a, b)) in got_h.iter().zip(&reference_h).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "rig {rig_no} window {n} (x0 {x0} z0 {z0} {width}x{depth} stride {stride} zoom {zoom}) sample {k}: {a} vs {b}"
                    );
                }
                let ys = field
                    .surface_ys_strided(x0, z0, width, depth, stride, zoom)
                    .unwrap();
                let reference = field
                    .surface_ys_strided_reference(x0, z0, width, depth, stride, zoom)
                    .unwrap();
                assert_eq!(ys, reference, "rig {rig_no} window {n}");
                if stride == 1 {
                    assert_eq!(
                        field.surface_ys(x0, z0, width, depth, zoom).unwrap(),
                        reference
                    );
                }
                compared += 1;
            }
        }
        eprintln!(
            "window plan test: {compared} windows equal, {polar_windows} polar (no plan), {skipped} skipped (too many tiles), {missing_checked} checked while missing, {crossed_seam} across tiles, zooms {:?}",
            zooms_seen
                .iter()
                .enumerate()
                .filter(|(_, s)| **s)
                .map(|(z, _)| z)
                .collect::<Vec<_>>()
        );
        assert!(compared >= 300, "only {compared} windows compared");
        assert!(
            crossed_seam >= 100,
            "only {crossed_seam} windows across tiles"
        );
        assert!(
            zooms_seen.iter().filter(|s| **s).count() >= 12,
            "zooms {zooms_seen:?}"
        );
    }

    #[test]
    fn an_empty_window_plan_is_empty() {
        let rig = build(0.0, 0.0, 100.0, smooth);
        let plan = rig.field.window_plan(0, 0, 0, 5, 3, 8).unwrap();
        assert!(plan.heights_m().is_empty() && plan.tiles.is_empty());
        assert_eq!(
            rig.field.surface_ys_strided(0, 0, 4, 0, 3, 8),
            Some(Vec::new())
        );
        assert_eq!(
            rig.field.surface_ys_strided_reference(0, 0, 4, 0, 3, 8),
            Some(Vec::new())
        );
    }

    #[test]
    fn a_batched_read_with_a_tile_missing_gives_none_and_fetches_nothing() {
        let rig = build(0.0, 0.0, 100.0, smooth);
        rig.field
            .store()
            .load(TileId {
                z: 8,
                x: 127,
                y: 127,
            })
            .unwrap();
        assert!(rig.field.heights_m(-20, -20, 8, 8, 8).is_some());
        assert_eq!(rig.field.heights_m(-4, -4, 8, 8, 8), None);
        assert_eq!(rig.field.surface_ys(-4, -4, 8, 8, 8), None);
        assert_eq!(rig.fetcher.fetch_count(), 1);
        assert_eq!(rig.field.heights_m(0, 0, 0, 5, 8), Some(Vec::new()));
    }

    #[test]
    fn a_missing_tile_gives_none_never_a_number() {
        let rig = build(0.0, 0.0, 100.0, smooth);
        // Hold only the tile north-west of the origin's corner.
        rig.field
            .store()
            .load(TileId {
                z: 8,
                x: 127,
                y: 127,
            })
            .unwrap();
        // Deep inside it, the point is covered.
        assert!(rig.field.height_m(-30.0, -30.0, 8).is_some());
        // Near the corner a neighbouring tile is needed, and it is not local.
        assert_eq!(rig.field.height_m(2.0, 2.0, 8), None);
        assert_eq!(rig.field.surface_y(2, 2, 8), None);
        assert_eq!(rig.field.range(-10, -10, 10, 10, 8), None);
        // Nothing was fetched to find out.
        assert_eq!(rig.fetcher.fetch_count(), 1);
        // A point that is not a number has no height either.
        assert_eq!(rig.field.height_m(f64::NAN, 0.0, 8), None);
    }

    #[test]
    fn a_failing_fetcher_gives_an_error_from_the_blocking_form() {
        let rig = build(0.0, 0.0, 100.0, smooth);
        rig.fetcher
            .fail_with(Some(crate::source::FetchError::Temporary("offline".into())));
        assert!(rig.field.height_m_blocking(0.0, 0.0, 8).is_err());
        assert!(rig.field.range_blocking(0, 0, 5, 5, 8).is_err());
        assert_eq!(rig.field.height_m(0.0, 0.0, 8), None);
    }

    #[test]
    fn range_bounds_every_height_inside_small_and_large_rectangles() {
        // 60 m blocks at zoom 12 (38 m pixels): a block is bigger than a pixel. 5 m blocks: far smaller.
        for (scale, zoom) in [(60.0, 12u8), (5.0, 12), (400.0, 9)] {
            let rig = build(0.0, 0.0, scale, rough);
            let mut seed = 7u64;
            // Small rectangles, one across the seam at the origin, big ones, one wide enough to cover many tiles.
            for &(x0, z0, x1, z1) in &[
                (3, 4, 3, 4),
                (-2, -2, 2, 2),
                (10, 10, 12, 14),
                (-40, -35, 90, 77),
                (-300, -300, 300, 300),
            ] {
                let (lo, hi) = rig
                    .field
                    .range_blocking(x0, z0, x1, z1, zoom)
                    .unwrap()
                    .unwrap();
                assert!(lo <= hi);
                for _ in 0..400 {
                    let x = f64::from(x0) + unit(&mut seed) * f64::from(x1 - x0 + 1);
                    let z = f64::from(z0) + unit(&mut seed) * f64::from(z1 - z0 + 1);
                    let h = rig.field.height_m(x, z, zoom).unwrap();
                    assert!(
                        lo <= h && h <= hi,
                        "scale {scale}: {h} at ({x}, {z}) is outside {lo}..{hi} of rect {x0},{z0}..{x1},{z1}"
                    );
                }
            }
        }
    }

    #[test]
    fn range_bounds_heights_across_the_antimeridian_and_at_the_edge_of_the_map() {
        for (lat0, lon0) in [(5.0, 179.995), (84.9, 10.0)] {
            // Zoom 8 keeps the pole case, where a block spans many degrees of longitude, to a handful of tiles.
            let rig = build(lat0, lon0, 100.0, rough);
            let mut seed = 99u64;
            let (x0, z0, x1, z1) = (-300, -300, 700, 400);
            let (lo, hi) = rig
                .field
                .range_blocking(x0, z0, x1, z1, 8)
                .unwrap()
                .unwrap();
            for _ in 0..500 {
                let x = f64::from(x0) + unit(&mut seed) * f64::from(x1 - x0 + 1);
                let z = f64::from(z0) + unit(&mut seed) * f64::from(z1 - z0 + 1);
                let h = rig.field.height_m_blocking(x, z, 8).unwrap().unwrap();
                assert!(
                    lo <= h && h <= hi,
                    "{h} at ({x}, {z}) outside {lo}..{hi} near {lat0},{lon0}"
                );
            }
        }
    }

    #[test]
    fn range_is_tight_enough_to_be_useful() {
        // Height equals the longitude in degrees times ten: the range of a rectangle is its longitude span plus
        // about two pixels each side, nothing like the whole world's -1800..1800.
        let rig = build(0.0, 0.0, 100.0, |_, lon| lon * 10.0);
        let (lo, hi) = rig.field.range_blocking(0, 0, 99, 99, 9).unwrap().unwrap();
        let pixel_degrees = 360.0 / (256.0 * 512.0);
        let east_degrees = 100.0 * 100.0 / (crate::projection::EARTH_RADIUS_M.to_radians());
        assert!(
            f64::from(lo) > -2.5 * pixel_degrees * 10.0 && f64::from(lo) <= 0.0,
            "lo {lo}"
        );
        assert!(
            f64::from(hi) >= east_degrees * 10.0
                && f64::from(hi) < (east_degrees + 3.0 * pixel_degrees) * 10.0,
            "hi {hi}"
        );
        // A flat world has a flat range, however big the rectangle.
        let flat = build(0.0, 0.0, 100.0, |_, _| 42.5);
        assert_eq!(
            flat.field
                .range_blocking(-3000, -3000, 3000, 3000, 8)
                .unwrap(),
            Some((42.5, 42.5))
        );
    }

    #[test]
    fn zoom_for_picks_the_coarsest_zoom_that_is_fine_enough() {
        let at = |lat: f64| build(lat, 0.0, 1.0, smooth).field;
        let equator = at(0.0);
        // 156543 / 2^z m per pixel: 1223 (z7), 611.5 (z8), 305.7 (z9), 76.4 (z11), 4.78 (z15).
        assert_eq!(equator.zoom_for(1000.0), 8);
        assert_eq!(equator.zoom_for(611.5), 8);
        assert_eq!(equator.zoom_for(611.4), 9);
        assert_eq!(equator.zoom_for(100.0), 11);
        assert_eq!(equator.zoom_for(200_000.0), 0);
        assert_eq!(equator.zoom_for(0.5), 15);
        // At 60° pixels are half as wide on the ground: 782.7 (z6), 391.4 (z7), 195.7 (z8), 97.9 (z9), 76.4 (z10).
        let sixty = at(60.0);
        assert_eq!(sixty.zoom_for(100.0), 10);
        assert_eq!(sixty.zoom_for(1000.0), 7);
        assert!(sixty.zoom_for(100.0) < equator.zoom_for(100.0) + 1);
        // The ceiling is configurable; nonsense spacing gets the finest zoom.
        let capped = at(0.0).with_max_zoom(10);
        assert_eq!(capped.zoom_for(1.0), 10);
        assert_eq!(equator.zoom_for(f64::NAN), 15);
        assert_eq!(equator.zoom_for(-5.0), 15);
        assert_eq!(equator.with_max_zoom(99).max_zoom(), 15);
    }

    #[test]
    fn surface_y_is_the_scaled_elevation_rounded_down_at_the_block_centre() {
        let rig = build(20.0, 30.0, 2.0, |_, _| 123.7);
        // 63 + 123.7 / 2 = 124.85, and 0.0039 m of quantisation cannot reach 125.
        assert_eq!(rig.field.surface_y_blocking(5, -9, 12).unwrap(), Some(124));
        assert_eq!(rig.field.surface_y(5, -9, 12), Some(124));
        let sea = build(20.0, 30.0, 2.0, |_, _| 0.0);
        assert_eq!(sea.field.surface_y_blocking(0, 0, 12).unwrap(), Some(63));
        let trench = build(20.0, 30.0, 1.0, |_, _| -10.5);
        assert_eq!(trench.field.surface_y_blocking(0, 0, 12).unwrap(), Some(52));
    }

    #[test]
    fn tiles_for_lists_exactly_the_tiles_a_rectangle_reads() {
        // The origin at the middle of tile 4/5/6 and tiny blocks: one block reads that tile alone.
        let centre =
            crate::projection::pixel_to_latlon(5.0 * 256.0 + 128.0, 6.0 * 256.0 + 128.0, 4);
        let rig = build(centre.lat, centre.lon, 10.0, smooth);
        let one = TileId { z: 4, x: 5, y: 6 };
        assert_eq!(rig.field.tiles_for(0, 0, 0, 0, 4), vec![one]);
        // A rectangle across a seam lists both sides, sorted and without repeats.
        let seam = build(0.0, 0.0, 100.0, smooth);
        let ids = seam.field.tiles_for(-4, -4, 4, 4, 8);
        assert_eq!(ids.len(), 4);
        assert!(ids.windows(2).all(|w| w[0] < w[1]));
        // Loading exactly those makes range answer without another fetch.
        for id in &ids {
            seam.field.store().load(*id).unwrap();
        }
        assert!(seam.field.range(-4, -4, 4, 4, 8).is_some());
        assert_eq!(seam.fetcher.fetch_count(), 4);
    }

    /// A pole's flatness test terrain: smooth in longitude and latitude, so any jump is the field's own.
    fn polar_rig(lat0: f64, lon0: f64, scale: f64) -> Rig {
        build(lat0, lon0, scale, smooth)
    }

    /// Loads every tile a rectangle needs, so the non-blocking reads can answer.
    fn load_for(field: &ElevationField, x0: i32, z0: i32, x1: i32, z1: i32, zoom: u8) {
        for id in field.tiles_for(x0, z0, x1, z1, zoom) {
            field.store().load_or_sea(id).unwrap();
        }
    }

    #[test]
    fn the_surface_is_finite_and_continuous_over_a_pole() {
        // 1 km blocks from 80 degrees north: the pole is 1,112 blocks north, and the walk goes on to 4,000.
        let rig = polar_rig(80.0, 170.0, 1000.0);
        let zoom = 4;
        let (mut prev, mut worst, mut in_cap, mut folded): (Option<f64>, f64, usize, usize) =
            (None, 0.0, 0, 0);
        for i in 0..=4000 {
            let z = -f64::from(i);
            let h = rig
                .field
                .height_m_blocking(3.0, z, zoom)
                .unwrap()
                .expect("a height");
            assert!(h.is_finite(), "z {z}: {h}");
            if let Some(p) = prev {
                worst = worst.max((f64::from(h) - p).abs());
            }
            prev = Some(f64::from(h));
            let raw = rig.field.projection().to_lat_lon_unwrapped(3.0, z).lat;
            in_cap += usize::from(raw.abs() > crate::projection::MAX_LATITUDE);
            folded += usize::from(raw > 90.0);
        }
        assert!(
            in_cap > 500 && folded > 500,
            "cap {in_cap}, folded {folded}"
        );
        // The cap swings at most about 700 m over 550 blocks; no wall, no jump at the pole.
        assert!(worst < 2.0, "largest step between blocks {worst} m");
        // At the pole the surface is the pole's mean height, whatever the longitude.
        let north = rig.field.store().load(POLE_TILE).unwrap().north_edge_mean();
        let pole_z = -(10.0f64.to_radians() * crate::projection::EARTH_RADIUS_M / 1000.0);
        for lon_blocks in [-300.0, 0.0, 250.0] {
            let h = rig
                .field
                .height_m_blocking(lon_blocks, pole_z, zoom)
                .unwrap()
                .unwrap();
            assert!((h - north).abs() < 1.0, "{h} at the pole, mean {north}");
        }
        // And the same over the south pole.
        let south_rig = polar_rig(-80.0, -100.0, 1000.0);
        let south = south_rig
            .field
            .store()
            .load(POLE_TILE)
            .unwrap()
            .south_edge_mean();
        let h = south_rig
            .field
            .height_m_blocking(40.0, -pole_z, zoom)
            .unwrap()
            .unwrap();
        assert!(
            (h - south).abs() < 1.0,
            "{h} at the south pole, mean {south}"
        );
        let mut prev: Option<f64> = None;
        let mut worst = 0.0f64;
        for i in 0..=4000 {
            let h = south_rig
                .field
                .height_m_blocking(3.0, f64::from(i), zoom)
                .unwrap()
                .unwrap();
            assert!(h.is_finite());
            if let Some(p) = prev {
                worst = worst.max((f64::from(h) - p).abs());
            }
            prev = Some(f64::from(h));
        }
        assert!(worst < 2.0, "largest step over the south pole {worst} m");
    }

    #[test]
    fn the_surface_is_continuous_across_the_antimeridian_inside_the_polar_cap() {
        // 1 km blocks from 85 degrees north; 20 blocks north of that is inside the cap, where a block is 0.1 degrees
        // of longitude, so a walk east goes round the pole's circle in a few thousand blocks.
        let rig = polar_rig(85.0, 179.0, 1000.0);
        let zoom = 4;
        let (mut prev, mut worst, mut crossed): (Option<f64>, f64, bool) = (None, 0.0, false);
        for i in -1500..=2500 {
            let x = f64::from(i);
            let h = rig
                .field
                .height_m_blocking(x, -20.0, zoom)
                .unwrap()
                .unwrap();
            assert!(h.is_finite());
            if let Some(p) = prev {
                worst = worst.max((f64::from(h) - p).abs());
            }
            prev = Some(f64::from(h));
            let lon = rig.field.projection().to_lat_lon_unwrapped(x, -20.0).lon;
            crossed |= lon > 180.0;
        }
        assert!(crossed);
        assert!(worst < 1.0, "largest step between blocks {worst} m");
    }

    #[test]
    fn every_read_path_agrees_near_a_pole_and_across_the_antimeridian() {
        use crate::window::WindowPlanError;
        // (origin lat, origin lon, metres per block, x0, z0, stride, zoom, samples per side)
        let cases: [(f64, f64, f64, i32, i32, i32, u8, usize); 7] = [
            // Folded past the north pole, a little past the Mercator limit, across the antimeridian.
            (84.0, 179.9, 500.0, -5, -2400, 1, 5, 16),
            // Straddling the pole itself.
            (84.0, 179.9, 500.0, -8, -1334 - 8, 1, 5, 16),
            // Strided over the pole and the antimeridian: a far node of the octree.
            (84.0, 179.9, 500.0, -300, -1500, 37, 5, 16),
            // The south pole.
            (-84.0, -179.95, 500.0, -100, 1326, 1, 5, 16),
            // Inside the cap, not folded.
            (84.9, 10.0, 2000.0, -50, -30, 3, 6, 12),
            // Whole laps of both axes: 20 km blocks, 4,000 km between samples.
            (60.0, 100.0, 20_000.0, -3000, -1000, 200, 3, 16),
            // No pole at all: the fast path must still be taken and agree.
            (10.0, 179.99, 50.0, -500, -40, 25, 9, 16),
        ];
        for (case, &(lat0, lon0, scale, x0, z0, stride, zoom, n)) in cases.iter().enumerate() {
            let rig = polar_rig(lat0, lon0, scale);
            let field = &rig.field;
            let (last_x, last_z) = (x0 + stride * (n as i32 - 1), z0 + stride * (n as i32 - 1));
            // Nothing is local yet: no answer, whichever way it is asked.
            assert_eq!(field.surface_ys_strided(x0, z0, n, n, stride, zoom), None);
            assert_eq!(field.range(x0, z0, last_x, last_z, zoom), None);
            let ids = field.tiles_for(x0, z0, last_x, last_z, zoom);
            let side = 1usize << zoom;
            assert!(
                ids.iter().filter(|id| id.z == zoom).count() <= side * side,
                "case {case}: {} tiles",
                ids.len()
            );
            let polar = (0..n).any(|j| {
                let z = f64::from(z0) + (j as f64) * f64::from(stride) + 0.5;
                field.projection().to_lat_lon_unwrapped(0.0, z).lat.abs()
                    > crate::projection::MAX_LATITUDE
            });
            assert_eq!(
                ids.contains(&POLE_TILE),
                polar,
                "case {case}: the pole tile is listed exactly when the cap is read"
            );
            for id in ids {
                field.store().load(id).unwrap();
            }
            // The separable plan exists away from the poles, and is declined at them.
            match field.window_plan(x0, z0, n, n, stride, zoom) {
                Ok(_) => assert!(!polar, "case {case}: plan across a pole"),
                Err(WindowPlanError::TooManyTiles) => assert!(polar, "case {case}"),
                Err(e) => panic!("case {case}: {e:?}"),
            }
            let strided = field
                .surface_ys_strided(x0, z0, n, n, stride, zoom)
                .unwrap_or_else(|| panic!("case {case}: strided read has no answer"));
            let heights = field
                .heights_strided_reference(x0, z0, n, n, stride, zoom)
                .unwrap();
            let (lo, hi) = field.range(x0, z0, last_x, last_z, zoom).unwrap();
            assert!(lo <= hi);
            for j in 0..n {
                for i in 0..n {
                    let (x, z) = (x0 + i as i32 * stride, z0 + j as i32 * stride);
                    let point = field
                        .height_m(f64::from(x) + 0.5, f64::from(z) + 0.5, zoom)
                        .unwrap();
                    assert!(point.is_finite(), "case {case}: {x},{z}");
                    assert_eq!(
                        point.to_bits(),
                        heights[j * n + i].to_bits(),
                        "case {case}: {x},{z}"
                    );
                    assert_eq!(Some(strided[j * n + i]), field.surface_y(x, z, zoom));
                    assert_eq!(strided[j * n + i], field.block_y_of(point));
                    assert!(
                        lo <= point && point <= hi,
                        "case {case}: {point} outside {lo}..{hi}"
                    );
                }
            }
            if stride == 1 {
                let batch = field.heights_m(x0, z0, n, n, zoom).unwrap();
                assert_eq!(
                    batch.iter().map(|h| h.to_bits()).collect::<Vec<_>>(),
                    heights.iter().map(|h| h.to_bits()).collect::<Vec<_>>(),
                    "case {case}"
                );
                assert_eq!(field.surface_ys(x0, z0, n, n, zoom).unwrap(), strided);
            }
        }
    }

    #[test]
    fn a_rectangle_wider_than_a_lap_lists_each_tile_once_and_reads_finite_heights() {
        let rig = polar_rig(60.0, 20.0, 1000.0);
        let field = &rig.field;
        // A lap of longitude at 60 degrees is 20,037 blocks of 1 km: this rectangle is seven laps wide.
        let lap = 2.0 * std::f64::consts::PI * crate::projection::EARTH_RADIUS_M * 0.5 / 1000.0;
        assert!((lap - 20_037.5).abs() < 1.0);
        for zoom in [0u8, 1, 2, 3] {
            let ids = field.tiles_for(-70_000, -3_000, 70_000, 3_000, zoom);
            let side = 1usize << zoom;
            let of_zoom: Vec<_> = ids.iter().filter(|id| id.z == zoom).collect();
            assert!(
                of_zoom.len() <= side * side,
                "zoom {zoom}: {} tiles",
                of_zoom.len()
            );
            assert!(ids.windows(2).all(|w| w[0] < w[1]), "sorted and unique");
            // Every column of the world is read, once.
            let mut columns: Vec<u32> = of_zoom.iter().map(|id| id.x).collect();
            columns.sort_unstable();
            columns.dedup();
            assert_eq!(columns.len(), side, "zoom {zoom}");
            // 54 degrees of latitude from 33 to 87 reach the north cap.
            assert!(ids.contains(&POLE_TILE), "zoom {zoom}");
        }
        // Taller than a lap of latitude: the whole world once.
        let all = field.tiles_for(-100, -80_000, 100, 80_000, 2);
        assert_eq!(all.iter().filter(|id| id.z == 2).count(), 16);
        // Heights across the laps are finite, bounded by the range, and periodic in longitude.
        let (lo, hi) = field
            .range_blocking(-70_000, -3_000, 70_000, 3_000, 3)
            .unwrap()
            .unwrap();
        assert!(lo.is_finite() && hi.is_finite() && lo <= hi);
        for i in 0..40 {
            let x = -70_000.0 + f64::from(i) * 3_511.0;
            let z = -2_500.0 + f64::from(i) * 120.0;
            let h = field.height_m_blocking(x, z, 3).unwrap().unwrap();
            assert!(h.is_finite() && lo <= h && h <= hi, "{h} at {x},{z}");
            let again = field.height_m_blocking(x + lap, z, 3).unwrap().unwrap();
            assert!((h - again).abs() < 0.05, "a lap on: {h} vs {again}");
        }
        // A strided window of seven laps and of 900 degrees of latitude is finite and equals the point reads.
        let (x0, z0, stride, n) = (-60_000, -40_000, 9_000, 16);
        load_for(
            field,
            x0,
            z0,
            x0 + stride * (n as i32 - 1),
            z0 + stride * (n as i32 - 1),
            2,
        );
        let ys = field.surface_ys_strided(x0, z0, n, n, stride, 2).unwrap();
        for j in 0..n {
            for i in 0..n {
                let (x, z) = (x0 + i as i32 * stride, z0 + j as i32 * stride);
                assert_eq!(Some(ys[j * n + i]), field.surface_y(x, z, 2), "{x},{z}");
            }
        }
        // A row window seven laps wide still plans (its row has no pole) and equals the point reads bit for bit.
        load_for(field, -70_000, 0, 65_000, 0, 3);
        let plan = field
            .window_plan(-70_000, 0, 16, 1, 9_000, 3)
            .expect("a plan across laps");
        let want = field
            .heights_strided_reference(-70_000, 0, 16, 1, 9_000, 3)
            .unwrap();
        let got = plan.heights_m();
        assert_eq!(
            got.iter().map(|h| h.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|h| h.to_bits()).collect::<Vec<_>>()
        );
        assert!(got.iter().all(|h| h.is_finite()));
    }

    #[test]
    fn block_coordinates_up_to_two_to_the_thirty_do_not_overflow() {
        let far = 1i32 << 30;
        for (lat0, lon0, scale) in [
            (60.0, 20.0, 1.0),
            (0.0, 0.0, 1.0),
            (84.9, 179.9, 100.0),
            (-60.0, -170.0, 0.5),
        ] {
            let rig = polar_rig(lat0, lon0, scale);
            let field = &rig.field;
            for &(x, z) in &[
                (far, far),
                (-far, far),
                (far, -far),
                (-far, -far),
                (i32::MAX, i32::MIN),
                (i32::MIN, i32::MAX),
                (0, far),
                (far, 0),
            ] {
                let h = field
                    .height_m_blocking(f64::from(x) + 0.5, f64::from(z) + 0.5, 2)
                    .unwrap()
                    .unwrap_or_else(|| panic!("{lat0}: no height at {x},{z}"));
                assert!(h.is_finite(), "{h} at {x},{z}");
                assert_eq!(
                    field.surface_y_blocking(x, z, 2).unwrap(),
                    Some(field.block_y_of(h))
                );
                // A node-sized rectangle (2^26 blocks) around the point, clamped to i32.
                let half = 1i32 << 25;
                let (xa, xb) = (x.saturating_sub(half), x.saturating_add(half));
                let (za, zb) = (z.saturating_sub(half), z.saturating_add(half));
                let (lo, hi) = field
                    .range_blocking(xa, za, xb, zb, 2)
                    .unwrap()
                    .expect("a range");
                assert!(lo.is_finite() && hi.is_finite() && lo <= hi);
                let ids = field.tiles_for(xa, za, xb, zb, 2);
                assert!(ids.iter().filter(|id| id.z == 2).count() <= 16);
                assert!(ids.iter().all(|id| id.validate().is_ok()));
                // A strided far node window of 16 by 16 samples 2^26 blocks apart.
                let (x0, z0) = (
                    x.clamp(-far, far - 16 * (1 << 26)),
                    z.clamp(-far, far - 16 * (1 << 26)),
                );
                load_for(field, x0, z0, x0 + 15 * (1 << 26), z0 + 15 * (1 << 26), 2);
                let ys = field
                    .surface_ys_strided(x0, z0, 16, 16, 1 << 26, 2)
                    .expect("a strided window");
                assert_eq!(ys.len(), 256);
                let (i, j) = (3, 11);
                assert_eq!(
                    Some(ys[j * 16 + i]),
                    field.surface_y(x0 + i as i32 * (1 << 26), z0 + j as i32 * (1 << 26), 2)
                );
            }
        }
    }

    #[test]
    fn a_bad_pixel_row_in_a_tile_leaves_no_trace_in_reads_or_ranges() {
        use crate::projection::pixel_to_latlon;
        // One pixel row of zoom-15 tile (24295, 13727) reads 4,475 m too low; the terrain is a smooth slope.
        let pit = pixel_to_latlon(24295.0 * 256.0 + 100.5, 13727.0 * 256.0 + 105.5, 15);
        let (pit_lat, lat0) = (pit.lat, pit.lat);
        let height = move |lat: f64, _lon: f64| {
            let smooth = 7280.0 + (lat - lat0) * 10_000.0;
            if (lat - pit_lat).abs() < 1e-9 {
                smooth - 4475.0
            } else {
                smooth
            }
        };
        let dir = TempDir::new();
        let fetcher = Arc::new(MemoryFetcher::new(height));
        let store = Arc::new(TileStore::new(dir.path(), fetcher, 64));
        let field = ElevationField::new(
            store,
            Projection::local(pit.lat, pit.lon, 1.0).unwrap(),
            VerticalMap::new(63, 1.0),
        );
        // At the pit, a few metres either side, and in a rectangle over it (the rows are about 4 m apart).
        for dz in [-8.0, -4.0, -2.0, 0.0, 2.0, 4.0, 8.0] {
            let h = field.height_m_blocking(0.0, dz, 15).unwrap().unwrap();
            assert!((7200.0..7360.0).contains(&h), "{h} m at dz {dz}");
        }
        let (lo, hi) = field.range_blocking(-60, -60, 60, 60, 15).unwrap().unwrap();
        assert!(lo > 7000.0 && hi < 7500.0, "range {lo}..{hi}");
        let tile = field
            .store()
            .load(TileId::new(15, 24295, 13727).unwrap())
            .unwrap();
        assert_eq!(tile.repaired(), 256);
        assert!(tile.min() > 7000.0, "tile min {}", tile.min());
    }
}
