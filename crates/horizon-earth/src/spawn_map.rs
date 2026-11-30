//! The maths behind the spawn picker: a scrollable, zoomable world map the player clicks to choose where to start.
//!
//! No UI, no GPU and no I/O: plain `f64` arithmetic that a screen can drive. [`MapView`] is the camera (a centre in
//! Web-Mercator units and a fractional zoom) with drag-to-pan, zoom around the cursor, the clamps that keep the map
//! on the world, and the conversion between map-local pixels and latitude/longitude; the map repeats sideways, so a
//! click right of the antimeridian is a negative longitude. [`MapView::visible_tiles`] lists the elevation tiles to
//! draw with their rectangles, [`fallback`] says what to draw for a tile that has not arrived (a cut-out of the
//! nearest ancestor that has), and [`colour`] and [`tile_rgba`] turn elevation into map colours with light hill
//! shading.
//!
//! Mercator units run from 0 to 1 across the world: `x` from the west edge (-180 degrees) to the east edge, `y`
//! from the northern limit ([`MAX_LATITUDE`](crate::projection::MAX_LATITUDE)) to the southern one.

use crate::coarse::SNOWLINE_M;
use crate::projection::{
    LatLon, clamp_latitude, latlon_to_pixel, pixel_to_latlon, wrap_longitude,
};
use crate::tile::{MAX_ZOOM as DATA_MAX_ZOOM, TILE_SIZE, Tile, TileId};

/// GUI pixels a tile spans at its own whole zoom: at zoom z the whole world is `TILE_PX * 2^z` pixels across.
pub const TILE_PX: f64 = 128.0;
/// The finest zoom of the view (town level). Tiles exist to `tile::MAX_ZOOM`; 13 is a town's streets.
pub const MAX_ZOOM: f64 = 13.0;
/// The finest tile zoom drawn.
pub const MAX_TILE_ZOOM: u8 = 13;

const _: () = assert!(MAX_TILE_ZOOM <= DATA_MAX_ZOOM);

/// The world's Mercator pixel space at zoom 0 is this many pixels across (the projection's own unit).
const UNIT_PX: f64 = TILE_SIZE as f64;

/// What the map shows: its centre in Web-Mercator units (`x` 0..1 west to east from -180 degrees, wraps; `y` 0..1
/// north to south, 0 = [`MAX_LATITUDE`](crate::projection::MAX_LATITUDE) north) and a fractional zoom.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MapView {
    pub x: f64,
    pub y: f64,
    pub zoom: f64,
}

/// A tile to draw: its id and where it goes, map-local GUI pixels `[x, y, w, h]` (top-left of the map is 0,0).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placed {
    pub id: TileId,
    pub rect: [f64; 4],
}

/// Mercator units of a place.
fn to_mercator(lat: f64, lon: f64) -> (f64, f64) {
    let (px, py) = latlon_to_pixel(lat, lon, 0);
    (px / UNIT_PX, py / UNIT_PX)
}

impl MapView {
    /// A view of size `size` (w, h GUI px) centred on lat/lon at `zoom`, clamped (see [`MapView::clamp`]).
    pub fn centred(lat: f64, lon: f64, zoom: f64, size: (f64, f64)) -> Self {
        let (x, y) = to_mercator(lat, lon);
        let mut view = Self { x, y, zoom };
        view.clamp(size);
        view
    }

    /// The coarsest zoom for a map of `size`: the world's height (`TILE_PX * 2^zoom`) fills the map's height, never
    /// below 0.
    pub fn min_zoom(size: (f64, f64)) -> f64 {
        if size.1.is_finite() && size.1 > TILE_PX {
            (size.1 / TILE_PX).log2().min(MAX_ZOOM)
        } else {
            0.0
        }
    }

    /// Pixels across the whole world at this zoom: `TILE_PX * 2^zoom`.
    pub fn scale(&self) -> f64 {
        TILE_PX * self.zoom.exp2()
    }

    /// Keeps the view valid: zoom in `[min_zoom(size), MAX_ZOOM]`; `x` wrapped into `[0, 1)`; `y` so the view never
    /// shows past the Mercator limit north or south (when the world is shorter than the view, `y = 0.5`).
    pub fn clamp(&mut self, size: (f64, f64)) {
        self.zoom = if self.zoom.is_finite() {
            self.zoom
        } else {
            0.0
        };
        self.zoom = self.zoom.max(Self::min_zoom(size)).min(MAX_ZOOM);
        self.x = if self.x.is_finite() {
            self.x.rem_euclid(1.0)
        } else {
            0.5
        };
        // rem_euclid can round a tiny negative up to exactly 1.0.
        if self.x >= 1.0 {
            self.x = 0.0;
        }
        let half = size.1 / 2.0 / self.scale();
        self.y = if !self.y.is_finite() || half >= 0.5 {
            0.5
        } else {
            self.y.clamp(half, 1.0 - half)
        };
    }

    /// The centre as latitude/longitude (lon in `[-180, 180)`).
    pub fn centre(&self) -> LatLon {
        unit_to_latlon(self.x, self.y)
    }

    /// The place under map-local pixel `(px, py)`: latitude clamped to +-[`MAX_LATITUDE`](crate::projection::MAX_LATITUDE), longitude wrapped to
    /// `[-180, 180)` (the map repeats sideways).
    pub fn to_latlon(&self, at: (f64, f64), size: (f64, f64)) -> LatLon {
        let scale = self.scale();
        unit_to_latlon(
            self.x + (at.0 - size.0 / 2.0) / scale,
            self.y + (at.1 - size.1 / 2.0) / scale,
        )
    }

    /// Map-local pixel of lat/lon: of the sideways copies, the one nearest the map's centre.
    pub fn to_screen(&self, lat: f64, lon: f64, size: (f64, f64)) -> (f64, f64) {
        let (mx, my) = to_mercator(lat, lon);
        let mx = mx + (self.x - mx).round();
        let scale = self.scale();
        (
            size.0 / 2.0 + (mx - self.x) * scale,
            size.1 / 2.0 + (my - self.y) * scale,
        )
    }

    /// Drags the map by `(dx, dy)` pixels: the ground under the pointer follows it (pointer moves right => centre
    /// `x` decreases by `dx / scale`). Clamped after.
    pub fn pan(&mut self, delta: (f64, f64), size: (f64, f64)) {
        let scale = self.scale();
        self.x -= delta.0 / scale;
        self.y -= delta.1 / scale;
        self.clamp(size);
    }

    /// Zooms by `delta` levels (positive = in) keeping the place under map-local `at` under it (except where clamps
    /// forbid). Clamped after.
    pub fn zoom_at(&mut self, delta: f64, at: (f64, f64), size: (f64, f64)) {
        let (ox, oy) = (at.0 - size.0 / 2.0, at.1 - size.1 / 2.0);
        let scale = self.scale();
        let (anchor_x, anchor_y) = (self.x + ox / scale, self.y + oy / scale);
        self.zoom += delta;
        self.clamp(size);
        let scale = self.scale();
        self.x = anchor_x - ox / scale;
        self.y = anchor_y - oy / scale;
        self.clamp(size);
    }

    /// The zoom of the tiles drawn: `floor(zoom)` clamped to `0..=MAX_TILE_ZOOM` (a tile then spans `TILE_PX..2 *
    /// TILE_PX` pixels; data is 256 px so never blurrier than 2:1).
    pub fn tile_zoom(&self) -> u8 {
        self.zoom.floor().clamp(0.0, f64::from(MAX_TILE_ZOOM)) as u8
    }

    /// Every tile of [`MapView::tile_zoom`] the view shows, each with its map-local rectangle; the world repeats
    /// sideways so the same id appears once per visible copy (`x` index wrapped modulo `2^z`); rows outside
    /// `0..2^z` left out. Nearest the centre first.
    pub fn visible_tiles(&self, size: (f64, f64)) -> Vec<Placed> {
        let z = self.tile_zoom();
        let n = f64::from(1u32 << z);
        let scale = self.scale();
        let side = scale / n;
        let (half_w, half_h) = (size.0 / 2.0 / scale, size.1 / 2.0 / scale);
        if !(size.0 > 0.0 && size.1 > 0.0 && side > 0.0) {
            return Vec::new();
        }
        let col_first = ((self.x - half_w) * n).floor();
        let col_last = (((self.x + half_w) * n).ceil() - 1.0).max(col_first);
        let row_first = ((self.y - half_h) * n).floor().max(0.0);
        let row_last = (((self.y + half_h) * n).ceil() - 1.0).min(n - 1.0);
        let mut tiles = Vec::new();
        let mut row = row_first;
        while row <= row_last {
            let mut col = col_first;
            while col <= col_last {
                tiles.push(Placed {
                    id: TileId {
                        z,
                        x: col.rem_euclid(n) as u32,
                        y: row as u32,
                    },
                    rect: [
                        size.0 / 2.0 + (col / n - self.x) * scale,
                        size.1 / 2.0 + (row / n - self.y) * scale,
                        side,
                        side,
                    ],
                });
                col += 1.0;
            }
            row += 1.0;
        }
        let centre = (size.0 / 2.0, size.1 / 2.0);
        let distance = |p: &Placed| {
            let (dx, dy) = (
                p.rect[0] + side / 2.0 - centre.0,
                p.rect[1] + side / 2.0 - centre.1,
            );
            dx * dx + dy * dy
        };
        tiles.sort_by(|a, b| distance(a).total_cmp(&distance(b)));
        tiles
    }
}

/// Mercator units (x may be outside 0..1: the map repeats) to a place on the globe.
fn unit_to_latlon(x: f64, y: f64) -> LatLon {
    let at = pixel_to_latlon(x * UNIT_PX, y * UNIT_PX, 0);
    LatLon {
        lat: clamp_latitude(at.lat),
        lon: wrap_longitude(at.lon),
    }
}

/// What to draw for tile `id` given which tiles are at hand: `id` itself with uv `[0, 0, 1, 1]` when `have(id)`;
/// else the nearest ancestor (parent, grandparent ... up to zoom 0) that `have()` says is at hand, with the uv
/// sub-rectangle `[u0, v0, u1, v1]` of that ancestor that covers `id`; `None` when no ancestor is at hand.
pub fn fallback(id: TileId, have: impl Fn(TileId) -> bool) -> Option<(TileId, [f64; 4])> {
    let mut at = id;
    let mut uv = [0.0, 0.0, 1.0, 1.0];
    loop {
        if have(at) {
            return Some((at, uv));
        }
        let parent = at.parent()?;
        // `at` is one quarter of `parent`: its column and row parity say which.
        let (right, below) = (f64::from(at.x & 1), f64::from(at.y & 1));
        uv = [
            (uv[0] + right) / 2.0,
            (uv[1] + below) / 2.0,
            (uv[2] + right) / 2.0,
            (uv[3] + below) / 2.0,
        ];
        at = parent;
    }
}

/// Water at the surface (0 m), as RGB.
const WATER_SHALLOW: [f32; 3] = [86.0, 150.0, 205.0];
/// Water at [`WATER_DEEP_M`] and below.
const WATER_DEEP: [f32; 3] = [12.0, 38.0, 96.0];
/// The depth in metres at which water reaches its darkest.
const WATER_DEEP_M: f32 = 6000.0;

/// Land colour stops, `(height in metres, RGB)`, rising: lowland green, yellow-green, tan, brown, dark brown, grey
/// rock, then white at the snowline. Between two stops the colour is a straight blend; above the last it stays.
const LAND_STOPS: [(f32, [f32; 3]); 7] = [
    (0.0, [64.0, 128.0, 62.0]),
    (250.0, [112.0, 158.0, 70.0]),
    (700.0, [204.0, 192.0, 110.0]),
    (1500.0, [172.0, 134.0, 84.0]),
    (3000.0, [116.0, 88.0, 68.0]),
    (4500.0, [150.0, 148.0, 146.0]),
    (SNOWLINE_M as f32, [250.0, 251.0, 255.0]),
];

fn mix(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn to_bytes(rgb: [f32; 3]) -> [u8; 4] {
    let byte = |v: f32| v.round().clamp(0.0, 255.0) as u8;
    [byte(rgb[0]), byte(rgb[1]), byte(rgb[2]), 255]
}

/// The colour (RGB, 0..255 as floats) of ground at `height_m`.
fn base_colour(height_m: f32) -> [f32; 3] {
    if height_m.is_nan() || height_m <= 0.0 {
        let depth = if height_m.is_nan() {
            0.0
        } else {
            (-height_m / WATER_DEEP_M).clamp(0.0, 1.0)
        };
        return mix(WATER_SHALLOW, WATER_DEEP, depth);
    }
    for pair in LAND_STOPS.windows(2) {
        let ((h0, c0), (h1, c1)) = (pair[0], pair[1]);
        if height_m < h1 {
            return mix(c0, c1, (height_m - h0) / (h1 - h0));
        }
    }
    LAND_STOPS[LAND_STOPS.len() - 1].1
}

/// The colour of ground at `height_m` metres as RGBA: water (height <= 0) blue, deeper darker; land by elevation:
/// green lowland -> yellow/tan -> brown mountains -> grey rock -> white above [`SNOWLINE_M`]. A smooth gradient
/// between the stop constants.
pub fn colour(height_m: f32) -> [u8; 4] {
    to_bytes(base_colour(height_m))
}

/// Metres of height difference between neighbouring pixels that shade fully, at zoom 0 (where a pixel spans
/// ~150 km, so even great ranges differ by little from one pixel to the next).
const SHADE_FULL_M_AT_ZOOM_0: f32 = 900.0;
/// How fast that difference shrinks with each zoom level: a pixel covers half the ground, but slopes are not
/// self-similar, so less than half (2^-0.6 a level) keeps mountains visible without turning hills into noise.
const SHADE_ZOOM_FALLOFF: f32 = 0.6;
/// The most a pixel is lightened or darkened by the hill shading, as a fraction of its colour.
const SHADE_STRENGTH: f32 = 0.45;

/// The tile as 256x256 RGBA bytes (row-major, north row first, 4 bytes a pixel, alpha 255): [`colour`] of each
/// height, land lightly hill-shaded from the height difference to the west and north neighbours (a light from the
/// north-west: ground rising to the east or south faces the light and brightens; water is not shaded). The shading
/// strength is scaled for the tile's `zoom` so mountains show at every zoom.
pub fn tile_rgba(tile: &Tile, zoom: u8) -> Vec<u8> {
    let side = TILE_SIZE as usize;
    let full = SHADE_FULL_M_AT_ZOOM_0 * (-SHADE_ZOOM_FALLOFF * f32::from(zoom)).exp2();
    let heights = tile.heights();
    let mut out = Vec::with_capacity(side * side * 4);
    for py in 0..side {
        for px in 0..side {
            let h = heights[py * side + px];
            let mut rgb = base_colour(h);
            if h > 0.0 {
                let west = heights[py * side + px.saturating_sub(1)];
                let north = heights[py.saturating_sub(1) * side + px];
                let slope = ((h - west) + (h - north)) / full;
                let light = 1.0 + slope.clamp(-1.0, 1.0) * SHADE_STRENGTH;
                rgb = [rgb[0] * light, rgb[1] * light, rgb[2] * light];
            }
            out.extend_from_slice(&to_bytes(rgb));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::projection::MAX_LATITUDE;
    use crate::testing::{encode_height, encode_png};
    use std::collections::HashSet;

    const SIZE: (f64, f64) = (400.0, 300.0);
    const PLACES: [(f64, f64); 6] = [
        (0.0, 0.0),
        (48.85, 2.35),
        (-33.87, 151.21),
        (-34.6, -58.38),
        (64.1, -21.9),
        (-77.8, 166.7),
    ];

    fn view_at(lat: f64, lon: f64, zoom: f64) -> MapView {
        MapView::centred(lat, lon, zoom, SIZE)
    }

    #[test]
    fn pixel_and_place_round_trip_at_several_zooms() {
        for zoom in [0.6, 3.0, 7.5, 13.0] {
            let view = view_at(10.0, 20.0, zoom);
            for (lat, lon) in PLACES {
                let at = view.to_screen(lat, lon, SIZE);
                let back = view.to_latlon(at, SIZE);
                assert!(
                    (back.lat - lat).abs() < 1e-6,
                    "lat {lat} at zoom {zoom}: {back:?}"
                );
                let dlon = wrap_longitude(back.lon - lon);
                assert!(dlon.abs() < 1e-6, "lon {lon} at zoom {zoom}: {back:?}");
            }
            let c = view.to_latlon((SIZE.0 / 2.0, SIZE.1 / 2.0), SIZE);
            let centre = view.centre();
            assert!((c.lat - centre.lat).abs() < 1e-9 && (c.lon - centre.lon).abs() < 1e-9);
        }
    }

    #[test]
    fn centred_view_puts_its_place_in_the_middle() {
        let view = view_at(48.85, 2.35, 9.0);
        let at = view.to_screen(48.85, 2.35, SIZE);
        assert!(
            (at.0 - 200.0).abs() < 1e-6 && (at.1 - 150.0).abs() < 1e-6,
            "{at:?}"
        );
        let c = view.centre();
        assert!((c.lat - 48.85).abs() < 1e-9 && (c.lon - 2.35).abs() < 1e-9);
    }

    #[test]
    fn known_values_at_the_origin() {
        let zoom = 4.0;
        let view = view_at(0.0, 0.0, zoom);
        let c = view.to_latlon((SIZE.0 / 2.0, SIZE.1 / 2.0), SIZE);
        assert!(c.lat.abs() < 1e-9 && c.lon.abs() < 1e-9, "{c:?}");
        // A quarter of the world's width east of the centre is 90 degrees east.
        let quarter = TILE_PX * 16.0 / 4.0;
        let east = view.to_latlon((SIZE.0 / 2.0 + quarter, SIZE.1 / 2.0), SIZE);
        assert!(
            (east.lon - 90.0).abs() < 1e-9 && east.lat.abs() < 1e-9,
            "{east:?}"
        );
        let west = view.to_latlon((SIZE.0 / 2.0 - quarter, SIZE.1 / 2.0), SIZE);
        assert!((west.lon + 90.0).abs() < 1e-9, "{west:?}");
    }

    #[test]
    fn zoom_stays_between_min_and_max() {
        let mut view = view_at(0.0, 0.0, 5.0);
        let min = MapView::min_zoom(SIZE);
        assert!((min - (300.0f64 / TILE_PX).log2()).abs() < 1e-12);
        view.zoom_at(50.0, (10.0, 10.0), SIZE);
        assert_eq!(view.zoom, MAX_ZOOM);
        view.zoom_at(-50.0, (390.0, 290.0), SIZE);
        assert_eq!(view.zoom, min);
        assert_eq!(MapView::min_zoom((100.0, 50.0)), 0.0);
        let tiny = MapView::centred(0.0, 0.0, -3.0, (100.0, 50.0));
        assert_eq!(tiny.zoom, 0.0);
    }

    #[test]
    fn panning_never_shows_past_the_poles() {
        let min = MapView::min_zoom(SIZE);
        let mut view = view_at(0.0, 0.0, min);
        view.pan((0.0, 5000.0), SIZE);
        let top = view.to_latlon((200.0, 0.0), SIZE);
        let bottom = view.to_latlon((200.0, SIZE.1), SIZE);
        assert!((top.lat - MAX_LATITUDE).abs() < 1e-6, "{top:?}");
        assert!((bottom.lat + MAX_LATITUDE).abs() < 1e-6, "{bottom:?}");

        // Zoomed in: pushed north, the top edge sits exactly at the limit, and further pushing does nothing.
        let mut view = view_at(60.0, 10.0, 5.0);
        view.pan((0.0, 1.0e7), SIZE);
        let top = view.to_latlon((200.0, 0.0), SIZE);
        assert!((top.lat - MAX_LATITUDE).abs() < 1e-6, "{top:?}");
        let before = view;
        view.pan((0.0, 100.0), SIZE);
        assert_eq!(view, before);
        view.pan((0.0, -1.0e7), SIZE);
        let bottom = view.to_latlon((200.0, SIZE.1), SIZE);
        assert!((bottom.lat + MAX_LATITUDE).abs() < 1e-6, "{bottom:?}");
        // Whatever the pixel, the latitude is a real Mercator latitude.
        for py in [-500.0, 0.0, 300.0, 900.0] {
            assert!(view.to_latlon((10.0, py), SIZE).lat.abs() <= MAX_LATITUDE);
        }
    }

    #[test]
    fn zoom_at_keeps_the_place_under_the_cursor() {
        let mut view = view_at(35.0, 139.7, 6.0);
        let cursor = (310.0, 90.0);
        let before = view.to_latlon(cursor, SIZE);
        for delta in [1.0, 0.37, -0.8, -1.5, 2.2] {
            view.zoom_at(delta, cursor, SIZE);
            let after = view.to_latlon(cursor, SIZE);
            assert!(
                (after.lat - before.lat).abs() < 1e-6,
                "delta {delta}: {after:?} vs {before:?}"
            );
            assert!(
                wrap_longitude(after.lon - before.lon).abs() < 1e-6,
                "delta {delta}: {after:?}"
            );
        }
        assert!((view.zoom - (6.0 + 1.0 + 0.37 - 0.8 - 1.5 + 2.2)).abs() < 1e-12);
    }

    #[test]
    fn dragging_moves_the_ground_with_the_pointer() {
        let mut view = view_at(40.0, -3.7, 8.0);
        let grabbed = view.to_latlon((100.0, 100.0), SIZE);
        view.pan((60.0, 25.0), SIZE);
        let under = view.to_latlon((160.0, 125.0), SIZE);
        assert!((under.lat - grabbed.lat).abs() < 1e-6 && (under.lon - grabbed.lon).abs() < 1e-6);
    }

    #[test]
    fn the_map_wraps_at_the_antimeridian() {
        let mut view = view_at(10.0, 179.9, 6.0);
        view.pan((-200.0, 0.0), SIZE);
        let c = view.centre();
        assert!((-180.0..-170.0).contains(&c.lon), "{c:?}");
        assert!(view.x >= 0.0 && view.x < 1.0);

        let view = view_at(10.0, 179.9, 6.0);
        let right = view.to_latlon((SIZE.0 - 1.0, 150.0), SIZE);
        assert!((-180.0..0.0).contains(&right.lon), "{right:?}");
        let left = view.to_latlon((0.0, 150.0), SIZE);
        assert!(left.lon > 170.0 && left.lon < 180.0, "{left:?}");

        let across = view.to_screen(10.0, -179.9, SIZE);
        assert!(across.0 > SIZE.0 / 2.0 && across.0 < SIZE.0, "{across:?}");
        // 0.2 degrees at this zoom, TILE_PX * 64 px for 360 degrees.
        assert!((across.0 - 200.0 - 0.2 / 360.0 * TILE_PX * 64.0).abs() < 1e-6);
    }

    #[test]
    fn the_world_repeats_at_zoom_0_on_a_wide_map() {
        let wide = (1000.0, 128.0);
        let view = MapView::centred(0.0, 0.0, 0.0, wide);
        assert_eq!(view.zoom, 0.0);
        let tiles = view.visible_tiles(wide);
        let copies: Vec<_> = tiles
            .iter()
            .filter(|t| t.id == TileId { z: 0, x: 0, y: 0 })
            .collect();
        assert!(copies.len() >= 7, "{}", copies.len());
        let mut xs: Vec<f64> = copies.iter().map(|t| t.rect[0]).collect();
        xs.sort_by(f64::total_cmp);
        for pair in xs.windows(2) {
            assert!((pair[1] - pair[0] - 128.0).abs() < 1e-9, "{xs:?}");
        }
        assert!(
            copies
                .iter()
                .all(|t| t.rect[2] == 128.0 && t.rect[3] == 128.0)
        );
        // The first one holds the centre.
        let first = tiles[0].rect;
        assert!(first[0] <= 500.0 && 500.0 < first[0] + first[2]);
    }

    #[test]
    fn visible_tiles_cover_the_map_with_valid_ids() {
        let view = view_at(30.0, 175.0, 3.4);
        let tiles = view.visible_tiles(SIZE);
        assert!(
            tiles
                .iter()
                .all(|t| t.id.z == 3 && t.id.x < 8 && t.id.y < 8)
        );
        // Tiles of zoom 3 at 3.4: 128 * 2^0.4 pixels a side.
        let side = 128.0 * 0.4f64.exp2();
        assert!(
            tiles
                .iter()
                .all(|t| (t.rect[2] - side).abs() < 1e-9 && (t.rect[3] - side).abs() < 1e-9)
        );
        for corner in [
            (0.0, 0.0),
            (SIZE.0 - 1e-6, 0.0),
            (0.0, SIZE.1 - 1e-6),
            (SIZE.0 - 1e-6, SIZE.1 - 1e-6),
            (200.0, 150.0),
        ] {
            let hits = tiles
                .iter()
                .filter(|t| {
                    t.rect[0] <= corner.0 + 1e-9
                        && corner.0 < t.rect[0] + t.rect[2] + 1e-9
                        && t.rect[1] <= corner.1 + 1e-9
                        && corner.1 < t.rect[1] + t.rect[3] + 1e-9
                })
                .count();
            assert!(hits >= 1, "nothing covers {corner:?}");
        }
        let first = tiles[0].rect;
        assert!(first[0] <= 200.0 && 200.0 < first[0] + first[2]);
        assert!(first[1] <= 150.0 && 150.0 < first[1] + first[3]);
        // The antimeridian is in view: both the last and the first column appear, the same id never twice at one place.
        let columns: HashSet<u32> = tiles.iter().map(|t| t.id.x).collect();
        assert!(columns.contains(&7) && columns.contains(&0));
        let places: HashSet<(i64, i64)> = tiles
            .iter()
            .map(|t| (t.rect[0].round() as i64, t.rect[1].round() as i64))
            .collect();
        assert_eq!(places.len(), tiles.len());
    }

    #[test]
    fn rows_beyond_the_world_are_left_out() {
        // Zoomed out so the world is as tall as the map: every row once, none missing or extra.
        let min = MapView::min_zoom(SIZE);
        let view = MapView::centred(0.0, 0.0, min, SIZE);
        let tiles = view.visible_tiles(SIZE);
        let z = view.tile_zoom();
        assert!(tiles.iter().all(|t| t.id.y < 1 << z));
        let rows: HashSet<u32> = tiles.iter().map(|t| t.id.y).collect();
        assert_eq!(rows.len(), 1 << z);
    }

    #[test]
    fn tile_zoom_follows_the_floor_of_the_zoom() {
        let mut view = view_at(0.0, 0.0, 5.99);
        assert_eq!(view.tile_zoom(), 5);
        view.zoom = 6.0;
        assert_eq!(view.tile_zoom(), 6);
        view.zoom = 13.0;
        assert_eq!(view.tile_zoom(), MAX_TILE_ZOOM);
    }

    fn id(z: u8, x: u32, y: u32) -> TileId {
        TileId { z, x, y }
    }

    #[test]
    fn fallback_prefers_the_tile_itself() {
        let got = fallback(id(2, 3, 1), |t| t == id(2, 3, 1) || t == id(0, 0, 0));
        assert_eq!(got, Some((id(2, 3, 1), [0.0, 0.0, 1.0, 1.0])));
    }

    #[test]
    fn fallback_cuts_the_right_part_out_of_an_ancestor() {
        // 2/3/1 is the south-east quarter of 1/1/0, which is the north-east quarter of 0/0/0.
        let got = fallback(id(2, 3, 1), |t| t == id(0, 0, 0));
        assert_eq!(got, Some((id(0, 0, 0), [0.75, 0.25, 1.0, 0.5])));
        let got = fallback(id(1, 0, 1), |t| t == id(0, 0, 0));
        assert_eq!(got, Some((id(0, 0, 0), [0.0, 0.5, 0.5, 1.0])));
        // 3/4/6 spans x 4/8..5/8, y 6/8..7/8 of the world; 1/1/1 is its south-east quarter (x, y 1/2..1).
        let got = fallback(id(3, 4, 6), |t| t == id(1, 1, 1));
        assert_eq!(got, Some((id(1, 1, 1), [0.0, 0.5, 0.25, 0.75])));
        // The nearest ancestor wins over a farther one.
        let got = fallback(id(2, 0, 0), |t| t == id(1, 0, 0) || t == id(0, 0, 0));
        assert_eq!(got, Some((id(1, 0, 0), [0.0, 0.0, 0.5, 0.5])));
    }

    #[test]
    fn fallback_with_nothing_at_hand_is_none() {
        assert_eq!(fallback(id(5, 9, 9), |_| false), None);
        assert_eq!(fallback(id(0, 0, 0), |_| false), None);
    }

    #[test]
    fn water_is_blue_and_darker_when_deep() {
        for depth in [-1.0, -100.0, -4000.0] {
            let [r, g, b, a] = colour(depth);
            assert!(b > r && b > g && a == 255, "{depth}: {r} {g} {b}");
        }
        let sum = |c: [u8; 4]| u32::from(c[0]) + u32::from(c[1]) + u32::from(c[2]);
        assert!(sum(colour(-5000.0)) < sum(colour(-50.0)));
        assert!(sum(colour(-50.0)) < sum(colour(-5.0)));
    }

    #[test]
    fn land_runs_from_green_to_white_snow() {
        let low = colour(20.0);
        assert!(low[1] > low[0] && low[1] > low[2], "{low:?}");
        let snow = colour(SNOWLINE_M as f32 + 500.0);
        assert!(
            snow[0] >= 240 && snow[1] >= 240 && snow[2] >= 240,
            "{snow:?}"
        );
        let rock = colour(4500.0);
        assert!(
            rock[0].abs_diff(rock[1]) < 12 && rock[1].abs_diff(rock[2]) < 12,
            "{rock:?}"
        );
        // No jumps within land: a metre apart is nearly the same colour.
        let mut h = 1.0f32;
        while h < 7000.0 {
            let (a, b) = (colour(h), colour(h + 1.0));
            for i in 0..3 {
                assert!(a[i].abs_diff(b[i]) <= 2, "jump at {h} m: {a:?} {b:?}");
            }
            h += 7.0;
        }
    }

    #[test]
    fn a_flat_sea_tile_is_uniform_water() {
        let rgba = tile_rgba(&Tile::flat(-30.0), 5);
        assert_eq!(rgba.len(), 256 * 256 * 4);
        assert!(rgba.chunks_exact(4).all(|p| p == colour(-30.0)));
    }

    fn tile_of(height_at: impl Fn(usize, usize) -> f64) -> Tile {
        let mut rgb = Vec::new();
        for py in 0..256 {
            for px in 0..256 {
                rgb.extend(encode_height(height_at(px, py)));
            }
        }
        let png = encode_png(256, 256, png::ColorType::Rgb, png::BitDepth::Eight, &rgb);
        Tile::decode(&png, 8).expect("test tile decodes")
    }

    #[test]
    fn hills_facing_the_north_west_are_lit() {
        let flat = tile_rgba(&Tile::flat(1500.0), 8);
        let rising = tile_rgba(&tile_of(|px, _| 1000.0 + 5.0 * px as f64), 8);
        let falling = tile_rgba(&tile_of(|px, _| 2000.0 - 5.0 * px as f64), 8);
        let at = (100 * 256 + 100) * 4;
        let total = |p: &[u8]| p[at..at + 3].iter().map(|&v| u32::from(v)).sum::<u32>();
        assert!(
            total(&rising) > total(&flat),
            "{} {}",
            total(&rising),
            total(&flat)
        );
        assert!(
            total(&falling) < total(&flat),
            "{} {}",
            total(&falling),
            total(&flat)
        );
        assert!(flat.chunks_exact(4).all(|p| p == colour(1500.0)));
    }

    #[test]
    fn the_same_range_shows_at_coarse_and_fine_zoom() {
        let ramp = tile_of(|px, _| 1000.0 + 2.0 * px as f64);
        let flat = tile_rgba(&Tile::flat(1400.0), 0);
        for zoom in [0, 6, 13] {
            let shaded = tile_rgba(&ramp, zoom);
            let at = (100 * 256 + 100) * 4;
            assert!(
                shaded[at..at + 3] != flat[at..at + 3],
                "no shading at zoom {zoom}"
            );
        }
    }

    #[test]
    fn water_is_not_shaded() {
        let rgba = tile_rgba(&tile_of(|px, _| -10.0 - 5.0 * px as f64), 8);
        let at = (100 * 256 + 100) * 4;
        assert_eq!(rgba[at..at + 4], colour(-510.0));
    }
}
