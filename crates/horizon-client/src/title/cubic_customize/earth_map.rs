//! The spawn picker on Earth's page: a world map the player drags, zooms with the wheel and clicks to choose
//! where the world starts. The maths (view, projection, tile choice, colours) is `horizon_earth::spawn_map`;
//! this module holds the map's state on the page, loads its tiles in the background and draws it.
//!
//! Tiles are the world's own elevation tiles, from the same cache folder the game reads
//! (`earth_net::cache_root`, one folder per tile address): what is cached shows at once and works offline; what
//! is not is downloaded (only from a host the player approved) by [`LOAD_THREADS`] background threads, nearest the
//! map's centre first. Until a tile arrives, the nearest coarser tile that has stands in for it, cut to its part.
use crate::earth_consent::Approved;
use crate::earth_net::{self, HttpTileFetcher};
use crate::hud::{HudAtlas, HudBatch, pictures::Picture, rgba};
use horizon_earth::projection::{LatLon, MAX_LATITUDE};
use horizon_earth::source::{FetchError, LoadError, TileStore};
use horizon_earth::spawn_map::{self as maps, MapView};
use horizon_earth::tile::TileId;
use horizon_world::cubic::earth::EarthSettings;
use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// The map's height on the page, GUI pixels (its width is the page's column).
pub(super) const HEIGHT: f32 = 160.0;
/// The zoom a place button shows its place at (a region of a few tens of kilometres).
pub(super) const PLACE_ZOOM: f64 = 9.0;
/// Zoom levels one wheel step moves.
pub(super) const WHEEL_ZOOM: f64 = 0.5;
/// How far (GUI pixels) the pointer may move between press and release and still be a click, not a drag.
pub(super) const CLICK_SLOP: f32 = 3.0;
/// Decimal places of a clicked latitude and longitude (5: about a metre).
pub(super) const DECIMALS: usize = 5;
/// Background threads that read and download the map's tiles.
pub(super) const LOAD_THREADS: usize = 2;
/// The most map tiles kept as pictures (each 256 KiB of RGBA); the least recently drawn go first.
pub(super) const MAX_PICTURES: usize = 160;
/// Decoded tiles the map's own tile store keeps in memory (the pictures are what is drawn).
const STORE_TILES: usize = 32;
/// How long a tile whose download failed for now (no connection, a busy server) waits before it is asked again.
const RETRY_AFTER: Duration = Duration::from_secs(15);
/// How many zoom levels above the drawn tiles the coarse stand-ins are asked for first.
const COARSE_STEPS: u8 = 3;

/// The marker: dark outline and red middle.
const MARKER_EDGE: u32 = rgba(0, 0, 0, 255);
const MARKER: u32 = rgba(0xE5, 0x39, 0x35, 255);
/// The frame round the map and its background where no tile has arrived yet.
const FRAME: u32 = rgba(0x8B, 0x8B, 0x8B, 255);
const EMPTY: u32 = rgba(0x1C, 0x2A, 0x3A, 255);

/// The map's size on the page, GUI pixels.
pub(super) fn size() -> (f64, f64) {
    (f64::from(super::WIDTH), f64::from(HEIGHT))
}

/// A press on the map not yet released: where it started and where the pointer is, map-local GUI pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Press {
    start: (f32, f32),
    last: (f32, f32),
    /// The pointer left [`CLICK_SLOP`] of the start: a drag, not a click.
    moved: bool,
}

/// The spawn picker's state: what the map shows, the press in progress and the tiles.
#[derive(Clone, Debug)]
pub(super) struct SpawnMap {
    /// What the map shows. A cell: drawing follows a typed place the view had lost.
    view: Cell<MapView>,
    /// The marker the view last followed (lat, lon), to notice a newly typed place.
    followed: Cell<Option<(f64, f64)>>,
    press: Option<Press>,
    tiles: Tiles,
}

impl SpawnMap {
    /// The whole world, centred on `lat`, `lon`.
    pub(super) fn new(lat: f64, lon: f64) -> Self {
        Self {
            view: Cell::new(MapView::centred(lat, lon, 0.0, size())),
            followed: Cell::new(Some((lat, lon))),
            press: None,
            tiles: Tiles::default(),
        }
    }

    /// A fresh view of the whole world centred on `lat`, `lon` that keeps this map's tiles.
    pub(super) fn recentred(&self, lat: f64, lon: f64) -> Self {
        Self {
            tiles: self.tiles.clone(),
            ..Self::new(lat, lon)
        }
    }

    #[cfg(test)]
    pub(super) fn view(&self) -> MapView {
        self.view.get()
    }

    /// Shows `lat`, `lon` in the middle at `zoom`.
    pub(super) fn show(&self, lat: f64, lon: f64, zoom: f64) {
        self.view.set(MapView::centred(lat, lon, zoom, size()));
        self.followed.set(Some((lat, lon)));
    }

    /// The view for a marker at `marker`: when the marker changed since the last call (the place was typed) and
    /// lies outside the map, the map moves to it at the same zoom.
    pub(super) fn follow(&self, marker: Option<(f64, f64)>) -> MapView {
        if marker != self.followed.get() {
            self.followed.set(marker);
            if let Some((lat, lon)) = marker {
                let view = self.view.get();
                let (w, h) = size();
                let (x, y) = view.to_screen(lat, lon, (w, h));
                if !(0.0..w).contains(&x) || !(0.0..h).contains(&y) {
                    self.view.set(MapView::centred(lat, lon, view.zoom, (w, h)));
                }
            }
        }
        self.view.get()
    }

    /// A press at map-local `at`.
    pub(super) fn press(&mut self, at: (f32, f32)) {
        self.press = Some(Press {
            start: at,
            last: at,
            moved: false,
        });
    }

    /// Whether a press on the map is held.
    pub(super) fn pressed(&self) -> bool {
        self.press.is_some()
    }

    /// The pointer moved to map-local `at` while pressed: once it has left [`CLICK_SLOP`] of the press, the map
    /// follows it.
    pub(super) fn drag(&mut self, at: (f32, f32)) {
        let Some(press) = &mut self.press else { return };
        let (dx, dy) = (at.0 - press.start.0, at.1 - press.start.1);
        if !press.moved && dx.hypot(dy) <= CLICK_SLOP {
            return;
        }
        if !press.moved {
            press.moved = true;
            // The drag starts where the press was: the ground under it follows the pointer from there.
            press.last = press.start;
        }
        let mut view = self.view.get();
        view.pan(
            (
                f64::from(at.0 - press.last.0),
                f64::from(at.1 - press.last.1),
            ),
            size(),
        );
        self.view.set(view);
        press.last = at;
    }

    /// The press ended: the place clicked, when it was a click rather than a drag.
    pub(super) fn release(&mut self) -> Option<LatLon> {
        let press = self.press.take()?;
        if press.moved {
            return None;
        }
        Some(
            self.view
                .get()
                .to_latlon((f64::from(press.start.0), f64::from(press.start.1)), size()),
        )
    }

    /// The wheel turned `steps` (positive = up, in) over map-local `at`: zooms about the pointer.
    pub(super) fn wheel(&mut self, steps: f32, at: (f32, f32)) {
        let mut view = self.view.get();
        view.zoom_at(
            f64::from(steps) * WHEEL_ZOOM,
            (f64::from(at.0), f64::from(at.1)),
            size(),
        );
        self.view.set(view);
    }
}

/// `value` as the lat/lon boxes show a clicked place: [`DECIMALS`] places, no trailing zeros.
pub(super) fn write_degrees(value: f64) -> String {
    let text = format!("{value:.DECIMALS$}");
    let text = text.trim_end_matches('0').trim_end_matches('.');
    match text {
        "-0" | "" => "0".to_owned(),
        t => t.to_owned(),
    }
}

/// The place `lat`, `lon` (the boxes' text) as the marker: none unless both are numbers of a real place.
pub(super) fn marker(lat: &str, lon: &str) -> Option<(f64, f64)> {
    let parse = |t: &str| t.trim().replace(',', ".").parse::<f64>().ok();
    let (lat, lon) = (parse(lat)?, parse(lon)?);
    (lat.is_finite() && lon.is_finite() && lat.abs() <= MAX_LATITUDE && lon.abs() <= 180.0)
        .then_some((lat, lon))
}

// ---------------------------------------------------------------------------
// Tiles
// ---------------------------------------------------------------------------

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The map's tiles, shared by the page's copies; made on first draw, remade when the tile address changes.
#[derive(Clone, Default)]
struct Tiles(Arc<Mutex<Option<Loader>>>);

impl std::fmt::Debug for Tiles {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Tiles")
    }
}

/// What the loader threads share with the page: the tiles wanted, best first, and whether to stop.
#[derive(Default)]
struct Queue {
    wanted: Vec<TileId>,
    /// Taken by a thread and not handed back yet.
    taken: HashSet<TileId>,
    closed: bool,
}

/// The pictures of one tile address, and the threads that make them.
struct Loader {
    /// The tile address and whether downloads were allowed when this was made: a change makes a new loader.
    key: (String, bool),
    queue: Arc<(Mutex<Queue>, Condvar)>,
    results: Receiver<(TileId, Result<Vec<u8>, FetchError>)>,
    pictures: HashMap<TileId, (Arc<Picture>, u64)>,
    /// Tiles that cannot be had (none on the server, downloads refused): never asked again.
    missing: HashSet<TileId>,
    /// Tiles whose download failed for now, and when they may be asked again.
    later: HashMap<TileId, Instant>,
    clock: u64,
}

impl Drop for Loader {
    fn drop(&mut self) {
        lock(&self.queue.0).closed = true;
        self.queue.1.notify_all();
    }
}

impl Loader {
    fn new(key: (String, bool), store: Arc<TileStore>) -> Self {
        let queue: Arc<(Mutex<Queue>, Condvar)> = Arc::default();
        let (send, results) = channel();
        for n in 0..LOAD_THREADS {
            let (queue, store, send) = (Arc::clone(&queue), Arc::clone(&store), send.clone());
            let spawned = std::thread::Builder::new()
                .name(format!("Earth map {n}"))
                .spawn(move || load_tiles(&queue, &store, &send));
            if let Err(why) = spawned {
                log::warn!("Horizon: the spawn map could not start a tile thread: {why}");
            }
        }
        Self {
            key,
            queue,
            results,
            pictures: HashMap::new(),
            missing: HashSet::new(),
            later: HashMap::new(),
            clock: 0,
        }
    }

    /// Takes what the threads finished.
    fn collect(&mut self) {
        while let Ok((id, result)) = self.results.try_recv() {
            lock(&self.queue.0).taken.remove(&id);
            match result {
                Ok(rgba) => {
                    let side = horizon_earth::tile::TILE_SIZE;
                    let picture = Picture::from_rgba(side, side, rgba, true);
                    self.pictures.insert(id, (picture, self.clock));
                }
                Err(FetchError::Temporary(_) | FetchError::Other(_)) => {
                    self.later.insert(id, Instant::now() + RETRY_AFTER);
                }
                Err(FetchError::NotFound | FetchError::Refused(_)) => {
                    self.missing.insert(id);
                }
            }
        }
        if self.pictures.len() > MAX_PICTURES {
            let mut ages: Vec<(u64, TileId)> =
                self.pictures.iter().map(|(id, (_, t))| (*t, *id)).collect();
            ages.sort_unstable_by_key(|(t, id)| (*t, id.z, id.x, id.y));
            let excess = self.pictures.len() - MAX_PICTURES;
            for (t, id) in ages.into_iter().take(excess) {
                // Never what this frame draws.
                if t < self.clock {
                    self.pictures.remove(&id);
                }
            }
        }
    }

    /// Hands the threads the tiles in `wanted` (best first) that are neither here nor coming nor missing.
    fn want(&mut self, wanted: Vec<TileId>) {
        let now = Instant::now();
        self.later.retain(|_, at| *at > now);
        let mut seen = HashSet::new();
        let mut q = lock(&self.queue.0);
        q.wanted = wanted
            .into_iter()
            .filter(|id| seen.insert(*id))
            .filter(|id| {
                !self.pictures.contains_key(id)
                    && !q.taken.contains(id)
                    && !self.missing.contains(id)
                    && !self.later.contains_key(id)
            })
            .collect();
        let any = !q.wanted.is_empty();
        drop(q);
        if any {
            self.queue.1.notify_all();
        }
    }

    /// The picture of `id`, marked as drawn this frame.
    fn picture(&mut self, id: TileId) -> Option<Arc<Picture>> {
        let clock = self.clock;
        self.pictures.get_mut(&id).map(|(p, t)| {
            *t = clock;
            Arc::clone(p)
        })
    }
}

/// A loader thread: takes the best wanted tile, reads it from the cache or downloads it, colours it and hands it
/// back; sleeps while nothing is wanted; ends when the loader is dropped.
fn load_tiles(
    queue: &(Mutex<Queue>, Condvar),
    store: &TileStore,
    send: &Sender<(TileId, Result<Vec<u8>, FetchError>)>,
) {
    loop {
        let id = {
            let mut q = lock(&queue.0);
            loop {
                if q.closed {
                    return;
                }
                if !q.wanted.is_empty() {
                    let id = q.wanted.remove(0);
                    q.taken.insert(id);
                    break id;
                }
                q = queue.1.wait(q).unwrap_or_else(PoisonError::into_inner);
            }
        };
        let result = match store.load(id) {
            Ok(tile) => Ok(maps::tile_rgba(&tile, id.z)),
            Err(LoadError::Fetch(why)) => Err(why),
            Err(why) => Err(FetchError::Other(why.to_string())),
        };
        if send.send((id, result)).is_err() {
            return;
        }
    }
}

/// The settings the map's tile store downloads with: the page's address, downloads on (the fetcher still
/// refuses a host the player has not approved).
fn store_settings(rest: &EarthSettings, url: &str) -> EarthSettings {
    let mut settings = rest.clone();
    settings.tile_url = url.trim().to_owned();
    settings.allow_downloads = true;
    settings
}

/// The tiles to ask for when `placed` are drawn: the whole world's coarsest tile, then each drawn tile's
/// stand-in [`COARSE_STEPS`] levels up (quick to come, it covers the map soon), then the drawn tiles, nearest the
/// centre first (`placed` is in that order).
pub(super) fn wanted(placed: &[maps::Placed]) -> Vec<TileId> {
    let mut out = vec![TileId { z: 0, x: 0, y: 0 }];
    for p in placed {
        let mut up = p.id;
        for _ in 0..COARSE_STEPS {
            match up.parent() {
                Some(parent) => up = parent,
                None => break,
            }
        }
        out.push(up);
    }
    out.extend(placed.iter().map(|p| p.id));
    let mut seen = HashSet::new();
    out.retain(|id| seen.insert(*id));
    out
}

/// What the map shows, for horizon-ctl's `ui` (`value`): centre, zoom, marker and tiles drawn of those wanted.
fn status(view: &MapView, marker: Option<(f64, f64)>, drawn: usize, placed: usize) -> String {
    let c = view.centre();
    let marker = marker.map_or_else(
        || "none".to_owned(),
        |(lat, lon)| format!("{lat:.5},{lon:.5}"),
    );
    format!(
        "centre {:.5},{:.5} zoom {:.2} marker {marker} tiles {drawn}/{placed}",
        c.lat, c.lon, view.zoom
    )
}

/// Draws the map at `rect` (GUI pixels on the screen), clipped to rows `clip` (the page's list), with the marker
/// at `marker`; loads what it lacks in the background.
#[allow(clippy::too_many_arguments)]
pub(super) fn draw(
    map: &SpawnMap,
    rest: &EarthSettings,
    url: &str,
    approved: &Approved,
    marker: Option<(f64, f64)>,
    batch: &mut HudBatch,
    atlas: &HudAtlas,
    rect: [f32; 4],
    clip: (f32, f32),
) {
    let [x, y, w, h] = rect;
    let view = map.follow(marker);
    let start = batch.vertices.len();
    batch.fill(atlas, x, y, w, h, EMPTY);
    let placed = view.visible_tiles((f64::from(w), f64::from(h)));
    let mut drawn = 0;
    {
        let settings = store_settings(rest, url);
        let downloads = HttpTileFetcher::new(&settings, approved).downloads();
        let key = (settings.tile_url.clone(), downloads);
        let mut slot = lock(&map.tiles.0);
        if slot.as_ref().is_none_or(|l| l.key != key) {
            let dir = earth_net::cache_root().join(earth_net::address_key(&settings.tile_url));
            let fetcher = Arc::new(HttpTileFetcher::new(&settings, approved));
            *slot = Some(Loader::new(
                key,
                Arc::new(TileStore::new(dir, fetcher, STORE_TILES)),
            ));
        }
        let loader = slot.as_mut().expect("made above");
        loader.clock += 1;
        loader.collect();
        for p in &placed {
            let have = |id: TileId| loader.pictures.contains_key(&id);
            let Some((id, uv)) = maps::fallback(p.id, have) else {
                continue;
            };
            let Some(picture) = loader.picture(id) else {
                continue;
            };
            if id == p.id {
                drawn += 1;
            }
            let [px, py, pw, ph] = p.rect;
            batch.picture_part(
                &picture,
                [x + px as f32, y + py as f32, pw as f32, ph as f32],
                uv.map(|v| v as f32),
                u32::MAX,
            );
        }
        loader.want(wanted(&placed));
    }
    if let Some((lat, lon)) = marker {
        let (mx, my) = view.to_screen(lat, lon, (f64::from(w), f64::from(h)));
        let (mx, my) = ((x + mx as f32).floor(), (y + my as f32).floor());
        batch.fill(atlas, mx - 3.0, my - 3.0, 7.0, 7.0, MARKER_EDGE);
        batch.fill(atlas, mx - 2.0, my - 2.0, 5.0, 5.0, MARKER);
    }
    batch.clip_since(start, x, y.max(clip.0), x + w, (y + h).min(clip.1));
    let frame = batch.vertices.len();
    batch.fill(atlas, x - 1.0, y - 1.0, w + 2.0, 1.0, FRAME);
    batch.fill(atlas, x - 1.0, y + h, w + 2.0, 1.0, FRAME);
    batch.fill(atlas, x - 1.0, y, 1.0, h, FRAME);
    batch.fill(atlas, x + w, y, 1.0, h, FRAME);
    batch.clip_since(frame, 0.0, clip.0, batch.width, clip.1);
    crate::widgets::record_value("spawn-map", status(&view, marker, drawn, placed.len()));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_click_is_the_place_under_it_and_a_drag_is_not_a_click() {
        let mut map = SpawnMap::new(0.0, 0.0);
        map.show(48.85, 2.35, 10.0);
        let (w, h) = size();
        let at = (w as f32 / 2.0, h as f32 / 2.0);
        map.press(at);
        map.drag((at.0 + 1.0, at.1 - 1.0));
        let place = map.release().expect("a click");
        assert!((place.lat - 48.85).abs() < 1e-6 && (place.lon - 2.35).abs() < 1e-6);

        let before = map.view();
        map.press(at);
        map.drag((at.0 + 40.0, at.1));
        map.drag((at.0 + 60.0, at.1 + 10.0));
        assert_eq!(map.release(), None, "a drag sets nothing");
        // The ground under the press followed the pointer the whole way.
        let under = map
            .view()
            .to_latlon((f64::from(at.0 + 60.0), f64::from(at.1 + 10.0)), size());
        let was = before.to_latlon((f64::from(at.0), f64::from(at.1)), size());
        assert!((under.lat - was.lat).abs() < 1e-6 && (under.lon - was.lon).abs() < 1e-6);
        assert!(!map.pressed());
    }

    #[test]
    fn the_wheel_zooms_about_the_pointer() {
        let mut map = SpawnMap::new(20.0, 30.0);
        map.show(20.0, 30.0, 5.0);
        let at = (50.0, 40.0);
        let before = map.view().to_latlon((50.0, 40.0), size());
        map.wheel(2.0, at);
        assert!((map.view().zoom - (5.0 + 2.0 * WHEEL_ZOOM)).abs() < 1e-12);
        let after = map.view().to_latlon((50.0, 40.0), size());
        assert!((after.lat - before.lat).abs() < 1e-6 && (after.lon - before.lon).abs() < 1e-6);
    }

    #[test]
    fn a_typed_place_off_the_map_moves_the_map_to_it() {
        let map = SpawnMap::new(0.0, 0.0);
        map.show(48.85, 2.35, 10.0);
        // Still the same marker: the view stays where the player dragged it.
        assert_eq!(map.follow(Some((48.85, 2.35))), map.view());
        let near = map.follow(Some((48.851, 2.351)));
        assert!(
            (near.centre().lon - 2.35).abs() < 1e-9,
            "on the map: no move"
        );
        let far = map.follow(Some((-33.87, 151.21)));
        assert!((far.centre().lat + 33.87).abs() < 1e-6 && (far.zoom - 10.0).abs() < 1e-12);
    }

    #[test]
    fn degrees_are_written_short() {
        assert_eq!(write_degrees(48.856_613_2), "48.85661");
        assert_eq!(write_degrees(-0.000_001), "0");
        assert_eq!(write_degrees(7.5), "7.5");
        assert_eq!(write_degrees(-120.0), "-120");
        assert_eq!(marker("48,5", " 2.25 "), Some((48.5, 2.25)));
        assert_eq!(marker("91", "0"), None);
        assert_eq!(marker("x", "0"), None);
    }

    #[test]
    fn the_coarse_stand_ins_are_asked_for_before_the_tiles_drawn() {
        let view = MapView::centred(48.85, 2.35, 9.5, size());
        let placed = view.visible_tiles(size());
        let ids = wanted(&placed);
        assert_eq!(ids[0], TileId { z: 0, x: 0, y: 0 });
        let first_fine = ids.iter().position(|id| id.z == 9).expect("drawn tiles");
        assert!(ids[..first_fine].iter().all(|id| id.z <= 6));
        assert!(ids[1..first_fine].iter().any(|id| id.z == 6));
        assert_eq!(ids[first_fine], placed[0].id, "nearest the centre first");
        let unique: HashSet<_> = ids.iter().collect();
        assert_eq!(unique.len(), ids.len());
    }
}
