//! A cubic level's terrain and saves (docs/cubic-chunks.md, "v1
//! architecture"). The level's chunks hold its window of cubes
//! (`LevelShape::cubic_window`); this module makes those columns from cubes
//! and saves them back as cubes.
//!
//! - [`CubicLevel`]: the level's cube store (`region3d/`, with writes the
//!   loads see before they reach the disk), its generator for the cubes
//!   outside vanilla's range, and the bookkeeping that keeps unchanged cubes
//!   from being written again.
//! - [`CubicTerrain`]: a `ChunkGenerator` around the vanilla one. The
//!   vanilla generator makes each column's -64..320 once, whole (surface,
//!   carvers, decoration, structures), which is saved as cubes; the window's
//!   columns are then put together from cubes.
//! - `SaveDir` sends a cubic level's columns here (`SaveDir::cubic`), and
//!   its entities too.
//!
//! What a cube record holds (a vanilla chunk record of one section):
//! blocks and biomes, block entities, the scheduled block and fluid ticks
//! at positions in the cube (vanilla's `block_ticks`/`fluid_ticks`, with
//! absolute positions), and under `horizon:entities` the entities whose
//! `Pos` is in the cube (vanilla entity NBT). The cube is the unit of
//! entities, so a column's entities outside the window wait in their cubes'
//! records and nothing keeps them in memory. Entity saves and block saves
//! reach the same record, so each is a read-modify-write under one lock
//! (`CubicLevel::edit`): a block save keeps the record's entities, an entity
//! save keeps its blocks.
//!
//! Points of interest are not saved for a cubic level: Horizon keeps no POI
//! state besides what its blocks give (`PoiSections` is rebuilt from a
//! section's blocks, and the `poi/` files are written for vanilla's sake but
//! never read), so a loaded cube has its POIs again.

use crate::biome::Biomes;
use crate::chunk::{Chunk, ColumnLayout, LevelShape, Section, block_strategy};
use crate::cubic_gen::{
    CubicGeneration, CubicKind, Generation, Held, PARTIAL, POPULATED, PopRegion, Population,
    STRUCTURES, root_flags, set_root_flags,
};
use crate::save::{ChunkExtras, Persistent, SaveTables, decode_with, encode_with};
use crate::streaming::{ChunkGenerator, Proto};
use horizon_core::nbt::{NamedTag, Tag};
use horizon_core::paletted::PalettedContainer;
use horizon_core::position::{ChunkPos, SectionPos};
use horizon_core::ticks::SavedTick;
use horizon_world::cubic::store::CubeStore;
use horizon_world::cubic::{MAX_CUBE_Y, MIN_CUBE_Y};
use horizon_world::registry::BlockRegistry;
use horizon_world::worldgen::structure::start::StructureStart;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex};

/// The cube Ys vanilla's Overworld generator makes (-64..320), in a Hybrid
/// world.
pub use crate::cubic_gen::VANILLA_CUBES;
/// The cube whose record says the column's vanilla range was generated and
/// holds the column's own data (structure starts and references, the
/// surface heights).
pub const MARKER_CUBE: i32 = -4;
/// A shard's window, shared with the shard's terrain, whose worker threads
/// load columns into it (`CubicTerrain::window`). The game thread moves it
/// with the shard's world.
pub type ShardWindow = Arc<Mutex<ColumnLayout>>;

/// A new shard's window cell, holding `shape`'s column layout.
pub fn shard_window(shape: LevelShape) -> ShardWindow {
    Arc::new(Mutex::new(shape.column()))
}

/// What makes a shard's streaming: the level's terrain around the given
/// window cell (`CubicLevel::new_shard_streaming`).
pub type ShardMaker = Box<dyn Fn(ShardWindow) -> crate::streaming::Streaming + Send + Sync>;

/// The window a new cubic world opens with: vanilla's surface in its
/// middle (the default vertical distance's height; the first player
/// resizes and recentres it, `follow_cubic_window`).
pub const FIRST_WINDOW_MIN_Y: i32 = -80;
/// The window is `2V + 3` cubes tall around the player's cube (V is the
/// vertical distance in cubes, `Graphics.cubic_vertical`): V cubes each way
/// and one of hysteresis.
pub const fn window_cubes(vertical: i32) -> i32 {
    2 * vertical + 3
}
/// The most cubes a window may hold, whatever the players' ranges add up to.
pub const MAX_WINDOW_CUBES: i32 = 99;
/// A window is centred again when a player's cube is this many cubes (or
/// more) from its centre cube.
pub const RECENTRE_CUBES: i32 = 2;
/// The layers above and below the window the prefetch ring keeps ready in
/// memory (`cubic_prefetch`); a window moves at most this far at a time.
pub const RING: i32 = 2;
/// The vertical distance a guest has until its client says otherwise.
pub const DEFAULT_VERTICAL: u8 = crate::graphics::CUBIC_VERTICAL_DEFAULT as u8;
/// A guest's vertical distance, kept to what the setting allows.
pub fn clamp_vertical(vertical: u8) -> u8 {
    vertical.clamp(
        crate::graphics::CUBIC_VERTICAL_MIN as u8,
        crate::graphics::CUBIC_VERTICAL_MAX as u8,
    )
}
/// The key in a column's marker cube with its vanilla surface heights.
const SURFACE_KEY: &str = "horizon:cubic_surface";
/// The key in a cube record with the entities whose position is in the cube.
const ENTITIES_KEY: &str = "horizon:entities";

/// A cube as saved, for putting into a column that is loaded (a window
/// moving in place) or for building one.
#[derive(Clone)]
pub struct LoadedCube {
    pub pos: SectionPos,
    /// Blocks and biomes.
    pub section: Arc<Section>,
    /// Block entities at absolute positions in the cube.
    pub block_entities: Vec<((i32, i32, i32), crate::containers::BlockEntity)>,
    pub block_names: Vec<((i32, i32, i32), Tag)>,
    /// The entities saved in the cube (vanilla entity NBT, absolute `Pos`).
    pub entities: Vec<Tag>,
    /// Scheduled ticks at positions in the cube, as saved (`delay` relative
    /// to the save time).
    pub block_ticks: Vec<SavedTick>,
    pub fluid_ticks: Vec<SavedTick>,
    /// The marker cube's column data (empty elsewhere).
    pub structure_refs: Vec<(Arc<str>, (i32, i32))>,
    pub structure_starts: Vec<Arc<horizon_world::worldgen::structure::start::StructureStart>>,
    /// The marker cube's vanilla surface heights (`z << 4 | x`).
    pub surface: Option<Vec<i32>>,
    /// The cube had no record: the generator made it.
    pub generated: bool,
}

/// The cubes (first, last) a player in cube `cube` with vertical distance
/// `vertical` wants loaded: `[cube - V - 1, cube + V + 1]`.
pub fn wanted_cubes(cube: i32, vertical: u8) -> (i32, i32) {
    let v = i32::from(clamp_vertical(vertical));
    (cube - v - 1, cube + v + 1)
}

/// The union of players' cube ranges, capped at `MAX_WINDOW_CUBES` (around
/// the middle of the union when it is taller) and kept in the cubic range;
/// `None` for no players.
pub fn union_cubes(ranges: impl IntoIterator<Item = (i32, i32)>) -> Option<(i32, i32)> {
    // Players whose ranges do not meet are in shards of their own
    // (`cubic_shards`), so a union is of ranges that overlap; one taller than
    // the cap is a chain of them, and the outermost players stay on its edge.
    let (lo, hi) = ranges
        .into_iter()
        .reduce(|(a, b), (c, d)| (a.min(c), b.max(d)))?;
    let (mut lo, mut hi) = (lo, hi);
    if hi - lo + 1 > MAX_WINDOW_CUBES {
        let middle = lo + (hi - lo) / 2;
        lo = middle - MAX_WINDOW_CUBES / 2;
        hi = lo + MAX_WINDOW_CUBES - 1;
    }
    let (min, max) = (
        horizon_world::cubic::MIN_CUBE_Y,
        horizon_world::cubic::MAX_CUBE_Y,
    );
    let shift = (min - lo).max(0) - (hi - max).max(0);
    Some(((lo + shift).max(min), (hi + shift).min(max)))
}

/// The cubes (first, last) a window holds.
pub fn window_cube_range(window: LevelShape) -> (i32, i32) {
    (window.min_y >> 4, (window.max_y() >> 4) - 1)
}

/// The window of cubes `first..=last`.
pub fn window_of_cubes(level: LevelShape, (first, last): (i32, i32)) -> LevelShape {
    LevelShape::cubic_window(level, first * 16, (last - first + 1) * 16)
}

/// Whether the level's `window` should move to the cubes `wanted` (the
/// union of the players' ranges): its height changed (a vertical distance
/// did), or its centre cube is `RECENTRE_CUBES` or more from the wanted
/// one's. For one player the wanted centre is the player's cube.
pub fn needs_new_window(window: LevelShape, wanted: (i32, i32)) -> bool {
    if !window.cubic {
        return false;
    }
    let have = window_cube_range(window);
    let centre = |(lo, hi): (i32, i32)| (lo + hi).div_euclid(2);
    have.1 - have.0 != wanted.1 - wanted.0
        || (centre(have) - centre(wanted)).abs() >= RECENTRE_CUBES
}

/// The window a slide moves to on the way to `wanted`: each end moves at
/// most `RING` layers (what the ring has ready), unless the two do not
/// overlap, which is a jump to `wanted` whole.
pub fn next_window(have: (i32, i32), wanted: (i32, i32)) -> (i32, i32) {
    if wanted.1 < have.0 || wanted.0 > have.1 {
        return wanted;
    }
    let step = |from: i32, to: i32| from + (to - from).clamp(-RING, RING);
    let (lo, hi) = (step(have.0, wanted.0), step(have.1, wanted.1));
    (lo.min(hi), hi.max(lo))
}

impl LoadedCube {
    /// A cube of `section` with nothing else in it.
    pub fn empty(pos: SectionPos, section: Arc<Section>) -> Self {
        Self {
            pos,
            section,
            block_entities: Vec::new(),
            block_names: Vec::new(),
            entities: Vec::new(),
            block_ticks: Vec::new(),
            fluid_ticks: Vec::new(),
            structure_refs: Vec::new(),
            structure_starts: Vec::new(),
            surface: None,
            generated: false,
        }
    }
}

/// The cubes `next` holds that `have` does not, nearest the window's middle
/// last (they are layers on its two sides).
pub fn entering_cubes(have: (i32, i32), next: (i32, i32)) -> Vec<i32> {
    (next.0..=next.1)
        .filter(|cy| !(have.0..=have.1).contains(cy))
        .collect()
}

/// The runs of cubes `have` holds that `next` does not: below and above.
pub fn leaving_ranges(have: (i32, i32), next: (i32, i32)) -> Vec<std::ops::RangeInclusive<i32>> {
    let mut ranges = Vec::new();
    if next.0 > have.0 {
        ranges.push(have.0..=(next.0 - 1).min(have.1));
    }
    if next.1 < have.1 {
        ranges.push((next.1 + 1).max(have.0)..=have.1);
    }
    ranges
}

/// A cubic level's cube store and the writes queued for it, shared with its
/// writer thread, which drains the queue before it ends.
struct CubeIo {
    store: CubeStore,
    /// Cube records queued for the writer and not yet on disk: loads read
    /// these first.
    pending: Mutex<HashMap<SectionPos, Arc<Record>>>,
    /// Writes in flight, and a signal for `flush`.
    queued: (Mutex<usize>, Condvar),
}

impl CubeIo {
    fn read(&self, pos: SectionPos) -> Option<NamedTag> {
        // Only the `Arc` is cloned under the lock; the record is copied
        // outside it, so loads never wait on a copy.
        let queued = self.pending.lock().unwrap().get(&pos).cloned();
        if let Some(record) = queued {
            return Some(record.tag().clone());
        }
        match self.store.read(pos) {
            Ok(tag) => tag,
            Err(e) => {
                log::warn!("Horizon: cube {pos:?} unreadable: {e}");
                None
            }
        }
    }

    fn write_now(&self, pos: SectionPos, record: &Arc<Record>) {
        // A record a newer one replaced is not written: the newer one's turn
        // comes after it.
        let current = self
            .pending
            .lock()
            .unwrap()
            .get(&pos)
            .is_some_and(|t| Arc::ptr_eq(t, record));
        if current {
            if let Err(e) = store_record(&self.store, pos, record.tag()) {
                log::warn!("Horizon: cube {pos:?} not saved: {e}");
            }
            let mut pending = self.pending.lock().unwrap();
            if pending.get(&pos).is_some_and(|t| Arc::ptr_eq(t, record)) {
                pending.remove(&pos);
            }
        }
        let (count, done) = &self.queued;
        let mut count = count.lock().unwrap();
        *count = count.saturating_sub(1);
        if *count == 0 {
            done.notify_all();
        }
    }

    fn flush(&self) {
        let (count, done) = &self.queued;
        let mut count = count.lock().unwrap();
        while *count > 0 {
            count = done.wait(count).unwrap();
        }
        drop(count);
        if let Err(e) = self.store.sync() {
            log::warn!("Horizon: cubes not synced: {e}");
        }
    }
}

/// A cube record queued for the writer: made, or a population's cube made
/// into one when it is first needed (written or read), so a cube that later
/// populations write again is not encoded for each of them.
enum Record {
    Tag(NamedTag),
    Cube {
        pos: SectionPos,
        section: Held,
        entities: Vec<Tag>,
        /// Block entities as saved (`x`, `y`, `z` and their data).
        block_entities: Vec<Tag>,
        flags: u8,
        registry: &'static BlockRegistry,
        biomes: Arc<Biomes>,
        tables: Option<Arc<SaveTables>>,
        tag: std::sync::OnceLock<NamedTag>,
    },
}

impl Record {
    fn tag(&self) -> &NamedTag {
        match self {
            Record::Tag(tag) => tag,
            Record::Cube {
                pos,
                section,
                entities,
                block_entities,
                flags,
                registry,
                biomes,
                tables,
                tag,
            } => tag.get_or_init(|| {
                let ctx = Codec {
                    registry,
                    biomes,
                    tables: tables.as_deref(),
                };
                let mut one =
                    Chunk::with_layout(pos.x, pos.z, ColumnLayout::window(pos.y * 16, 16));
                one.sections[0] = section.section();
                let mut root = ctx.encode(&one, 0, false, entities);
                if !block_entities.is_empty()
                    && let Tag::Compound(map) = &mut root.tag
                {
                    map.insert("block_entities".into(), Tag::List(block_entities.clone()));
                }
                set_root_flags(&mut root, *flags);
                root
            }),
        }
    }
}

/// Writes cube record `tag` at `pos`: in the store's uniform sidecar when it
/// is one block state and nothing else, else in a region file.
pub(crate) fn store_record(
    store: &CubeStore,
    pos: SectionPos,
    tag: &NamedTag,
) -> std::io::Result<()> {
    if is_uniform_record(tag) {
        store
            .write_uniform(pos, tag)
            .or_else(|_| store.write(pos, tag))
    } else {
        store.write(pos, tag)
    }
}

/// One cube of a vanilla column, as `finish_vanilla` saves it.
pub(crate) struct ColumnCube {
    pub cy: i32,
    /// `None` for a cube that needs no record (air with nothing in it; a
    /// missing vanilla cube reads as air).
    pub root: Option<NamedTag>,
    pub block_ticks: Vec<SavedTick>,
    pub fluid_ticks: Vec<SavedTick>,
    pub has_entities: bool,
}

/// A finished vanilla column's cubes as records (`vanilla_column_records`).
pub(crate) struct ColumnRecords {
    pub cubes: Vec<ColumnCube>,
    /// The column's surface heights, kept in its marker cube.
    pub heights: Vec<i32>,
}

/// The records of a finished vanilla column (`-64..320`) in a Hybrid world:
/// one per vanilla cube, `entities` (by cube, `split_by_cube`) in theirs, the
/// marker cube with the column's structures and surface heights. The one
/// definition of the record format: `finish_vanilla` and the world converter
/// both save through it.
pub(crate) fn vanilla_column_records(
    registry: &BlockRegistry,
    biomes: &Biomes,
    tables: Option<&SaveTables>,
    vanilla: &Chunk,
    entities: &BTreeMap<i32, Vec<Tag>>,
) -> ColumnRecords {
    let ctx = Codec {
        registry,
        biomes,
        tables,
    };
    let air = |v: u32| v == 0;
    let heights: Vec<i32> = (0..256)
        .map(|i| vanilla.world_surface(i & 15, i >> 4, air))
        .collect();
    let vanilla_base = vanilla.min_y() >> 4;
    let mut cubes = Vec::new();
    for (s, section) in vanilla.sections.iter().enumerate() {
        let cy = vanilla_base + s as i32;
        if !VANILLA_CUBES.contains(&cy) {
            continue;
        }
        let (block_ticks, fluid_ticks) = cube_ticks(vanilla, cy);
        let marker = cy == MARKER_CUBE;
        let low = cy * 16;
        // A missing vanilla cube reads as air: the air above the ground
        // needs no record (the marker always has one).
        let bare = !marker
            && section.blocks.uniform() == Some(0)
            && block_ticks.is_empty()
            && fluid_ticks.is_empty()
            && !entities.contains_key(&cy)
            && !vanilla
                .block_entities
                .iter()
                .any(|(p, _)| p.1 >= low && p.1 < low + 16);
        let here = entities.get(&cy).map_or(&[][..], |e| &e[..]);
        let root = (!bare).then(|| {
            let mut root = ctx.encode(vanilla, s, marker, here);
            if marker && let Tag::Compound(map) = &mut root.tag {
                map.insert(SURFACE_KEY.into(), Tag::IntArray(heights.clone()));
            }
            root
        });
        cubes.push(ColumnCube {
            cy,
            root,
            block_ticks,
            fluid_ticks,
            has_entities: !here.is_empty(),
        });
    }
    ColumnRecords { cubes, heights }
}

/// Vanilla's bedrock floor (y -64..-60) as `deepslate`, so the world can go
/// deeper.
pub(crate) fn replace_bedrock(chunk: &mut Chunk, bedrock: u32, deepslate: u32) {
    for y in chunk.min_y()..chunk.min_y() + 5 {
        for z in 0..16 {
            for x in 0..16 {
                if chunk.get(x, y, z) == bedrock {
                    chunk.set(x, y, z, deepslate);
                }
            }
        }
    }
}

/// One cubic level's cubes on disk and in generation.
pub struct CubicLevel {
    io: Arc<CubeIo>,
    send: Mutex<Option<Sender<(SectionPos, Arc<Record>)>>>,
    /// Columns whose vanilla range is known to be generated (`has_vanilla`).
    vanilla_done: Mutex<std::collections::HashSet<(i32, i32)>>,
    wg: Arc<Generation>,
    /// Population state: flags, cubes in flight, the striped locks.
    pop: Population,
    /// The window the level's chunks hold now.
    window: Mutex<ColumnLayout>,
    /// A hash of each cube's blocks as last loaded, generated or saved: a
    /// save skips cubes whose blocks are the same and that hold no block
    /// entity.
    clean: Mutex<HashMap<SectionPos, u64>>,
    /// Cubes whose record holds entities, as far as this level has loaded or
    /// saved them: an entity save looks only at these and at the cubes it
    /// brings entities for.
    with_entities: Mutex<HashSet<SectionPos>>,
    /// Held while a cube record is read, changed and queued, so a block save
    /// and an entity save of one cube do not lose each other's data.
    edit: Mutex<()>,
    /// The save tables cube records are coded with (set by the terrain).
    tables: std::sync::OnceLock<Arc<SaveTables>>,
    /// Uniform cubes made by the generator, shared by every column.
    uniform: Mutex<HashMap<(u32, u16), Arc<Section>>>,
    /// The air section of a generated vanilla range's missing cubes.
    air: std::sync::OnceLock<Arc<Section>>,
    bedrock: Option<u32>,
    deepslate: Option<u32>,
    /// What cube records are decoded with for the far terrain.
    registry: &'static BlockRegistry,
    biomes: Arc<Biomes>,
    /// The far terrain the level remembers (`horizon_cube_lod/`): every cube
    /// saved erases the nodes over it.
    lod_cache: Option<Arc<crate::lod::cube_cache::CubeLodCache>>,
    /// The cubes just outside the window, ready in memory
    /// (`cubic_prefetch`).
    ring: crate::cubic_prefetch::Ring,
    /// An Earth world's background fetch of the tiles around the players
    /// (`earth_prefetch`); none when the world downloads nothing.
    earth_follow: Option<crate::earth_prefetch::Prefetcher>,
    /// Each column's vanilla surface heights, for the sky a window's top
    /// leaves open (`sky_cover`); `None` for a column without them.
    surfaces: Mutex<HashMap<(i32, i32), Option<Arc<Vec<i32>>>>>,
    /// Held while a column's vanilla range is written (`finish_vanilla`): two
    /// shards that both need a column generated write it once, and the second
    /// reads what the first wrote instead of overwriting edits made since.
    vanilla_write: Mutex<()>,
    /// The east-west period in chunks of a world-map Earth level, set once
    /// built ([`Self::wrap_period`]): every position the level stores,
    /// generates or populates by is its canonical copy (`cubic_wrap`).
    /// 0 for a level that does not wrap.
    wrap_chunks: std::sync::atomic::AtomicI32,
    /// Makes the streaming of another shard (set where the level's terrain is
    /// built).
    shard_maker: std::sync::OnceLock<ShardMaker>,
    /// The window cell of the primary shard's terrain.
    primary_window: std::sync::OnceLock<ShardWindow>,
}

impl CubicLevel {
    /// The cubic level saved in `level_dir` (its `region3d/`), generating
    /// with `seed` as `generation` says, its chunks holding `window`. `data`
    /// is the generator data of 26.3 (its biomes and features); without it
    /// the level has plains everywhere and no vegetation.
    pub fn new(
        level_dir: &Path,
        seed: i64,
        registry: &'static BlockRegistry,
        biomes: &Arc<Biomes>,
        window: LevelShape,
        generation: &CubicGeneration,
        data: Option<&Arc<horizon_world::worldgen::generator::GeneratorData>>,
    ) -> Result<Arc<Self>, String> {
        let wg = Generation::new(generation, seed, registry, data)?;
        Self::with_generation(level_dir, seed, registry, biomes, window, generation, wg)
    }

    /// [`CubicLevel::new`] over a generation made by the caller (an Earth
    /// level over tiles of its own, `Generation::with_tiles`).
    pub fn with_generation(
        level_dir: &Path,
        seed: i64,
        registry: &'static BlockRegistry,
        biomes: &Arc<Biomes>,
        window: LevelShape,
        generation: &CubicGeneration,
        wg: Generation,
    ) -> Result<Arc<Self>, String> {
        let wg = Arc::new(wg);
        // Altitude flight proves the ground under a flying player with this generator.
        if let Some(air) = registry.default_state("minecraft:air") {
            crate::altitude_flight::set_prover(&wg.generator, air.0);
        }
        crate::flight_hold::set_generation(&wg);
        let io = Arc::new(CubeIo {
            store: CubeStore::new(level_dir),
            pending: Mutex::default(),
            queued: (Mutex::new(0usize), Condvar::new()),
        });
        let earth_follow = match &wg.earth {
            Some(earth) if earth.tiles.downloads || earth.tiles.land.is_some() => {
                crate::earth_prefetch::Prefetcher::start(&wg.generator, crate::earth_prefetch::GAP)
            }
            _ => None,
        };
        // The far terrain cache is keyed by what decides the terrain.
        let fingerprint_text = match &wg.earth {
            Some(earth) => earth_terrain_text(&earth.settings),
            None => generation.settings_json.clone(),
        };
        let (send, receive) = channel::<(SectionPos, Arc<Record>)>();
        let writer = io.clone();
        std::thread::Builder::new()
            .name("Cube writer".into())
            .spawn(move || write_cubes(&writer, receive))
            .map_err(|e| e.to_string())?;
        let level = Arc::new(Self {
            io,
            send: Mutex::new(Some(send)),
            vanilla_done: Mutex::default(),
            wg,
            pop: Population::new(),
            window: Mutex::new(window.column()),
            clean: Mutex::default(),
            with_entities: Mutex::default(),
            edit: Mutex::default(),
            tables: std::sync::OnceLock::new(),
            uniform: Mutex::default(),
            air: std::sync::OnceLock::new(),
            bedrock: registry.default_state("minecraft:bedrock").map(|s| s.0),
            deepslate: registry.default_state("minecraft:deepslate").map(|s| s.0),
            registry,
            biomes: biomes.clone(),
            lod_cache: crate::lod::cube_cache::CubeLodCache::open(
                &level_dir.join("horizon_cube_lod"),
                &format!(
                    "{}generator {} {:016x}
",
                    crate::lod::cube_cache::fingerprint(seed, registry.len()),
                    generation.kind.id(),
                    settings_hash(&fingerprint_text)
                ),
            ),
            ring: crate::cubic_prefetch::Ring::new(),
            earth_follow,
            surfaces: Mutex::default(),
            vanilla_write: Mutex::new(()),
            shard_maker: std::sync::OnceLock::new(),
            primary_window: std::sync::OnceLock::new(),
            wrap_chunks: std::sync::atomic::AtomicI32::new(0),
        });
        if let Some(period) = level.wrap_period() {
            level.set_wrap_chunks((period / 16) as i32);
        }
        // world map wrap hook (earth/worldmap): far nodes are cached by their canonical copy.
        if let Some(cache) = &level.lod_cache {
            cache.set_wrap_period(level.wrap_period());
        }
        LIVE_LEVELS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        level.ring.start(Arc::downgrade(&level));
        Ok(level)
    }

    /// A saved cube's section (blocks and biomes), for the far terrain:
    /// `None` when the cube was never saved (the generator's as it is).
    pub fn saved_section(&self, pos: SectionPos) -> Option<Arc<Section>> {
        let root = self.read(pos)?;
        let ctx = Codec {
            registry: self.registry,
            biomes: &self.biomes,
            tables: None,
        };
        let cube = ctx.decode(&root, pos.y)?;
        cube.sections.into_iter().next()
    }

    /// A far-terrain sampler of the level (`cubic_lod`), reading a Hybrid
    /// world's vanilla band from `vanilla`, the vanilla generator's.
    pub fn lod_sampler(
        self: &Arc<Self>,
        vanilla: Box<dyn crate::streaming::LodSampler>,
        registry: &BlockRegistry,
    ) -> crate::cubic_lod::CubicLodSampler {
        crate::cubic_lod::CubicLodSampler::new(
            self.clone(),
            vanilla,
            registry,
            self.lod_cache.clone(),
        )
    }

    /// Where a new world's spawn search starts (`game/initial_spawn.rs`): the
    /// chunk and the height to stand at, for a world that is not Hybrid. A
    /// Flat world's is the origin; a Custom world's, the first chunk of a
    /// spiral round it whose surface is above the sea (land); an Earth
    /// world's, its origin place ([`Self::earth_spawn_origin`]).
    pub fn spawn_origin(&self) -> Option<((i32, i32), i32)> {
        let generator = &self.wg.generator;
        match self.wg.kind {
            CubicKind::Hybrid => None,
            CubicKind::Earth => self.earth_spawn_origin()?.ok(),
            CubicKind::Flat => {
                let y = generator.surface_y(8, 8, 320).unwrap_or(0);
                Some(((0, 0), y + 1))
            }
            CubicKind::Custom => {
                let sea = generator.sea_level();
                let mut best: Option<((i32, i32), i32)> = None;
                for radius in 0..24i32 {
                    for dz in -radius..=radius {
                        for dx in -radius..=radius {
                            if dx.abs().max(dz.abs()) != radius {
                                continue;
                            }
                            let (cx, cz) = (dx * 2, dz * 2);
                            let Some(y) = generator.surface_y(cx * 16 + 8, cz * 16 + 8, 320) else {
                                continue;
                            };
                            if y > sea {
                                return Some(((cx, cz), y + 1));
                            }
                            best.get_or_insert(((cx, cz), y + 1));
                        }
                    }
                }
                best.or(Some(((0, 0), sea + 1)))
            }
        }
    }

    /// An Earth world's spawn: the chunk of the world's origin place (world
    /// block (0, 0) on a local map, the place's own blocks on the world map,
    /// [`EarthSettings::origin_block`]) and the height to stand at, on the exact surface there, or on the water when the
    /// origin is under the sea. `None` for the other types. It reads only
    /// tiles that are local or load at once: when the tile at the origin is
    /// neither cached nor downloadable, the error says so (and why), instead
    /// of waiting for it for ever.
    pub fn earth_spawn_origin(&self) -> Option<Result<((i32, i32), i32), String>> {
        let earth = self.wg.generator.earth_generator()?;
        // On the world map the place picked for the world is only its spawn; a local map's is block (0, 0).
        let (x, z) = self
            .wg
            .earth
            .as_ref()
            .and_then(|e| e.settings.origin_block().ok())
            .unwrap_or((0, 0));
        let missing = match earth.surface_y(x, z) {
            Ok(surface) => {
                return Some(Ok((
                    (x >> 4, z >> 4),
                    spawn_height(surface, earth.sea_level()),
                )));
            }
            Err(not_ready) => not_ready.tiles,
        };
        // One try at the tile, for the reason it cannot be had.
        let why = missing.first().map_or_else(
            || "there is no elevation data there".to_owned(),
            |&id| match earth.field().store().load(id) {
                Ok(_) => "there is no elevation data there".to_owned(),
                Err(e) => format!("{e}"),
            },
        );
        Some(match earth.surface_y(x, z) {
            Ok(surface) => Ok(((x >> 4, z >> 4), spawn_height(surface, earth.sea_level()))),
            Err(_) => Err(format!(
                "Earth: the elevation tiles at the world's origin are not available ({why}). \
                 Give the world a tile server and allow downloads, or put the tiles in {}",
                self.wg.earth.as_ref().map_or_else(
                    || "the tile cache".to_owned(),
                    |e| e.tiles.dir.display().to_string()
                )
            )),
        })
    }

    /// Aims the Earth tile prefetcher at the players' columns (`centres`),
    /// `near` chunks of load distance and `far` chunks of far view around
    /// them. Does nothing for the other types, or a world that downloads
    /// nothing.
    pub fn follow_players(&self, centres: &[(i32, i32)], near: i32, far: i32) {
        if let Some(follow) = &self.earth_follow {
            follow.follow(crate::earth_prefetch::Target {
                centres: centres.to_vec(),
                near_chunks: near,
                far_chunks: far,
            });
        }
    }

    /// The level is shutting down: an Earth generator stops waiting for tiles
    /// and its prefetcher stops, so no worker stays blocked on a download.
    /// What the generator made once this was called is not terrain (air in
    /// place of what it could not read) and is never kept: not cached, not
    /// written, not handed to the far view. Does nothing for the other types.
    pub fn cancel_generation(&self) {
        self.wg.generator.set_earth_cancelled(true);
        if let Some(follow) = &self.earth_follow {
            follow.stop();
        }
    }

    /// Whether [`Self::cancel_generation`] was called on an Earth level.
    pub fn generation_cancelled(&self) -> bool {
        self.wg
            .generator
            .earth_generator()
            .is_some_and(|earth| earth.is_cancelled())
    }

    /// The client's biome table (the ids sections and far nodes carry).
    pub fn client_biomes(&self) -> &Arc<Biomes> {
        &self.biomes
    }

    /// The client biome id of the block column (`x`, `z`) in the biome
    /// source.
    pub fn biome_id_at(&self, x: i32, z: i32) -> u16 {
        let id = self.wg.columns.biome(x >> 2, z >> 2);
        self.biomes.id(self.wg.columns.biome_name(id))
    }

    /// The window of the shard in place (`Game::swap_level` and a slide set
    /// it): what an entity save stands for (`save_entities`). A shard's
    /// terrain loads into the window of its own (`CubicTerrain::window`).
    pub fn window(&self) -> ColumnLayout {
        *self.window.lock().unwrap()
    }

    /// Moves the window of the shard in place: the columns it loads from now
    /// on hold `window`. The caller saved the leaving cubes and their
    /// entities (`save_leaving_entities`) first. What is known of the cubes
    /// that stay (`clean`) stays.
    pub fn set_window(&self, window: LevelShape) {
        *self.window.lock().unwrap() = window.column();
    }

    /// The window cell of the primary shard's terrain, which the game moves
    /// with the primary's world.
    pub fn primary_window(&self) -> Option<ShardWindow> {
        self.primary_window.get().cloned()
    }

    /// Records the primary shard's window cell (where its terrain is built).
    pub fn set_primary_window(&self, window: ShardWindow) {
        let _ = self.primary_window.set(window);
    }

    /// Lets the level make the streaming of other shards (`new_shard_streaming`).
    pub fn set_shard_maker(&self, maker: ShardMaker) {
        let _ = self.shard_maker.set(maker);
    }

    /// Lets the level make the streaming of other shards over `persistent` (the vanilla
    /// generator with the level's save): `stream` makes a shard's streaming of its terrain. The
    /// maker holds the level and `persistent` weakly. The save holds the level
    /// (`SaveDir::cubic`), so a strong hold was a cycle that kept the whole level (its
    /// generator, Earth stores, far cache, ring and writer threads) for the rest of the process
    /// once its world was left. The primary shard's terrain holds both while the world is open.
    pub fn set_shard_terrain<G: Send + Sync + 'static>(
        self: &Arc<Self>,
        persistent: &Arc<crate::save::Persistent<G>>,
        stream: impl Fn(Arc<CubicTerrain<G>>) -> crate::streaming::Streaming + Send + Sync + 'static,
    ) {
        let (level, persistent) = (Arc::downgrade(self), Arc::downgrade(persistent));
        self.set_shard_maker(Box::new(move |window| {
            let level = level
                .upgrade()
                .expect("a level makes its shards while it is alive");
            let inner = persistent
                .upgrade()
                .expect("a level makes its shards while its world is open");
            stream(Arc::new(CubicTerrain {
                inner,
                level,
                window,
            }))
        }));
    }

    /// The streaming of a new shard around `window`: the same terrain, saves,
    /// generator and population as the level's others, loading into
    /// its own window. `None` when the level cannot make one.
    pub fn new_shard_streaming(&self, window: ShardWindow) -> Option<crate::streaming::Streaming> {
        self.shard_maker.get().map(|make| make(window))
    }

    /// Forgets that cube `pos` was loaded as it is (it left the window and
    /// was saved): memory for a flight of a million cubes would otherwise
    /// grow with it.
    pub fn release_cube(&self, pos: SectionPos) {
        self.clean.lock().unwrap().remove(&self.canon(pos));
    }

    /// Aims the prefetch ring at the layers around `window` of `columns`
    /// (the loaded columns of shard `shard`), nearest to `centres` first
    /// (`cubic_prefetch`). Each shard has its own target; the ring holds all.
    pub fn retarget_shard_ring(
        &self,
        shard: u16,
        window: ColumnLayout,
        centres: &[(i32, i32)],
        columns: impl IntoIterator<Item = (i32, i32)>,
    ) {
        self.ring.retarget_shard(shard, window, centres, columns);
    }

    /// `retarget_shard_ring` for the primary shard and the window in place.
    pub fn retarget_ring(
        &self,
        centres: &[(i32, i32)],
        columns: impl IntoIterator<Item = (i32, i32)>,
    ) {
        self.ring.retarget(self.window(), centres, columns);
    }

    /// Drops shard `shard`'s ring target (the shard closed).
    pub fn drop_ring_target(&self, shard: u16) {
        self.ring.forget(shard);
    }

    /// Whether cube `pos` waits in the ring.
    pub fn is_prefetched(&self, pos: SectionPos) -> bool {
        self.ring.has(pos)
    }

    /// Cube `pos`'s record: a queued write's, else the disk's.
    /// A world-map level's cube at `pos` is its canonical copy's record,
    /// moved to `pos` (`cubic_wrap`, docs/earth.md "World map").
    pub fn read(&self, pos: SectionPos) -> Option<NamedTag> {
        let (at, dx) = self.canonical(pos);
        let mut root = self.io.read(at)?;
        crate::cubic_wrap::relabel_record(&mut root, dx);
        Some(root)
    }

    /// Cube `pos`'s canonical copy and the blocks from it to `pos` (a whole
    /// number of periods; 0 for a canonical cube or a level that does not
    /// wrap). Everything the level keeps by position is kept there.
    fn canonical(&self, pos: SectionPos) -> (SectionPos, i32) {
        match self.wrap_chunks() {
            Some(period) => crate::cubic_wrap::canonical(pos, period).unwrap_or((pos, 0)),
            None => (pos, 0),
        }
    }

    /// The level's east-west period in chunks, `None` when it does not wrap.
    fn wrap_chunks(&self) -> Option<i32> {
        let period = self.wrap_chunks.load(std::sync::atomic::Ordering::Relaxed);
        (period > 0).then_some(period)
    }

    /// Makes the level wrap every `period` chunks (even); tests give a
    /// level that is not Earth's a period.
    pub(crate) fn set_wrap_chunks(&self, period: i32) {
        debug_assert!(period > 0 && period % 2 == 0);
        (self.wrap_chunks).store(period, std::sync::atomic::Ordering::Relaxed);
    }

    /// `canonical`'s position alone.
    fn canon(&self, pos: SectionPos) -> SectionPos {
        self.canonical(pos).0
    }

    /// The population flags a record written at `pos` now keeps.
    fn record_flags(&self, pos: SectionPos) -> u8 {
        let pos = self.canon(pos);
        // The record keeps its population flags whoever writes it.
        match self.pop.flags(pos) {
            Some(flags) => flags,
            None => {
                let flags = self.read(pos).map_or(0, |old| root_flags(&old));
                self.pop.learn_flags(pos, flags);
                flags
            }
        }
    }

    fn write_later(&self, pos: SectionPos, mut tag: NamedTag) {
        set_root_flags(&mut tag, self.record_flags(pos));
        self.queue_record(pos, Record::Tag(tag));
    }

    /// `write_later` of population's cube `pos`, `section` with `entities`
    /// and `block_entities` (as saved), encoded when first needed.
    fn write_cube_later(
        &self,
        pos: SectionPos,
        section: Held,
        entities: Vec<Tag>,
        mut block_entities: Vec<Tag>,
    ) {
        // A world-map level writes the canonical copy (`cubic_wrap`).
        let (pos, dx) = self.canonical(pos);
        let mut entities = entities;
        if dx != 0 {
            for e in &mut entities {
                crate::cubic_wrap::relabel_entity(e, -dx);
            }
            for be in &mut block_entities {
                crate::cubic_wrap::relabel_block_entity(be, -dx);
            }
        }
        let flags = self.record_flags(pos);
        self.queue_record(
            pos,
            Record::Cube {
                pos,
                section,
                entities,
                block_entities,
                flags,
                registry: self.registry,
                biomes: self.biomes.clone(),
                tables: self.tables.get().cloned(),
                tag: std::sync::OnceLock::new(),
            },
        );
    }

    fn queue_record(&self, pos: SectionPos, mut record: Record) {
        crate::flight_stats::RECORDS_QUEUED.bump();
        // A world-map level writes the canonical copy (`cubic_wrap`): a
        // record made at another copy is moved there.
        let (at, dx) = self.canonical(pos);
        if dx != 0
            && let Record::Tag(tag) = &mut record
        {
            crate::cubic_wrap::relabel_record(tag, -dx);
        }
        let pos = at;
        self.pop.forget(pos);
        if let Some(cache) = &self.lod_cache {
            cache.invalidate(pos);
        }
        if self.is_marker(pos.y) {
            self.surfaces.lock().unwrap().remove(&(pos.x, pos.z));
        }
        let tag = Arc::new(record);
        self.io.pending.lock().unwrap().insert(pos, tag.clone());
        // A cube read before this write is older than its record. Dropped
        // once the record can be read, so the ring (one for every shard) does
        // not read the old one again in between.
        self.ring.invalidate(pos);
        // The ring may hold the cube at a copy a lap away.
        if let Some(period) = self.wrap_chunks() {
            for lap in [-1, 1] {
                (self.ring).invalidate(SectionPos::new(pos.x + lap * period, pos.y, pos.z));
            }
        }
        *self.io.queued.0.lock().unwrap() += 1;
        let sent = self
            .send
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|send| send.send((pos, tag.clone())).is_ok());
        if !sent {
            // No writer: write here.
            self.io.write_now(pos, &tag);
        }
    }

    /// Waits until every queued cube is on disk.
    pub fn flush(&self) {
        self.io.flush();
    }

    /// Whether column (x, z)'s vanilla range was generated (its marker cube
    /// is saved).
    pub fn has_vanilla(&self, x: i32, z: i32) -> bool {
        if self.wg.kind != CubicKind::Hybrid {
            return true;
        }
        if self.vanilla_done.lock().unwrap().contains(&(x, z)) {
            return true;
        }
        let done = self.read(SectionPos::new(x, MARKER_CUBE, z)).is_some();
        if done {
            self.vanilla_done.lock().unwrap().insert((x, z));
        }
        done
    }

    /// The east-west period in blocks of a world-map Earth level (`Projection::period`): chunk
    /// x and x + period / 16 are the same stored column (`world_wrap`). `None` for every other
    /// level, which does not wrap.
    pub fn wrap_period(&self) -> Option<i64> {
        let earth = self.wg.earth.as_ref()?;
        if !earth.settings.is_world_map() {
            return None;
        }
        earth.settings.projection().ok()?.period()
    }

    /// The level's world type.
    pub fn kind(&self) -> CubicKind {
        self.wg.kind
    }

    /// The generator and what hangs off it (far terrain, spawn).
    pub fn generation(&self) -> &Arc<Generation> {
        &self.wg
    }

    /// Whether cube Y `cy` is vanilla's (a Hybrid world's band).
    pub fn is_vanilla(&self, cy: i32) -> bool {
        crate::cubic_gen::is_vanilla_cube(self.wg.kind, cy)
    }

    /// Whether `cy` is the cube that holds a Hybrid column's own data.
    fn is_marker(&self, cy: i32) -> bool {
        self.wg.kind == CubicKind::Hybrid && cy == MARKER_CUBE
    }

    /// Population counters (cubes generated and populated, mean times).
    pub fn population_stats(&self) -> crate::cubic_gen::PopulationStats {
        self.pop.stats()
    }

    /// The generator's terrain for cube `pos` (before population), uniform
    /// cubes shared, with the biomes of the biome source. A mixed cube is
    /// kept as its blocks, made into a section when one is asked for.
    fn generate(&self, pos: SectionPos) -> Held {
        // A world-map level's copies are its canonical cube's (`cubic_wrap`).
        let pos = self.canon(pos);
        if !horizon_world::cubic::has_cube(pos) {
            return Held::Section(self.air.get_or_init(Default::default).clone());
        }
        let start = std::time::Instant::now();
        let mut values = Box::new([0u32; 4096]);
        // The terrain as the structures nearby adapt it (vanilla's beard).
        let beard =
            (self.wg.structures.as_ref()).and_then(|s| s.beard(ChunkPos::new(pos.x, pos.z)));
        let uniform = (self.wg.generator).generate_adapted(pos, &mut values, beard.as_deref());
        let biomes = self.wg.biome_container(&self.biomes, pos.x, pos.z);
        let held = match (uniform, biomes.uniform()) {
            (Some(state), Some(biome)) => Held::Section({
                let mut shared = self.uniform.lock().unwrap();
                shared
                    .entry((state, biome as u16))
                    .or_insert_with(|| {
                        Arc::new(Section {
                            blocks: PalettedContainer::new(block_strategy(), state),
                            biomes: biomes.clone(),
                            ..Section::default()
                        })
                    })
                    .clone()
            }),
            (Some(state), None) => Held::Section(Arc::new(Section {
                blocks: PalettedContainer::new(block_strategy(), state),
                biomes,
                ..Section::default()
            })),
            (None, _) => Held::blocks(values, biomes),
        };
        crate::flight_stats::GEN_CUBES.bump();
        crate::flight_stats::GEN_NANOS.add_since(start);
        if uniform.is_some_and(|state| self.wg.air_proof.air == Some(state)) {
            crate::flight_stats::GEN_AIR.bump();
        }
        self.pop
            .generated
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.pop.generate_nanos.fetch_add(
            start.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        held
    }

    /// Cube `pos` as terrain, with whatever population wrote into it so far:
    /// a cube in flight, else its record, else the generator's. Whether it
    /// came from a record or a cube in flight is the second answer.
    fn terrain_section(&self, pos: SectionPos) -> (Arc<Section>, bool) {
        let (held, recorded) = self.terrain_held(pos);
        (held.section(), recorded)
    }

    /// `terrain_section`, as the cache holds the cube.
    fn terrain_held(&self, pos: SectionPos) -> (Held, bool) {
        let pos = self.canon(pos);
        if let Some(held) = self.pop.cached(pos) {
            return (held, true);
        }
        if let Some(root) = self.read(pos) {
            self.pop.learn_flags(pos, root_flags(&root));
            if let Some(cube) = self.codec().decode(&root, pos.y)
                && let Some(section) = cube.sections.into_iter().next()
            {
                let held = Held::Section(section);
                self.pop.keep(pos, held.clone());
                return (held, true);
            }
        }
        let held = self.generate(pos);
        // Nothing made after the generator was cancelled is terrain.
        if !self.generation_cancelled() {
            self.pop.keep(pos, held.clone());
        }
        (held, false)
    }

    /// Terrain of cube `pos` for a light view (no population).
    pub fn terrain(&self, pos: SectionPos) -> Arc<Section> {
        self.terrain_section(pos).0
    }

    /// Custom Cubic's structure references of chunk (`x`, `z`) (vanilla's
    /// `createReferences`: the starts within 8 chunks whose box crosses
    /// it), as (structure, start chunk), leaving out those whose terrain
    /// was populated before the world had structures.
    pub fn structure_refs(&self, x: i32, z: i32) -> Vec<(Arc<str>, (i32, i32))> {
        let Some(structures) = &self.wg.structures else {
            return Vec::new();
        };
        let (bx, bz) = (x * 16, z * 16);
        let starts = structures.touching([bx, bz], [bx + 15, bz + 15]);
        (starts.into_iter())
            .filter(|s| !self.made_before_structures(s))
            .map(|s| (Arc::from(s.name.as_str()), (s.chunk.x, s.chunk.z)))
            .collect()
    }

    /// Whether `start` lies in terrain populated before the world had
    /// structures (an older world's cubes, or ones made with them off): its
    /// first piece's middle cube was populated without placing them. Such a
    /// structure was never built, so `/locate`, maps and structure spawns
    /// pass over it.
    pub fn made_before_structures(&self, start: &StructureStart) -> bool {
        let Some(piece) = start.pieces.first() else {
            return false;
        };
        let c = piece.bounding_box().center();
        let pos = self.canon(SectionPos::new(c[0] >> 4, c[1] >> 4, c[2] >> 4));
        let flags = match self.pop.flags(pos) {
            Some(flags) => flags,
            None => {
                let flags = self.read(pos).map_or(0, |root| root_flags(&root));
                self.pop.learn_flags(pos, flags);
                flags
            }
        };
        flags & POPULATED != 0 && flags & STRUCTURES == 0
    }

    /// Whether the population of `p` ran (its record's flag).
    fn is_populated(&self, p: SectionPos) -> bool {
        let p = self.canon(p);
        let flags = match self.pop.flags(p) {
            Some(flags) => flags,
            None => {
                let flags = self.read(p).map_or(0, |root| root_flags(&root));
                self.pop.learn_flags(p, flags);
                flags
            }
        };
        flags & POPULATED != 0
    }

    /// Runs the eight populations that touch `pos` that have not run
    /// (`c - d` for `d` in 0 or 1 on each axis), so the cube is final.
    fn ensure_populated_around(&self, pos: SectionPos) {
        for d in 0..8 {
            let p = SectionPos::new(pos.x - (d & 1), pos.y - (d >> 1 & 1), pos.z - (d >> 2 & 1));
            if self.wg.needs_population(p)
                && horizon_world::cubic::has_cube_y(p.y)
                && !self.is_populated(p)
            {
                // Proven to write nothing (all air far above the ground): not run, nothing
                // recorded. The flag is known in memory only: a reload proves it again.
                if self.wg.population_is_empty(p) {
                    let structures = if self.wg.structures.is_some() { STRUCTURES } else { 0 };
                    let known = self.pop.flags(p).unwrap_or(0);
                    self.pop.set_flags(p, (known | POPULATED | structures) & !PARTIAL);
                    continue;
                }
                self.populate(p);
            }
        }
    }

    /// CubicWorldGen's population of cube `p`: its 2 x 2 x 2 region (terrain
    /// from the records that exist, else the generator) gets ores, lakes,
    /// vegetation and springs, and the cubes it changed are written, `p`'s
    /// record flagged populated. Regions that overlap are serialised by the
    /// striped locks, which every population takes in the same order.
    fn populate(&self, p: SectionPos) {
        // A world-map level populates its canonical copy; a region over the
        // seam reaches cubes of the other side by their copies past it
        // (`cubic_wrap`), locked by their canonical stripes.
        let p = self.canon(p);
        let wrap = self.wrap_chunks();
        let _locks = self.pop.lock_region_wrapped(p, wrap);
        if self.is_populated(p) {
            return;
        }
        let start = std::time::Instant::now();
        let at = |d: usize| {
            SectionPos::new(
                p.x + (d & 1) as i32,
                p.y + (d >> 1 & 1) as i32,
                p.z + (d >> 2 & 1) as i32,
            )
        };
        let loaded: [(Held, bool); 8] = std::array::from_fn(|d| self.terrain_held(at(d)));
        let held: [Held; 8] = std::array::from_fn(|d| loaded[d].0.clone());
        let mut region = PopRegion::new(
            p,
            &held,
            self.wg.columns.clone(),
            self.wg.vegetation.clone(),
        )
        .with_structures(self.wg.structures.clone());
        self.wg.generator.populate(p, &mut region);
        // Nothing made after the generator was cancelled (an Earth level
        // shutting down: air terrain, plants missing) is saved.
        if self.generation_cancelled() {
            return;
        }
        let (placed_block_entities, placed_entities) = region.take_placed();
        let dirty = region.dirty();
        let mut blocks = region.into_blocks();
        for d in 0..8 {
            let q = at(d);
            if !horizon_world::cubic::has_cube(q) {
                continue;
            }
            let own = d == 0;
            let inside = |x: i32, y: i32, z: i32| SectionPos::new(x >> 4, y >> 4, z >> 4) == q;
            let new_block_entities: Vec<Tag> = placed_block_entities
                .iter()
                .filter(|(p, _)| inside(p[0], p[1], p[2]))
                .map(|(p, nbt)| placed_block_entity(*p, nbt))
                .collect();
            let new_entities: Vec<Tag> = placed_entities
                .iter()
                .filter(|e| entity_block(e).is_some_and(|[x, y, z]| inside(x, y, z)))
                .map(|e| Tag::Compound(e.clone()))
                .collect();
            let placed = !new_block_entities.is_empty() || !new_entities.is_empty();
            if !own && !dirty[d] && !placed {
                continue;
            }
            let section = if dirty[d] {
                let b = blocks[d].take().expect("each cube once");
                Held::blocks(b, held[d].biomes())
            } else {
                held[d].clone()
            };
            // A plain cube's record is the section a population wrote, with
            // no entities: no need to read it.
            let qc = self.canon(q);
            let plain = self.pop.is_plain(qc);
            let old = if plain { None } else { self.read(q) };
            let known = self.pop.flags(qc).unwrap_or(0);
            let flags = if own {
                let structures = if self.wg.structures.is_some() {
                    STRUCTURES
                } else {
                    0
                };
                (known | POPULATED | structures) & !PARTIAL
            } else if known & (POPULATED | PARTIAL) != 0
                || (loaded[d].1 && (plain || old.is_some()))
            {
                known
            } else {
                known | PARTIAL
            };
            self.pop.set_flags(qc, flags);
            let mut entities = old.as_ref().map(record_entities).unwrap_or_default();
            entities.extend(new_entities);
            let mut block_entities = old.as_ref().map(record_block_entities).unwrap_or_default();
            for be in new_block_entities {
                let at = block_entity_pos(&be);
                block_entities.retain(|old| block_entity_pos(old) != at);
                block_entities.push(be);
            }
            let plain = entities.is_empty() && block_entities.is_empty() && !self.is_marker(q.y);
            if !entities.is_empty() {
                self.note_entities(q, true);
            }
            self.write_cube_later(q, section.clone(), entities, block_entities);
            if plain {
                self.pop.keep_plain(qc, section);
            } else {
                self.pop.keep(qc, section);
            }
        }
        crate::flight_stats::POP_RUNS.bump();
        crate::flight_stats::POP_NANOS.add_since(start);
        self.pop
            .populations
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.pop.populate_nanos.fetch_add(
            start.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    fn note_clean(
        &self,
        pos: SectionPos,
        section: &Section,
        block_ticks: &[SavedTick],
        fluid_ticks: &[SavedTick],
    ) {
        let hash = cube_hash(section, block_ticks, fluid_ticks);
        self.clean.lock().unwrap().insert(self.canon(pos), hash);
    }

    /// The save tables cube records are coded with.
    fn codec(&self) -> Codec<'_> {
        Codec {
            registry: self.registry,
            biomes: &self.biomes,
            tables: self.tables.get().map(|t| &**t),
        }
    }

    /// Sets the save tables `load_cube`/`save_cube` code records with (the
    /// terrain does it before its first load).
    pub fn set_tables(&self, tables: Arc<SaveTables>) {
        let _ = self.tables.set(tables);
    }

    /// Cube `pos` as saved: its record's blocks, block entities, entities and
    /// ticks. With no record, a cube outside vanilla's range is the
    /// generator's (`generated`, no entities), and one inside it is `None`:
    /// air in a column whose vanilla range was generated (`has_vanilla`).
    /// The cube is noted as unchanged (`save_cube` skips it until it
    /// changes) and its entities as saved there. For a window moving in
    /// place: the cubes entering a loaded column come from here.
    pub fn load_cube(&self, pos: SectionPos) -> Option<LoadedCube> {
        self.load_cube_with(pos, &self.codec())
    }

    fn load_cube_with(&self, pos: SectionPos, ctx: &Codec) -> Option<LoadedCube> {
        let cube = self.read_cube(pos, ctx)?;
        self.adopt_cube(&cube);
        Some(cube)
    }

    /// Notes cube `cube` as loaded: unchanged since, and holding entities or
    /// not, as far as saves are concerned.
    fn adopt_cube(&self, cube: &LoadedCube) {
        self.note_clean(
            cube.pos,
            &cube.section,
            &cube.block_ticks,
            &cube.fluid_ticks,
        );
        if !cube.generated {
            self.note_entities(cube.pos, !cube.entities.is_empty());
        }
    }

    /// Cube `pos` as it is now, changing nothing in the level's books (so
    /// the ring's thread may call it): `load_cube`'s answer.
    fn read_cube(&self, pos: SectionPos, ctx: &Codec) -> Option<LoadedCube> {
        // A cube outside vanilla's band is final once the eight populations
        // that touch it have run.
        if !self.is_vanilla(pos.y) {
            self.ensure_populated_around(pos);
        }
        if let Some(section) = self.pop.plain_section(self.canon(pos)) {
            return Some(LoadedCube::empty(pos, section));
        }
        if let Some(root) = self.read(pos)
            && let Some(mut cube) = ctx.decode(&root, pos.y)
        {
            self.pop.learn_flags(self.canon(pos), root_flags(&root));
            let entities = record_entities(&root);
            let saved = cube.saved.take();
            let (block_ticks, fluid_ticks) = saved
                .map(|e| (e.block_ticks.clone(), e.fluid_ticks.clone()))
                .unwrap_or_default();
            let marker = self.is_marker(pos.y);
            let section = cube.sections[0].clone();
            return Some(LoadedCube {
                pos,
                section,
                block_entities: cube.block_entities,
                block_names: cube.block_names,
                entities,
                block_ticks,
                fluid_ticks,
                structure_refs: if marker {
                    cube.structure_refs
                } else {
                    Vec::new()
                },
                structure_starts: if marker {
                    cube.structure_starts
                } else {
                    Vec::new()
                },
                surface: if marker { surface_heights(&root) } else { None },
                generated: false,
            });
        }
        if self.is_vanilla(pos.y) {
            return None;
        }
        let mut cube = LoadedCube::empty(pos, self.terrain_section(pos).0);
        cube.generated = true;
        Some(cube)
    }

    /// Whether `make_cube` can answer for `pos` now: not for a cube in
    /// vanilla's range of a column whose vanilla generation has not run
    /// (that column goes the normal way), nor before the save tables are set.
    pub fn can_make_cube(&self, pos: SectionPos) -> bool {
        self.tables.get().is_some() && (!self.is_vanilla(pos.y) || self.has_vanilla(pos.x, pos.z))
    }

    /// Cube `pos` from its record, else the generator's, else air (a cube of
    /// a generated vanilla range with no record). The one place cubes are
    /// made; a generator needing neighbours extends it here. Changes nothing
    /// in the level's books: [`Self::ready_cube`] does that for the cube it
    /// hands out.
    pub fn make_cube(&self, pos: SectionPos) -> LoadedCube {
        self.read_cube(pos, &self.codec()).unwrap_or_else(|| {
            LoadedCube::empty(pos, self.air.get_or_init(Default::default).clone())
        })
    }

    /// Cube `pos` for a window sliding over it: the ring's when it is ready,
    /// else made now. The level notes it as loaded (unchanged, its entities
    /// as saved). For a cube in vanilla's range the column must have its
    /// vanilla generation (`can_make_cube`).
    pub fn ready_cube(&self, pos: SectionPos) -> LoadedCube {
        let cube = self.ring.take(pos).unwrap_or_else(|| self.make_cube(pos));
        self.adopt_cube(&cube);
        cube
    }

    fn note_entities(&self, pos: SectionPos, has: bool) {
        let pos = self.canon(pos);
        let mut set = self.with_entities.lock().unwrap();
        if has {
            set.insert(pos);
        } else {
            set.remove(&pos);
        }
    }

    /// Column (x, z) of the window, from saved cubes and the generator; its
    /// vanilla range must have been generated (`has_vanilla`). The column
    /// holds the entities of its cubes (`entities`) and their ticks.
    fn assemble(&self, x: i32, z: i32, window: ColumnLayout, ctx: &Codec) -> Chunk {
        let _timed = crate::flight_stats::Timed::start(
            &crate::flight_stats::COLUMNS_ASSEMBLED,
            &crate::flight_stats::COLUMN_NANOS,
        );
        let mut chunk = Chunk::with_layout(x, z, window);
        let base = window.min_y() >> 4;
        let mut surface = None;
        let (mut block_ticks, mut fluid_ticks) = (Vec::new(), Vec::new());
        for s in 0..window.sections() {
            let cy = base + s as i32;
            let pos = SectionPos::new(x, cy, z);
            let Some(cube) = self.load_cube_with(pos, ctx) else {
                // Missing from a generated column: air, as vanilla's empty
                // sections (and as saved).
                self.note_clean(pos, &chunk.sections[s], &[], &[]);
                continue;
            };
            chunk.sections[s] = cube.section;
            chunk.block_entities.extend(cube.block_entities);
            chunk.block_names.extend(cube.block_names);
            chunk.entities.extend(cube.entities);
            block_ticks.extend(cube.block_ticks);
            fluid_ticks.extend(cube.fluid_ticks);
            if self.is_marker(cy) {
                chunk.structure_refs = cube.structure_refs;
                chunk.structure_starts = cube.structure_starts;
                surface = cube.surface;
            }
        }
        if !block_ticks.is_empty() || !fluid_ticks.is_empty() {
            chunk.saved = Some(Arc::new(ChunkExtras {
                block_ticks,
                fluid_ticks,
                ..ChunkExtras::default()
            }));
        }
        if self.wg.kind != CubicKind::Hybrid {
            chunk.sky_covered = self.sky_cover(x, z, window);
            chunk.structure_refs = self.structure_refs(x, z);
            return chunk;
        }
        // The column's own data lives in the marker cube. A window that does
        // not hold it (another shard may) reads it: the same surface and
        // structure data whichever shard loads the column.
        if surface.is_none()
            && let Some(root) = self.read(SectionPos::new(x, MARKER_CUBE, z))
        {
            surface = surface_heights(&root);
            if let Some(cube) = ctx.decode(&root, MARKER_CUBE) {
                chunk.structure_refs = cube.structure_refs;
                chunk.structure_starts = cube.structure_starts;
            }
        }
        chunk.sky_covered = sky_covered(surface.as_deref(), window);
        chunk
    }

    /// A finished vanilla column (`-64..320`): its bedrock floor replaced by
    /// deepslate, its 24 cubes saved, and the window's column made of it and
    /// the generator's cubes.
    fn finish_vanilla(&self, mut vanilla: Chunk, window: ColumnLayout, ctx: &Codec) -> Chunk {
        let (x, z) = (vanilla.x, vanilla.z);
        // Two shards can both need this column generated. The first writes
        // its cubes; the second takes them from the store, so it does not write
        // the generated cubes over edits made since.
        let _write = self.vanilla_write.lock().unwrap();
        if self.vanilla_done.lock().unwrap().contains(&(x, z)) {
            return self.assemble(x, z, window, ctx);
        }
        self.strip_bedrock(&mut vanilla);
        // The column's entities by cube: each is saved in its cube's record.
        let entities = split_by_cube(std::mem::take(&mut vanilla.entities));
        let records =
            vanilla_column_records(self.registry, &self.biomes, ctx.tables, &vanilla, &entities);
        let heights = records.heights;
        let vanilla_base = vanilla.min_y() >> 4;
        for cube in records.cubes {
            let pos = SectionPos::new(x, cube.cy, z);
            let section = &vanilla.sections[(cube.cy - vanilla_base) as usize];
            self.note_clean(pos, section, &cube.block_ticks, &cube.fluid_ticks);
            let Some(root) = cube.root else {
                continue;
            };
            self.note_entities(pos, cube.has_entities);
            self.write_later(pos, root);
        }
        self.vanilla_done.lock().unwrap().insert((x, z));
        let mut chunk = Chunk::with_layout(x, z, window);
        let base = window.min_y() >> 4;
        for s in 0..window.sections() {
            let cy = base + s as i32;
            let pos = SectionPos::new(x, cy, z);
            let y = cy * 16;
            if let Some(i) = vanilla.section_index(y)
                && self.is_vanilla(cy)
            {
                chunk.sections[s] = vanilla.sections[i].clone();
            } else if !self.is_vanilla(cy) {
                // Outside the band: terrain with the populations around it run.
                if let Some(cube) = self.load_cube_with(pos, ctx) {
                    chunk.sections[s] = cube.section;
                    chunk.block_entities.extend(cube.block_entities);
                    chunk.block_names.extend(cube.block_names);
                    chunk.entities.extend(cube.entities);
                }
            }
        }
        let inside = |y: i32| y >= window.min_y() && y < window.max_y();
        chunk.block_entities = std::mem::take(&mut vanilla.block_entities)
            .into_iter()
            .filter(|(p, _)| inside(p.1))
            .collect();
        chunk.block_names = std::mem::take(&mut vanilla.block_names)
            .into_iter()
            .filter(|(p, _)| inside(p.1))
            .collect();
        chunk.postprocess = std::mem::take(&mut vanilla.postprocess)
            .into_iter()
            .filter(|p| inside(p[1]))
            .collect();
        chunk.structure_refs = std::mem::take(&mut vanilla.structure_refs);
        chunk.structure_starts = std::mem::take(&mut vanilla.structure_starts);
        // The window's ticks; the others are in their cubes' records.
        chunk.saved = vanilla.saved.take().map(|saved| {
            let mut saved = (*saved).clone();
            let keep = |t: &SavedTick| inside(t.pos.y);
            saved.block_ticks.retain(keep);
            saved.fluid_ticks.retain(keep);
            Arc::new(saved)
        });
        chunk.fresh = vanilla.fresh;
        chunk.generated = vanilla.generated;
        // Those in the window spawn now; all are in their records, and the
        // column's entity save replaces the window's.
        chunk.entities = entities
            .into_iter()
            .filter(|(cy, _)| inside(cy * 16))
            .flat_map(|(_, e)| e)
            .collect();
        chunk.sky_covered = sky_covered(Some(&heights), window);
        chunk
    }

    fn strip_bedrock(&self, chunk: &mut Chunk) {
        if let (Some(bedrock), Some(deepslate)) = (self.bedrock, self.deepslate) {
            replace_bedrock(chunk, bedrock, deepslate);
        }
    }

    /// The columns whose sky is cut off above `window` at column (`x`, `z`)
    /// (`Chunk::sky_covered`): from a Hybrid column's vanilla surface (its
    /// marker cube's), from the generator's surface elsewhere (cached).
    pub fn sky_cover(&self, x: i32, z: i32, window: ColumnLayout) -> Option<Arc<[u64; 4]>> {
        // A world-map column's sky is its canonical copy's (`cubic_wrap`).
        let x = self.canon(SectionPos::new(x, 0, z)).x;
        let cached = self.surfaces.lock().unwrap().get(&(x, z)).cloned();
        let surface = match cached {
            Some(surface) => surface,
            None => {
                let surface = if self.wg.kind == CubicKind::Hybrid {
                    self.read(SectionPos::new(x, MARKER_CUBE, z))
                        .and_then(|root| surface_heights(&root))
                        .map(Arc::new)
                } else {
                    Some(Arc::new(self.generated_surface(x, z)))
                };
                if !self.generation_cancelled() {
                    let mut surfaces = self.surfaces.lock().unwrap();
                    if surfaces.len() >= 1 << 16 {
                        surfaces.clear();
                    }
                    surfaces.insert((x, z), surface.clone());
                }
                surface
            }
        };
        sky_covered(surface.as_deref().map(Vec::as_slice), window)
    }

    /// One above the generator's surface of each block column of cube column
    /// (`x`, `z`) (`z << 4 | x`), looked at once per 8 x 8 blocks from y 320
    /// (columns with no surface read as far below).
    fn generated_surface(&self, x: i32, z: i32) -> Vec<i32> {
        let mut heights = vec![i32::MIN / 2; 256];
        // An Earth column's surface is known to the block, from the tiles.
        if let Some(earth) = self.wg.generator.earth_generator() {
            if let Some(tops) = earth.chunk_tops_blocking(x, z)
                && tops.len() == 256
            {
                for (h, top) in heights.iter_mut().zip(tops) {
                    *h = top.saturating_add(1);
                }
            }
            return heights;
        }
        let mut sample = [[0i32; 2]; 2];
        for (qz, row) in sample.iter_mut().enumerate() {
            for (qx, cell) in row.iter_mut().enumerate() {
                let (bx, bz) = (x * 16 + qx as i32 * 8 + 4, z * 16 + qz as i32 * 8 + 4);
                *cell = self
                    .wg
                    .generator
                    .surface_y(bx, bz, 320)
                    .map_or(i32::MIN / 2, |y| y + 1);
            }
        }
        for (i, h) in heights.iter_mut().enumerate() {
            let (bx, bz) = (i & 15, i >> 4);
            *h = sample[bz / 8][bx / 8];
        }
        heights
    }

    /// Saves the `entities` of column (`x`, `z`) in cubes `cubes` (those
    /// leaving a window that slides): each of those cubes' records takes the
    /// entities of the list that are in it, and loses the ones it had. Other
    /// cubes are untouched, unlike [`Self::save_entities`], whose list stands
    /// for the whole window.
    pub fn save_leaving_entities(
        &self,
        x: i32,
        z: i32,
        cubes: std::ops::RangeInclusive<i32>,
        entities: Vec<Tag>,
    ) {
        let mut groups = split_by_cube(entities);
        for cy in cubes {
            let here = groups.remove(&cy).unwrap_or_default();
            let pos = SectionPos::new(x, cy, z);
            let known = self
                .with_entities
                .lock()
                .unwrap()
                .contains(&self.canon(pos));
            if here.is_empty() && !known {
                continue;
            }
            self.save_cube_entities(pos, here);
        }
        // An entity that strayed outside the cubes it was listed for keeps
        // its own cube's record.
        for (cy, here) in groups {
            self.add_cube_entities(SectionPos::new(x, cy, z), here);
        }
    }

    /// Saves column (x, z)'s `entities` (vanilla entity NBT) into the records
    /// of their cubes, by `Pos[1]`. The list stands for the column's cubes in
    /// the window: those cubes lose entities not in it, and cubes outside the
    /// window (that the list reaches only with an entity that strayed there)
    /// keep what they had. Call it before the window moves.
    pub fn save_entities(&self, x: i32, z: i32, entities: Vec<Tag>) {
        let window = self.window();
        let mut groups = split_by_cube(entities);
        let base = window.min_y() >> 4;
        let inside = base..base + window.sections() as i32;
        let cubes: Vec<i32> = inside
            .clone()
            .chain(groups.keys().copied().filter(|cy| !inside.contains(cy)))
            .collect();
        for cy in cubes {
            let here = groups.remove(&cy).unwrap_or_default();
            let pos = SectionPos::new(x, cy, z);
            let known = self
                .with_entities
                .lock()
                .unwrap()
                .contains(&self.canon(pos));
            if here.is_empty() && !known {
                continue;
            }
            self.save_cube_entities(pos, here);
        }
    }

    /// Replaces the entities saved in cube `pos` with `entities` (those
    /// whose position is in it): the record's blocks stay. A cube with no
    /// record gets one of its generated blocks (air inside vanilla's range).
    pub fn save_cube_entities(&self, pos: SectionPos, entities: Vec<Tag>) {
        let ctx = self.codec();
        let _edit = self.edit.lock().unwrap();
        let mut root = match self.read(pos) {
            Some(root) => root,
            None if entities.is_empty() => {
                self.note_entities(pos, false);
                return;
            }
            // The generator's cube cannot be trusted once it was cancelled:
            // the entities wait in the world, which is closing.
            None => match self.blank_record(pos, &ctx) {
                Some(root) => root,
                None => return,
            },
        };
        self.note_entities(pos, !entities.is_empty());
        if record_entities(&root) == entities {
            return;
        }
        set_entities(&mut root, entities);
        self.write_later(pos, root);
    }

    /// Adds `entities` to the ones saved in cube `pos` (entities a column of
    /// an older save kept in its entity file).
    fn add_cube_entities(&self, pos: SectionPos, entities: Vec<Tag>) {
        let _edit = self.edit.lock().unwrap();
        let ctx = self.codec();
        let Some(mut root) = self.read(pos).or_else(|| self.blank_record(pos, &ctx)) else {
            return;
        };
        let mut all = record_entities(&root);
        all.extend(entities);
        self.note_entities(pos, !all.is_empty());
        set_entities(&mut root, all);
        self.write_later(pos, root);
    }

    /// A record of cube `pos` as the generator makes it; `None` when an Earth
    /// generator was cancelled, whose cube is not terrain.
    fn blank_record(&self, pos: SectionPos, ctx: &Codec) -> Option<NamedTag> {
        let section = if self.is_vanilla(pos.y) {
            Arc::new(Section::default())
        } else {
            let section = self.terrain_section(pos).0;
            if self.generation_cancelled() {
                return None;
            }
            section
        };
        let mut one = Chunk::with_layout(pos.x, pos.z, ColumnLayout::window(pos.y * 16, 16));
        one.sections[0] = section;
        Some(ctx.encode(&one, 0, false, &[]))
    }

    /// Moves the entities a column of an older save kept in its entity file
    /// into its cubes (the caller empties the file).
    pub fn adopt_legacy_entities(&self, x: i32, z: i32, entities: Vec<Tag>) {
        for (cy, here) in split_by_cube(entities) {
            self.add_cube_entities(SectionPos::new(x, cy, z), here);
        }
    }

    /// Saves the cubes of `chunks` (window columns) that changed since they
    /// were loaded, generated or last saved, or that hold block entities.
    /// Entities are saved apart (`save_entities`).
    pub fn save_columns(
        &self,
        chunks: &[Arc<Chunk>],
        registry: &'static BlockRegistry,
        biomes: &Biomes,
        tables: Option<&SaveTables>,
        wait: bool,
    ) -> usize {
        let ctx = Codec {
            registry,
            biomes,
            tables,
        };
        let mut written = 0;
        for chunk in chunks {
            let base = chunk.min_y() >> 4;
            for s in 0..chunk.sections.len() {
                if self.save_cube_in(chunk, base + s as i32, &ctx) {
                    written += 1;
                }
            }
        }
        if wait {
            self.flush();
        }
        written
    }

    /// Saves cube `cy` of `chunk` (a column holding it) when its blocks or
    /// ticks changed since it was loaded, generated or last saved, or when
    /// it holds block entities; whether it did. The record's entities stay.
    /// For a window moving in place: the cubes leaving a loaded column go
    /// through here (and `save_cube_entities` with their entities).
    pub fn save_cube(&self, chunk: &Chunk, cy: i32) -> bool {
        self.save_cube_in(chunk, cy, &self.codec())
    }

    fn save_cube_in(&self, chunk: &Chunk, cy: i32, ctx: &Codec) -> bool {
        let s = (cy - (chunk.min_y() >> 4)) as usize;
        let Some(section) = chunk.sections.get(s) else {
            return false;
        };
        let pos = SectionPos::new(chunk.x, cy, chunk.z);
        let low = cy * 16;
        let has_block_entities = chunk
            .block_entities
            .iter()
            .any(|(p, _)| p.1 >= low && p.1 < low + 16);
        let (block_ticks, fluid_ticks) = cube_ticks(chunk, cy);
        let hash = cube_hash(section, &block_ticks, &fluid_ticks);
        let changed = self.clean.lock().unwrap().get(&self.canon(pos)) != Some(&hash);
        if !changed && !has_block_entities {
            return false;
        }
        let marker = self.is_marker(cy);
        let _edit = self.edit.lock().unwrap();
        let known = self
            .with_entities
            .lock()
            .unwrap()
            .contains(&self.canon(pos));
        let old = (marker || known).then(|| self.read(pos)).flatten();
        let entities = old.as_ref().map(record_entities).unwrap_or_default();
        let mut root = ctx.encode(chunk, s, marker, &entities);
        if marker
            && let Some(old) = &old
            && let Some(surface) = old.tag.get(SURFACE_KEY).cloned()
            && let Tag::Compound(map) = &mut root.tag
        {
            map.insert(SURFACE_KEY.into(), surface);
        }
        self.write_later(pos, root);
        self.clean.lock().unwrap().insert(self.canon(pos), hash);
        true
    }
}

impl Drop for CubicLevel {
    fn drop(&mut self) {
        self.cancel_generation();
        self.send.lock().unwrap().take();
        LIVE_LEVELS.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

static LIVE_LEVELS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Cubic levels alive in the process (`horizon-ctl status`): 0 at the title once every world was
/// left. Each holds its generator (an Earth one's stores), far cache, ring and writer threads.
pub fn live_levels() -> usize {
    LIVE_LEVELS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The block Y to stand at over an Earth column whose ground is at `surface`
/// with the sea at `sea`: on the ground, or on the water over it.
fn spawn_height(surface: i32, sea: i32) -> i32 {
    surface.saturating_add(1).max(sea)
}

/// The Earth settings that decide what a level's terrain looks like, as the
/// far terrain cache's key: the tile server and the download switch do not
/// (the same place gives the same land whoever serves the tiles).
fn earth_terrain_text(settings: &horizon_world::cubic::earth::EarthSettings) -> String {
    let mut terrain = settings.clone();
    terrain.tile_url.clear();
    terrain.allow_downloads = false;
    terrain.terrain_key()
}

/// The writer thread: cubes to disk in the order they were queued, until
/// the level is gone and its queue empty.
fn write_cubes(io: &CubeIo, receive: Receiver<(SectionPos, Arc<Record>)>) {
    // While idle, the store's uniform cubes (kept in memory and written in
    // batches) are written too, so a crash loses at most a second of them.
    loop {
        match receive.recv_timeout(std::time::Duration::from_secs(1)) {
            Ok((pos, tag)) => io.write_now(pos, &tag),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                if let Err(e) = io.store.flush_uniform() {
                    log::warn!("Horizon: uniform cubes not saved: {e}");
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    if let Err(e) = io.store.sync() {
        log::warn!("Horizon: cubes not synced: {e}");
    }
}

/// What a cube record is encoded and decoded with.
struct Codec<'a> {
    registry: &'a BlockRegistry,
    biomes: &'a Biomes,
    tables: Option<&'a SaveTables>,
}

impl Codec<'_> {
    /// Section `s` of `chunk` as a cube record: a vanilla chunk record with
    /// that one section (`Y` an int past a byte), its block entities, and
    /// with `column` the column's structure starts and references.
    fn encode(&self, chunk: &Chunk, s: usize, column: bool, entities: &[Tag]) -> NamedTag {
        let cy = (chunk.min_y() >> 4) + s as i32;
        let low = cy * 16;
        let mut one = Chunk::with_layout(chunk.x, chunk.z, ColumnLayout::window(low, 16));
        one.sections[0] = chunk.sections[s].clone();
        let inside = |y: i32| y >= low && y < low + 16;
        one.block_entities = chunk
            .block_entities
            .iter()
            .filter(|(p, _)| inside(p.1))
            .cloned()
            .collect();
        one.block_names = chunk
            .block_names
            .iter()
            .filter(|(p, _)| inside(p.1))
            .cloned()
            .collect();
        if column {
            one.structure_refs = chunk.structure_refs.clone();
            one.structure_starts = chunk.structure_starts.clone();
        }
        let (block_ticks, fluid_ticks) = cube_ticks(chunk, cy);
        if !block_ticks.is_empty() || !fluid_ticks.is_empty() {
            one.saved = Some(Arc::new(ChunkExtras {
                block_ticks,
                fluid_ticks,
                ..ChunkExtras::default()
            }));
        }
        // Light is made again when a cube loads.
        one.lit = false;
        let shape = LevelShape::cubic_window(LevelShape::OVERWORLD, low, 16);
        let mut root = encode_with(&one, self.registry, self.biomes, self.tables, shape);
        set_entities(&mut root, entities.to_vec());
        root
    }

    /// A cube record of cube Y `cy` as a one-section column.
    fn decode(&self, root: &NamedTag, cy: i32) -> Option<Chunk> {
        decode_with(
            root,
            self.registry,
            self.biomes,
            self.tables,
            ColumnLayout::window(cy * 16, 16),
        )
    }
}

/// A hash of the settings text a level generates with (the far terrain cache
/// is keyed by it).
fn settings_hash(text: &str) -> u64 {
    text.bytes().fold(0xCBF2_9CE4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01B3)
    })
}

/// The vanilla surface heights a marker cube keeps (256, `z << 4 | x`).
fn surface_heights(root: &NamedTag) -> Option<Vec<i32>> {
    match root.tag.get(SURFACE_KEY)? {
        Tag::IntArray(v) if v.len() == 256 => Some(v.clone()),
        _ => None,
    }
}

/// The columns whose sky is cut off above `window`: a block of the
/// generated surface (`surface`, one above the highest block) is above the
/// window's top. Below vanilla's range every column is covered.
fn sky_covered(surface: Option<&[i32]>, window: ColumnLayout) -> Option<Arc<[u64; 4]>> {
    let top = window.max_y();
    let mut bits = [0u64; 4];
    let mut any = false;
    for i in 0..256 {
        let covered = match surface {
            Some(heights) => heights[i] > top,
            None => top <= VANILLA_CUBES.start() * 16,
        };
        if covered {
            bits[i / 64] |= 1 << (i % 64);
            any = true;
        }
    }
    any.then(|| Arc::new(bits))
}

/// The entities a cube record holds.
fn record_entities(root: &NamedTag) -> Vec<Tag> {
    match root.tag.get(ENTITIES_KEY) {
        Some(Tag::List(list)) => list.clone(),
        _ => Vec::new(),
    }
}

/// The block entities a cube record saved, as saved.
fn record_block_entities(root: &NamedTag) -> Vec<Tag> {
    match root.tag.get("block_entities") {
        Some(Tag::List(list)) => list.clone(),
        _ => Vec::new(),
    }
}

/// A saved block entity's position.
fn block_entity_pos(tag: &Tag) -> Option<(i64, i64, i64)> {
    let int = |k: &str| match tag.get(k) {
        Some(Tag::Int(v)) => Some(i64::from(*v)),
        Some(Tag::Long(v)) => Some(*v),
        Some(Tag::Short(v)) => Some(i64::from(*v)),
        Some(Tag::Byte(v)) => Some(i64::from(*v)),
        _ => None,
    };
    Some((int("x")?, int("y")?, int("z")?))
}

/// A block entity a structure placed at `p`, as a record saves it.
fn placed_block_entity(p: [i32; 3], nbt: &horizon_core::nbt::Compound) -> Tag {
    let mut map = nbt.clone();
    map.insert("x".into(), Tag::Int(p[0]));
    map.insert("y".into(), Tag::Int(p[1]));
    map.insert("z".into(), Tag::Int(p[2]));
    Tag::Compound(map)
}

/// The block an entity's `Pos` is in.
fn entity_block(entity: &horizon_core::nbt::Compound) -> Option<[i32; 3]> {
    let Some(Tag::List(pos)) = entity.get(&"Pos".into()) else {
        return None;
    };
    let mut out = [0; 3];
    for (o, v) in out.iter_mut().zip(pos) {
        let f = match v {
            Tag::Double(bits) => f64::from_bits(*bits),
            Tag::Float(bits) => f64::from(f32::from_bits(*bits)),
            _ => return None,
        };
        if !f.is_finite() {
            return None;
        }
        *o = f.floor() as i32;
    }
    (pos.len() == 3).then_some(out)
}

/// Puts `entities` in a cube record, or takes the key out for none.
fn set_entities(root: &mut NamedTag, entities: Vec<Tag>) {
    if let Tag::Compound(map) = &mut root.tag {
        if entities.is_empty() {
            map.remove(&ENTITIES_KEY.into());
        } else {
            map.insert(ENTITIES_KEY.into(), Tag::List(entities));
        }
    }
}

/// The cube Y of the cube an entity is in; one without a position is
/// dropped (it could not be placed).
fn entity_cube(entity: &Tag) -> Option<i32> {
    let y = entity_y(entity)?;
    if !y.is_finite() {
        return None;
    }
    let cube = (y.floor() as i64).div_euclid(16);
    Some(cube.clamp(i64::from(MIN_CUBE_Y), i64::from(MAX_CUBE_Y)) as i32)
}

/// A column's entities by the cube Y they are in.
pub(crate) fn split_by_cube(entities: Vec<Tag>) -> BTreeMap<i32, Vec<Tag>> {
    let mut cubes: BTreeMap<i32, Vec<Tag>> = BTreeMap::new();
    for entity in entities {
        match entity_cube(&entity) {
            Some(cy) => cubes.entry(cy).or_default().push(entity),
            None => log::warn!("Horizon: an entity without a position was not saved"),
        }
    }
    cubes
}

/// The ticks of `chunk` at positions in cube `cy`: block, fluid.
fn cube_ticks(chunk: &Chunk, cy: i32) -> (Vec<SavedTick>, Vec<SavedTick>) {
    let Some(saved) = chunk.saved.as_deref() else {
        return (Vec::new(), Vec::new());
    };
    let here = |ticks: &[SavedTick]| {
        ticks
            .iter()
            .filter(|t| t.pos.y >> 4 == cy)
            .copied()
            .collect::<Vec<_>>()
    };
    (here(&saved.block_ticks), here(&saved.fluid_ticks))
}

/// Whether a cube record is one block state and one biome throughout with
/// nothing else in it: what the store keeps in its uniform sidecar.
pub(crate) fn is_uniform_record(root: &NamedTag) -> bool {
    let empty = |key: &str| match root.tag.get(key) {
        None => true,
        Some(Tag::List(list)) => list.is_empty(),
        _ => false,
    };
    if !empty("block_entities")
        || !empty("block_ticks")
        || !empty("fluid_ticks")
        || root.tag.get(ENTITIES_KEY).is_some()
        || root.tag.get(SURFACE_KEY).is_some()
    {
        return false;
    }
    let structures_empty = match root.tag.get("structures") {
        None => true,
        Some(s) => ["References", "starts"].iter().all(|k| match s.get(k) {
            None => true,
            Some(Tag::Compound(c)) => c.is_empty(),
            _ => false,
        }),
    };
    let one_state = |container: Option<&Tag>| match container {
        Some(c) => {
            c.get("data").is_none()
                && matches!(c.get("palette"), Some(Tag::List(p)) if p.len() == 1)
        }
        None => false,
    };
    let Some(Tag::List(sections)) = root.tag.get("sections") else {
        return false;
    };
    let [section] = &sections[..] else {
        return false;
    };
    structures_empty
        && matches!(section, Tag::Compound(c) if c.keys().all(|k| {
            matches!(k.to_string_lossy().as_str(), "Y" | "block_states" | "biomes")
        }))
        && one_state(section.get("block_states"))
        && one_state(section.get("biomes"))
}

/// An entity tag's Y (`Pos[1]`).
fn entity_y(entity: &Tag) -> Option<f64> {
    match entity.get("Pos")? {
        Tag::List(pos) => match pos.get(1)? {
            Tag::Double(bits) => Some(f64::from_bits(*bits)),
            Tag::Float(bits) => Some(f64::from(f32::from_bits(*bits))),
            _ => None,
        },
        _ => None,
    }
}

/// A hash of a cube's block states and the ticks saved in it.
fn cube_hash(section: &Section, block_ticks: &[SavedTick], fluid_ticks: &[SavedTick]) -> u64 {
    let mut hash = blocks_hash(section);
    let mut mix = |v: u64| hash = (hash ^ v).wrapping_mul(0x0100_0000_01B3);
    for (n, ticks) in [block_ticks, fluid_ticks].into_iter().enumerate() {
        mix(0x51 + n as u64);
        for t in ticks {
            mix(u64::from(t.kind.0));
            mix(t.pos.x as u32 as u64);
            mix(t.pos.y as u32 as u64);
            mix(t.pos.z as u32 as u64);
            mix(t.delay as u32 as u64);
            mix(t.priority as i32 as u32 as u64);
        }
    }
    hash
}

/// A hash of a section's block states.
fn blocks_hash(section: &Section) -> u64 {
    if let Some(v) = section.blocks.uniform() {
        return 0x9E37_79B9_7F4A_7C15 ^ u64::from(v);
    }
    let mut values = [0u32; 4096];
    section.unpack(&mut values);
    let mut hash = 0xCBF2_9CE4_8422_2325u64;
    for v in values {
        hash = (hash ^ u64::from(v)).wrapping_mul(0x0100_0000_01B3);
    }
    hash
}

/// The vanilla generator (with its saves) inside a cubic level's window.
pub struct CubicTerrain<G> {
    pub inner: Arc<Persistent<G>>,
    pub level: Arc<CubicLevel>,
    /// The window of the shard this terrain loads columns into.
    pub window: ShardWindow,
}

impl<G: ChunkGenerator> CubicTerrain<G> {
    fn window(&self) -> ColumnLayout {
        *self.window.lock().unwrap()
    }

    fn codec(&self) -> Codec<'_> {
        let tables = self
            .inner
            .save
            .tables
            .get_or_init(|| Arc::new(SaveTables::new(&self.inner.registry)));
        self.level.set_tables(tables.clone());
        Codec {
            registry: self.inner.registry.registry,
            biomes: &self.inner.biomes,
            tables: Some(tables.as_ref()),
        }
    }

    /// A vanilla-range column (the proto's, or its blocks) as the window's.
    fn window_of(&self, vanilla: &Chunk) -> Chunk {
        let window = self.window();
        let mut chunk = Chunk::with_layout(vanilla.x, vanilla.z, window);
        let base = window.min_y() >> 4;
        for s in 0..window.sections() {
            let cy = base + s as i32;
            if self.level.is_vanilla(cy) {
                if let Some(i) = vanilla.section_index(cy * 16) {
                    chunk.sections[s] = vanilla.sections[i].clone();
                }
            } else {
                chunk.sections[s] = self
                    .level
                    .terrain(SectionPos::new(vanilla.x, cy, vanilla.z));
            }
        }
        chunk
    }
}

impl<G: ChunkGenerator> ChunkGenerator for CubicTerrain<G> {
    type Worker = G::Worker;
    fn worker(&self) -> G::Worker {
        self.inner.worker()
    }
    /// The vanilla generator's far terrain (a Hybrid world's band of the cubic
    /// far terrain, `cubic_lod`).
    fn lod_sampler(self: Arc<Self>) -> Box<dyn crate::streaming::LodSampler> {
        ChunkGenerator::lod_sampler(self.inner.clone())
    }
    fn lod_surface(&self, worker: &mut G::Worker, x: i32, z: i32) -> Option<crate::lod::Surface> {
        self.inner.lod_surface(worker, x, z)
    }
    fn spread_loads(&self) -> bool {
        true
    }
    fn load(&self, x: i32, z: i32) -> Option<Chunk> {
        let window = self.window();
        // A window that doesn't reach vanilla's range needs no vanilla
        // column: its cubes are saved ones and the generator's.
        let base = window.min_y() >> 4;
        let reaches_vanilla = VANILLA_CUBES.clone().any(|cy| {
            self.level.is_vanilla(cy) && (base..base + window.sections() as i32).contains(&cy)
        });
        if reaches_vanilla && !self.level.has_vanilla(x, z) {
            return None;
        }
        // Entities a column of an older save kept in its entity file move
        // into their cubes first.
        let legacy = self.inner.save.load_entities(x, z);
        if !legacy.is_empty() {
            self.level.adopt_legacy_entities(x, z, legacy);
            self.inner.save.clear_entity_file(x, z);
        }
        Some(self.level.assemble(x, z, window, &self.codec()))
    }
    fn prepare_loaded(&self, worker: &mut G::Worker, chunk: &Chunk) {
        self.inner.prepare_loaded(worker, chunk);
    }
    fn idle(&self, worker: &mut G::Worker) {
        self.inner.idle(worker);
    }
    fn all_idle(&self) {
        self.inner.all_idle();
    }
    fn proto(&self, worker: &mut G::Worker, x: i32, z: i32) -> Proto {
        self.inner.proto(worker, x, z)
    }
    fn decorates(&self) -> bool {
        self.inner.decorates()
    }
    fn decorate(&self, worker: &mut G::Worker, region: &mut [Proto; 9]) {
        self.inner.decorate(worker, region);
    }
    fn finish(&self, proto: Proto) -> Chunk {
        let vanilla = self.inner.finish(proto);
        self.level
            .finish_vanilla(vanilla, self.window(), &self.codec())
    }
    fn is_decorated(&self, proto: &Proto) -> bool {
        self.inner.is_decorated(proto)
    }
    fn light_view(&self, proto: &Proto) -> Option<Chunk> {
        let vanilla = self.inner.light_view(proto)?;
        Some(self.window_of(&vanilla))
    }
    fn non_air_sections(&self, proto: &Proto) -> Option<crate::section_mask::SectionMask> {
        let view = self.light_view(proto)?;
        let mut mask = crate::section_mask::SectionMask::default();
        for (s, section) in view.sections.iter().enumerate() {
            if !section.is_uniform(0) {
                mask.insert(s);
            }
        }
        Some(mask)
    }
    fn cache_census(&self) -> Vec<(&'static str, usize, Option<usize>)> {
        self.inner.cache_census()
    }
    fn proto_heap_bytes(&self, proto: &Proto) -> ([usize; 6], [usize; 16]) {
        self.inner.proto_heap_bytes(proto)
    }
    fn save_protos(&self, protos: &[&Proto]) {
        self.inner.save_protos(protos);
    }
    fn save_finished(&self, chunk: Chunk) {
        self.inner.save_finished(chunk);
    }
}

/// The file in a world's folder that makes its Overworld cubic, with the
/// window the Overworld's chunks held when it was last saved.
const WORLD_FILE: &str = "horizon_cubic.json";

/// Whether the world in `world_root` is cubic (its Overworld).
pub fn is_cubic_world(world_root: &Path) -> bool {
    world_root.join(WORLD_FILE).is_file()
}

/// Makes the world in `world_root` cubic, its Overworld opening on its
/// first window. Done once, when the world is created.
pub fn mark_cubic_world(world_root: &Path) -> std::io::Result<()> {
    save_window(
        world_root,
        FIRST_WINDOW_MIN_Y,
        window_cubes(i32::from(DEFAULT_VERTICAL)) * 16,
    )
}

/// The bottom and height (blocks) of the window a cubic world's Overworld
/// last held. A save from before windows had a height of their own has 512.
pub fn saved_window(world_root: &Path) -> Option<(i32, i32)> {
    let text = std::fs::read_to_string(world_root.join(WORLD_FILE)).ok()?;
    let json: serde_json::Value = serde_json::from_str(&text).ok()?;
    let min_y = json["window_min_y"].as_i64()? as i32;
    let height = json["window_height"]
        .as_i64()
        .map_or(512, |h| h as i32)
        .max(16);
    Some((min_y, height))
}

/// The window an Earth world opens with when it has none saved: the default
/// height of a window, around the cube the player stands in. That is the
/// saved player's cube when there is one, else the spawn's: world block
/// (0, 0)'s surface (or the sea over a sunken origin, `spawn_height`), read
/// from the tiles the way the spawn is (`CubicLevel::earth_spawn_origin`), so
/// the first window holds the ground wherever on the globe the world is.
/// `None` for the other types, and for an Earth world whose origin tile is
/// not available: it opens on the default window and the spawn says why.
pub fn earth_first_window(world_root: &Path) -> Option<(i32, i32)> {
    use horizon_world::cubic::earth::EarthSettings;
    let (kind, json) = crate::cubic_settings::load_world_generation(world_root)?;
    if kind != crate::cubic_settings::CubicKind::Earth {
        return None;
    }
    let saved = crate::save::Level::read(world_root)
        .filter(|level| level.dimension == "minecraft:overworld")
        .and_then(|level| level.position);
    let settings = EarthSettings::from_json(&json).ok()?;
    let tiles = crate::earth_net::open(&settings, &crate::earth_net::cache_root());
    earth_window(
        &settings,
        tiles.store.clone(),
        saved.map(|p| p[1].floor() as i32),
    )
}

/// [`earth_first_window`] over `store`: the window around `feet` when the
/// player is known to be there, else around the spawn at the world's origin place.
fn earth_window(
    settings: &horizon_world::cubic::earth::EarthSettings,
    store: Arc<horizon_earth::TileStore>,
    feet: Option<i32>,
) -> Option<(i32, i32)> {
    let feet = match feet {
        Some(y) => y,
        None => {
            let field = settings.elevation_field(store).ok()?;
            let zoom = field.zoom_for(settings.metres_per_block);
            let (x, z) = settings.origin_block().ok()?;
            let surface = field.surface_y_blocking(x, z, zoom).ok()??;
            spawn_height(surface, settings.sea_level_y)
        }
    };
    let window = window_of_cubes(
        LevelShape::OVERWORLD,
        wanted_cubes(feet >> 4, DEFAULT_VERTICAL),
    );
    Some((window.min_y, window.height))
}

/// Records the bottom and height (blocks) of the window a cubic world's
/// Overworld holds. The world type Create World chose stays (`cubic_settings`).
pub fn save_window(world_root: &Path, min_y: i32, height: i32) -> std::io::Result<()> {
    let mut json = serde_json::json!({
        "cubic": true,
        "window_min_y": min_y,
        "window_height": height,
    });
    if let Some(kind) = crate::cubic_settings::stored_type(world_root) {
        json["type"] = kind.into();
    }
    let temporary = world_root.join(format!("{WORLD_FILE}.tmp"));
    std::fs::write(&temporary, json.to_string())?;
    std::fs::rename(temporary, world_root.join(WORLD_FILE))
}

/// `shapes` with a cubic world's Overworld as its saved window (a flat or
/// debug world's never is).
pub fn cubic_shapes(
    world_root: &Path,
    mut shapes: crate::chunk::LevelShapes,
) -> crate::chunk::LevelShapes {
    use crate::save::{WorldGen, WorldPreset};
    if !is_cubic_world(world_root)
        || WorldGen::read(world_root)
            .is_some_and(|w| matches!(w.preset, WorldPreset::Flat | WorldPreset::Debug))
    {
        return shapes;
    }
    let (min_y, height) = saved_window(world_root)
        .or_else(|| earth_first_window(world_root))
        .unwrap_or((
            FIRST_WINDOW_MIN_Y,
            window_cubes(i32::from(DEFAULT_VERTICAL)) * 16,
        ));
    shapes.overworld = LevelShape::cubic_window(shapes.overworld, min_y, height);
    shapes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_window_is_two_v_plus_three_cubes_around_the_player() {
        assert_eq!(window_cubes(8), 19);
        assert_eq!(wanted_cubes(4, 8), (-5, 13));
        let level = LevelShape::OVERWORLD;
        let window = window_of_cubes(level, wanted_cubes(4, 8));
        assert!(window.cubic);
        assert_eq!((window.min_y, window.height), (-80, 304));
        assert_eq!(window_cube_range(window), (-5, 13));
        // A far window keeps its exact cubes.
        let far = window_of_cubes(level, wanted_cubes(62_000, 32));
        assert_eq!(window_cube_range(far), (61_967, 62_033));
        // The vertical distance is kept to what the setting allows.
        assert_eq!(wanted_cubes(0, 0), wanted_cubes(0, 2));
        assert_eq!(wanted_cubes(0, 200), wanted_cubes(0, 32));
    }

    #[test]
    fn a_window_recentres_two_cubes_from_the_middle_or_when_v_changes() {
        let window = window_of_cubes(LevelShape::OVERWORLD, wanted_cubes(10, 8));
        assert!(!needs_new_window(window, wanted_cubes(10, 8)));
        assert!(!needs_new_window(window, wanted_cubes(11, 8)));
        assert!(!needs_new_window(window, wanted_cubes(9, 8)));
        assert!(needs_new_window(window, wanted_cubes(12, 8)));
        assert!(needs_new_window(window, wanted_cubes(8, 8)));
        assert!(needs_new_window(window, wanted_cubes(10, 9)), "V changed");
        assert!(!needs_new_window(
            LevelShape::OVERWORLD,
            wanted_cubes(10, 8)
        ));
    }

    #[test]
    fn several_players_share_the_union_of_their_ranges_up_to_99_cubes() {
        assert_eq!(union_cubes([]), None);
        assert_eq!(
            union_cubes([wanted_cubes(0, 8), wanted_cubes(5, 8)]),
            Some((-9, 14))
        );
        // Far apart: capped at 99 cubes around the middle of the union.
        let (lo, hi) = union_cubes([wanted_cubes(0, 8), wanted_cubes(500, 8)]).unwrap();
        assert_eq!(hi - lo + 1, MAX_WINDOW_CUBES);
        assert!(lo < 250 && hi > 250);
        // Kept in the cubic range.
        let (lo, hi) = union_cubes([wanted_cubes(horizon_world::cubic::MAX_CUBE_Y, 8)]).unwrap();
        assert_eq!(hi, horizon_world::cubic::MAX_CUBE_Y);
        assert_eq!(lo, hi - 18);
    }

    #[test]
    fn a_slide_moves_each_end_by_the_ring_at_most() {
        assert_eq!(next_window((0, 18), (1, 19)), (1, 19));
        assert_eq!(next_window((0, 18), (2, 20)), (2, 20));
        assert_eq!(next_window((0, 18), (5, 23)), (2, 20), "two layers a step");
        assert_eq!(next_window((0, 18), (-5, 13)), (-2, 16));
        // The window growing: its ends move apart by the ring.
        assert_eq!(next_window((0, 18), (-10, 28)), (-2, 20));
        // No overlap: a jump.
        assert_eq!(next_window((0, 18), (100, 118)), (100, 118));
    }

    #[test]
    fn a_slide_enters_and_leaves_whole_layers() {
        let runs = |ranges: Vec<std::ops::RangeInclusive<i32>>| -> Vec<(i32, i32)> {
            ranges.iter().map(|r| (*r.start(), *r.end())).collect()
        };
        assert_eq!(entering_cubes((0, 18), (2, 20)), [19, 20]);
        assert_eq!(runs(leaving_ranges((0, 18), (2, 20))), [(0, 1)]);
        assert_eq!(entering_cubes((0, 18), (-2, 16)), [-2, -1]);
        assert_eq!(runs(leaving_ranges((0, 18), (-2, 16))), [(17, 18)]);
        // Growing keeps everything; shrinking leaves both ends.
        assert_eq!(entering_cubes((0, 18), (-2, 20)), [-2, -1, 19, 20]);
        assert!(leaving_ranges((0, 18), (-2, 20)).is_empty());
        assert_eq!(runs(leaving_ranges((0, 18), (3, 15))), [(0, 2), (16, 18)]);
        // A jump: the whole old window leaves once, the whole new one enters.
        assert_eq!(runs(leaving_ranges((0, 18), (100, 118))), [(0, 18)]);
        assert_eq!(runs(leaving_ranges((0, 18), (-100, -82))), [(0, 18)]);
        assert_eq!(entering_cubes((0, 18), (100, 118)).len(), 19);
    }

    #[test]
    fn sky_is_covered_under_the_surface_only() {
        let window = ColumnLayout::window(-192, 512);
        let mut heights = vec![64; 256];
        heights[5] = 400;
        let covered = sky_covered(Some(&heights), window).unwrap();
        assert_eq!(covered[0], 1 << 5);
        assert!(sky_covered(Some(&heights), ColumnLayout::window(512, 512)).is_none());
        // Deep below vanilla's range every column is covered, known or not.
        let deep = sky_covered(None, ColumnLayout::window(-10_000, 512)).unwrap();
        assert_eq!(*deep, [u64::MAX; 4]);
        assert!(sky_covered(None, ColumnLayout::window(10_000, 512)).is_none());
    }

    #[test]
    fn entity_heights_read_from_pos() {
        let entity = Tag::compound([(
            "Pos",
            Tag::List(vec![
                Tag::Double(1.5f64.to_bits()),
                Tag::Double(70.25f64.to_bits()),
                Tag::Double(0.0f64.to_bits()),
            ]),
        )]);
        assert_eq!(entity_y(&entity), Some(70.25));
        assert_eq!(entity_y(&Tag::compound([("id", Tag::Int(1))])), None);
    }

    #[test]
    fn a_world_is_cubic_by_its_file() {
        let dir = std::env::temp_dir().join(format!("horizon-cubic-world-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        assert!(!is_cubic_world(&dir));
        mark_cubic_world(&dir).unwrap();
        assert!(is_cubic_world(&dir));
        assert_eq!(saved_window(&dir), Some((FIRST_WINDOW_MIN_Y, 304)));
        save_window(&dir, 4096, 160).unwrap();
        assert_eq!(saved_window(&dir), Some((4096, 160)));
        let shapes = cubic_shapes(&dir, crate::chunk::LevelShapes::VANILLA);
        assert!(shapes.overworld.cubic && !shapes.nether.cubic);
        assert_eq!(
            (shapes.overworld.min_y, shapes.overworld.height),
            (4096, 160)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The game's assets, tables and a scratch level folder, when the test
    /// resources are there (`HORIZON_TEST_RESOURCES`).
    struct Fixture {
        assets: crate::assets::Assets,
        biomes: Arc<Biomes>,
        tables: Arc<SaveTables>,
        dir: std::path::PathBuf,
    }
    impl Fixture {
        fn new(name: &str) -> Option<Self> {
            let root = std::path::PathBuf::from(std::env::var_os("HORIZON_TEST_RESOURCES")?);
            let assets = crate::assets::Assets::load(&root).expect("assets");
            let biomes = Arc::new(
                Biomes::load(&horizon_assets::resource_source::ResourceRoot::directory(
                    root.clone(),
                ))
                .expect("biomes"),
            );
            let tables = Arc::new(SaveTables::new(&assets));
            let dir = std::env::temp_dir().join(format!(
                "horizon-cubic-{name}-{}-{:?}",
                std::process::id(),
                std::thread::current().id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Some(Self {
                assets,
                biomes,
                tables,
                dir,
            })
        }
        fn level(&self) -> Arc<CubicLevel> {
            self.level_of(CubicKind::Hybrid)
        }
        fn level_of(&self, kind: CubicKind) -> Arc<CubicLevel> {
            self.level_with(kind, String::new())
        }
        /// `level_with`, generating with 26.3's generator data (its biomes,
        /// vegetation and structures), loaded once per process.
        fn level_with_data(&self, kind: CubicKind, settings_json: String) -> Arc<CubicLevel> {
            let registry = self.assets.registry;
            let data = self.data();
            let window = LevelShape::cubic_window(LevelShape::OVERWORLD, -192, 512);
            let generation = CubicGeneration {
                kind,
                settings_json,
            };
            let level = CubicLevel::new(
                &self.dir,
                1,
                registry,
                &self.biomes,
                window,
                &generation,
                Some(data),
            )
            .expect("level");
            level.set_tables(self.tables.clone());
            level
        }
        /// 26.3's generator data, loaded once per process.
        fn data(&self) -> &'static Arc<horizon_world::worldgen::generator::GeneratorData> {
            static DATA: std::sync::OnceLock<
                Arc<horizon_world::worldgen::generator::GeneratorData>,
            > = std::sync::OnceLock::new();
            let registry = self.assets.registry;
            DATA.get_or_init(|| {
                let root = std::path::PathBuf::from(
                    std::env::var_os("HORIZON_TEST_RESOURCES").expect("resources"),
                );
                horizon_world::worldgen::generator::GeneratorData::load(
                    &root.join("worldgen"),
                    registry,
                )
                .expect("worldgen data")
            })
        }

        /// A level whose generator takes `settings_json` (a world's
        /// cubicgen.json; empty: the defaults).
        fn level_with(&self, kind: CubicKind, settings_json: String) -> Arc<CubicLevel> {
            let window = LevelShape::cubic_window(LevelShape::OVERWORLD, -192, 512);
            let generation = CubicGeneration {
                kind,
                settings_json,
            };
            let level = CubicLevel::new(
                &self.dir,
                1,
                self.assets.registry,
                &self.biomes,
                window,
                &generation,
                None,
            )
            .expect("level");
            level.set_tables(self.tables.clone());
            level
        }
        /// An Earth level over synthetic tiles (`fetcher`), caching them in a
        /// folder of the fixture's.
        fn earth_level(
            &self,
            settings: &horizon_world::cubic::earth::EarthSettings,
            fetcher: Arc<horizon_earth::testing::MemoryFetcher>,
        ) -> Arc<CubicLevel> {
            self.earth_level_with(settings, fetcher, None, None)
        }
        /// [`Self::earth_level`] reading land cover from `land` and 26.3's
        /// generator data (biomes and vegetation) from `data`.
        fn earth_level_with(
            &self,
            settings: &horizon_world::cubic::earth::EarthSettings,
            fetcher: Arc<horizon_earth::testing::MemoryFetcher>,
            land: Option<Arc<horizon_earth::LandCoverSource>>,
            data: Option<&Arc<horizon_world::worldgen::generator::GeneratorData>>,
        ) -> Arc<CubicLevel> {
            let dir = self.dir.join("tiles");
            let tiles = crate::earth_net::EarthTiles {
                store: Arc::new(horizon_earth::TileStore::new(&dir, fetcher, 64)),
                downloads: true,
                dir,
                land,
                climate: None,
            };
            let generation = CubicGeneration {
                kind: CubicKind::Earth,
                settings_json: settings.to_json_compact(),
            };
            let wg = Generation::with_tiles(
                &generation,
                1,
                self.assets.registry,
                data,
                Some(Arc::new(tiles)),
            )
            .expect("generation");
            let window = LevelShape::cubic_window(LevelShape::OVERWORLD, -192, 512);
            let level = CubicLevel::with_generation(
                &self.dir,
                1,
                self.assets.registry,
                &self.biomes,
                window,
                &generation,
                wg,
            )
            .expect("level");
            level.set_tables(self.tables.clone());
            level
        }
        fn state(&self, name: &str) -> u32 {
            self.assets.registry.default_state(name).unwrap().0
        }
        fn codec(&self) -> Codec<'_> {
            Codec {
                registry: self.assets.registry,
                biomes: &self.biomes,
                tables: Some(&self.tables),
            }
        }
        fn uniform(&self, name: &str) -> Arc<Section> {
            Arc::new(Section {
                blocks: PalettedContainer::new(block_strategy(), self.state(name)),
                biomes: PalettedContainer::new(
                    crate::chunk::BIOME_STRATEGY,
                    u32::from(self.biomes.id("minecraft:plains")),
                ),
                ..Section::default()
            })
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn mob(id: i32, y: f64) -> Tag {
        Tag::compound([
            ("id", Tag::String("minecraft:pig".into())),
            ("Tag", Tag::Int(id)),
            (
                "Pos",
                Tag::List(vec![
                    Tag::Double(0.5f64.to_bits()),
                    Tag::Double(y.to_bits()),
                    Tag::Double(0.5f64.to_bits()),
                ]),
            ),
        ])
    }

    fn tick(kind: u32, x: i32, y: i32, z: i32, delay: i32) -> SavedTick {
        SavedTick {
            kind: horizon_core::ticks::TickTypeId(kind),
            pos: horizon_core::position::BlockPos::new(x, y, z),
            delay,
            priority: horizon_core::ticks::TickPriority::Normal,
        }
    }

    /// A world's level with its save and the other shards' terrain set as a world opens
    /// (`game/world/world_loading.rs`): once the world lets go of its terrain and save, the level
    /// is gone, and its ring and writer threads end; twice, as a join, leave, join, leave would.
    #[test]
    fn a_left_worlds_level_is_dropped_with_its_threads() {
        let Some(f) = Fixture::new("left-level") else {
            eprintln!("no HORIZON_TEST_RESOURCES: skipped");
            return;
        };
        let root = std::path::PathBuf::from(std::env::var_os("HORIZON_TEST_RESOURCES").unwrap());
        let assets = Arc::new(crate::assets::Assets::load(&root).expect("assets"));
        for round in 0..2 {
            let level = f.level();
            let save = Arc::new(crate::save::SaveDir::new(
                f.dir.join(format!("save-{round}")),
                LevelShape::OVERWORLD,
            ));
            let _ = save.cubic.set(level.clone());
            let persistent = Arc::new(crate::save::Persistent {
                inner: Arc::new(()),
                save,
                registry: assets.clone(),
                biomes: f.biomes.clone(),
            });
            level.set_shard_terrain(&persistent, |_terrain| unreachable!("no shard is made"));
            let primary = CubicTerrain {
                inner: persistent,
                level,
                window: shard_window(LevelShape::OVERWORLD),
            };
            let gone = Arc::downgrade(&primary.level);
            let ring = Arc::downgrade(&primary.level.ring.shared);
            let writer = Arc::downgrade(&primary.level.io);
            drop(primary);
            assert!(gone.upgrade().is_none(), "the level outlived its world");
            // Each thread holds its state until it sees the level go.
            let t = std::time::Instant::now();
            while (ring.upgrade().is_some() || writer.upgrade().is_some())
                && t.elapsed() < std::time::Duration::from_secs(10)
            {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            assert!(ring.upgrade().is_none(), "the ring's thread still runs");
            assert!(writer.upgrade().is_none(), "the writer thread still runs");
        }
    }

    #[test]
    fn entities_and_ticks_round_trip_through_a_cube_record() {
        let Some(f) = Fixture::new("record") else {
            return;
        };
        let ctx = f.codec();
        let window = ColumnLayout::window(-192, 512);
        let mut chunk = Chunk::with_layout(3, -2, window);
        chunk.set(3, 70, 4, f.state("minecraft:stone"));
        chunk.saved = Some(Arc::new(ChunkExtras {
            block_ticks: vec![
                tick(0, 3 * 16 + 3, 70, -2 * 16 + 4, 7),
                tick(0, 48, 200, -32, 1),
            ],
            fluid_ticks: vec![tick(2, 50, 71, -30, 3)],
            ..ChunkExtras::default()
        }));
        let entities = vec![mob(1, 70.5), mob(2, 79.9)];
        let s = (4 - (window.min_y() >> 4)) as usize;
        let root = ctx.encode(&chunk, s, false, &entities);
        assert!(!is_uniform_record(&root));
        assert_eq!(record_entities(&root), entities);
        let cube = ctx.decode(&root, 4).expect("decodes");
        let saved = cube.saved.as_deref().expect("extras");
        // Only the ticks in this cube are in its record.
        assert_eq!(saved.block_ticks, [tick(0, 51, 70, -28, 7)]);
        assert_eq!(saved.fluid_ticks, [tick(2, 50, 71, -30, 3)]);
        // Without entities the key is gone.
        let bare = ctx.encode(&chunk, s, false, &[]);
        assert!(bare.tag.get(ENTITIES_KEY).is_none());
    }

    #[test]
    fn only_bare_uniform_cubes_are_uniform_records() {
        let Some(f) = Fixture::new("uniform") else {
            return;
        };
        let ctx = f.codec();
        let window = ColumnLayout::window(-192, 512);
        let mut chunk = Chunk::with_layout(0, 0, window);
        chunk.sections[3] = f.uniform("minecraft:deepslate");
        let root = ctx.encode(&chunk, 3, false, &[]);
        assert!(is_uniform_record(&root));
        // The store takes it and gives the same record back.
        let store = CubeStore::new(&f.dir);
        let pos = SectionPos::new(0, -9, 0);
        let root = {
            let mut one = Chunk::with_layout(0, 0, ColumnLayout::window(-9 * 16, 16));
            one.sections[0] = chunk.sections[3].clone();
            ctx.encode(&one, 0, false, &[])
        };
        store.write_uniform(pos, &root).expect("fits the sidecar");
        assert_eq!(store.read(pos).unwrap(), Some(root.clone()));
        // Entities, ticks or a block entity make it a full record.
        assert!(!is_uniform_record(&ctx.encode(
            &chunk,
            3,
            false,
            &[mob(1, -140.0)]
        )));
        let mut ticking = chunk.clone();
        ticking.saved = Some(Arc::new(ChunkExtras {
            fluid_ticks: vec![tick(2, 1, -140, 1, 3)],
            ..ChunkExtras::default()
        }));
        assert!(!is_uniform_record(&ctx.encode(&ticking, 3, false, &[])));
        // A cube of mixed blocks is not uniform.
        chunk.sections[3] = Arc::new(Section::default());
        chunk.set(1, -140, 1, f.state("minecraft:stone"));
        assert!(!is_uniform_record(&ctx.encode(&chunk, 3, false, &[])));
    }

    #[test]
    fn uniform_cubes_take_no_region_sector() {
        let Some(f) = Fixture::new("sectors") else {
            return;
        };
        let level = f.level();
        let window = level.window();
        // Cubes under vanilla's band populate on load (ores rewrite them): flag the populations
        // around the column as run, so the load reads back only the saved records.
        let base = window.min_y() >> 4;
        for x in 3..=4 {
            for z in 4..=5 {
                for y in base - 1..=base + 8 {
                    level.pop.set_flags(SectionPos::new(x, y, z), POPULATED);
                }
            }
        }
        let mut chunk = Chunk::with_layout(4, 5, window);
        for s in 0..8 {
            chunk.sections[s] = f.uniform("minecraft:deepslate");
        }
        chunk.set(1, -100, 1, f.state("minecraft:stone"));
        let written = level.save_columns(
            &[Arc::new(chunk)],
            f.assets.registry,
            &f.biomes,
            Some(&f.tables),
            true,
        );
        assert!(written >= 8);
        let store = &level.io.store;
        let uniform = SectionPos::new(4, base, 5);
        assert!(store.read(uniform).unwrap().is_some());
        assert!(store.uniform_path(uniform).exists());
        let loaded = level.load_cube(uniform).expect("saved");
        assert_eq!(
            loaded.section.blocks.uniform(),
            Some(f.state("minecraft:deepslate"))
        );
        assert!(!loaded.generated);
        // The one cube with a different block took a sector, the rest did not.
        let mixed = SectionPos::new(4, -7, 5);
        assert!(level.load_cube(mixed).is_some());
        assert!(store.region_path(mixed).exists());
        let sidecar = std::fs::metadata(store.uniform_path(uniform))
            .unwrap()
            .len();
        assert!(sidecar < 2048, "{sidecar} bytes");
    }

    #[test]
    fn a_columns_entities_split_into_cubes_and_come_back() {
        let Some(f) = Fixture::new("entities") else {
            return;
        };
        let level = f.level();
        let window = level.window();
        let (x, z) = (1, 2);
        let entities = vec![mob(1, 70.5), mob(2, 75.0), mob(3, -100.0), mob(4, 1000.0)];
        level.save_entities(x, z, entities.clone());
        level.flush();
        let cube = |cy: i32| level.load_cube(SectionPos::new(x, cy, z)).unwrap();
        assert_eq!(cube(4).entities, [mob(1, 70.5), mob(2, 75.0)]);
        assert_eq!(cube(-7).entities, [mob(3, -100.0)]);
        // Outside the window (cube 62): in its record too.
        assert_eq!(cube(62).entities, [mob(4, 1000.0)]);
        // The column of the window has those inside it.
        let column = level.assemble(x, z, window, &f.codec());
        let mut inside = column.entities.clone();
        inside.sort_by_key(|e| entity_y(e).unwrap() as i64);
        assert_eq!(inside, [mob(3, -100.0), mob(1, 70.5), mob(2, 75.0)]);
        // A later save of the column (one entity gone, one moved down a
        // cube) replaces the window's cubes' entities and leaves cube 62.
        level.save_entities(x, z, vec![mob(1, 70.5), mob(2, 60.0)]);
        level.flush();
        assert_eq!(cube(4).entities, [mob(1, 70.5)]);
        assert_eq!(cube(3).entities, [mob(2, 60.0)]);
        assert!(cube(-7).entities.is_empty());
        assert_eq!(cube(62).entities, [mob(4, 1000.0)]);
        // A new level over the same folder reads them.
        drop(level);
        let again = f.level();
        assert_eq!(
            again.load_cube(SectionPos::new(x, 62, z)).unwrap().entities,
            [mob(4, 1000.0)]
        );
        assert_eq!(
            again
                .assemble(x, z, again.window(), &f.codec())
                .entities
                .len(),
            2
        );
    }

    #[test]
    fn block_saves_and_entity_saves_keep_each_others_data() {
        let Some(f) = Fixture::new("merge") else {
            return;
        };
        let level = f.level();
        let (x, z) = (0, 0);
        level.save_entities(x, z, vec![mob(1, 70.5)]);
        // Load the column, change a block and a tick in the entities' cube,
        // and save the column.
        let mut column = level.assemble(x, z, level.window(), &f.codec());
        assert_eq!(column.entities, [mob(1, 70.5)]);
        column.set(2, 70, 2, f.state("minecraft:stone"));
        column.saved = Some(Arc::new(ChunkExtras {
            block_ticks: vec![tick(0, 2, 70, 2, 5)],
            ..ChunkExtras::default()
        }));
        let written = level.save_columns(
            &[Arc::new(column)],
            f.assets.registry,
            &f.biomes,
            Some(&f.tables),
            true,
        );
        assert!(written >= 1);
        let cube = level.load_cube(SectionPos::new(x, 4, z)).unwrap();
        assert_eq!(cube.entities, [mob(1, 70.5)]);
        assert_eq!(cube.block_ticks, [tick(0, 2, 70, 2, 5)]);
        assert_eq!(
            cube.section.get(((70 & 15) << 8) | (2 << 4) | 2),
            f.state("minecraft:stone")
        );
        // An entity save keeps the blocks and ticks.
        level.save_entities(x, z, vec![mob(1, 71.0), mob(2, 72.0)]);
        level.flush();
        let cube = level.load_cube(SectionPos::new(x, 4, z)).unwrap();
        assert_eq!(cube.entities.len(), 2);
        assert_eq!(cube.block_ticks.len(), 1);
        assert_eq!(
            cube.section.get(((70 & 15) << 8) | (2 << 4) | 2),
            f.state("minecraft:stone")
        );
        // The ticks come back with the column too.
        let column = level.assemble(x, z, level.window(), &f.codec());
        let saved = column.saved.as_deref().expect("ticks");
        assert_eq!(saved.block_ticks, [tick(0, 2, 70, 2, 5)]);
    }

    /// Waits (a few seconds at most) until `ready` holds.
    fn wait_until(ready: impl Fn() -> bool) -> bool {
        for _ in 0..500 {
            if ready() {
                return true;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        ready()
    }

    #[test]
    fn the_ring_has_the_layers_beyond_the_window_ready_and_drops_what_the_store_writes() {
        let Some(f) = Fixture::new("ring") else {
            return;
        };
        let level = f.level();
        // Cubes -12..=19 (the fixture's window): the ring is -14, -13, 20 and 21.
        level.retarget_ring(&[(0, 0)], [(0, 0), (1, 0)]);
        let ring: Vec<SectionPos> = [(0, 0), (1, 0)]
            .into_iter()
            .flat_map(|(x, z)| [-13, -14, 20, 21].map(|cy| SectionPos::new(x, cy, z)))
            .collect();
        assert!(wait_until(|| ring.iter().all(|&p| level.is_prefetched(p))));
        // A ready cube is the one `make_cube` makes. (Population saves the
        // cubes it writes, so it comes back as a record, not `generated`; and
        // the ring may take it up again at once, as its window still wants it.)
        let pos = SectionPos::new(0, 20, 0);
        let cube = level.ready_cube(pos);
        assert!(cube.section.same_as(&level.make_cube(pos).section));
        // The store writing a cube drops it; the ring loads it again, entities and all.
        let above = SectionPos::new(0, 21, 0);
        assert!(level.is_prefetched(above));
        level.save_cube_entities(above, vec![mob(1, 21.0 * 16.0 + 3.0)]);
        assert!(!level.is_prefetched(above) || level.ready_cube(above).entities.len() == 1);
        assert!(wait_until(|| level.is_prefetched(above)));
        assert_eq!(
            level.ready_cube(above).entities,
            [mob(1, 21.0 * 16.0 + 3.0)]
        );
    }

    #[test]
    fn the_ring_leaves_vanilla_cubes_of_columns_without_vanilla_generation_to_the_streaming() {
        let Some(f) = Fixture::new("ring-vanilla") else {
            return;
        };
        let level = f.level();
        // Cubes 0..=18: the ring below, -2 and -1, is vanilla's range; above it 19 is, 20 is not.
        level.set_window(LevelShape::cubic_window(LevelShape::OVERWORLD, 0, 304));
        level.retarget_ring(&[(0, 0)], [(0, 0)]);
        assert!(wait_until(|| level.is_prefetched(SectionPos::new(0, 20, 0))));
        std::thread::sleep(std::time::Duration::from_millis(200));
        for cy in [-1, -2, 19] {
            assert!(
                !level.is_prefetched(SectionPos::new(0, cy, 0)),
                "cube {cy} waits for its column's vanilla generation"
            );
            assert!(!level.can_make_cube(SectionPos::new(0, cy, 0)));
        }
        // Once the column has it, the next aim loads them (air where nothing was saved).
        level.vanilla_done.lock().unwrap().insert((0, 0));
        level.retarget_ring(&[(0, 0)], [(0, 0), (1, 0)]);
        assert!(wait_until(|| {
            [-1, -2, 19]
                .iter()
                .all(|&cy| level.is_prefetched(SectionPos::new(0, cy, 0)))
        }));
        let air = level.ready_cube(SectionPos::new(0, -1, 0));
        assert!(!air.generated && air.section.blocks.uniform() == Some(0));
    }

    /// A window sliding over a column: the sections both windows hold stay (the same
    /// `Arc`s), and the ones that enter, from the ring, are those the column assembled for
    /// the new window has.
    #[test]
    fn a_slide_keeps_the_arcs_of_unchanged_sections_and_enters_what_a_reload_would_hold() {
        let Some(f) = Fixture::new("slide") else {
            return;
        };
        let level = f.level();
        let a = LevelShape::cubic_window(LevelShape::OVERWORLD, 100 * 16, 19 * 16);
        let b = LevelShape::cubic_window(LevelShape::OVERWORLD, 102 * 16, 19 * 16);
        level.set_window(a);
        let ctx = f.codec();
        let before = level.assemble(0, 0, a.column(), &ctx);
        let mut world = crate::world::World::new(horizon_world::registry::BlockStateId(0), 0);
        world.shape = a;
        world.chunks.insert((0, 0), Arc::new(before.clone()));
        level.retarget_ring(&[(0, 0)], [(0, 0)]);
        assert!(wait_until(
            || (119..=120).all(|cy| level.is_prefetched(SectionPos::new(0, cy, 0)))
        ));
        level.set_window(b);
        world.relayout(b, |x, z, cy| {
            level.ready_cube(SectionPos::new(x, cy, z)).section
        });
        let after = &world.chunks[&(0, 0)];
        let reloaded = level.assemble(0, 0, b.column(), &ctx);
        assert_eq!(after.layout(), b.column());
        for (s, section) in after.sections.iter().enumerate() {
            assert!(section.same_as(&reloaded.sections[s]), "section {s}");
            // Cube 102 + s was in window A at index s + 2, up to its top.
            if s + 2 < before.sections.len() {
                assert!(
                    Arc::ptr_eq(section, &before.sections[s + 2]),
                    "section {s} moved"
                );
            }
        }
    }

    /// A world-map level (`cubic_wrap`, docs/earth.md "World map") stores
    /// one copy of each cube: a cube saved a lap east reads back at its
    /// canonical position and a lap west, its entities and block entities
    /// moved with it, and a cube never saved is generated the same at every
    /// copy. (A test period of 64 chunks over a Custom level.)
    #[test]
    fn a_world_map_cube_is_one_stored_cube_at_every_lap() {
        let Some(f) = Fixture::new("wrap") else {
            return;
        };
        let level = f.level_of(CubicKind::Custom);
        let period = 64;
        level.set_wrap_chunks(period);
        let (x, cy, z) = (2, 1250, 5);
        let east = x + period;
        let walker = |bx: f64| {
            Tag::compound([
                ("id", Tag::String("minecraft:pig".into())),
                (
                    "Pos",
                    Tag::List(vec![
                        Tag::Double(bx.to_bits()),
                        Tag::Double((cy as f64 * 16.0 + 2.0).to_bits()),
                        Tag::Double((z as f64 * 16.0 + 3.0).to_bits()),
                    ]),
                ),
            ])
        };
        let pos_x = |e: &Tag| match e.get("Pos") {
            Some(Tag::List(p)) => match p[0] {
                Tag::Double(bits) => f64::from_bits(bits),
                _ => f64::NAN,
            },
            _ => f64::NAN,
        };
        // Saved a lap east: blocks, then an entity in it.
        let mut cube = Chunk::with_layout(east, z, ColumnLayout::window(cy * 16, 16));
        // Bricks: no ore of the Custom level replaces them when the cube is populated on reading.
        cube.sections[0] = f.uniform("minecraft:bricks");
        assert!(level.save_cube(&cube, cy));
        level.save_cube_entities(
            SectionPos::new(east, cy, z),
            vec![walker(east as f64 * 16.0 + 4.5)],
        );
        level.flush();
        // One record, at the canonical copy, with its entity there.
        assert!(level.io.read(SectionPos::new(east, cy, z)).is_none());
        let stored = level
            .io
            .read(SectionPos::new(x, cy, z))
            .expect("canonical record");
        assert_eq!(pos_x(&record_entities(&stored)[0]), x as f64 * 16.0 + 4.5);
        let stone = f.state("minecraft:bricks");
        for (at, lap) in [(x, 0), (east, 1), (x - period, -1)] {
            let loaded = level.make_cube(SectionPos::new(at, cy, z));
            assert_eq!(loaded.pos, SectionPos::new(at, cy, z));
            assert_eq!(loaded.section.blocks.uniform(), Some(stone), "lap {lap}");
            assert_eq!(loaded.entities.len(), 1, "lap {lap}");
            assert_eq!(
                pos_x(&loaded.entities[0]),
                at as f64 * 16.0 + 4.5,
                "lap {lap}"
            );
        }
        // Saved at the canonical copy, read a lap east.
        let mut cube = Chunk::with_layout(x, z, ColumnLayout::window((cy + 1) * 16, 16));
        cube.sections[0] = f.uniform("minecraft:dirt");
        assert!(level.save_cube(&cube, cy + 1));
        level.flush();
        let east_cube = level.make_cube(SectionPos::new(east, cy + 1, z));
        assert_eq!(
            east_cube.section.blocks.uniform(),
            Some(f.state("minecraft:dirt"))
        );
        // A cube never saved is the generator's, the same at every lap.
        let near_surface = |at: i32| level.make_cube(SectionPos::new(at, 4, z)).section;
        assert!(near_surface(x).same_as(&near_surface(east)));
        assert!(near_surface(x).same_as(&near_surface(x - period)));
        // A seam column's two sides are neighbours: the cube west of the
        // seam (x = period / 2 - 1) and its east neighbour (a copy of
        // -period / 2) are both made, and the east one is the west edge's.
        let edge = level.make_cube(SectionPos::new(period / 2, 4, z)).section;
        assert!(edge.same_as(&near_surface(-period / 2)));
    }

    /// Two players at y 0 and y 20,000 are two shards over one level: each
    /// column is made from the cubes of its own window, from the same store.
    #[test]
    fn two_windows_over_one_level_each_make_their_own_columns_from_the_same_cubes() {
        let Some(f) = Fixture::new("shards") else {
            return;
        };
        let level = f.level_of(CubicKind::Custom);
        let near = LevelShape::cubic_window(LevelShape::OVERWORLD, -80, 19 * 16);
        let far = LevelShape::cubic_window(LevelShape::OVERWORLD, 20_000 - 144, 19 * 16);
        let (x, z) = (2, 5);
        let ctx = f.codec();
        // The upper shard builds a platform in cube 1250, and the store has it.
        let platform = f.uniform("minecraft:stone");
        let mut cube = Chunk::with_layout(x, z, ColumnLayout::window(1250 * 16, 16));
        cube.sections[0] = platform;
        assert!(level.save_cube(&cube, 1250));
        level.flush();
        let low = level.assemble(x, z, near.column(), &ctx);
        let high = level.assemble(x, z, far.column(), &ctx);
        assert_eq!((low.min_y(), high.min_y()), (-80, 20_000 - 144));
        assert_eq!(low.sections.len(), 19);
        assert_eq!(high.sections.len(), 19);
        // Each holds the cubes of its window and no other: the platform is the
        // upper column's alone, and the generator's terrain the lower's.
        let stone = f.state("minecraft:stone");
        let index = (1250 - (high.min_y() >> 4)) as usize;
        assert_eq!(high.sections[index].blocks.uniform(), Some(stone));
        assert!(
            low.sections.iter().any(|s| !s.is_uniform(0)),
            "terrain near the surface"
        );
        // The same cube, loaded by both layouts that hold it, is the same section.
        let overlap = LevelShape::cubic_window(LevelShape::OVERWORLD, 1250 * 16, 3 * 16);
        let again = level.assemble(x, z, overlap.column(), &ctx);
        assert!(again.sections[0].same_as(&high.sections[index]));
    }

    /// The column's sky data is the level's: whichever window loads the column
    /// is told the same covering, from the same surface.
    #[test]
    fn the_sky_over_a_column_is_one_answer_for_every_window() {
        let Some(f) = Fixture::new("sky") else {
            return;
        };
        let level = f.level_of(CubicKind::Custom);
        let (x, z) = (-3, 8);
        let under = LevelShape::cubic_window(LevelShape::OVERWORLD, -3000, 19 * 16);
        let above = LevelShape::cubic_window(LevelShape::OVERWORLD, 20_000, 19 * 16);
        let a = level.sky_cover(x, z, under.column());
        let b = level.sky_cover(x, z, above.column());
        assert!(a.is_some(), "a window deep under the surface is covered");
        assert!(b.is_none(), "a window above it sees the sky");
        // Asked again, in the other order and from a second view, the same.
        assert_eq!(level.sky_cover(x, z, above.column()), b);
        assert_eq!(level.sky_cover(x, z, under.column()), a);
    }

    /// An entity that leaves one shard's window is saved with its cube, and the
    /// shard whose window holds that cube loads it.
    #[test]
    fn an_entity_leaving_one_shard_is_loaded_by_the_shard_that_holds_its_cube() {
        let Some(f) = Fixture::new("carried") else {
            return;
        };
        let level = f.level_of(CubicKind::Custom);
        let (x, z) = (1, 1);
        let lower = LevelShape::cubic_window(LevelShape::OVERWORLD, 0, 19 * 16);
        let upper = LevelShape::cubic_window(LevelShape::OVERWORLD, 19 * 16, 19 * 16);
        level.set_window(lower);
        // The lower shard saves its entities, one in its top cube (18), and
        // that cube leaves it as the shard closes.
        let carried = mob(7, 18.0 * 16.0 + 4.5);
        level.save_entities(x, z, vec![carried.clone(), mob(8, 20.5)]);
        level.save_leaving_entities(x, z, 0..=18, vec![carried.clone(), mob(8, 20.5)]);
        level.flush();
        // The upper shard's window holds cube 19 and up: it does not have it...
        let theirs = level.assemble(x, z, upper.column(), &f.codec());
        assert!(theirs.entities.is_empty());
        // ...until the entity walks (is saved) into cube 19, which the upper
        // shard's column loads with it.
        let over = mob(7, 19.0 * 16.0 + 0.5);
        level.set_window(upper);
        level.save_entities(x, z, vec![over.clone()]);
        level.flush();
        let theirs = level.assemble(x, z, upper.column(), &f.codec());
        assert_eq!(theirs.entities, [over]);
        // The lower window's column still holds what its own cubes saved.
        let ours = level.assemble(x, z, lower.column(), &f.codec());
        assert_eq!(ours.entities.len(), 2, "{:?}", ours.entities);
    }

    #[test]
    fn entities_of_leaving_cubes_are_saved_there_and_come_back_with_the_window() {
        let Some(f) = Fixture::new("leaving") else {
            return;
        };
        let level = f.level();
        let a = LevelShape::cubic_window(LevelShape::OVERWORLD, 100 * 16, 19 * 16);
        level.set_window(a);
        let (x, z) = (3, -4);
        let (low, high) = (mob(1, 1610.5), mob(2, 1900.0));
        // The window's entities are saved whole; then cubes 100..=101 leave with theirs.
        level.save_entities(x, z, vec![low.clone(), high.clone()]);
        let gone = (100..=101).collect::<Vec<_>>();
        assert_eq!(gone.len(), 2);
        level.save_leaving_entities(x, z, 100..=101, vec![low.clone()]);
        level.flush();
        let cube = |cy: i32| level.load_cube(SectionPos::new(x, cy, z)).unwrap();
        assert_eq!(cube(100).entities, std::slice::from_ref(&low));
        assert_eq!(
            cube(118).entities,
            std::slice::from_ref(&high),
            "the other cubes are untouched"
        );
        // The window slides up: only the leaving cubes' lists were replaced.
        level.set_window(LevelShape::cubic_window(
            LevelShape::OVERWORLD,
            102 * 16,
            19 * 16,
        ));
        level.save_leaving_entities(x, z, 100..=101, Vec::new());
        level.flush();
        assert!(
            cube(100).entities.is_empty(),
            "an empty list empties the cube"
        );
        assert_eq!(cube(118).entities, std::slice::from_ref(&high));
        // Back down: the column holds what the cubes saved.
        level.save_leaving_entities(x, z, 100..=101, vec![low.clone()]);
        level.flush();
        level.set_window(a);
        let column = level.assemble(x, z, a.column(), &f.codec());
        let mut entities = column.entities.clone();
        entities.sort_by_key(|e| entity_y(e).unwrap() as i64);
        assert_eq!(entities, [low, high]);
    }

    #[test]
    fn points_of_interest_come_back_with_the_blocks() {
        let Some(f) = Fixture::new("poi") else {
            return;
        };
        // A cubic level saves no POI: a cube's POIs are those of its blocks.
        let ctx = f.codec();
        let mut one = Chunk::with_layout(0, 0, ColumnLayout::window(64, 16));
        one.set(5, 71, 5, f.state("minecraft:bell"));
        let root = ctx.encode(&one, 0, false, &[]);
        let loaded = ctx.decode(&root, 4).expect("decodes");
        let poi = crate::save::encode_poi(&loaded, &f.tables, None).expect("the bell is a POI");
        let again = crate::save::encode_poi(&one, &f.tables, None).unwrap();
        assert_eq!(poi, again);
    }

    /// Every block of a cube, by position in the cube.
    fn blocks_of(cube: &LoadedCube) -> Vec<u32> {
        let mut values = [0u32; 4096];
        cube.section.unpack(&mut values);
        values.to_vec()
    }

    #[test]
    fn custom_columns_load_without_vanilla() {
        let Some(f) = Fixture::new("custom-columns") else {
            return;
        };
        let level = f.level_of(CubicKind::Custom);
        assert!(level.has_vanilla(5, 5), "nothing to wait for");
        assert!(level.can_make_cube(SectionPos::new(5, 4, 5)));
        let column = level.assemble(5, 5, level.window(), &f.codec());
        // The surface (y 64-ish) is in the window: some cube has stone.
        assert!(column.sections.iter().any(|s| !s.is_uniform(0)));
        // Every cube a column holds has its populations behind it.
        for cy in -12..20 {
            for d in 0..8 {
                let p = SectionPos::new(5 - (d & 1), cy - (d >> 1 & 1), 5 - (d >> 2 & 1));
                assert!(level.is_populated(p), "{p:?}");
            }
        }
    }

    #[test]
    fn each_population_runs_once_whatever_the_order() {
        let (Some(a), Some(b)) = (Fixture::new("order-a"), Fixture::new("order-b")) else {
            return;
        };
        let (one, two) = (a.level_of(CubicKind::Custom), b.level_of(CubicKind::Custom));
        let cubes: Vec<SectionPos> = (0..3)
            .flat_map(|y| {
                (0..3).flat_map(move |z| (0..3).map(move |x| SectionPos::new(x, y + 2, z)))
            })
            .collect();
        let forward: Vec<LoadedCube> = cubes.iter().map(|&p| one.make_cube(p)).collect();
        let backward: Vec<LoadedCube> = cubes.iter().rev().map(|&p| two.make_cube(p)).collect();
        // The populations that touch the 3 x 3 x 3 block: 4 x 4 x 4 of them, each once.
        assert_eq!(one.population_stats().populations, 64);
        assert_eq!(two.population_stats().populations, 64);
        // Overlapping veins can differ by who went first; nearly every block agrees.
        let (mut same, mut total) = (0usize, 0usize);
        for (x, y) in forward.iter().zip(backward.iter().rev()) {
            let (bx, by) = (blocks_of(x), blocks_of(y));
            same += bx.iter().zip(&by).filter(|(p, q)| p == q).count();
            total += bx.len();
        }
        assert!(same * 1000 >= total * 995, "{same}/{total}");
    }

    /// A Custom level with 26.3's data, its proven-air fast path on or off.
    fn custom_level_air(f: &Fixture, fast: bool) -> Arc<CubicLevel> {
        let generation = CubicGeneration {
            kind: CubicKind::Custom,
            settings_json: String::new(),
        };
        let wg = Generation::new(&generation, 1, f.assets.registry, Some(f.data()))
            .expect("generation")
            .with_air_fast(fast);
        let window = LevelShape::cubic_window(LevelShape::OVERWORLD, -192, 512);
        let level =
            CubicLevel::with_generation(&f.dir, 1, f.assets.registry, &f.biomes, window, &generation, wg)
                .expect("level");
        level.set_tables(f.tables.clone());
        level
    }

    /// Over each column of `columns`, the lowest population (cube y in `ys`) proven empty: the riskiest,
    /// closest to the ground under it.
    fn lowest_proven(
        level: &CubicLevel,
        columns: impl Iterator<Item = (i32, i32)>,
        ys: std::ops::Range<i32>,
    ) -> (Vec<SectionPos>, usize) {
        let mut unproven = 0;
        let mut found = Vec::new();
        for (x, z) in columns {
            for y in ys.clone() {
                let p = SectionPos::new(x, y, z);
                if level.wg.population_is_empty(p) {
                    found.push(p);
                    break;
                }
                unproven += 1;
            }
        }
        (found, unproven)
    }

    /// The proven-air populations hold no block once every population touching their region ran in a
    /// level with the fast path off: the margins cover trees, huge mushrooms, meteors and structures.
    fn assert_proven_regions_stay_air(f: &Fixture, slow: &CubicLevel, proven: &[SectionPos]) {
        let air = f.state("minecraft:air");
        for p in proven {
            for (dx, dy, dz) in [(0, 0, 0), (1, 0, 0), (0, 0, 1), (1, 0, 1), (0, 1, 0), (1, 1, 0), (0, 1, 1), (1, 1, 1)] {
                let q = SectionPos::new(p.x + dx, p.y + dy, p.z + dz);
                let blocks = blocks_of(&slow.make_cube(q));
                let solid = blocks.iter().filter(|&&b| b != air).count();
                assert_eq!(solid, 0, "population {p:?} was proven empty, yet cube {q:?} holds {solid} blocks");
            }
        }
    }

    #[test]
    fn proven_air_populations_never_hold_a_block_custom() {
        let (Some(a), Some(b)) = (Fixture::new("air-proof-a"), Fixture::new("air-proof-b")) else {
            return;
        };
        let fast = custom_level_air(&a, true);
        let slow = custom_level_air(&b, false);
        let columns = (0..6).flat_map(|x| (0..6).map(move |z| (x * 3, z * 3)));
        let (proven, unproven) = lowest_proven(&fast, columns, 0..24);
        eprintln!("custom: {} columns proven empty from a height, {unproven} populations under them not", proven.len());
        assert!(proven.len() >= 30, "{} proven", proven.len());
        assert!(unproven > 0, "the ground itself is never proven air");
        assert!(!slow.wg.population_is_empty(proven[0]), "the fast path off proves nothing");
        assert_proven_regions_stay_air(&b, &slow, &proven);
        // The fast level skips them and makes the same cubes.
        let before = fast.population_stats().populations;
        for p in &proven {
            let _ = fast.make_cube(SectionPos::new(p.x, p.y + 1, p.z));
        }
        let _ = before;
        for p in proven.iter().take(6) {
            let q = SectionPos::new(p.x, p.y + 1, p.z);
            assert_eq!(blocks_of(&fast.make_cube(q)), blocks_of(&slow.make_cube(q)), "{q:?}");
        }
    }

    #[test]
    fn proven_air_populations_never_hold_a_block_earth() {
        let (Some(a), Some(b)) = (Fixture::new("air-proof-earth-a"), Fixture::new("air-proof-earth-b")) else {
            return;
        };
        let data = a.data();
        let fetcher = || Arc::new(MemoryFetcher::new(hills));
        let fast = a.earth_level_with(&earth_settings(), fetcher(), None, Some(data));
        let slow_level = b.earth_level_with(&earth_settings(), fetcher(), None, Some(data));
        let columns = (0..5).flat_map(|x| (0..5).map(move |z| (x * 3 - 6, z * 3 - 6)));
        // The ground is near y 63 + 150..218 here: cubes 13..14.
        let (proven, unproven) = lowest_proven(&fast, columns, 8..30);
        eprintln!("earth: {} columns proven empty from a height, {unproven} populations under them not", proven.len());
        assert!(proven.len() >= 20, "{} proven", proven.len());
        assert!(unproven > 0);
        assert_proven_regions_stay_air(&b, &slow_level, &proven);
    }

    #[test]
    fn populated_flags_survive_a_reopen() {
        let Some(f) = Fixture::new("flags") else {
            return;
        };
        let pos = SectionPos::new(1, 3, 1);
        let level = f.level_of(CubicKind::Custom);
        let before = blocks_of(&level.make_cube(pos));
        let runs = level.population_stats().populations;
        assert_eq!(runs, 8);
        level.flush();
        drop(level);
        let again = f.level_of(CubicKind::Custom);
        for d in 0..8 {
            let p = SectionPos::new(1 - (d & 1), 3 - (d >> 1 & 1), 1 - (d >> 2 & 1));
            assert!(again.is_populated(p), "{p:?} was populated");
        }
        let after = blocks_of(&again.make_cube(pos));
        assert_eq!(again.population_stats().populations, 0, "none run again");
        assert_eq!(before, after);
        // A cube only a neighbour's population wrote into is partial.
        let partial = again
            .read(SectionPos::new(2, 4, 2))
            .map_or(0, |r| root_flags(&r));
        assert_eq!(partial & POPULATED, 0);
    }

    #[test]
    fn the_far_generators_parameters_come_from_the_generator() {
        let Some(f) = Fixture::new("far") else {
            return;
        };
        let level = f.level_of(CubicKind::Custom);
        let setup = crate::cubic_lod::far_setup(&level, f.assets.registry).expect("terrain world");
        let tables = level.generation().generator.noise_tables().unwrap();
        for (desc, table) in setup.params.noises.iter().zip(&tables) {
            assert_eq!(desc.octaves.len(), table.octaves.len());
            assert_eq!(desc.factor, table.factor);
            assert_eq!(desc.frequency, table.frequency);
        }
        let shape = level.generation().generator.density_shape().unwrap();
        assert_eq!(setup.params.height_factor, shape[0]);
        assert_eq!(setup.params.height_variation_offset, shape[3]);
        assert_eq!(
            setup.params.sea_level,
            level.generation().generator.sea_level()
        );
        assert_eq!(setup.params.stone, f.state("minecraft:stone"));
        assert_eq!(setup.params.deepslate, f.state("minecraft:deepslate"));
        // The grass biome tops are grass.
        let plains = usize::from(f.biomes.id("minecraft:plains"));
        assert_eq!(
            setup.params.biomes[plains].top,
            f.state("minecraft:grass_block")
        );
        // A Flat world has nothing to evaluate.
        assert!(
            crate::cubic_lod::far_setup(&f.level_of(CubicKind::Flat), f.assets.registry).is_none()
        );
    }

    /// The near-terrain loading benchmark: lane B of the overnight loops
    /// (`tools/cube_load_bench.py`). It makes the cubes of a block around
    /// spawn in a fresh Custom world, as a teleport there loads them:
    /// generated, populated by the eight populations around each, and read
    /// back. It prints the time per cube and a hash of every block, so a
    /// faster generator that changes the terrain shows.
    /// `HORIZON_CUBE_BENCH` is "RADIUS,Y_LOW,Y_HIGH,THREADS" in cubes
    /// (default "4,-4,8,1"). More than one thread is faster, but its hash can
    /// differ from run to run: overlapping populations go in either order.
    /// Custom Cubic places a village near the origin (with block entities
    /// and entities), and its blocks don't depend on the order its cubes are
    /// made in: two levels make the cubes around its centre in opposite
    /// orders and hold the same building blocks and block entities. (The
    /// decoration around it may differ by a few blocks, as it does without
    /// structures: a population's ores, trees and feature piles reach into
    /// its neighbours' areas, so the first of two neighbours decides those.)
    #[test]
    fn structures_do_not_depend_on_the_order_cubes_are_made() {
        let (Some(f), Some(g)) = (
            Fixture::new("structure-order-a"),
            Fixture::new("structure-order-b"),
        ) else {
            eprintln!("no HORIZON_TEST_RESOURCES: skipped");
            return;
        };
        let a = f.level_with_data(CubicKind::Custom, String::new());
        let structures = a.generation().structures.clone().expect("structures");
        let starts = structures.touching([-1024, -1024], [1024, 1024]);
        let village = starts
            .iter()
            .filter(|s| s.name.contains("village"))
            .min_by_key(|s| {
                let c = s.bounding_box.center();
                i64::from(c[0]).pow(2) + i64::from(c[2]).pow(2)
            })
            .expect("a village within 1,024 blocks of the origin");
        let c = village.pieces[0].bounding_box().center();
        let mut cubes = Vec::new();
        for cy in (c[1] >> 4) - 1..=(c[1] >> 4) + 1 {
            for cz in (c[2] >> 4) - 1..=(c[2] >> 4) + 1 {
                for cx in (c[0] >> 4) - 1..=(c[0] >> 4) + 1 {
                    cubes.push(SectionPos::new(cx, cy, cz));
                }
            }
        }
        // What only the village builds, by name.
        let built = |name: &str| {
            [
                "planks",
                "door",
                "dirt_path",
                "lantern",
                "bell",
                "chest",
                "bed",
                "glass",
                "stairs",
                "slab",
                "cobblestone",
                "stripped",
                "fence",
                "farmland",
                "hay_block",
                "torch",
            ]
            .iter()
            .any(|k| name.contains(k))
        };
        let registry = f.assets.registry;
        let made = |level: &CubicLevel, order: &[SectionPos]| {
            let mut blocks = std::collections::BTreeSet::new();
            let mut block_entities = std::collections::BTreeSet::new();
            let mut entities = 0;
            let mut states = [0u32; 4096];
            for &p in order {
                let cube = level.make_cube(p);
                block_entities.extend(cube.block_entities.iter().map(|(at, _)| *at));
                entities += cube.entities.len();
                cube.section.unpack(&mut states);
                for (i, &s) in states.iter().enumerate() {
                    let name = registry
                        .state(horizon_world::registry::BlockStateId(s))
                        .map_or("", |st| st.name.as_str());
                    if built(name) {
                        let at = (
                            p.x * 16 + (i & 15) as i32,
                            p.y * 16 + (i >> 8) as i32,
                            p.z * 16 + (i >> 4 & 15) as i32,
                        );
                        blocks.insert((at, s));
                    }
                }
            }
            (blocks, block_entities, entities)
        };
        let (forward, forward_be, entities) = made(&a, &cubes);
        let b = g.level_with_data(CubicKind::Custom, String::new());
        cubes.reverse();
        let (backward, backward_be, _) = made(&b, &cubes);
        assert!(
            !forward.is_empty(),
            "{} at {:?}: nothing built",
            village.name,
            c
        );
        assert!(
            forward_be.len() + entities > 0,
            "{} at {:?}: no block entity or entity",
            village.name,
            c
        );
        let only: Vec<_> = forward.symmetric_difference(&backward).take(8).collect();
        assert!(
            only.is_empty(),
            "{} at {:?}: {} building blocks differ, e.g. {only:?}",
            village.name,
            c,
            forward.symmetric_difference(&backward).count()
        );
        assert_eq!(forward_be, backward_be, "{} at {:?}", village.name, c);
        drop((a, b));
        let _ = std::fs::remove_dir_all(&f.dir);
        let _ = std::fs::remove_dir_all(&g.dir);
    }

    /// Vanilla's terrain adaptation under a village (beard_thin): the
    /// village nearest the origin, on a slope, gets ground under its rigid
    /// pieces (a solid block one or two below each one's ground level, its
    /// box's bottom plus its `ground_level_delta`) and air at that level
    /// over most of their footprints, where the unadapted terrain leaves
    /// holes and humps. Not every column: the beards of streets that step
    /// down beside a house pull the ground down at its edge, as in vanilla
    /// (the house's foundation covers it), and caves may open under it.
    #[test]
    fn villages_stand_on_adapted_ground() {
        use horizon_world::worldgen::structure::jigsaw::Projection;
        use horizon_world::worldgen::structure::start::Piece;
        let Some(f) = Fixture::new("structure-ground") else {
            eprintln!("no HORIZON_TEST_RESOURCES: skipped");
            return;
        };
        let level = f.level_with_data(CubicKind::Custom, String::new());
        let structures = level.generation().structures.clone().expect("structures");
        let generator = level.generation().generator.clone();
        let starts = structures.touching([-1024, -1024], [1024, 1024]);
        let village = (starts.into_iter())
            .filter(|s| s.name.contains("village"))
            .min_by_key(|s| {
                let c = s.bounding_box.center();
                i64::from(c[0]).pow(2) + i64::from(c[2]).pow(2)
            })
            .expect("a village within 1,024 blocks of the origin");
        let air = f.assets.registry.default_state("minecraft:air").unwrap().0;
        let mut cubes: HashMap<(SectionPos, bool), Box<[u32; 4096]>> = HashMap::new();
        let mut block = |x: i32, y: i32, z: i32, adapted: bool| -> u32 {
            let pos = SectionPos::new(x >> 4, y >> 4, z >> 4);
            let cube = cubes.entry((pos, adapted)).or_insert_with(|| {
                let mut out = Box::new([0u32; 4096]);
                let beard = adapted
                    .then(|| structures.beard(ChunkPos::new(pos.x, pos.z)))
                    .flatten();
                generator.generate_adapted(pos, &mut out, beard.as_deref());
                out
            });
            cube[((y & 15) << 8 | (z & 15) << 4 | (x & 15)) as usize]
        };
        // Columns with ground under the piece, and with air at its ground
        // level: unadapted, adapted.
        let (mut columns, mut under, mut over) = (0, [0; 2], [0; 2]);
        for piece in &village.pieces {
            let Piece::Pool(pool) = piece else { continue };
            if pool.element.projection() != Projection::Rigid {
                continue;
            }
            let b = pool.bounding_box;
            let ground = b.min[1] + pool.ground_level_delta;
            for x in b.min[0]..=b.max[0] {
                for z in b.min[2]..=b.max[2] {
                    columns += 1;
                    for (i, adapted) in [false, true].into_iter().enumerate() {
                        // 1.12's surface replacer leaves the top block bare
                        // where its depth noise is negative: one more down.
                        let ground_under = block(x, ground - 1, z, adapted) != air
                            || block(x, ground - 2, z, adapted) != air;
                        under[i] += usize::from(ground_under);
                        over[i] += usize::from(block(x, ground, z, adapted) == air);
                    }
                }
            }
        }
        let c = village.bounding_box.center();
        let percent = |n: usize| n * 100 / columns.max(1);
        let report = format!(
            "{} at {c:?}, {columns} columns: ground under {}% -> {}%, air at the ground level {}% -> {}%",
            village.name,
            percent(under[0]),
            percent(under[1]),
            percent(over[0]),
            percent(over[1])
        );
        eprintln!("{report}");
        assert!(columns > 0, "{report}: no rigid piece");
        // Seed 1's snowy village: 78% -> 90% and 86% -> 100%. The rest are
        // houses whose ground is a street's (`ground_level_delta` 0) beside
        // streets stepping down, whose junctions' beards outweigh the
        // house's at its edge.
        assert!(
            percent(under[1]) >= 88 && percent(over[1]) >= 97,
            "{report}"
        );
        assert!(under[1] > under[0] && over[1] > over[0], "{report}");
        drop(level);
        let _ = std::fs::remove_dir_all(&f.dir);
    }

    /// Trees at the window's top plane: with the cube holding a forest's ground the top of the window (read,
    /// so its populations ran), the cube over it is saved with the crowns of the trunks that cross the plane.
    /// The far view draws that cube from the save (`of_saved_cubes`, a single cube over the window by the plan),
    /// so no trunk at the plane stands bare.
    #[test]
    fn the_cube_over_the_windows_top_is_saved_with_the_crowns_of_the_trunks_crossing_it() {
        let Some(f) = Fixture::new("crowns-over-window") else {
            eprintln!("no HORIZON_TEST_RESOURCES: skipped");
            return;
        };
        let level = f.level_with_data(CubicKind::Custom, String::new());
        let registry = f.assets.registry;
        let generator = level.generation().generator.clone();
        let name = |id: u32| registry.state(horizon_world::registry::BlockStateId(id)).map_or("", |s| s.name.as_str());
        let upright_log = |id: u32| {
            registry.state(horizon_world::registry::BlockStateId(id)).is_some_and(|s| {
                s.name.ends_with("_log") && s.properties.get("axis").is_none_or(|a| a == "y")
            })
        };
        let unpack_cube = |section: &Section| {
            let mut out = Box::new([0u32; 4096]);
            section.unpack(&mut *out);
            out
        };
        let (mut crossing, mut crowned, mut chunks) = (0, 0, 0);
        'search: for r in 0..24i32 {
            for cz in -r..=r {
                for cx in -r..=r {
                    if cx.abs().max(cz.abs()) != r {
                        continue;
                    }
                    chunks += 1;
                    let Some(s) = generator.surface_y(cx * 16 + 8, cz * 16 + 8, 320) else {
                        continue;
                    };
                    // The window's top: the cube holding the ground, read as a window's cubes are.
                    let top = SectionPos::new(cx, s >> 4, cz);
                    let cube = level.make_cube(top);
                    let here = unpack_cube(&*cube.section);
                    let mut over: Option<Box<[u32; 4096]>> = None;
                    for z in 0..16usize {
                        for x in 0..16usize {
                            // A trunk crossing the plane: logs at the cube's top layer and the one under it.
                            if !(upright_log(here[15 << 8 | z << 4 | x])
                                && upright_log(here[14 << 8 | z << 4 | x]))
                            {
                                continue;
                            }
                            crossing += 1;
                            let over = over.get_or_insert_with(|| {
                                let up = SectionPos::new(top.x, top.y + 1, top.z);
                                let section = level.saved_section(up).expect("the cube over the window is saved");
                                unpack_cube(&*section)
                            });
                            let leaves = (0..16usize).any(|y| {
                                (x.saturating_sub(3)..(x + 4).min(16)).any(|lx| {
                                    (z.saturating_sub(3)..(z + 4).min(16))
                                        .any(|lz| name(over[y << 8 | lz << 4 | lx]).ends_with("_leaves"))
                                })
                            });
                            if leaves {
                                crowned += 1;
                            } else {
                                eprintln!("bare trunk at {:?} {x} {z}", top);
                            }
                        }
                    }
                    if crossing >= 12 {
                        break 'search;
                    }
                }
            }
        }
        eprintln!("{chunks} chunks: {crossing} trunks cross the window's top, {crowned} crowned in the saved cube");
        assert!(crossing >= 12, "trunks crossing the plane found ({crossing} in {chunks} chunks)");
        assert_eq!(crowned, crossing, "every trunk crossing the window's top has its crown saved over it");
        drop(level);
        let _ = std::fs::remove_dir_all(&f.dir);
    }

    /// `/locate`, maps and structure spawns in Custom Cubic: the planner
    /// finds a village around the origin, the chunks under it reference
    /// its start (what `structures_at` and the spawner read), and in a world
    /// whose cubes there were populated before it had structures (made with
    /// them off, then reopened with them on) the village was never built:
    /// it is passed over and referenced nowhere.
    #[test]
    fn custom_structures_are_located_unless_their_terrain_came_first() {
        use horizon_core::position::ChunkPos;
        let Some(f) = Fixture::new("structure-locate") else {
            eprintln!("no HORIZON_TEST_RESOURCES: skipped");
            return;
        };
        let level = f.level_with_data(CubicKind::Custom, String::new());
        let structures = level.generation().structures.clone().expect("structures");
        let villages: Vec<String> = ["plains", "desert", "savanna", "snowy", "taiga"]
            .iter()
            .map(|b| format!("minecraft:village_{b}"))
            .collect();
        // Vanilla's search: the first start of the set's rings of sectors
        // around the origin (not always the nearest).
        let (name, at) = structures
            .locate(&villages, [0, 64, 0], 100, &|_, _| false)
            .expect("a village located");
        let chunk = ChunkPos::new(at[0] >> 4, at[2] >> 4);
        let village = (structures.starts_at(chunk).iter())
            .find(|s| s.name == name)
            .expect("the located village starts in its chunk")
            .clone();
        // A chunk under its first piece references it.
        let c = village.pieces[0].bounding_box().center();
        let referenced = |level: &CubicLevel| {
            (level.structure_refs(c[0] >> 4, c[2] >> 4).into_iter())
                .any(|(n, at)| *n == *village.name && at == (village.chunk.x, village.chunk.z))
        };
        assert!(
            referenced(&level),
            "{} at {c:?} is referenced",
            village.name
        );
        assert!(!level.made_before_structures(&village));
        drop(level);
        let _ = std::fs::remove_dir_all(&f.dir);

        // The same cubes populated with structures off, then the world
        // reopened with them on.
        let Some(g) = Fixture::new("structure-locate-old") else {
            return;
        };
        let mut off = horizon_world::cubic::custom::CustomGeneratorSettings::defaults();
        for v in horizon_world::cubic::custom::settings::OVERWORLD_STRUCTURE_SETS {
            off.set_structure_enabled(v.name, false);
        }
        let old = g.level_with_data(CubicKind::Custom, off.to_json_compact());
        old.make_cube(SectionPos::new(c[0] >> 4, c[1] >> 4, c[2] >> 4));
        old.flush();
        drop(old);
        let again = g.level_with_data(CubicKind::Custom, String::new());
        assert!(
            again.made_before_structures(&village),
            "{} came after its terrain",
            village.name
        );
        assert!(
            !referenced(&again),
            "{} is referenced nowhere",
            village.name
        );
        drop(again);
        let _ = std::fs::remove_dir_all(&g.dir);
    }

    /// The far view's trees (`cubic_far_structures`, "Trees"): a cell's sketch
    /// holds tree blocks only, nearly all over the terrain's surface, and a
    /// coarse far node over them shows them.
    #[test]
    fn the_far_view_grows_a_cells_trees_over_the_surface() {
        use crate::cubic_far_structures::{FarStructures, FarTrees};
        use crate::lod::cube::{CubeKey, CubeNode, Voxel};
        let Some(f) = Fixture::new("far-trees") else {
            eprintln!("no HORIZON_TEST_RESOURCES: skipped");
            return;
        };
        let level = f.level_with_data(CubicKind::Custom, String::new());
        let g = level.generation();
        let structures = g.structures.clone().expect("structures");
        let registry = f.assets.registry;
        let air = registry.default_state("minecraft:air").unwrap().0;
        let states = FarTrees::tree_states(registry);
        let trees = FarTrees {
            vegetation: g.vegetation.clone().expect("vegetation"),
            columns: g.columns.clone(),
            states: states.clone(),
        };
        let far = FarStructures::new(
            Some(structures.clone()),
            Some(trees),
            g.generator.clone(),
            None,
            air,
            None,
        )
        .expect("structures");
        // The first cell around the origin with trees.
        let cells = [
            (0, 0),
            (-1, 0),
            (0, -1),
            (-1, -1),
            (1, 0),
            (0, 1),
            (1, 1),
            (-1, 1),
            (1, -1),
        ];
        let cell = cells
            .into_iter()
            .find(|&cell| {
                let t = std::time::Instant::now();
                let grown = far.sketch_trees_now(cell);
                eprintln!(
                    "cell {cell:?}: trees {grown}, {:.2} s",
                    t.elapsed().as_secs_f64()
                );
                grown
            })
            .expect("trees within 512 blocks of the origin");
        let (x0, z0) = (cell.0 * 256, cell.1 * 256);
        let blocks = far.sketched([x0 - 32, -4096, z0 - 32], [x0 + 287, 4096, z0 + 287]);
        let name = |state: u32| {
            (registry.state(horizon_world::registry::BlockStateId(state)))
                .map_or(String::new(), |s| s.name.clone())
        };
        let leaves = blocks
            .iter()
            .filter(|(_, s)| name(*s).ends_with("_leaves"))
            .count();
        let above = blocks
            .iter()
            .filter(|(p, _)| p[1] > structures.column_top(p[0], p[2]))
            .count();
        eprintln!(
            "cell {cell:?}: {} tree blocks, {leaves} leaves, {above} over the surface",
            blocks.len()
        );
        assert!(blocks.len() > 100, "{} tree blocks", blocks.len());
        assert!(
            blocks.iter().all(|(_, s)| states.contains(s)),
            "tree blocks only"
        );
        assert!(leaves > 0, "leaves among them");
        assert!(
            above * 100 >= blocks.len() * 95,
            "{above} of {} over the surface",
            blocks.len()
        );
        // A level-4 node (256 blocks) over the first, all air, shows trees.
        let p = blocks[0].0;
        let key = CubeKey {
            level: 4,
            x: p[0].div_euclid(256),
            y: p[1].div_euclid(256),
            z: p[2].div_euclid(256),
        };
        let blank = CubeNode::uniform(
            key,
            Voxel {
                state: horizon_world::registry::BlockStateId(air),
                biome: 0,
            },
        );
        let (drawn, changed) = far.overlay(blank);
        let shown = (0..crate::lod::cube::VOLUME)
            .filter(|&i| states.contains(&drawn.at(i).state.0))
            .count();
        assert!(changed && shown > 0, "nothing in the far node");
        drop(level);
        let _ = std::fs::remove_dir_all(&f.dir);
    }

    /// The far view's sketch of a village (`cubic_far_structures`) holds the
    /// blocks the near terrain builds: the building blocks of the cubes
    /// around its first piece, made as the game makes them, are in the
    /// sketch at the same places, and a coarse far node over it shows them.
    #[test]
    fn the_far_sketch_of_a_village_holds_its_built_blocks() {
        use crate::cubic_far_structures::FarStructures;
        use crate::lod::cube::{CubeKey, CubeNode, Voxel};
        let Some(f) = Fixture::new("far-sketch") else {
            eprintln!("no HORIZON_TEST_RESOURCES: skipped");
            return;
        };
        let level = f.level_with_data(CubicKind::Custom, String::new());
        let structures = level.generation().structures.clone().expect("structures");
        let registry = f.assets.registry;
        let air = registry.default_state("minecraft:air").unwrap().0;
        let starts = structures.touching([-1024, -1024], [1024, 1024]);
        let village = (starts.iter())
            .filter(|s| s.name.contains("village"))
            .min_by_key(|s| i64::from(s.chunk.x).pow(2) + i64::from(s.chunk.z).pow(2))
            .expect("a village within 1,024 blocks of the origin");
        let far = FarStructures::new(
            Some(structures.clone()),
            None,
            level.generation().generator.clone(),
            None,
            air,
            None,
        )
        .expect("structures");
        let t = std::time::Instant::now();
        assert!(far.sketch_now(village), "{} sketched", village.name);
        eprintln!(
            "{} sketched in {:.2} s",
            village.name,
            t.elapsed().as_secs_f64()
        );
        let built = |name: &str| {
            [
                "planks",
                "cobblestone",
                "door",
                "glass",
                "stairs",
                "log",
                "bell",
                "hay_block",
            ]
            .iter()
            .any(|k| name.contains(k))
        };
        let c = village.pieces[0].bounding_box().center();
        let (lo, hi) = (
            [c[0] - 24, c[1] - 24, c[2] - 24],
            [c[0] + 23, c[1] + 23, c[2] + 23],
        );
        let sketched: HashMap<[i32; 3], u32> = far.sketched(lo, hi).into_iter().collect();
        let (mut near, mut found) = (0, 0);
        let mut states = [0u32; 4096];
        for cy in lo[1] >> 4..=hi[1] >> 4 {
            for cz in lo[2] >> 4..=hi[2] >> 4 {
                for cx in lo[0] >> 4..=hi[0] >> 4 {
                    let p = SectionPos::new(cx, cy, cz);
                    level.make_cube(p).section.unpack(&mut states);
                    for (i, &s) in states.iter().enumerate() {
                        let name = registry
                            .state(horizon_world::registry::BlockStateId(s))
                            .map_or("", |st| st.name.as_str());
                        if !built(name) {
                            continue;
                        }
                        let at = [
                            cx * 16 + (i & 15) as i32,
                            cy * 16 + (i >> 8) as i32,
                            cz * 16 + (i >> 4 & 15) as i32,
                        ];
                        if (0..3).any(|a| !(lo[a]..=hi[a]).contains(&at[a])) {
                            continue;
                        }
                        near += 1;
                        found += usize::from(sketched.get(&at) == Some(&s));
                    }
                }
            }
        }
        eprintln!(
            "{} at {c:?}: {found} of {near} built blocks in the sketch",
            village.name
        );
        assert!(
            near > 50,
            "{} at {c:?}: {near} built blocks near",
            village.name
        );
        // The populations' trees and features may change a few blocks.
        assert!(
            found * 100 >= near * 97,
            "{} at {c:?}: {found} of {near} built blocks in the sketch",
            village.name
        );
        // A level-4 node (256 blocks) over it, all air, shows the village.
        let key = CubeKey {
            level: 4,
            x: c[0].div_euclid(256),
            y: c[1].div_euclid(256),
            z: c[2].div_euclid(256),
        };
        let blank = CubeNode::uniform(
            key,
            Voxel {
                state: horizon_world::registry::BlockStateId(air),
                biome: 0,
            },
        );
        let (drawn, _) = far.overlay(blank);
        let shown = (0..crate::lod::cube::VOLUME)
            .filter(|&i| drawn.at(i).state.0 != air)
            .count();
        assert!(
            shown > 0,
            "{} at {c:?}: nothing in the far node",
            village.name
        );
        drop(level);
        let _ = std::fs::remove_dir_all(&f.dir);
    }

    /// With every structure switched off there are none.
    #[test]
    fn structures_switched_off_make_none() {
        let Some(f) = Fixture::new("structures-off") else {
            return;
        };
        let mut s = horizon_world::cubic::custom::CustomGeneratorSettings::defaults();
        for v in horizon_world::cubic::custom::settings::OVERWORLD_STRUCTURE_SETS {
            s.set_structure_enabled(v.name, false);
        }
        let level = f.level_with_data(CubicKind::Custom, s.to_json_compact());
        assert!(level.generation().structures.is_none());
        let on = f.level_with_data(CubicKind::Custom, String::new());
        assert!(
            on.generation().structures.is_some(),
            "the defaults have structures"
        );
        let _ = std::fs::remove_dir_all(&f.dir);
    }

    /// Custom Cubic's structures near the origin: the starts within
    /// `HORIZON_STRUCTURE_PROBE` blocks (default 1,024), then the cubes
    /// around the nearest village (or the nearest start) made, with what was
    /// placed in them: block counts, block entities, entities.
    #[test]
    #[ignore = "a probe: run with HORIZON_TEST_RESOURCES"]
    fn cubic_structures_probe() {
        let Some(f) = Fixture::new("structures") else {
            eprintln!("no HORIZON_TEST_RESOURCES: skipped");
            return;
        };
        let settings = std::env::var_os("HORIZON_CUBE_BENCH_SETTINGS")
            .map(|p| std::fs::read_to_string(p).expect("a readable settings file"))
            .unwrap_or_default();
        let level = f.level_with_data(CubicKind::Custom, settings);
        let structures = level
            .generation()
            .structures
            .clone()
            .expect("Custom Cubic has structures");
        println!("sets: {}", structures.set_names().join(", "));
        {
            let g = level.generation().generator.clone();
            let t = std::time::Instant::now();
            let mut sum = 0i64;
            for i in 0..16 {
                let tops = g.chunk_tops(312 + (i % 4), 437 + (i / 4));
                sum += tops.iter().map(|&t| i64::from(t.max(0))).sum::<i64>();
            }
            println!(
                "chunk_tops: {:.1} us per column (sum {sum})",
                t.elapsed().as_secs_f64() * 1e6 / 4096.0
            );
        }
        let r: i32 = std::env::var("HORIZON_STRUCTURE_PROBE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1024);
        let t = std::time::Instant::now();
        let mut starts = structures.touching([-r, -r], [r, r]);
        println!(
            "{} starts within {r} blocks ({:.2} s)",
            starts.len(),
            t.elapsed().as_secs_f64()
        );
        starts.sort_by_key(|s| {
            let c = s.bounding_box.center();
            i64::from(c[0]).pow(2) + i64::from(c[2]).pow(2)
        });
        let mut by_name: BTreeMap<String, usize> = BTreeMap::new();
        for s in &starts {
            *by_name.entry(s.name.clone()).or_default() += 1;
        }
        for (name, n) in &by_name {
            println!("  {name}: {n}");
        }
        for s in starts.iter().take(12) {
            let b = s.bounding_box;
            println!(
                "  {} chunk {:?} box {:?}..{:?} pieces {}",
                s.name,
                (s.chunk.x, s.chunk.z),
                b.min,
                b.max,
                s.pieces.len()
            );
        }
        let pick = std::env::var("HORIZON_STRUCTURE_PICK").unwrap_or_else(|_| "village".into());
        let Some(target) = starts
            .iter()
            .find(|s| s.name.contains(&pick))
            .or_else(|| starts.first())
        else {
            return;
        };
        let b = target.bounding_box;
        println!(
            "making the cubes of {} at {:?}..{:?}",
            target.name, b.min, b.max
        );
        let t = std::time::Instant::now();
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut block_entities = 0;
        let mut entities = 0;
        let mut cubes = 0;
        let mut states = [0u32; 4096];
        for cy in (b.min[1] >> 4) - 1..=(b.max[1] >> 4) + 1 {
            for cz in b.min[2] >> 4..=b.max[2] >> 4 {
                for cx in b.min[0] >> 4..=b.max[0] >> 4 {
                    let cube = level.make_cube(SectionPos::new(cx, cy, cz));
                    cubes += 1;
                    block_entities += cube.block_entities.len();
                    entities += cube.entities.len();
                    cube.section.unpack(&mut states);
                    for &s in &states {
                        let name = f
                            .assets
                            .registry
                            .state(horizon_world::registry::BlockStateId(s))
                            .map_or_else(|| "?".to_owned(), |st| st.name.clone());
                        *counts.entry(name).or_default() += 1;
                    }
                }
            }
        }
        println!(
            "{cubes} cubes in {:.2} s: {block_entities} block entities, {entities} entities",
            t.elapsed().as_secs_f64()
        );
        let mut counts: Vec<(String, usize)> = counts.into_iter().collect();
        counts.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
        for (name, n) in counts.iter().take(40) {
            println!("  {name}: {n}");
        }
        drop(level);
        let _ = std::fs::remove_dir_all(&f.dir);
    }

    /// The scratch level goes in the system's temporary folder (`TMPDIR`).
    /// `HORIZON_CUBE_BENCH_SETTINGS`: a cubicgen.json to generate with
    /// instead of the defaults (a world's own, to see what it costs).
    #[test]
    #[ignore = "a benchmark: tools/cube_load_bench.py"]
    fn cube_load_bench() {
        let Some(f) = Fixture::new("bench") else {
            eprintln!("no HORIZON_TEST_RESOURCES: skipped");
            return;
        };
        let spec = std::env::var("HORIZON_CUBE_BENCH").unwrap_or_else(|_| "4,-4,8,1".into());
        let v: Vec<i32> = spec
            .split(',')
            .map(|s| s.trim().parse().expect("HORIZON_CUBE_BENCH: four integers"))
            .collect();
        let (r, y0, y1, threads) = (v[0], v[1], v[2], v[3].max(1) as usize);
        let settings = std::env::var_os("HORIZON_CUBE_BENCH_SETTINGS")
            .map(|p| {
                std::fs::read_to_string(p).expect("HORIZON_CUBE_BENCH_SETTINGS: a readable file")
            })
            .unwrap_or_default();
        // `HORIZON_CUBE_BENCH_NO_STRUCTURES`: the preset with every structure
        // set off (to see what structures cost).
        let settings = if std::env::var_os("HORIZON_CUBE_BENCH_NO_STRUCTURES").is_some() {
            let mut s = horizon_world::cubic::custom::CustomGeneratorSettings::defaults();
            for v in horizon_world::cubic::custom::settings::OVERWORLD_STRUCTURE_SETS {
                s.set_structure_enabled(v.name, false);
            }
            s.to_json_compact()
        } else {
            settings
        };
        // `HORIZON_CUBE_BENCH_DATA`: generate with 26.3's data (biomes,
        // vegetation, structures), as the game does.
        let level = if std::env::var_os("HORIZON_CUBE_BENCH_DATA").is_some() {
            f.level_with_data(CubicKind::Custom, settings)
        } else {
            f.level_with(CubicKind::Custom, settings)
        };
        // `HORIZON_CUBE_BENCH_AT`: "X,Z", the cube column the block of cubes
        // is centred on (default the origin's).
        let at: Vec<i32> = std::env::var("HORIZON_CUBE_BENCH_AT")
            .map(|s| {
                s.split(',')
                    .map(|v| v.trim().parse().expect("HORIZON_CUBE_BENCH_AT: X,Z"))
                    .collect()
            })
            .unwrap_or_else(|_| vec![0, 0]);
        let mut cubes = Vec::new();
        for y in y0..=y1 {
            for z in -r..=r {
                for x in -r..=r {
                    cubes.push(SectionPos::new(at[0] + x, y, at[1] + z));
                }
            }
        }
        let start = std::time::Instant::now();
        let made: Vec<LoadedCube> = if threads == 1 {
            cubes.iter().map(|&p| level.make_cube(p)).collect()
        } else {
            // `HORIZON_CUBE_BENCH_ORDER`: "cubes" (default) hands out one cube at a
            // time; "columns" a whole column (as the game loads them); "checker"
            // whole columns in four rounds by x and z parity, so the columns made
            // at once are not neighbours (their populations overlap less).
            let order = std::env::var("HORIZON_CUBE_BENCH_ORDER").unwrap_or_default();
            let per_column = (y1 - y0 + 1) as usize;
            let mut jobs: Vec<Vec<usize>> = if order == "columns" || order == "checker" {
                let side = (2 * r + 1) as usize;
                let mut columns: Vec<(usize, usize)> =
                    (0..side * side).map(|c| (c % side, c / side)).collect();
                if order == "checker" {
                    columns.sort_by_key(|&(x, z)| (z % 2) * 2 + x % 2);
                }
                columns
                    .into_iter()
                    .map(|(x, z)| {
                        (0..per_column)
                            .map(|y| y * side * side + z * side + x)
                            .collect()
                    })
                    .collect()
            } else {
                (0..cubes.len()).map(|i| vec![i]).collect()
            };
            jobs.reverse();
            let jobs = Mutex::new(jobs);
            let slots: Vec<Mutex<Option<LoadedCube>>> =
                (0..cubes.len()).map(|_| Mutex::new(None)).collect();
            std::thread::scope(|scope| {
                for _ in 0..threads {
                    scope.spawn(|| {
                        loop {
                            let Some(job) = jobs.lock().unwrap().pop() else {
                                break;
                            };
                            for i in job {
                                *slots[i].lock().unwrap() = Some(level.make_cube(cubes[i]));
                            }
                        }
                    });
                }
            });
            slots
                .into_iter()
                .map(|slot| slot.into_inner().unwrap().expect("every cube made"))
                .collect()
        };
        let seconds = start.elapsed().as_secs_f64();
        // FNV-1a over each cube's position and its 4,096 block states.
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut eat = |v: u32| {
            for b in v.to_le_bytes() {
                hash = (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        let mut states = [0u32; 4096];
        for cube in &made {
            eat(cube.pos.x as u32);
            eat(cube.pos.y as u32);
            eat(cube.pos.z as u32);
            cube.section.unpack(&mut states);
            for &state in &states {
                eat(state);
            }
        }
        let pops = level.population_stats();
        println!(
            "CUBE_BENCH {{\"cubes\":{},\"seconds\":{:.4},\"ms_per_cube\":{:.4},\"hash\":\"{:016x}\",\"populations\":{},\"populate_micros\":{:.1},\"generated\":{},\"generate_micros\":{:.1},\"threads\":{}}}",
            made.len(),
            seconds,
            seconds * 1000.0 / made.len() as f64,
            hash,
            pops.populations,
            pops.populate_micros,
            pops.generated,
            pops.generate_micros,
            threads
        );
        drop(made);
        drop(level);
        let _ = std::fs::remove_dir_all(&f.dir);
    }

    // ---------------------------------------------------------------- Earth's first window

    /// A tile store over synthetic terrain, caching in a folder of its own.
    fn synthetic_store(
        name: &str,
        fetcher: Arc<horizon_earth::testing::MemoryFetcher>,
    ) -> Arc<horizon_earth::TileStore> {
        let dir = std::env::temp_dir().join(format!(
            "horizon-earth-window-{name}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        Arc::new(horizon_earth::TileStore::new(&dir, fetcher, 16))
    }

    /// The first cube the window holds and the last, in blocks.
    fn blocks_held(window: (i32, i32)) -> (i32, i32) {
        (window.0, window.0 + window.1 - 1)
    }

    #[test]
    fn a_new_earth_world_over_a_high_summit_opens_its_window_on_the_summit() {
        use horizon_world::cubic::earth::EarthSettings;
        // A 1 block per metre world whose origin stands about 8,700 m up.
        let summit =
            |lat: f64, lon: f64| 8700.0 + 20.0 * (lat * 2000.0).sin() + 10.0 * (lon * 3000.0).cos();
        let mut settings = EarthSettings::local_at(27.9881, 86.925);
        settings.metres_per_block = 1.0;
        let store = synthetic_store(
            "summit",
            Arc::new(horizon_earth::testing::MemoryFetcher::new(summit)),
        );
        let window = earth_window(&settings, store, None).expect("a window");
        assert_eq!(window.0 % 16, 0);
        assert_eq!(window.1 % 16, 0);
        assert_eq!(window.1, window_cubes(i32::from(DEFAULT_VERTICAL)) * 16);
        // The ground at the origin, from the terrain function alone (the tiles interpolate between
        // pixels, a few blocks off); the player stands on it. The window reaches the vertical
        // distance (V cubes) below and above that, and not much further.
        let ground = summit(27.9881, 86.925).floor() as i32;
        let v = i32::from(DEFAULT_VERTICAL) * 16;
        let (low, high) = blocks_held(window);
        assert!(
            low <= ground - 4 - v,
            "window starts at {low}, ground {ground}"
        );
        assert!(
            high >= ground + 4 + v,
            "window ends at {high}, ground {ground}"
        );
        assert!(
            low > ground - v - 64 && high < ground + v + 64,
            "{low}..{high}"
        );
    }

    #[test]
    fn a_new_earth_world_over_a_sunken_origin_opens_its_window_on_the_water() {
        use horizon_world::cubic::earth::EarthSettings;
        let mut settings = EarthSettings::local_at(10.0, 20.0);
        // The sea is high up and the sea floor 200 m under it: the player stands on the water.
        settings.sea_level_y = 5000;
        let store = synthetic_store(
            "sunken",
            Arc::new(horizon_earth::testing::MemoryFetcher::new(|_, _| -200.0)),
        );
        let window = earth_window(&settings, store, None).expect("a window");
        let (low, high) = blocks_held(window);
        let v = i32::from(DEFAULT_VERTICAL) * 16;
        assert!(low <= 5000 - v && high >= 5000 + v, "{low}..{high}");
        assert!(low > 5000 - v - 64 && high < 5000 + v + 64);
    }

    #[test]
    fn an_earth_world_without_its_origin_tile_keeps_the_default_window() {
        use horizon_world::cubic::earth::EarthSettings;
        let fetcher = Arc::new(horizon_earth::testing::MemoryFetcher::new(|_, _| 100.0));
        fetcher.fail_with(Some(horizon_earth::FetchError::Other("no network".into())));
        let store = synthetic_store("offline", fetcher);
        assert_eq!(
            earth_window(&EarthSettings::local_at(46.0, 7.5), store, None),
            None
        );
    }

    #[test]
    fn a_player_already_somewhere_decides_an_earth_window_over_the_spawn() {
        use horizon_world::cubic::earth::EarthSettings;
        let store = synthetic_store(
            "player",
            Arc::new(horizon_earth::testing::MemoryFetcher::new(|_, _| 300.0)),
        );
        let window = earth_window(&EarthSettings::local_at(46.0, 7.5), store, Some(1234)).unwrap();
        let (low, high) = blocks_held(window);
        assert!(low <= 1234 && 1234 <= high);
        assert_eq!(
            window_cube_range(window_of_cubes(
                LevelShape::OVERWORLD,
                (low >> 4, high >> 4)
            )),
            (low >> 4, high >> 4)
        );
    }

    #[test]
    fn a_saved_earth_window_is_kept_and_other_types_are_left_alone() {
        let dir =
            std::env::temp_dir().join(format!("horizon-earth-saved-window-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("horizon_cubic.json"),
            r#"{"cubic":true,"type":"earth","window_min_y":9856,"window_height":304}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("cubicgen.json"),
            r#"{"originLatitude":27.9881,"originLongitude":86.925,"tileUrl":"http://127.0.0.1:9/{z}/{x}/{y}.png"}"#,
        )
        .unwrap();
        let shapes = cubic_shapes(&dir, crate::chunk::LevelShapes::VANILLA);
        assert_eq!(
            (shapes.overworld.min_y, shapes.overworld.height),
            (9856, 304)
        );
        // A Custom world with no window has none chosen for it.
        std::fs::write(
            dir.join("horizon_cubic.json"),
            r#"{"cubic":true,"type":"custom"}"#,
        )
        .unwrap();
        assert_eq!(earth_first_window(&dir), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ---------------------------------------------------------------- Earth

    use horizon_earth::testing::MemoryFetcher;
    use horizon_world::cubic::earth::EarthSettings;

    /// Land at about 300 m with 40 m ripples a couple of hundred metres across.
    fn hills(lat: f64, lon: f64) -> f64 {
        300.0 + 40.0 * (lat * 3000.0).sin() + 25.0 * (lon * 4000.0).cos()
    }

    fn earth_settings() -> EarthSettings {
        let mut s = EarthSettings::local_at(46.0, 7.5);
        s.metres_per_block = 2.0;
        s.sea_level_y = 63;
        s
    }

    /// The block height the surface should be at the origin, worked out from the terrain function alone.
    fn origin_surface() -> i32 {
        63 + (hills(46.0, 7.5) / 2.0).floor() as i32
    }

    fn block_at(level: &CubicLevel, x: i32, y: i32, z: i32) -> u32 {
        let cube = level.make_cube(SectionPos::new(x >> 4, y >> 4, z >> 4));
        cube.section
            .get(((y & 15) << 8) as usize | ((z & 15) << 4) as usize | (x & 15) as usize)
    }

    #[test]
    fn an_earth_level_spawns_at_the_origin_on_the_surface() {
        let Some(f) = Fixture::new("earth-spawn") else {
            return;
        };
        let level = f.earth_level(&earth_settings(), Arc::new(MemoryFetcher::new(hills)));
        assert_eq!(level.kind(), CubicKind::Earth);
        let ((cx, cz), y) = level.spawn_origin().expect("a spawn");
        assert_eq!((cx, cz), (0, 0));
        let surface = origin_surface();
        assert!(
            (y - 1 - surface).abs() <= 2,
            "the player stands at {y}, over a surface near {surface}"
        );
        // The blocks agree: grass under the feet, air at them.
        assert_eq!(
            block_at(&level, 0, y - 1, 0),
            f.state("minecraft:grass_block")
        );
        assert_eq!(block_at(&level, 0, y, 0), f.state("minecraft:air"));
        assert_eq!(level.earth_spawn_origin().unwrap().unwrap(), ((0, 0), y));
    }

    #[test]
    fn a_world_map_level_spawns_at_the_picked_place_not_at_block_zero() {
        let Some(f) = Fixture::new("earth-worldmap-spawn") else {
            return;
        };
        let settings = EarthSettings {
            map: horizon_world::cubic::earth::EarthMap::World,
            ..earth_settings()
        };
        // The place's own blocks on the one map: x = R lon, z = -R lat.
        let r = horizon_earth::WorldMap::new(2.0).radius_blocks();
        let (px, pz) = (
            (r * 7.5f64.to_radians()).floor() as i32,
            (-r * 46.0f64.to_radians()).floor() as i32,
        );
        let (ox, oz) = settings.origin_block().unwrap();
        assert!(
            (ox - px).abs() <= 1 && (oz - pz).abs() <= 1,
            "{ox},{oz} vs {px},{pz}"
        );
        let (px, pz) = (ox, oz);
        let level = f.earth_level(&settings, Arc::new(MemoryFetcher::new(hills)));
        let ((cx, cz), y) = level.spawn_origin().expect("a spawn");
        assert_eq!((cx, cz), (px >> 4, pz >> 4));
        let surface = origin_surface();
        assert!(
            (y - 1 - surface).abs() <= 2,
            "the player stands at {y}, over a surface near {surface}"
        );
    }

    #[test]
    fn an_earth_spawn_high_up_stands_on_the_ground_inside_the_first_window() {
        let Some(f) = Fixture::new("earth-high-spawn") else {
            return;
        };
        let summit =
            |lat: f64, lon: f64| 8700.0 + 20.0 * (lat * 2000.0).sin() + 10.0 * (lon * 3000.0).cos();
        let mut settings = EarthSettings::local_at(27.9881, 86.925);
        settings.metres_per_block = 1.0;
        let level = f.earth_level(&settings, Arc::new(MemoryFetcher::new(summit)));
        let (_, y) = level.spawn_origin().expect("a spawn");
        let ground = summit(27.9881, 86.925).floor() as i32;
        assert!(
            (y - 1 - ground).abs() <= 4,
            "the player stands at {y}, ground {ground}"
        );
        // Solid ground under the feet, air at them, and both inside the window a new world opens with.
        assert_ne!(block_at(&level, 0, y - 1, 0), f.state("minecraft:air"));
        assert_eq!(block_at(&level, 0, y, 0), f.state("minecraft:air"));
        let store = level
            .generation()
            .earth
            .as_ref()
            .unwrap()
            .tiles
            .store
            .clone();
        let window = earth_window(&settings, store, None).unwrap();
        let (low, high) = blocks_held(window);
        assert!(low < y && y <= high, "{y} outside {low}..{high}");
    }

    #[test]
    fn an_earth_spawn_over_the_sea_stands_on_the_water() {
        let Some(f) = Fixture::new("earth-sea-spawn") else {
            return;
        };
        let ocean = |_: f64, _: f64| -200.0;
        let level = f.earth_level(&earth_settings(), Arc::new(MemoryFetcher::new(ocean)));
        let (_, y) = level.spawn_origin().expect("a spawn");
        // The sea is at 63 (its top water block is 62): the player is on it.
        assert_eq!(y, 63);
        assert_eq!(block_at(&level, 0, 62, 0), f.state("minecraft:water"));
        assert_eq!(block_at(&level, 0, 63, 0), f.state("minecraft:air"));
    }

    #[test]
    fn an_earth_spawn_says_why_when_the_origin_has_no_tile() {
        let Some(f) = Fixture::new("earth-no-spawn") else {
            return;
        };
        let fetcher = Arc::new(MemoryFetcher::new(hills));
        fetcher.fail_with(Some(horizon_earth::FetchError::Other(
            "tile downloads are off".into(),
        )));
        let level = f.earth_level(&earth_settings(), fetcher);
        let error = level.earth_spawn_origin().unwrap().unwrap_err();
        assert!(error.contains("tile downloads are off"), "{error}");
        assert!(error.contains("origin"), "{error}");
        assert_eq!(level.spawn_origin(), None);
    }

    #[test]
    fn an_earth_cube_over_a_refused_tile_is_made_and_the_spawn_still_says_why() {
        let Some(f) = Fixture::new("earth-refused") else {
            return;
        };
        let fetcher = Arc::new(MemoryFetcher::new(hills));
        fetcher.fail_with(Some(horizon_earth::FetchError::Refused(
            "you have not approved downloads from the tile server".into(),
        )));
        let level = Arc::new(f.earth_level(&earth_settings(), fetcher));
        // What a reopened world does for the player's saved position: make the cubes around it. With a
        // tile that cannot come this used to wait for ever; a watchdog turns that into a failure.
        let watchdog = {
            let level = level.clone();
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_secs(10));
                level.cancel_generation();
            })
        };
        let at = SectionPos::new(300, 3, 300);
        let cube = level.make_cube(at);
        assert!(
            !level.generation_cancelled(),
            "the cube waited for its tile"
        );
        assert!(cube.generated);
        assert_eq!(block_at(&level, 4800, 50, 4800), f.state("minecraft:water"));
        drop(watchdog);
        // The spawn is the one place that says why instead: a world with no tile at its origin has nowhere to
        // start, which is not the same as a sea.
        let error = level.earth_spawn_origin().unwrap().unwrap_err();
        assert!(error.contains("not approved"), "{error}");
        assert_eq!(level.spawn_origin(), None);
    }

    #[test]
    fn an_earth_cube_at_the_surface_follows_the_terrain_rule() {
        let Some(f) = Fixture::new("earth-surface") else {
            return;
        };
        let level = f.earth_level(&earth_settings(), Arc::new(MemoryFetcher::new(hills)));
        let (_, stand) = level.spawn_origin().unwrap();
        let s = stand - 1;
        let name = |n: &str| f.state(n);
        // Stone from four below the surface down, soil between, grass on top, then sky.
        assert_eq!(block_at(&level, 0, s, 0), name("minecraft:grass_block"));
        for y in s - 3..s {
            assert_eq!(block_at(&level, 0, y, 0), name("minecraft:dirt"), "y {y}");
        }
        for y in [s - 4, s - 5, s - 40] {
            assert_eq!(block_at(&level, 0, y, 0), name("minecraft:stone"), "y {y}");
        }
        for y in [s + 1, s + 2, s + 60] {
            assert_eq!(block_at(&level, 0, y, 0), name("minecraft:air"), "y {y}");
        }
        // The column is a plains one, and a generated cube is not a saved one.
        assert_eq!(level.biome_id_at(0, 0), f.biomes.id("minecraft:plains"));
        let at = SectionPos::new(0, s >> 4, 0);
        assert!(level.make_cube(at).generated);
        assert!(level.read(at).is_none());
    }

    #[test]
    fn earth_cubes_high_in_the_sky_and_deep_underground_are_uniform_and_shared() {
        let Some(f) = Fixture::new("earth-uniform") else {
            return;
        };
        let level = f.earth_level(&earth_settings(), Arc::new(MemoryFetcher::new(hills)));
        let section = |x, y, z| level.make_cube(SectionPos::new(x, y, z)).section;
        let (a, b) = (section(0, 200, 0), section(5, 300, -3));
        assert!(a.same_as(&b));
        assert_eq!(a.get(0), f.state("minecraft:air"));
        assert_eq!(a.get(4095), f.state("minecraft:air"));
        let (c, d) = (section(0, -100, 0), section(-4, -300, 7));
        assert!(c.same_as(&d));
        assert_eq!(c.get(0), f.state("minecraft:stone"));
        assert_eq!(c.get(2048), f.state("minecraft:stone"));
        // They are the same section, not equal copies.
        assert!(Arc::ptr_eq(&section(1, 250, 1), &section(2, 251, 2)));
    }

    #[test]
    fn an_earth_world_file_round_trips_and_its_cubes_are_never_populated() {
        let Some(f) = Fixture::new("earth-world-file") else {
            return;
        };
        crate::cubic::mark_cubic_world(&f.dir).unwrap();
        let settings = earth_settings();
        crate::cubic_settings::save_world_generation(
            &f.dir,
            CubicKind::Earth,
            &settings.to_json_compact(),
        )
        .unwrap();
        let generation = CubicGeneration::of_world(&f.dir);
        assert_eq!(generation.kind, CubicKind::Earth);
        assert_eq!(
            EarthSettings::from_json(&generation.settings_json).unwrap(),
            settings
        );
        assert!(!crate::cubic_gen::needs_population(
            CubicKind::Earth,
            SectionPos::new(0, 5, 0)
        ));
        assert!(!crate::cubic_gen::needs_population(
            CubicKind::Earth,
            SectionPos::new(9, -90, 4)
        ));
    }

    /// Logs and leaves above the ground in the 3 x 3 cube columns around the
    /// origin, at the surface's cube and the one above it.
    fn tree_blocks(f: &Fixture, level: &CubicLevel) -> usize {
        let surface = origin_surface();
        let tree = |name: &str| name.ends_with("_log") || name.ends_with("_leaves");
        let mut count = 0;
        for cx in -1..=1 {
            for cz in -1..=1 {
                for cy in [surface >> 4, (surface >> 4) + 1] {
                    let cube = level.make_cube(SectionPos::new(cx, cy, cz));
                    for i in 0..4096 {
                        let state = horizon_world::registry::BlockStateId(cube.section.get(i));
                        if (f.assets.registry.state(state)).is_some_and(|s| tree(&s.name)) {
                            count += 1;
                        }
                    }
                }
            }
        }
        count
    }

    #[test]
    fn an_earth_world_with_vegetation_grows_trees_on_tree_cover_and_one_without_the_key_grows_none()
    {
        use horizon_earth::testing::MemoryLandCover;
        use horizon_earth::{LandCoverStore, WorldCoverFile};
        let Some(f) = Fixture::new("earth-trees") else {
            return;
        };
        let land_of = |settings: &EarthSettings, code: u8| {
            let mut land = MemoryLandCover::new();
            for (dlat, dlon) in [(-0.7, -0.7), (-0.7, 0.7), (0.7, -0.7), (0.7, 0.7)] {
                if let Some(file) = WorldCoverFile::containing(46.0 + dlat, 7.5 + dlon) {
                    land = land.with_classes(file, 384, 96, 2, move |_, _| code);
                }
            }
            let fetcher: Arc<dyn horizon_earth::LandCoverFetcher> = Arc::new(land);
            settings
                .land_cover_source(
                    Arc::new(LandCoverStore::new(f.dir.join(format!("land-{code}")), 64)),
                    fetcher,
                )
                .unwrap()
        };
        // Tree cover (ESA class 10) with vegetation on: the population runs and grows trees.
        let mut settings = earth_settings();
        settings.land_cover = true;
        settings.vegetation = true;
        let level = f.earth_level_with(
            &settings,
            Arc::new(MemoryFetcher::new(hills)),
            Some(land_of(&settings, 10)),
            Some(f.data()),
        );
        assert!(level.generation().vegetation.is_some());
        assert!(
            level
                .generation()
                .needs_population(SectionPos::new(0, 5, 0))
        );
        let forest = tree_blocks(&f, &level);
        assert!(
            forest > 50,
            "a forest grows trees: {forest} log and leaf blocks"
        );
        drop(level);
        // The same forest in a world whose file has no `vegetation` key: nothing to populate.
        let Some(g) = Fixture::new("earth-no-trees") else {
            return;
        };
        let mut old = earth_settings();
        old.land_cover = true;
        // Structures are on by default and populate on their own.
        old.structures = false;
        let level = g.earth_level_with(
            &old,
            Arc::new(MemoryFetcher::new(hills)),
            Some(land_of(&old, 10)),
            Some(g.data()),
        );
        assert!(level.generation().vegetation.is_none());
        assert!(
            !level
                .generation()
                .needs_population(SectionPos::new(0, 5, 0))
        );
        assert_eq!(tree_blocks(&g, &level), 0);
        // Vegetation without land cover grows nothing, and the settings in force say so (the far-view key).
        let Some(h) = Fixture::new("earth-no-land") else {
            return;
        };
        let mut no_land = earth_settings();
        no_land.vegetation = true;
        let level = h.earth_level_with(
            &no_land,
            Arc::new(MemoryFetcher::new(hills)),
            None,
            Some(h.data()),
        );
        assert!(level.generation().vegetation.is_none());
        let earth = level.generation().earth.as_ref().unwrap();
        assert!(!earth.settings.vegetation);
        // Snow runs in the vegetation's population: without vegetation in force it is off in the settings in force.
        let Some(i) = Fixture::new("earth-no-veg-snow") else {
            return;
        };
        no_land.snow = true;
        let level = i.earth_level_with(
            &no_land,
            Arc::new(MemoryFetcher::new(hills)),
            None,
            Some(i.data()),
        );
        assert!(!level.generation().earth.as_ref().unwrap().settings.snow);
    }

    /// The `minecraft:snow` and `minecraft:ice` blocks in the 3 x 3 cube columns around the origin at `lat`,
    /// from the cube under the surface to two above it.
    fn snow_blocks(f: &Fixture, level: &CubicLevel, lat: f64) -> (usize, usize) {
        let surface = 63 + (hills(lat, 7.5) / 2.0).floor() as i32;
        let (mut snow, mut ice) = (0, 0);
        for cy in [surface >> 4, (surface >> 4) + 1, (surface >> 4) + 2] {
            for cx in -1..=1 {
                for cz in -1..=1 {
                    let cube = level.make_cube(SectionPos::new(cx, cy, cz));
                    for i in 0..4096 {
                        let state = horizon_world::registry::BlockStateId(cube.section.get(i));
                        match f.assets.registry.state(state).map(|s| s.name.as_str()) {
                            Some("minecraft:snow") => snow += 1,
                            Some("minecraft:ice") => ice += 1,
                            _ => {}
                        }
                    }
                }
            }
        }
        (snow, ice)
    }

    #[test]
    fn an_earth_world_with_snow_covers_a_cold_forest_and_one_without_the_key_or_in_a_warm_place_has_none()
     {
        use horizon_earth::testing::MemoryLandCover;
        use horizon_earth::{LandCoverStore, WorldCoverFile};
        let Some(f) = Fixture::new("earth-snow") else {
            return;
        };
        // Tree cover at `lat` (70 degrees north is snowy taiga, 46 a forest), with `snow` as asked.
        let make = |f: &Fixture, lat: f64, snow: bool| {
            let mut settings = EarthSettings::local_at(lat, 7.5);
            settings.metres_per_block = 2.0;
            settings.sea_level_y = 63;
            settings.land_cover = true;
            settings.vegetation = true;
            settings.snow = snow;
            let mut land = MemoryLandCover::new();
            for (dlat, dlon) in [(-0.7, -0.7), (-0.7, 0.7), (0.7, -0.7), (0.7, 0.7)] {
                if let Some(file) = WorldCoverFile::containing(lat + dlat, 7.5 + dlon) {
                    land = land.with_classes(file, 384, 96, 2, |_, _| 10);
                }
            }
            let fetcher: Arc<dyn horizon_earth::LandCoverFetcher> = Arc::new(land);
            let source = settings
                .land_cover_source(
                    Arc::new(LandCoverStore::new(
                        f.dir.join(format!("land-{lat}-{snow}")),
                        64,
                    )),
                    fetcher,
                )
                .unwrap();
            f.earth_level_with(
                &settings,
                Arc::new(MemoryFetcher::new(hills)),
                Some(source),
                Some(f.data()),
            )
        };
        // Snow on: the layer lies on the ground and the spruces, and the settings in force keep the key.
        let level = make(&f, 70.0, true);
        assert!(level.generation().earth.as_ref().unwrap().settings.snow);
        let (snow, ice) = snow_blocks(&f, &level, 70.0);
        assert!(snow > 500, "a cold forest under snow: {snow} snow blocks");
        assert_eq!(ice, 0);
        drop(level);
        // The same forest in a world whose file has no `snow` key: no snow (the old look).
        let Some(g) = Fixture::new("earth-no-snow") else {
            return;
        };
        let level = make(&g, 70.0, false);
        assert!(!level.generation().earth.as_ref().unwrap().settings.snow);
        assert_eq!(snow_blocks(&g, &level, 70.0), (0, 0));
        drop(level);
        // A warm place with snow on is no different from one without it.
        let Some(h) = Fixture::new("earth-warm-snow") else {
            return;
        };
        let level = make(&h, 46.0, true);
        assert_eq!(snow_blocks(&h, &level, 46.0), (0, 0));
    }

    #[test]
    fn what_an_earth_generator_made_after_it_was_cancelled_is_never_kept_or_saved() {
        let Some(f) = Fixture::new("earth-cancel") else {
            return;
        };
        let fetcher = Arc::new(MemoryFetcher::new(hills));
        fetcher.fail_with(Some(horizon_earth::FetchError::Temporary(
            "no route".into(),
        )));
        let level = f.earth_level(&earth_settings(), fetcher);
        let pos = SectionPos::new(0, 13, 0);
        let worker = {
            let level = level.clone();
            std::thread::spawn(move || {
                let started = std::time::Instant::now();
                (level.make_cube(pos), started.elapsed())
            })
        };
        // The worker is stuck waiting for a tile that does not come.
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert!(!worker.is_finished());
        level.cancel_generation();
        let (cube, waited) = worker.join().unwrap();
        assert!(waited < std::time::Duration::from_secs(3), "{waited:?}");
        assert!(level.generation_cancelled());
        // It made air in place of terrain, which the level did not keep...
        assert_eq!(cube.section.get(0), f.state("minecraft:air"));
        assert!(level.pop.cached(pos).is_none());
        // ... and a save that would write the generator's cube, for the entities in it, writes nothing.
        level.save_cube_entities(pos, vec![mob(1, 13.0 * 16.0 + 2.0)]);
        level.flush();
        assert!(level.read(pos).is_none());
        // Nor is the sky cover cached.
        let _ = level.sky_cover(0, 0, level.window());
        assert!(level.surfaces.lock().unwrap().is_empty());
    }

    #[test]
    fn an_earth_level_that_downloads_follows_the_players_and_stops_at_shutdown() {
        let Some(f) = Fixture::new("earth-follow") else {
            return;
        };
        let fetcher = Arc::new(MemoryFetcher::new(hills));
        let level = f.earth_level(&earth_settings(), fetcher.clone());
        let earth = level.generation().generator.clone();
        level.follow_players(&[(0, 0)], 3, 0);
        assert!(wait_until(|| fetcher.fetch_count() > 0));
        assert!(wait_until(|| earth
            .earth_generator()
            .unwrap()
            .missing_tiles(-100, -100, 100, 100)
            .is_empty()));
        level.cancel_generation();
        std::thread::sleep(std::time::Duration::from_millis(100));
        let count = fetcher.fetch_count();
        level.follow_players(&[(4000, 4000)], 3, 0);
        std::thread::sleep(std::time::Duration::from_millis(300));
        assert_eq!(fetcher.fetch_count(), count, "a stopped prefetcher fetched");
    }

    #[test]
    fn the_far_cache_of_an_earth_level_ignores_the_tile_server_but_not_the_place() {
        let mut a = earth_settings();
        let mut b = a.clone();
        b.tile_url = "https://tiles.example.com/{z}/{x}/{y}.png".into();
        b.allow_downloads = true;
        assert_eq!(earth_terrain_text(&a), earth_terrain_text(&b));
        a.origin_latitude += 0.01;
        assert_ne!(earth_terrain_text(&a), earth_terrain_text(&b));
        let mut c = earth_settings();
        c.vertical_exaggeration = 2.0;
        assert_ne!(
            earth_terrain_text(&c),
            earth_terrain_text(&earth_settings())
        );
    }
}
