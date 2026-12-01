//! Custom Cubic's and Earth's structures and ore meteors in the far view
//! (docs/cubic-v2-plan.md, "Far view: the owner's decisions and later work",
//! item 4).
//!
//! The far view first draws its terrain without structures, as before. Once
//! every planned node is drawn ([`LateContent::view`] says so), a background
//! thread at idle priority looks for structure starts around the camera,
//! nearest and in front first. It asks the planner only at the chunks where
//! a set can start one ([`CubicStructures::candidates`]; sets fewer than
//! [`MIN_SPACING`] chunks apart, mineshafts and buried treasure, stay
//! underground and are left out). No chunk is generated for it.
//!
//! A start found is *sketched*. Every population area its columns cross is
//! placed by the near terrain's own code ([`CubicStructures::place`]) into a
//! scratch copy of the generator's cubes. The blocks it changes, other than
//! to air, are the structure's voxels. The far nodes over the start's box
//! are then made again with those voxels ([`FarStructures::overlay`]):
//! * Level 0 takes them exactly.
//! * A coarser voxel shows the structure's most common block when the
//!   structure fills at least 1/64 of it, whatever the terrain there (built
//!   blocks win over natural ones, as item 5 asks). A voxel of air also needs
//!   the structure's blocks in it to span [`AIR_SPAN`] of its height, so the
//!   one layer of a sunken ruin that pokes out of the sea does not stand up as
//!   a whole coarse voxel (a lump 8 or 16 blocks tall in the far sea).
//!
//! The nodes' kept copies on disk are erased under the structure, so they
//! are rebuilt with it. Villages, temples and monuments thus fill in over
//! time.
//!
//! # Earth
//!
//! An Earth world with structures on gets the same sketch: its starts come
//! from the same planner on the real ground (`cubic::earth::structure_ground`),
//! and the scratch cubes are the Earth generator's. Earth's far trees are its
//! own (`cubic_lod::earth`), so nothing here grows them.
//!
//! # Meteors
//!
//! Ore meteors (`cubic::ores::meteors`) load by exactly the same rules: the
//! same search (a 32-block region with a meteor is taken in its turn by
//! distance, like a start), the same scratch copy of the owner cube's
//! population window, placed by the near terrain's own code
//! ([`CustomCubicGenerator::place_meteors`]), the same voxels (the blocks it
//! changes: body, core and rim), the same 1/64 rule and the same erase of
//! the kept nodes. Its crater's dug air is drawn too, so the near world takes
//! over with no jump: level 0 exactly, a coarser voxel when the dug air fills
//! half of it (craters fade out with distance). Structures hand over no dug
//! air (their digs are mostly underground, where they would only add hidden
//! far faces). Buried meteors stay underground and are left out, like
//! mineshafts.
//!
//! # Trees
//!
//! Trees fill in the same way, after the terrain and at the same idle
//! priority, a 256-block cell at a time, nearest first (a cell and a
//! structure start are taken in order of distance). For every population
//! area of the cell with a surface, the near terrain's own population
//! ([`CustomCubicGenerator::populate`] with the vegetation hook) runs on
//! scratch cubes at the surface's height. The tree blocks it grows into open
//! air (logs, leaves, stems, mushroom and wart blocks: [`FarTrees::states`])
//! are the cell's sketch, drawn by the rules above. Trees reach
//! [`TREE_RADIUS`] blocks; past that a tree is a fraction of a voxel. A tree
//! a neighbouring population grew first can stand where the scratch grows
//! another, so a few trees differ from the near terrain's.
//!
//! Height-map tiles (levels 12 and up) are left as they are. A tile column
//! spans 4,096 blocks or more, many times the largest structure, so a
//! structure changes neither a tile's heights nor its materials.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};

use horizon_core::position::{ChunkPos, SectionPos};
use horizon_world::cubic::custom::CustomCubicGenerator;
use horizon_world::cubic::custom::biomes::BiomeColumns;
use horizon_world::cubic::custom::populate::CubeWorld;
use horizon_world::cubic::custom::rng::JRandom;
use horizon_world::cubic::custom::structures::CubicStructures;
use horizon_world::cubic::custom::vegetation::Vegetation;
use horizon_world::registry::BlockStateId;
use horizon_world::worldgen::structure::start::StructureStart;

use crate::lod::cube::{CubeKey, CubeNode, LateContent, VOLUME, Voxel};
use crate::lod::cube_cache::CubeLodCache;

/// Placement sectors this many chunks apart or more are searched (see the
/// module docs).
pub const MIN_SPACING: i32 = 8;
/// How far around the camera starts are looked for, in blocks, at most (the
/// far distance when it is less).
const RADIUS: f64 = 4096.0;
/// The search starts again around the camera when it moved this far.
const RESEARCH: f64 = 512.0;
/// Sketched blocks kept, at most (4 bytes each): the farthest sketches go
/// first.
const MAX_BLOCKS: usize = 8 << 20;
/// Side of the index's cells, in blocks.
const CELL: i32 = 256;
/// How far around the camera trees are sketched, in blocks, at most.
pub const TREE_RADIUS: f64 = 1024.0;
/// Population cubes sketched for one area at most (a steep area's surface
/// spans several).
const TREE_CUBES: i32 = 4;
/// Side of a meteor's region, in blocks (`cubic::ores::meteors`).
const METEOR_REGION: i32 = 32;
/// A start whose box spans more cubes than this is sketched without the
/// terrain's heights around it (its box's own).
const MAX_CUBES: usize = 16_384;

/// One structure's voxels: the blocks its placement changes (but to air), by
/// cube, each `index << 20 | state` with the cube's `y << 8 | z << 4 | x`
/// index.
pub struct Sketch {
    min: [i32; 3],
    max: [i32; 3],
    cubes: Vec<(SectionPos, Box<[u32]>)>,
    /// The cell of a sketch of trees.
    trees: Option<(i32, i32)>,
}

impl Sketch {
    fn blocks(&self) -> usize {
        self.cubes.iter().map(|(_, b)| b.len()).sum()
    }

    fn touches(&self, min: [i32; 3], max: [i32; 3]) -> bool {
        (0..3).all(|i| self.min[i] <= max[i] && self.max[i] >= min[i])
    }
}

#[derive(Default)]
struct Index {
    sketches: HashMap<u64, Arc<Sketch>>,
    cells: HashMap<(i32, i32), Vec<u64>>,
    blocks: usize,
    next: u64,
}

impl Index {
    fn cells_of(min: [i32; 3], max: [i32; 3]) -> impl Iterator<Item = (i32, i32)> {
        let (x0, x1) = (min[0].div_euclid(CELL), max[0].div_euclid(CELL));
        let (z0, z1) = (min[2].div_euclid(CELL), max[2].div_euclid(CELL));
        (x0..=x1).flat_map(move |x| (z0..=z1).map(move |z| (x, z)))
    }

    fn insert(&mut self, sketch: Sketch) {
        let id = self.next;
        self.next += 1;
        for cell in Self::cells_of(sketch.min, sketch.max) {
            self.cells.entry(cell).or_default().push(id);
        }
        self.blocks += sketch.blocks();
        self.sketches.insert(id, Arc::new(sketch));
    }

    fn remove(&mut self, id: u64) {
        let Some(sketch) = self.sketches.remove(&id) else {
            return;
        };
        self.blocks -= sketch.blocks();
        for cell in Self::cells_of(sketch.min, sketch.max) {
            if let Some(ids) = self.cells.get_mut(&cell) {
                ids.retain(|&i| i != id);
                if ids.is_empty() {
                    self.cells.remove(&cell);
                }
            }
        }
    }

    fn touching(&self, min: [i32; 3], max: [i32; 3]) -> Vec<Arc<Sketch>> {
        // A box wider than the index (a coarse node high up: millions of blocks, billions of
        // cells) looks at the sketches themselves.
        let cells = |a: i32, b: i32| i64::from(b.div_euclid(CELL)) - i64::from(a.div_euclid(CELL)) + 1;
        if cells(min[0], max[0]) * cells(min[2], max[2]) > self.cells.len() as i64 {
            return (self.sketches.values())
                .filter(|s| s.touches(min, max))
                .cloned()
                .collect();
        }
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for cell in Self::cells_of(min, max) {
            for id in self.cells.get(&cell).into_iter().flatten() {
                if seen.insert(*id) {
                    let sketch = &self.sketches[id];
                    if sketch.touches(min, max) {
                        out.push(sketch.clone());
                    }
                }
            }
        }
        out
    }
}

/// What a level's far view grows trees with.
pub struct FarTrees {
    pub vegetation: Arc<Vegetation>,
    /// The biomes the vegetation reads (the generation's own source).
    pub columns: Arc<dyn BiomeColumns>,
    /// The block states the far view shows of what the vegetation grows.
    pub states: HashSet<u32>,
}

impl FarTrees {
    /// The states of trees and huge fungi and mushrooms (by block name), of
    /// `registry`.
    pub fn tree_states(registry: &horizon_world::registry::BlockRegistry) -> HashSet<u32> {
        let tree = |name: &str| {
            let name = name.split_once(':').map_or(name, |(_, n)| n);
            [
                "_leaves",
                "_log",
                "_wood",
                "_stem",
                "_hyphae",
                "mushroom_block",
                "wart_block",
            ]
            .iter()
            .any(|end| name.ends_with(end))
                || name == "shroomlight"
        };
        (0..registry.len() as u32)
            .filter(|&id| (registry.state(BlockStateId(id))).is_some_and(|state| tree(&state.name)))
            .collect()
    }
}

#[derive(Clone, Copy, Default)]
struct View {
    camera: [f64; 3],
    forward: [f64; 3],
    radius: f64,
    complete: bool,
    known: bool,
}

struct Inner {
    /// The level's structures (none: only its meteors are sketched).
    structures: Option<Arc<CubicStructures>>,
    trees: Option<FarTrees>,
    generator: Arc<CustomCubicGenerator>,
    /// Whether the generator places ore meteors.
    meteors: bool,
    cache: Option<Arc<CubeLodCache>>,
    air: u32,
    /// The sea's (and lakes') water state, when the level has one.
    water: Option<u32>,
    view: Mutex<View>,
    wake: Condvar,
    stop: AtomicBool,
    index: RwLock<Index>,
    /// Sketches in the index (read without the lock on every node).
    count: AtomicUsize,
    refreshes: Mutex<Vec<([i32; 3], [i32; 3])>>,
    started: AtomicBool,
    /// Meteors and structures logged so far (the first few, to find one).
    said: [AtomicUsize; 2],
}

/// A cubic level's structures for its far view: the background search, the
/// sketches it made, and their voxels for the far nodes. Shared by the far
/// samplers; the search stops when the last one goes.
pub struct FarStructures {
    inner: Arc<Inner>,
}

impl Drop for FarStructures {
    fn drop(&mut self) {
        self.inner.stop.store(true, Ordering::Relaxed);
        self.inner.wake.notify_all();
    }
}

impl FarStructures {
    /// The far content of a level with `structures` and/or ore meteors (the
    /// generator's), or `None` when it has neither. `trees` needs the
    /// structures (their ground).
    pub fn new(
        structures: Option<Arc<CubicStructures>>,
        trees: Option<FarTrees>,
        generator: Arc<CustomCubicGenerator>,
        cache: Option<Arc<CubeLodCache>>,
        air: u32,
        water: Option<u32>,
    ) -> Option<Arc<Self>> {
        let meteors = generator.has_meteors();
        if structures.is_none() && !meteors {
            return None;
        }
        Some(Arc::new(Self {
            inner: Arc::new(Inner {
                trees: trees.filter(|_| structures.is_some()),
                structures,
                generator,
                meteors,
                cache,
                air,
                water,
                view: Mutex::default(),
                wake: Condvar::new(),
                stop: AtomicBool::new(false),
                index: RwLock::default(),
                count: AtomicUsize::new(0),
                refreshes: Mutex::default(),
                started: AtomicBool::new(false),
                said: Default::default(),
            }),
        }))
    }

    /// Whether a sketch has blocks in the node `key` (cheap when there is
    /// none).
    pub fn touches(&self, key: CubeKey) -> bool {
        if self.inner.count.load(Ordering::Relaxed) == 0 {
            return false;
        }
        let (min, max) = key_box(key);
        let sketches = self.inner.index.read().unwrap().touching(min, max);
        sketches.iter().any(|s| {
            s.cubes.iter().any(|(p, _)| {
                let o = [p.x * 16, p.y * 16, p.z * 16];
                (0..3).all(|i| o[i] <= max[i] && o[i] + 15 >= min[i])
            })
        })
    }

    /// `node` with the voxels of the sketches over it (the module docs'
    /// rules), and whether they changed it.
    pub fn overlay(&self, node: CubeNode) -> (CubeNode, bool) {
        if self.inner.count.load(Ordering::Relaxed) == 0 {
            return (node, false);
        }
        let key = node.key;
        let (min, max) = key_box(key);
        let sketches = self.inner.index.read().unwrap().touching(min, max);
        if sketches.is_empty() {
            return (node, false);
        }
        overlay(node, &sketches, self.inner.air, self.inner.water)
    }

    /// Sketches `start` now (for tests and probes): its voxels go in the
    /// index as the search's would.
    pub fn sketch_now(&self, start: &StructureStart) -> bool {
        match sketch(&self.inner, start) {
            Some(s) => {
                self.inner.index.write().unwrap().insert(s);
                self.inner.count.fetch_add(1, Ordering::Relaxed);
                true
            }
            None => false,
        }
    }

    /// Sketches the meteor of the 32-block region `region` now (for tests and
    /// probes), as the search would.
    pub fn sketch_meteor_now(&self, region: (i32, i32)) -> bool {
        match sketch_meteor(&self.inner, region) {
            Some(s) => {
                add(&self.inner, s);
                true
            }
            None => false,
        }
    }

    /// Sketches the trees of the 256-block cell `cell` now (for tests and
    /// probes), as the search would.
    pub fn sketch_trees_now(&self, cell: (i32, i32)) -> bool {
        match sketch_trees(&self.inner, cell) {
            Some(s) => {
                self.inner.index.write().unwrap().insert(s);
                self.inner.count.fetch_add(1, Ordering::Relaxed);
                true
            }
            None => false,
        }
    }

    /// The sketched blocks in `min..=max` (inclusive), for tests and probes.
    pub fn sketched(&self, min: [i32; 3], max: [i32; 3]) -> Vec<([i32; 3], u32)> {
        let index = self.inner.index.read().unwrap();
        let mut out = Vec::new();
        for sketch in index.touching(min, max) {
            for (pos, blocks) in &sketch.cubes {
                for &b in blocks.iter() {
                    let i = (b >> 20) as i32;
                    let p = [
                        pos.x * 16 + (i & 15),
                        pos.y * 16 + (i >> 8),
                        pos.z * 16 + (i >> 4 & 15),
                    ];
                    if (0..3).all(|a| (min[a]..=max[a]).contains(&p[a])) {
                        out.push((p, b & 0xF_FFFF));
                    }
                }
            }
        }
        out
    }

    fn start_search(&self) {
        if self.inner.started.swap(true, Ordering::Relaxed) {
            return;
        }
        let inner = self.inner.clone();
        if let Err(e) = std::thread::Builder::new()
            .name("Cube far structures".into())
            .spawn(move || {
                horizon_threads::idle_current();
                search(&inner);
            })
        {
            log::warn!("Horizon: no far structures: {e}");
        }
    }
}

impl LateContent for FarStructures {
    fn view(&self, camera: [f64; 3], forward: [f64; 3], max_distance: f64, complete: bool) {
        self.start_search();
        let mut view = self.inner.view.lock().unwrap();
        let woke = complete && !view.complete;
        *view = View {
            camera,
            forward,
            radius: max_distance.min(RADIUS),
            complete,
            known: true,
        };
        drop(view);
        if woke {
            self.inner.wake.notify_all();
        }
    }

    fn take_refreshes(&self) -> Vec<([i32; 3], [i32; 3])> {
        std::mem::take(&mut *self.inner.refreshes.lock().unwrap())
    }
}

/// A node's box of blocks (inclusive).
fn key_box(key: CubeKey) -> ([i32; 3], [i32; 3]) {
    let o = key.origin();
    let size = key.size();
    (o, o.map(|v| v.saturating_add(size - 1)))
}

/// A refresh box: blocks `min..=max`, inclusive.
type Box3 = ([i32; 3], [i32; 3]);

/// The extents of every node, at every level, that crosses `b`.
fn node_boxes(b: Box3) -> Vec<Box3> {
    let mut out = Vec::new();
    for level in 0..=crate::lod::cube::MAX_CUBE_LEVEL {
        let size = 16i64 << level;
        let span = |i: usize| {
            let lo = i64::from(b.0[i]).div_euclid(size) as i32;
            let hi = i64::from(b.1[i]).div_euclid(size) as i32;
            lo..=hi
        };
        for x in span(0) {
            for y in span(1) {
                for z in span(2) {
                    out.push(key_box(CubeKey::new(level, x, y, z)));
                }
            }
        }
    }
    out
}

/// A sketch's node given back by the producer (about to split) is handed
/// out again after this long, if still drawn (as the second pass does).
const SKETCH_DEFER: std::time::Duration = std::time::Duration::from_millis(500);

/// One late content for a far view that has a second pass of its own (an
/// Earth world's, `cubic_lod::refine`) and these sketches. The second pass
/// hands out exact node extents; a sketch's box is handed out as the extents
/// of the nodes crossing it at every level, so the producer remakes the drawn
/// ones (the others are no drawn node's and are dropped). Everything else is
/// the second pass's.
pub struct WithSecondPass {
    pass: Arc<dyn LateContent>,
    far: Arc<FarStructures>,
    state: Mutex<PassState>,
}

#[derive(Default)]
struct PassState {
    /// The second pass's boxes in the last take (its own to hear about).
    pass_boxes: HashSet<Box3>,
    /// The sketches' node boxes in the last take.
    ours: HashSet<Box3>,
    /// Sketch node boxes given back, and when.
    later: Vec<(std::time::Instant, Box3)>,
}

impl WithSecondPass {
    pub fn new(pass: Arc<dyn LateContent>, far: Arc<FarStructures>) -> Arc<Self> {
        Arc::new(Self {
            pass,
            far,
            state: Mutex::default(),
        })
    }

    /// Of `boxes`, the second pass's (to tell it) and the sketches'.
    fn split(&self, boxes: &[Box3]) -> (Vec<Box3>, Vec<Box3>) {
        let s = self.state.lock().unwrap();
        boxes
            .iter()
            .copied()
            .partition(|b| s.pass_boxes.contains(b) || !s.ours.contains(b))
    }
}

impl LateContent for WithSecondPass {
    fn view(&self, camera: [f64; 3], forward: [f64; 3], max_distance: f64, complete: bool) {
        self.pass.view(camera, forward, max_distance, complete);
        self.far.view(camera, forward, max_distance, complete);
    }

    fn take_refreshes(&self) -> Vec<Box3> {
        let mut out = self.pass.take_refreshes();
        let mut s = self.state.lock().unwrap();
        s.pass_boxes = out.iter().copied().collect();
        s.ours.clear();
        let now = std::time::Instant::now();
        let (due, wait): (Vec<_>, Vec<_>) = (std::mem::take(&mut s.later).into_iter())
            .partition(|(at, _)| now.duration_since(*at) >= SKETCH_DEFER);
        s.later = wait;
        let mut ours: Vec<Box3> = due.into_iter().map(|(_, b)| b).collect();
        for b in self.far.take_refreshes() {
            ours.extend(node_boxes(b));
        }
        for b in ours {
            if s.ours.insert(b) && !s.pass_boxes.contains(&b) {
                out.push(b);
            }
        }
        out
    }

    fn not_drawn(&self, boxes: &[Box3]) {
        let (pass, _) = self.split(boxes);
        if !pass.is_empty() {
            self.pass.not_drawn(&pass);
        }
    }

    fn exact(&self) -> bool {
        true
    }

    fn coarse_first(&self, keys: &[CubeKey], all: bool) {
        self.pass.coarse_first(keys, all);
    }

    fn wants_coarse_first(&self) -> bool {
        self.pass.wants_coarse_first()
    }

    fn not_now(&self, boxes: &[Box3]) {
        let (pass, ours) = self.split(boxes);
        if !pass.is_empty() {
            self.pass.not_now(&pass);
        }
        let now = std::time::Instant::now();
        let mut s = self.state.lock().unwrap();
        s.later.extend(ours.into_iter().map(|b| (now, b)));
    }
}

/// The search (see the module docs), until the samplers are gone.
fn search(inner: &Inner) {
    let mut visited: HashSet<(i32, i32)> = HashSet::new();
    let mut seen: HashSet<(usize, i32, i32)> = HashSet::new();
    let mut todo: Vec<(f64, ChunkPos)> = Vec::new();
    let mut grown: HashSet<(i32, i32)> = HashSet::new();
    let mut cells: Vec<(f64, (i32, i32))> = Vec::new();
    // Meteor regions sketched, and those to look at (the next one last).
    let mut struck: HashSet<(i32, i32)> = HashSet::new();
    let mut rocks: Vec<(f64, (i32, i32))> = Vec::new();
    // The cells grown since the queue was last empty, and since when.
    let mut growing: Option<(std::time::Instant, usize)> = None;
    let mut around: Option<[f64; 3]> = None;
    loop {
        // Wait for a complete far view.
        let view = {
            let mut view = inner.view.lock().unwrap();
            while !inner.stop.load(Ordering::Relaxed) && !(view.known && view.complete) {
                view = inner
                    .wake
                    .wait_timeout(view, std::time::Duration::from_millis(500))
                    .unwrap()
                    .0;
            }
            *view
        };
        if inner.stop.load(Ordering::Relaxed) {
            return;
        }
        let moved = around.is_none_or(|a| {
            let (dx, dz) = (a[0] - view.camera[0], a[2] - view.camera[2]);
            (dx * dx + dz * dz).sqrt() > RESEARCH
        });
        if moved {
            around = Some(view.camera);
            todo = candidates(inner, &view, &visited);
            forget_far(
                inner,
                &view,
                &mut visited,
                &mut seen,
                &mut grown,
                &mut struck,
            );
            cells = tree_cells(inner, &view, &grown);
            rocks = meteor_regions(inner, &view, &struck);
        }
        // A meteor in its turn by distance, as a start is.
        let rock_first = rocks.last().is_some_and(|rock| {
            todo.last().is_none_or(|start| rock.0 <= start.0)
                && cells.last().is_none_or(|cell| rock.0 <= cell.0)
        });
        if rock_first {
            if let Some((_, region)) = rocks.pop()
                && struck.insert(region)
                && let Some(sketch) = sketch_meteor(inner, region)
            {
                // The first few, to find one in game.
                if inner.said[0].fetch_add(1, Ordering::Relaxed) < 8 {
                    let mid = [0, 1, 2].map(|i| (sketch.min[i] + sketch.max[i]) / 2);
                    log::info!("Horizon: far meteor sketched near {mid:?}");
                }
                add(inner, sketch);
            }
            continue;
        }
        // The nearer of the next start's chunk and the next cell of trees.
        let trees_first = match (todo.last(), cells.last()) {
            (_, None) => false,
            (None, Some(_)) => true,
            (Some(start), Some(cell)) => cell.0 < start.0,
        };
        if trees_first {
            let Some((_, cell)) = cells.pop() else {
                continue;
            };
            if grown.insert(cell) {
                growing.get_or_insert((std::time::Instant::now(), 0)).1 += 1;
                if let Some(sketch) = sketch_trees(inner, cell) {
                    add(inner, sketch);
                }
            }
            if cells.is_empty()
                && let Some((since, count)) = growing.take()
            {
                log::info!(
                    "Horizon: far trees: {count} cells of {CELL} blocks grown in {:.1} s",
                    since.elapsed().as_secs_f64()
                );
            }
            continue;
        }
        let Some((_, chunk)) = todo.pop() else {
            // All found here: wait for the camera to move on.
            let view = inner.view.lock().unwrap();
            let _ = inner
                .wake
                .wait_timeout(view, std::time::Duration::from_millis(1000));
            continue;
        };
        if !visited.insert((chunk.x, chunk.z)) {
            continue;
        }
        let Some(structures) = &inner.structures else {
            continue;
        };
        for start in structures.starts_at(chunk).iter() {
            if !seen.insert((start.structure, start.chunk.x, start.chunk.z)) {
                continue;
            }
            if let Some(sketch) = sketch(inner, start) {
                if inner.said[1].fetch_add(1, Ordering::Relaxed) < 12 {
                    let b = start.bounding_box;
                    log::info!(
                        "Horizon: far {} sketched at {:?}",
                        structures.structure_name(start.structure),
                        [0, 1, 2].map(|i| (b.min[i] + b.max[i]) / 2)
                    );
                }
                add(inner, sketch);
            }
        }
    }
}

/// A sketch the search made: into the index, and its nodes made again.
fn add(inner: &Inner, sketch: Sketch) {
    // An Earth generator shut down reads air for its tiles: what it sketched
    // then is not the world's.
    if (inner.generator.earth_generator()).is_some_and(|e| e.is_cancelled()) {
        return;
    }
    // The kept nodes under it are made again, with it.
    if let Some(cache) = &inner.cache {
        for (pos, _) in &sketch.cubes {
            cache.invalidate(*pos);
        }
    }
    let bounds = (sketch.min, sketch.max);
    inner.index.write().unwrap().insert(sketch);
    inner.count.fetch_add(1, Ordering::Relaxed);
    inner.refreshes.lock().unwrap().push(bounds);
}

/// The search's order: the distance from the camera, up to three times it
/// behind the camera (1 straight ahead).
fn weight(view: &View, dx: f64, dz: f64) -> f64 {
    let (fx, fz) = (view.forward[0], view.forward[2]);
    let flen = (fx * fx + fz * fz).sqrt();
    let d = (dx * dx + dz * dz).sqrt();
    let behind = if flen > 0.0 && d > 0.0 {
        2.0 - (dx * fx + dz * fz) / (d * flen)
    } else {
        1.0
    };
    d * behind
}

/// The cells of trees around the camera not grown yet, the next one last
/// (as [`candidates`]); none without vegetation.
/// The meteor regions around the camera not sketched yet, the next one last
/// (as [`candidates`], within the same radius); none without meteors.
fn meteor_regions(
    inner: &Inner,
    view: &View,
    struck: &HashSet<(i32, i32)>,
) -> Vec<(f64, (i32, i32))> {
    if !inner.meteors {
        return Vec::new();
    }
    let r = view.radius.max(0.0);
    let (cx, cz) = (view.camera[0], view.camera[2]);
    let block = |v: f64| (v.floor() as i64).clamp(-(1 << 30), 1 << 30) as i32;
    let mut found: Vec<(f64, (i32, i32))> = (inner.generator)
        .meteor_regions(block(cx - r), block(cz - r), block(cx + r), block(cz + r))
        .into_iter()
        .filter(|region| !struck.contains(region))
        .filter_map(|(rx, rz)| {
            let (dx, dz) = (
                f64::from(rx * METEOR_REGION + METEOR_REGION / 2) - cx,
                f64::from(rz * METEOR_REGION + METEOR_REGION / 2) - cz,
            );
            if (dx * dx + dz * dz).sqrt() > r {
                return None;
            }
            Some((weight(view, dx, dz), (rx, rz)))
        })
        .collect();
    found.sort_by(|a, b| b.0.total_cmp(&a.0));
    found
}

fn tree_cells(inner: &Inner, view: &View, grown: &HashSet<(i32, i32)>) -> Vec<(f64, (i32, i32))> {
    if inner.trees.is_none() {
        return Vec::new();
    }
    let r = view.radius.clamp(0.0, TREE_RADIUS);
    let (cx, cz) = (view.camera[0], view.camera[2]);
    let cell = |v: f64| ((v.floor() as i64).clamp(-(1 << 30), 1 << 30) as i32).div_euclid(CELL);
    let mut found = Vec::new();
    for x in cell(cx - r)..=cell(cx + r) {
        for z in cell(cz - r)..=cell(cz + r) {
            if grown.contains(&(x, z)) {
                continue;
            }
            // From the cell's nearest point.
            let near = |c: f64, lo: i32| c.clamp(f64::from(lo * CELL), f64::from(lo * CELL + CELL));
            let (dx, dz) = (near(cx, x) - cx, near(cz, z) - cz);
            if (dx * dx + dz * dz).sqrt() > r {
                continue;
            }
            // A cell's middle sets which way it lies.
            let (mx, mz) = (
                f64::from(x * CELL + CELL / 2) - cx,
                f64::from(z * CELL + CELL / 2) - cz,
            );
            let d = (dx * dx + dz * dz).sqrt();
            let m = (mx * mx + mz * mz).sqrt().max(1.0);
            found.push((weight(view, mx / m * d, mz / m * d), (x, z)));
        }
    }
    found.sort_by(|a, b| b.0.total_cmp(&a.0));
    found
}

/// The candidate chunks around the camera not visited yet, the next one
/// last: nearest first, those in front before those behind.
fn candidates(inner: &Inner, view: &View, visited: &HashSet<(i32, i32)>) -> Vec<(f64, ChunkPos)> {
    let r = view.radius.max(0.0);
    let (cx, cz) = (view.camera[0], view.camera[2]);
    let chunk = |v: f64| (v.floor() as i64).clamp(-(1 << 30), 1 << 30) as i32 >> 4;
    let min = ChunkPos::new(chunk(cx - r), chunk(cz - r));
    let max = ChunkPos::new(chunk(cx + r), chunk(cz + r));
    let Some(structures) = &inner.structures else {
        return Vec::new();
    };
    let mut found: Vec<(f64, ChunkPos)> = (structures.candidates(min, max, MIN_SPACING))
        .into_iter()
        .filter(|c| !visited.contains(&(c.x, c.z)))
        .filter_map(|c| {
            let (dx, dz) = (f64::from(c.x * 16 + 8) - cx, f64::from(c.z * 16 + 8) - cz);
            if (dx * dx + dz * dz).sqrt() > r {
                return None;
            }
            Some((weight(view, dx, dz), c))
        })
        .collect();
    found.sort_by(|a, b| b.0.total_cmp(&a.0));
    found
}

/// Drops the sketches past twice the radius when the index is over its
/// size, farthest first (their chunks can be found again).
fn forget_far(
    inner: &Inner,
    view: &View,
    visited: &mut HashSet<(i32, i32)>,
    seen: &mut HashSet<(usize, i32, i32)>,
    grown: &mut HashSet<(i32, i32)>,
    struck: &mut HashSet<(i32, i32)>,
) {
    let mut index = inner.index.write().unwrap();
    if index.blocks <= MAX_BLOCKS {
        return;
    }
    let distance = |s: &Sketch| {
        let (x, z) = (
            f64::from(s.min[0] / 2 + s.max[0] / 2) - view.camera[0],
            f64::from(s.min[2] / 2 + s.max[2] / 2) - view.camera[2],
        );
        (x * x + z * z).sqrt()
    };
    let mut far: Vec<(f64, u64)> = (index.sketches.iter())
        .map(|(&id, s)| (distance(s), id))
        .filter(|(d, _)| *d > 2.0 * view.radius)
        .collect();
    far.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (_, id) in far {
        if index.blocks <= MAX_BLOCKS / 2 {
            break;
        }
        if let Some(cell) = index.sketches.get(&id).and_then(|s| s.trees) {
            grown.remove(&cell);
        }
        index.remove(id);
        inner.count.fetch_sub(1, Ordering::Relaxed);
    }
    // Let the search find what it dropped when the camera comes back.
    visited.clear();
    seen.clear();
    struck.clear();
}

/// The blocks a start's placement changes (see the module docs), or `None`
/// when it places none.
fn sketch(inner: &Inner, start: &StructureStart) -> Option<Sketch> {
    let structures = inner.structures.as_ref()?;
    let b = start.bounding_box;
    // Pieces that settle on the ground leave their box's heights: the
    // terrain's around the box count too.
    let (mut y0, mut y1) = (b.min[1], b.max[1]);
    let span = |lo: i32, hi: i32| i64::from(((hi - 8) >> 4) - ((lo - 8) >> 4) + 1);
    let columns = span(b.min[0], b.max[0]) * span(b.min[2], b.max[2]);
    let mid = [(b.min[0] + b.max[0]) / 2, (b.min[2] + b.max[2]) / 2];
    for (x, z) in [
        (b.min[0], b.min[2]),
        (b.max[0], b.min[2]),
        (b.min[0], b.max[2]),
        (b.max[0], b.max[2]),
        (mid[0], mid[1]),
    ] {
        let top = structures.column_top(x, z);
        if top > horizon_world::cubic::custom::NO_TOP
            && columns * span(y0.min(top - 16), y1.max(top + 32)) <= MAX_CUBES as i64
        {
            y0 = y0.min(top - 16);
            y1 = y1.max(top + 32);
        }
    }
    let mut terrain: HashMap<SectionPos, Arc<[u32; 4096]>> = HashMap::new();
    let mut changed: HashMap<SectionPos, Vec<u32>> = HashMap::new();
    for cy in (y0 - 8) >> 4..=(y1 - 8) >> 4 {
        for cz in (b.min[2] - 8) >> 4..=(b.max[2] - 8) >> 4 {
            for cx in (b.min[0] - 8) >> 4..=(b.max[0] - 8) >> 4 {
                let cube = SectionPos::new(cx, cy, cz);
                let mut world = Scratch::new(inner, cube, &mut terrain);
                structures.place(cube, &mut world);
                for (p, state) in world.writes {
                    let inside = (b.min[0]..=b.max[0]).contains(&p[0])
                        && (b.min[2]..=b.max[2]).contains(&p[2]);
                    let pos = SectionPos::new(p[0] >> 4, p[1] >> 4, p[2] >> 4);
                    let i = ((p[1] & 15) << 8 | (p[2] & 15) << 4 | (p[0] & 15)) as u32;
                    if inside
                        && state != inner.air
                        && state != 0
                        && terrain[&pos][i as usize] != state
                    {
                        changed.entry(pos).or_default().push(i << 20 | state);
                    }
                }
            }
        }
        // Cubes below the ones still to place are done with.
        terrain.retain(|p, _| p.y >= cy);
    }
    to_sketch(changed, None)
}

/// A sketch of the blocks `changed` (by cube, `index << 20 | state`, the last
/// write of a block last), or `None` for none.
fn to_sketch(changed: HashMap<SectionPos, Vec<u32>>, trees: Option<(i32, i32)>) -> Option<Sketch> {
    if changed.is_empty() {
        return None;
    }
    let mut min = [i32::MAX; 3];
    let mut max = [i32::MIN; 3];
    let cubes = changed
        .into_iter()
        .map(|(pos, mut blocks)| {
            // The last write of a block wins.
            blocks.reverse();
            let mut once = HashSet::new();
            blocks.retain(|b| once.insert(b >> 20));
            for (i, v) in [pos.x, pos.y, pos.z].into_iter().enumerate() {
                min[i] = min[i].min(v * 16);
                max[i] = max[i].max(v * 16 + 15);
            }
            (pos, blocks.into_boxed_slice())
        })
        .collect();
    Some(Sketch {
        min,
        max,
        cubes,
        trees,
    })
}

/// The meteor of the 32-block region `region` (the module docs' "Meteors"):
/// the blocks its owner cube's placement changes over the generator's
/// terrain, the crater's dug air too. `None` for none, a buried one, or one that changes
/// nothing.
fn sketch_meteor(inner: &Inner, region: (i32, i32)) -> Option<Sketch> {
    let (owner, spot) = inner.generator.meteor_of_region(region.0, region.1)?;
    if spot.placement == "buried" {
        return None;
    }
    let mut terrain: HashMap<SectionPos, Arc<[u32; 4096]>> = HashMap::new();
    let mut world = Scratch::new(inner, owner, &mut terrain);
    inner.generator.place_meteors(owner, &mut world);
    let mut changed: HashMap<SectionPos, Vec<u32>> = HashMap::new();
    let mut once = HashSet::new();
    for &(p, _) in &world.writes {
        if !once.insert(p) {
            continue;
        }
        // The block it ends as (the crater dug, then the body set).
        let state = world.block(p);
        let pos = SectionPos::new(p[0] >> 4, p[1] >> 4, p[2] >> 4);
        let i = ((p[1] & 15) << 8 | (p[2] & 15) << 4 | (p[0] & 15)) as u32;
        if terrain[&pos][i as usize] != state {
            changed.entry(pos).or_default().push(i << 20 | state);
        }
    }
    to_sketch(changed, None)
}

/// The trees of the 256-block cell `cell` (the module docs' "Trees"), or
/// `None` when none grows there or the level has no vegetation.
fn sketch_trees(inner: &Inner, cell: (i32, i32)) -> Option<Sketch> {
    let trees = inner.trees.as_ref()?;
    let structures = inner.structures.as_ref()?;
    let per_side = CELL / 16;
    let mut terrain: HashMap<SectionPos, Arc<[u32; 4096]>> = HashMap::new();
    let mut changed: HashMap<SectionPos, Vec<u32>> = HashMap::new();
    // Population cube `p` decorates the area from `p * 16 + 8`: the cell's
    // areas are those of its chunks.
    for pz in cell.1 * per_side..(cell.1 + 1) * per_side {
        for px in cell.0 * per_side..(cell.0 + 1) * per_side {
            let (x0, z0) = (px * 16 + 8, pz * 16 + 8);
            // Where a plant stands (on the topmost solid block), at the area's
            // corners and middle.
            let tops: Vec<i32> = [(0, 0), (15, 0), (0, 15), (15, 15), (8, 8)]
                .iter()
                .map(|&(dx, dz)| structures.column_top(x0 + dx, z0 + dz))
                .filter(|&top| top > horizon_world::cubic::custom::NO_TOP)
                .map(|top| (top + 1 - 8) >> 4)
                .collect();
            let (Some(&lo), Some(&hi)) = (tops.iter().min(), tops.iter().max()) else {
                continue;
            };
            for py in lo..=hi.min(lo + TREE_CUBES - 1) {
                let cube = SectionPos::new(px, py, pz);
                let mut world = TreeWorld {
                    scratch: Scratch::new(inner, cube, &mut terrain),
                    trees,
                };
                inner.generator.populate(cube, &mut world);
                for (p, state) in world.scratch.writes {
                    if !trees.states.contains(&state) {
                        continue;
                    }
                    let pos = SectionPos::new(p[0] >> 4, p[1] >> 4, p[2] >> 4);
                    let i = ((p[1] & 15) << 8 | (p[2] & 15) << 4 | (p[0] & 15)) as u32;
                    // Grown into open air, not over the terrain's own blocks.
                    if terrain[&pos][i as usize] == inner.air {
                        changed.entry(pos).or_default().push(i << 20 | state);
                    }
                }
            }
        }
        // The next row of areas reads from the next row of cubes on.
        terrain.retain(|p, _| p.z > pz);
    }
    to_sketch(changed, Some(cell))
}

/// A population's scratch cubes with the vegetation hook: what the near
/// terrain's population does there, without the structures (sketched apart).
struct TreeWorld<'a> {
    scratch: Scratch,
    trees: &'a FarTrees,
}

impl CubeWorld for TreeWorld<'_> {
    fn block(&self, p: [i32; 3]) -> u32 {
        self.scratch.block(p)
    }
    fn set_block(&mut self, p: [i32; 3], state: u32) {
        self.scratch.set_block(p, state);
    }
    fn decorate_surface(&mut self, cube: SectionPos, random: &mut JRandom) {
        let columns = self.trees.columns.clone();
        (self.trees.vegetation).decorate(cube, random, &mut self.scratch, &*columns);
    }
}

/// A population's 2 x 2 x 2 cubes from the generator (terrain and carvers),
/// for a placement whose writes are kept.
struct Scratch {
    origin: [i32; 3],
    cubes: [Box<[u32; 4096]>; 8],
    writes: Vec<([i32; 3], u32)>,
}

impl Scratch {
    fn new(
        inner: &Inner,
        cube: SectionPos,
        terrain: &mut HashMap<SectionPos, Arc<[u32; 4096]>>,
    ) -> Self {
        let cubes = std::array::from_fn(|d| {
            let pos = SectionPos::new(
                cube.x + (d as i32 & 1),
                cube.y + (d as i32 >> 1 & 1),
                cube.z + (d as i32 >> 2 & 1),
            );
            let blocks = terrain.entry(pos).or_insert_with(|| {
                let mut out = Box::new([0u32; 4096]);
                inner.generator.generate(pos, &mut out);
                Arc::from(out)
            });
            Box::new(**blocks)
        });
        Self {
            origin: [cube.x * 16, cube.y * 16, cube.z * 16],
            cubes,
            writes: Vec::new(),
        }
    }

    fn slot(&self, p: [i32; 3]) -> Option<(usize, usize)> {
        let l = [0, 1, 2].map(|i| p[i].wrapping_sub(self.origin[i]));
        if l.iter().any(|v| !(0..32).contains(v)) {
            return None;
        }
        let d = (l[0] >> 4 | (l[1] >> 4) << 1 | (l[2] >> 4) << 2) as usize;
        Some((
            d,
            ((l[1] & 15) << 8 | (l[2] & 15) << 4 | (l[0] & 15)) as usize,
        ))
    }
}

impl CubeWorld for Scratch {
    fn block(&self, p: [i32; 3]) -> u32 {
        self.slot(p).map_or(0, |(d, i)| self.cubes[d][i])
    }
    fn set_block(&mut self, p: [i32; 3], state: u32) {
        if let Some((d, i)) = self.slot(p) {
            self.cubes[d][i] = state;
            self.writes.push((p, state));
        }
    }
}

/// `node` with `sketches`' voxels (the module docs' rules), and whether they
/// changed it.
/// A far voxel of `water` stays water: under the sea, a structure (an ocean ruin, a shipwreck,
/// a meteor's crater) would fill a coarse voxel up through the surface, and the far view does
/// not see under the water anyway.
/// The share of a coarse voxel of air's height a structure's blocks in it must span to fill it
/// (see the module docs): 0.5 keeps a house's walls and drops a ruin's top layer at the sea.
pub const AIR_SPAN: f32 = 0.5;

fn overlay(
    node: CubeNode,
    sketches: &[Arc<Sketch>],
    air: u32,
    water: Option<u32>,
) -> (CubeNode, bool) {
    let key = node.key;
    let (min, max) = key_box(key);
    let shift = u32::from(key.level);
    // Per voxel: (state, count) of the structure's blocks in it.
    let mut counts: HashMap<usize, Vec<(u32, u32)>> = HashMap::new();
    // Per voxel: the lowest and highest block of the structure (not dug air) in it, from its bottom.
    let mut spans: HashMap<usize, (i32, i32)> = HashMap::new();
    for sketch in sketches {
        for (pos, blocks) in &sketch.cubes {
            let o = [pos.x * 16, pos.y * 16, pos.z * 16];
            if (0..3).any(|i| o[i] > max[i] || o[i] + 15 < min[i]) {
                continue;
            }
            for &b in blocks.iter() {
                let i = (b >> 20) as i32;
                let p = [o[0] + (i & 15), o[1] + (i >> 8), o[2] + (i >> 4 & 15)];
                if (0..3).any(|a| p[a] < min[a] || p[a] > max[a]) {
                    continue;
                }
                let v = [0, 1, 2].map(|a| ((p[a] - min[a]) >> shift) as usize);
                let index = CubeNode::index(v[0], v[1], v[2]);
                let slot = counts.entry(index).or_default();
                let state = b & 0xF_FFFF;
                if state != air {
                    let dy = (p[1] - min[1]) & ((1 << shift) - 1);
                    let e = spans.entry(index).or_insert((dy, dy));
                    *e = (e.0.min(dy), e.1.max(dy));
                }
                match slot.iter_mut().find(|(s, _)| *s == state) {
                    Some(e) => e.1 += 1,
                    None => slot.push((state, 1)),
                }
            }
        }
    }
    if counts.is_empty() {
        return (node, false);
    }
    // A coarse voxel shows the structure from 1/64 of its volume.
    let volume = 1u64 << (3 * shift);
    let need = (volume / 64).max(1);
    let mut dense: Box<[Voxel; VOLUME]> = Box::new(std::array::from_fn(|index| node.at(index)));
    let mut changed = false;
    for (index, states) in counts {
        if water == Some(dense[index].state.0) {
            continue;
        }
        // Dug air (a meteor's crater) empties a voxel it fills half of, when
        // it is the most common; level 0 takes it exactly.
        let dug = states
            .iter()
            .find(|s| s.0 == air)
            .map_or(0, |s| u64::from(s.1));
        if dug * 2 >= volume && states.iter().all(|s| u64::from(s.1) <= dug) {
            dense[index].state = BlockStateId(air);
            changed = true;
            continue;
        }
        let built = states.iter().filter(|s| s.0 != air);
        let total: u64 = built.clone().map(|s| u64::from(s.1)).sum();
        if total < need {
            continue;
        }
        if dense[index].state.0 == air
            && let Some(&(lo, hi)) = spans.get(&index)
            && ((hi - lo + 1) as f32) < AIR_SPAN * (1u32 << shift) as f32
        {
            continue;
        }
        if let Some(&(state, _)) = built.max_by_key(|s| s.1) {
            dense[index].state = BlockStateId(state);
            changed = true;
        }
    }
    if !changed {
        return (node, false);
    }
    let covered = node.covered_mask().cloned().map(Box::new);
    let tops = node.fluid_tops().cloned().map(Box::new);
    (
        CubeNode::from_dense(key, dense)
            .with_covered(covered)
            .with_fluid_tops(tops),
        true,
    )
}

#[cfg(test)]
#[path = "cubic_far_structures_tests.rs"]
mod far_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn sketch_at(min: [i32; 3], blocks: &[([i32; 3], u32)]) -> Arc<Sketch> {
        let mut cubes: HashMap<SectionPos, Vec<u32>> = HashMap::new();
        for &(p, state) in blocks {
            let pos = SectionPos::new(p[0] >> 4, p[1] >> 4, p[2] >> 4);
            let i = ((p[1] & 15) << 8 | (p[2] & 15) << 4 | (p[0] & 15)) as u32;
            cubes.entry(pos).or_default().push(i << 20 | state);
        }
        Arc::new(Sketch {
            min,
            max: min.map(|v| v + 15),
            cubes: (cubes.into_iter())
                .map(|(p, b)| (p, b.into_boxed_slice()))
                .collect(),
            trees: None,
        })
    }

    fn stone_node(key: CubeKey) -> CubeNode {
        CubeNode::uniform(
            key,
            Voxel {
                state: BlockStateId(1),
                biome: 0,
            },
        )
    }

    /// Level 0 takes a structure's blocks exactly; a coarse voxel shows the
    /// structure's most common block from 1/64 of its volume, and not below.
    #[test]
    fn structures_show_in_far_voxels_where_they_fill_enough_of_one() {
        let key = CubeKey {
            level: 0,
            x: 0,
            y: 0,
            z: 0,
        };
        let sketch = sketch_at([0; 3], &[([3, 4, 5], 7)]);
        let (node, _) = overlay(stone_node(key), &[sketch], 0, None);
        assert_eq!(node.get(3, 4, 5).state, BlockStateId(7));
        assert_eq!(node.get(3, 4, 6).state, BlockStateId(1));
        // Level 2: a voxel is 64 blocks, so one block fills enough of it;
        // level 4: 4,096, so 64 are needed.
        let coarse = CubeKey {
            level: 4,
            x: 0,
            y: 0,
            z: 0,
        };
        let few: Vec<([i32; 3], u32)> = (0..63).map(|i| ([i % 16, i / 16, 0], 9)).collect();
        let (node, changed) = overlay(stone_node(coarse), &[sketch_at([0; 3], &few)], 0, None);
        assert!(!changed);
        assert_eq!(
            node.get(0, 0, 0).state,
            BlockStateId(1),
            "63 blocks are too few"
        );
        let mut enough = few.clone();
        enough.push(([15, 3, 0], 9));
        enough.push(([1, 1, 1], 8));
        let (node, changed) = overlay(stone_node(coarse), &[sketch_at([0; 3], &enough)], 0, None);
        assert!(changed);
        assert_eq!(
            node.get(0, 0, 0).state,
            BlockStateId(9),
            "the most common block"
        );
        assert_eq!(node.get(1, 0, 0).state, BlockStateId(1));
    }

    /// A sunken ruin's top layer over the sea (one block in a coarse voxel of air) does not fill
    /// the voxel; a wall as tall as the voxel does.
    #[test]
    fn a_coarse_voxel_of_air_needs_the_structure_to_span_half_its_height() {
        let key = CubeKey {
            level: 3,
            x: 0,
            y: 0,
            z: 0,
        };
        let air_node = || {
            CubeNode::uniform(
                key,
                Voxel {
                    state: BlockStateId(0),
                    biome: 0,
                },
            )
        };
        let layer: Vec<([i32; 3], u32)> = (0..64).map(|i| ([i % 8, 0, i / 8], 5)).collect();
        let (node, changed) = overlay(air_node(), &[sketch_at([0; 3], &layer)], 0, None);
        assert!(!changed, "one layer of a sunken ruin");
        assert_eq!(node.get(0, 0, 0).state, BlockStateId(0));
        let wall: Vec<([i32; 3], u32)> = (0..8).map(|y| ([0, y, 0], 5)).collect();
        let (node, changed) = overlay(air_node(), &[sketch_at([0; 3], &wall)], 0, None);
        assert!(changed, "a wall as tall as the voxel");
        assert_eq!(node.get(0, 0, 0).state, BlockStateId(5));
    }

    #[test]
    fn a_far_voxel_of_water_stays_water_under_a_structure() {
        let water = 9;
        let key = CubeKey {
            level: 0,
            x: 0,
            y: 0,
            z: 0,
        };
        let node = CubeNode::uniform(
            key,
            Voxel {
                state: BlockStateId(water),
                biome: 0,
            },
        );
        let ruin: Vec<([i32; 3], u32)> = (0..16).map(|x| ([x, 0, 0], 5)).collect();
        let (node, changed) = overlay(node, &[sketch_at([0; 3], &ruin)], 0, Some(water));
        assert!(!changed);
        assert_eq!(node.get(3, 0, 0).state, BlockStateId(water));
    }

    /// A box of billions of cells (a high far node) is answered from the sketches at once.
    #[test]
    fn the_index_answers_a_box_wider_than_itself_from_its_sketches() {
        let mut index = Index::default();
        let sketch = sketch_at([300, 0, 300], &[([300, 0, 300], 7)]);
        index.insert(Arc::try_unwrap(sketch).ok().unwrap());
        let t = std::time::Instant::now();
        let wide = index.touching([-(1 << 30), 0, -(1 << 30)], [1 << 30, 15, 1 << 30]);
        assert_eq!(wide.len(), 1);
        assert!(index.touching([1 << 20, 0, 1 << 20], [1 << 30, 15, 1 << 30]).is_empty());
        assert!(t.elapsed() < std::time::Duration::from_secs(1));
    }

    #[test]
    fn the_index_finds_sketches_by_their_box() {
        let mut index = Index::default();
        index.insert(Sketch {
            min: [500, 60, -20],
            max: [520, 80, 10],
            cubes: vec![(
                SectionPos::new(31, 4, -1),
                vec![5 << 20 | 3].into_boxed_slice(),
            )],
            trees: None,
        });
        assert_eq!(index.touching([510, 0, 0], [511, 100, 1]).len(), 1);
        assert!(index.touching([0, 0, 0], [255, 255, 255]).is_empty());
        assert!(index.touching([510, 90, 0], [511, 100, 1]).is_empty());
        index.remove(0);
        assert!(index.touching([510, 0, 0], [511, 100, 1]).is_empty());
        assert_eq!(index.blocks, 0);
    }
}
