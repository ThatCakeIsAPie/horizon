//! What a cubic level's far terrain is sampled from (docs/cubic-chunks.md):
//! the cube octree (`lod::cube`) asks for a node of 16³ voxels, each
//! `1 << level` blocks wide.
//!
//! - Levels 0 and 1 come from saved cubes (what the player saw and built),
//!   else from CubicWorldGen's density and replacers (`block_at`, no caves
//!   or population).
//! - Levels 2 and up come from `GpuCubeSampler` (`far`, built from the
//!   generator's noise tables: [`far_setup`]), on the renderer's device when
//!   [`CubicLodSampler::with_device`] gave it one, else its CPU reference.
//!   Its 2D input, the node's columns, is made with the biome pass
//!   (`gfx/biome_gen`) when the biome size is the default, else from the
//!   generator's own blend (on the CPU: the fixed-biome and non-default
//!   `biomeSize` worlds keep that, and the CPU pre-pass with it).
//!   - On the GPU path of a Custom level (sparse descent on) the columns are
//!     made by the GPU thread in the same submission as the generation
//!     (`GpuCubeSampler::with_biomes`): the far workers do no per-node CPU
//!     work, and the descent keeps uniform nodes from being requested.
//!   - Otherwise (CPU reference, Hybrid) the columns are made on the calling
//!     worker with `CpuBiomes`, the biome pass's reference, which also feeds
//!     the 2D pre-pass (`classify`).
//! - A Hybrid world's vanilla band (-64..320) is read from the vanilla
//!   generator's far-terrain columns (one grid per node column, kept for the
//!   nodes above and below it); a node straddling the band's edge is sampled
//!   per voxel from both.
//!
//! - An Earth world's nodes (`earth`) are made from the elevation tiles by the generator's classification and one
//!   batched read of the node's surfaces, never per voxel and never waiting for a download: a node whose tiles are
//!   missing is "later" and the tiles are requested.
//!
//! What was seen is kept (`lod::cube_cache`, `<dimension>/horizon_cube_lod/`):
//! every FINAL node, of every level up to `MAX_CACHED_LEVEL`, is stored: a
//! node made of saved cubes (the player's edits, vanilla's decorated terrain),
//! or sampled where the generator is exact (outside a Hybrid world's vanilla
//! band), level 0 (generated cubes, not saved ones) to the coarsest. Not final
//! and never stored ([`final_node`]): a node in a Hybrid band (a guess until
//! its cubes are saved), a coarse Earth node (the first pass, refined later:
//! the whole one is stored when it is made, and replaces any older record),
//! one made after the level shut down, and one that is "later" (no answer).
//! A node whose eight children are stored is built from them if it is not
//! stored itself. A node is asked for from the store first, then built from
//! stored children or saved cubes, and only then sampled.
//! `CubeLodCache::invalidate` (called by the level when it saves a cube, and
//! by the far structures when they reach a cube) erases the stored nodes over
//! a cube at every level.
//!
//! Writes never happen on the far workers or the main thread: [`Keeper`], the
//! "Cube far writer" thread, takes the nodes from a queue, batches them and
//! appends each bucket file's records in one write; a full queue drops the
//! write (counted). The store is size-bounded (default 1 GB,
//! `HORIZON_FAR_DISK_MB`).
//!
//! GPU products are not stored: on the GPU path of a Custom level a node the
//! far generator leaves in the GPU node pool (`Resident::Slot`) is never read
//! back. The GPU regenerates one in well under a millisecond, reading it back
//! would add a GPU to CPU sync and PCIe traffic on the GPU thread, and the
//! cache exists to save CPU builds. Nodes the CPU built (`Resident::Node`:
//! structures, the CPU reference sampler) are stored like any other.
//!
//! Nodes also carry which columns have something solid over them
//! (`CubeNode::column_covered`): terrain, overhangs or floating land over a
//! node (probed with the generator's `block_at` at a few heights above it).
//! The mesher darkens those voxels. Nodes generated on the GPU into pool
//! slots carry none.

use crate::cubic::CubicLevel;
use crate::cubic_gen::{CubicKind, Generation};
use crate::gfx::biome_gen::{BiomeGenParams, BiomeTerrain, ClimateNoises, CpuBiomes};
use crate::gfx::cube_gen::{
    BiomeBlocks, ColumnFn, CubeGenParams, GpuBackend, GpuCubeSampler, NodeColumns, NoiseDesc,
    OctaveDesc,
};
use crate::lod::Column;
use crate::lod::cube::{
    Changes, CoverMask, CubeKey, CubeNode, CubeSampler, Kind, NodeClass, Resident, Voxel,
    downsample,
};
use crate::lod::cube_cache::{CubeLodCache, MAX_CACHED_LEVEL};
use crate::streaming::LodSampler;
use horizon_core::position::SectionPos;
use horizon_world::registry::{BlockRegistry, BlockStateId};
use std::collections::VecDeque;
use std::sync::Arc;

mod earth;
pub mod earth_window;
mod refine;

/// Node columns of vanilla far terrain kept per sampler.
const KEPT_GRIDS: usize = 64;
/// Vanilla's Overworld range, which the vanilla generator's columns cover.
const VANILLA: std::ops::Range<i32> = -64..320;
/// Nodes this level or finer get their sky cover worked out; coarser ones
/// are drawn lit.
const COVER_LEVEL: u8 = 8;
/// How far above a node's top the land that shades it is looked for: a few
/// looks, spread wider the higher they go (a mountain's slope, an overhang,
/// floating land).
const COVER_LOOKS: [i32; 6] = [2, 12, 36, 100, 260, 600];

/// A cubic level's far-terrain sampler (`CubeSampler`), one per far
/// terrain thread.
pub struct CubicLodSampler {
    /// The level's saved cubes: the finest nodes are made of them where
    /// they are (the player's edits, vanilla's decorated terrain).
    level: Arc<CubicLevel>,
    wg: Arc<Generation>,
    vanilla: Box<dyn LodSampler>,
    air: u32,
    stone: u32,
    deepslate: u32,
    /// The states downsampling counts as fluid (water and lava sources).
    fluids: Vec<u32>,
    grids: VecDeque<((u8, i32, i32), Arc<Vec<Column>>)>,
    /// The level's kept nodes, shared by every sampler and the saves.
    cache: Option<Arc<CubeLodCache>>,
    /// Writes kept nodes (and the parents they complete) on a thread of its
    /// own, shared by every fork: see [`Keeper`].
    keeper: Option<Arc<Keeper>>,
    /// How far this sampler has read the cache's changes.
    cursor: u64,
    /// Levels 2 and up outside a Hybrid band: the GPU sampler (or its CPU
    /// reference); `None` for a Flat world.
    far: Option<Box<dyn CubeSampler>>,
    /// What `far` is made of, to remake it on a device ([`Self::with_device`]).
    far_setup: Option<FarSetup>,
    /// The biome of air with no column to say (plains).
    plains: u16,
    /// Custom Cubic's and Earth's structures and ore meteors, found in the
    /// background and drawn into the nodes they reach
    /// (`cubic_far_structures`); shared by every fork.
    structures: Option<Arc<crate::cubic_far_structures::FarStructures>>,
    /// What [`CubeSampler::late`] hands out: `refine` and/or `structures`
    /// (both: `cubic_far_structures::WithSecondPass`); shared by every fork.
    late: Option<Arc<dyn crate::lod::cube::LateContent>>,
    /// An Earth world with far trees: its nodes are drawn coarse (without trees) first and made whole
    /// behind the rest (`refine`, docs/earth.md "Far view"); shared by every fork.
    refine: Option<Arc<refine::Refine>>,
    /// An Earth world's node pool on the renderer's device ([`Self::with_device`]):
    /// its nodes, all sampled on the CPU, are uploaded there for the GPU mesher
    /// and draw path (`CubeLod::set_gpu_path`). `None` elsewhere (a Custom
    /// world's backend is its far generator's) and without a usable device.
    pool: Option<GpuBackend>,
    /// Pregeneration's sampler ([`Self::for_pregen`]): its writes wait for room
    /// in the writer's queue rather than being dropped.
    wait_writes: bool,
}

/// The inputs of the far generator: parameters and the node columns.
#[derive(Clone)]
pub struct FarSetup {
    pub params: CubeGenParams,
    pub columns: ColumnFn,
    /// The same climate, flattened for the GPU biome pass (`gfx/biome_gen`);
    /// `None` for worlds whose columns come from the generator's own blend
    /// (another biome size, a single biome) or whose noises do not fit.
    pub biomes: Option<BiomeGenParams>,
}

/// The block state a name gives, air when unknown.
fn state_of(registry: &BlockRegistry, name: &str) -> u32 {
    registry.default_state(name).map_or(0, |s| s.0)
}

/// `CubeGenParams` and the column function of the level's generator, for
/// `GpuCubeSampler`. `None` for a Flat world (nothing to evaluate). The
/// per-biome tables are indexed by the client's biome ids (the ids nodes
/// carry), mapped by name from the generator data's.
pub fn far_setup(level: &CubicLevel, registry: &BlockRegistry) -> Option<FarSetup> {
    let wg = level.generation();
    let tables = wg.generator.noise_tables()?;
    let shape = wg.generator.density_shape()?;
    let desc = |t: &horizon_world::cubic::custom::NoiseTable| NoiseDesc {
        factor: t.factor,
        offset: t.offset,
        frequency: t.frequency,
        octaves: t
            .octaves
            .iter()
            .map(|o| OctaveDesc {
                permutations: o.permutations,
                offsets: o.offsets,
            })
            .collect(),
    };
    let biomes = level.client_biomes();
    // The client's biome names by id.
    let mut names: Vec<&str> = vec!["minecraft:plains"; 256];
    for (name, &id) in &biomes.index {
        if let Some(slot) = names.get_mut(usize::from(id)) {
            *slot = name;
        }
    }
    let top = |name: &str| state_of(registry, &format!("minecraft:{name}"));
    let infos: Vec<horizon_world::cubic::custom::biomes::BiomeInfo> = names
        .iter()
        .map(|n| horizon_world::cubic::custom::biomes::biome_info(n))
        .collect();
    let params = CubeGenParams {
        noises: [
            desc(&tables[0]),
            desc(&tables[1]),
            desc(&tables[2]),
            desc(&tables[3]),
        ],
        height_factor: shape[0],
        height_offset: shape[1],
        height_variation_factor: shape[2],
        height_variation_offset: shape[3],
        below_average_factor: shape[4],
        sea_level: wg.generator.sea_level(),
        air: state_of(registry, "minecraft:air"),
        stone: state_of(registry, "minecraft:stone"),
        deepslate: state_of(registry, "minecraft:deepslate"),
        water: state_of(registry, "minecraft:water"),
        biomes: infos
            .iter()
            .map(|i| BiomeBlocks {
                top: top(i.top),
                filler: top(i.filler),
            })
            .collect(),
        filler_depth: 3.0,
        deepslate_from: 0.0,
        deepslate_to: 8.0,
    };
    let scale = wg.settings.as_ref().map_or(1.0, |s| s.biome_scale());
    let terrain: Vec<BiomeTerrain> = infos
        .iter()
        .map(|i| BiomeTerrain {
            base_height: i.base_height,
            height_variation: i.height_variation,
        })
        .collect();
    // The terrain curves shape the far columns as they do the generator's.
    let curve_words = wg.settings.as_ref().map_or_else(Vec::new, |s| {
        horizon_world::cubic::custom::biome_curves::BiomeCurves::new(s).gpu_words()
    });
    let mut gpu_biomes = None;
    let columns: ColumnFn = match (
        &wg.climate,
        scale == 1.0 && wg.settings.as_ref().is_some_and(|s| s.biome.is_empty()),
    ) {
        (Some(climate), true) => {
            // The climate's biome ids are the generator data's: the index
            // maps them to the client's by name.
            let data = climate.data();
            let entries = climate
                .index()
                .entries()
                .iter()
                .map(|(point, id)| {
                    (
                        *point,
                        u32::from(
                            biomes
                                .id(data.biome_name(horizon_world::worldgen::biome::BiomeId(*id))),
                        ),
                    )
                })
                .collect();
            let index =
                Arc::new(horizon_world::worldgen::climate::ClimateIndex::new(entries).ok()?);
            // The GPU pass reads the same climate, from a router compiled
            // for the seed again (the adapter keeps only the sampler).
            gpu_biomes = data
                .overworld_climate(wg.seed)
                .ok()
                .and_then(|c| ClimateNoises::from_router(c.router, &c.compiler))
                .and_then(|noises| BiomeGenParams::new(noises, &index, terrain.clone()))
                .map(|p| p.with_curves(&curve_words));
            Arc::new(
                CpuBiomes::new(climate.climate().clone(), index, terrain).with_curves(&curve_words),
            )
            .column_fn()
        }
        _ => generator_columns(wg.clone(), biomes.clone()),
    };
    Some(FarSetup {
        params,
        columns,
        biomes: gpu_biomes,
    })
}

/// A node's columns from the generator's own blend (`column_terrain`) and
/// biome source, for worlds whose biomes the GPU pass does not reproduce
/// (another biome size, a single biome).
fn generator_columns(wg: Arc<Generation>, biomes: Arc<crate::biome::Biomes>) -> ColumnFn {
    Arc::new(move |key: CubeKey| {
        let origin = key.origin();
        let step = 1i32 << key.level;
        let mut columns = NodeColumns::flat(0.0, 0.0, 0);
        for z in 0..16usize {
            for x in 0..16usize {
                let wx = origin[0] + x as i32 * step + step / 2;
                let wz = origin[2] + z as i32 * step + step / 2;
                let (h, v) = wg.generator.column_terrain(wx, wz).unwrap_or((0.0, 0.0));
                columns.height[z * 16 + x] = h as f32;
                columns.volatility[z * 16 + x] = v as f32;
                let id = wg.columns.biome(wx >> 2, wz >> 2);
                columns.biome[z * 16 + x] = biomes.id(wg.columns.biome_name(id));
            }
        }
        columns
    })
}

impl CubicLodSampler {
    pub fn new(
        level: Arc<CubicLevel>,
        vanilla: Box<dyn LodSampler>,
        registry: &BlockRegistry,
        cache: Option<Arc<CubeLodCache>>,
    ) -> Self {
        let id = |name: &str| state_of(registry, name);
        let level_plains = level.client_biomes().id("minecraft:plains");
        let far_setup = far_setup(&level, registry);
        let far: Option<Box<dyn CubeSampler>> = far_setup.as_ref().map(|f| {
            Box::new(GpuCubeSampler::cpu(f.params.clone(), f.columns.clone()))
                as Box<dyn CubeSampler>
        });
        // Custom's and Earth's structures and meteors are sketched in the far view by the same rules; Earth's far
        // trees are its own.
        let kind = level.generation().kind;
        let structures = (matches!(kind, CubicKind::Custom | CubicKind::Earth))
            .then(|| {
                let trees = (level.generation().vegetation.clone())
                    .filter(|_| kind == CubicKind::Custom)
                    .map(|vegetation| crate::cubic_far_structures::FarTrees {
                        vegetation,
                        columns: level.generation().columns.clone(),
                        states: crate::cubic_far_structures::FarTrees::tree_states(registry),
                    });
                crate::cubic_far_structures::FarStructures::new(
                    level.generation().structures.clone(),
                    trees,
                    level.generation().generator.clone(),
                    cache.clone(),
                    id("minecraft:air"),
                    Some(id("minecraft:water")),
                )
            })
            .flatten();
        let refine = earth::two_pass(&level).then(|| Arc::new(refine::Refine::default()));
        let late: Option<Arc<dyn crate::lod::cube::LateContent>> = match (&refine, &structures) {
            (Some(r), Some(s)) => Some(crate::cubic_far_structures::WithSecondPass::new(
                r.clone(),
                s.clone(),
            )),
            (Some(r), None) => Some(r.clone()),
            (None, Some(s)) => Some(s.clone()),
            (None, None) => None,
        };
        Self {
            wg: level.generation().clone(),
            level,
            vanilla,
            air: id("minecraft:air"),
            stone: id("minecraft:stone"),
            deepslate: id("minecraft:deepslate"),
            fluids: vec![id("minecraft:water"), id("minecraft:lava")],
            grids: VecDeque::new(),
            cursor: cache.as_ref().map_or(0, |c| c.cursor()),
            keeper: cache.as_ref().and_then(|c| {
                Keeper::start(
                    c.clone(),
                    id("minecraft:air"),
                    vec![id("minecraft:water"), id("minecraft:lava")],
                )
            }),
            cache,
            far,
            far_setup,
            plains: level_plains,
            structures,
            late,
            refine,
            pool: None,
            wait_writes: false,
        }
    }

    /// The sampler pregeneration (`cubic_pregen`) builds the far cache with:
    /// every node it makes is whole (no coarse first pass to refine) and
    /// every write is kept, waiting for the writer when its queue is full.
    pub fn for_pregen(mut self) -> Self {
        self.refine = None;
        self.wait_writes = true;
        self
    }

    /// Another sampler of the same level, sharing the cache and its writer,
    /// for another thread ([`CubeSampler::fork`]'s, unboxed).
    pub fn fork_sampler(&self) -> Option<Self> {
        Some(Self {
            level: self.level.clone(),
            wg: self.wg.clone(),
            vanilla: self.vanilla.fork()?,
            air: self.air,
            stone: self.stone,
            deepslate: self.deepslate,
            fluids: self.fluids.clone(),
            grids: VecDeque::new(),
            cursor: self.cache.as_ref().map_or(0, |c| c.cursor()),
            cache: self.cache.clone(),
            keeper: self.keeper.clone(),
            far: match &self.far {
                Some(far) => Some(far.fork()?),
                None => None,
            },
            far_setup: self.far_setup.clone(),
            plains: self.plains,
            structures: self.structures.clone(),
            late: self.late.clone(),
            refine: self.refine.clone(),
            pool: self.pool.clone(),
            wait_writes: self.wait_writes,
        })
    }

    /// The far cache this sampler reads and writes, if the level has one.
    pub fn far_cache(&self) -> Option<&Arc<CubeLodCache>> {
        self.cache.as_ref()
    }

    /// Waits (at most `limit`) until the far writer has stored or passed
    /// over every node this sampler and its forks handed it (pregeneration
    /// builds a level from the one under it); whether it has.
    pub fn settle_writes(&self, limit: std::time::Duration) -> bool {
        self.keeper.as_ref().is_none_or(|k| k.settle(limit))
    }

    /// The far generator on the renderer's device and queue (levels 2 and up
    /// then generate there, and the renderer can mesh and draw the nodes
    /// without reading them back). Without compute shaders there it stays
    /// the CPU reference.
    // world map wrap hook (earth/worldmap): the far planner's world follows the camera east-west.
    /// The level's east-west period in blocks when it repeats (the world map), else `None`.
    pub fn wrap_period(&self) -> Option<i64> {
        self.level.wrap_period()
    }

    pub fn with_device(mut self, device: wgpu::Device, queue: wgpu::Queue) -> Self {
        if let Some(earth) = self.wg.generator.earth_generator() {
            earth_window::install(earth, &device, &queue);
        }
        // Earth has no far generator (`far_setup` needs CubicWorldGen's noises):
        // its nodes stay the CPU's, and a node pool on this device lets the
        // GPU mesher draw them (`GpuBackend::pool_only`). No descent, no
        // surface tiles: both are a generator's.
        //
        // Opt-in (`HORIZON_EARTH_GPU_MESH=1`): measured on the desktop (GTX
        // 1070 Ti) it made the far view complete sooner (reopen 2.5 s against
        // 5-6, forest 15.7 against 17), but frames slower (walk 2.96 ms against
        // 2.10, GPU 2.86 against 1.98) and far trees showed farther out than
        // the CPU mesher draws them.
        if self.is_earth() {
            if crate::lod::cube::far_knob("HORIZON_EARTH_GPU_MESH", 0) != 0 {
                let water = self.fluids.first().copied().unwrap_or(self.air);
                self.pool = GpuBackend::pool_only(device, queue, Vec::new(), self.air, water);
            }
            return self;
        }
        if let Some(f) = &self.far_setup {
            let sampler = GpuCubeSampler::new(device, queue, f.params.clone(), f.columns.clone());
            // The sparse descent proves subtrees uniform from CubicWorldGen's
            // density bound alone, so only where that density is the whole
            // world: Custom (Hybrid's vanilla band is another generator's).
            let sampler = match self.wg.generator.gpu_terms() {
                Some(terms) if self.wg.kind == CubicKind::Custom => sampler.with_descent(&terms),
                _ => sampler,
            };
            // Columns on the GPU only where the descent replaces the 2D
            // pre-pass (which needs CPU columns): otherwise every uniform
            // node would be generated.
            let sampler = match &f.biomes {
                Some(biomes) if sampler.descent().is_some() => sampler.with_biomes(biomes.clone()),
                _ => sampler,
            };
            self.far = Some(Box::new(sampler));
        }
        self
    }

    /// Whether node `key` overlaps a Hybrid world's vanilla band.
    fn in_band(&self, key: CubeKey) -> bool {
        self.wg.kind == CubicKind::Hybrid && in_vanilla(key)
    }

    /// Whether the far generator makes node `key`: level 2 or up, and none
    /// of it vanilla's.
    fn far_makes(&self, key: CubeKey) -> bool {
        self.far.is_some() && key.level >= 2 && !self.in_band(key)
    }

    /// Whether the far view makes node `key` on the CPU, and keeps it in the
    /// far cache, while the far generator runs on the GPU (`resident`):
    /// levels 0 and 1, the band, and nodes a structure touches. What
    /// pregeneration builds ahead in a Custom world.
    pub fn cpu_makes_beside_gpu(&self, key: CubeKey) -> bool {
        key.level < 2 || self.in_band(key) || self.has_structures(key)
    }
}

impl CubicLodSampler {
    /// The vanilla far columns under node column (`level`, `x`, `z`): 16 x 16,
    /// one at each voxel's centre.
    fn grid(&mut self, key: CubeKey) -> Arc<Vec<Column>> {
        let id = (key.level, key.x, key.z);
        if let Some((_, grid)) = self.grids.iter().find(|(k, _)| *k == id) {
            return grid.clone();
        }
        let origin = key.origin();
        let step = 1i32 << key.level;
        // The sampler takes each cell's corner and samples its centre.
        let grid = Arc::new(self.vanilla.grid(origin[0], origin[2], step, 16));
        if self.grids.len() >= KEPT_GRIDS {
            self.grids.pop_front();
        }
        self.grids.push_back((id, grid.clone()));
        grid
    }

    /// The vanilla column's block at height `y` (`step` blocks a voxel): its
    /// span's, stone below a span's top voxel (a far column's run is one
    /// material all the way down), air in a gap.
    fn vanilla_voxel(&self, column: &Column, y: i32, step: i32) -> Voxel {
        for span in column.spans.iter() {
            let (min, max) = (i32::from(span.min), i32::from(span.max));
            if (min..max).contains(&y) {
                let state = if y < max - step.max(4) && span.state.0 != self.air {
                    self.stone
                } else {
                    span.state.0
                };
                return Voxel {
                    state: BlockStateId(state),
                    biome: span.biome,
                };
            }
        }
        Voxel {
            state: BlockStateId(self.air),
            biome: column.surface.map_or(self.plains, |s| s.biome),
        }
    }
}

impl CubicLodSampler {
    /// A level 0 node from its saved cube, if it was saved.
    fn saved_cube(&self, pos: SectionPos) -> Option<CubeNode> {
        let section = self.level.saved_section(pos)?;
        let key = CubeKey::new(0, pos.x, pos.y, pos.z);
        if let Some(state) = section.blocks.uniform() {
            let biome = section.biomes.get(0) as u16;
            return Some(CubeNode::uniform(
                key,
                Voxel {
                    state: BlockStateId(state),
                    biome,
                },
            ));
        }
        let mut blocks = [0u32; 4096];
        section.unpack(&mut blocks);
        Some(CubeNode::from_fn(key, |x, y, z| Voxel {
            state: BlockStateId(blocks[y << 8 | z << 4 | x]),
            biome: section.biomes.get((y >> 2) << 4 | (z >> 2) << 2 | (x >> 2)) as u16,
        }))
    }

    /// Air, fluid or solid, as the downsampling counts it.
    fn kind(&self, state: BlockStateId) -> Kind {
        if state.0 == self.air {
            Kind::Air
        } else if self.fluids.contains(&state.0) {
            Kind::Fluid
        } else {
            Kind::Solid
        }
    }

    /// A node of the finest levels made of the saved cubes it holds (the
    /// others sampled as usual), or [`Saved::No`] when none of them was saved.
    /// The flag says whether it is worth keeping (see [`Self::keep`]).
    ///
    /// In an Earth world the node gets its sky cover and its columns' water
    /// tops the way a generated one does ([`Self::earth_covered`]): without
    /// the tops the mesher takes water ending on a node's top (the sea, a
    /// bay) to go on in the node above and draws the sand bed instead. When
    /// the tiles those read are missing the node is [`Saved::Later`] (they
    /// are asked for), never drawn without them.
    fn of_saved_cubes(&mut self, key: CubeKey) -> Saved {
        match key.level {
            0 => {
                let Some(node) = self.saved_cube(SectionPos::new(key.x, key.y, key.z)) else {
                    return Saved::No;
                };
                if self.is_earth() {
                    return match self.earth_covered(key, node) {
                        Some(node) => Saved::Node(node, false),
                        None => Saved::Later,
                    };
                }
                Saved::Node(self.covered(node), false)
            }
            1 => {
                let children = key.children();
                let saved: Vec<Option<CubeNode>> = children
                    .iter()
                    .map(|c| self.saved_cube(SectionPos::new(c.x, c.y, c.z)))
                    .collect();
                if saved.iter().all(Option::is_none) {
                    return Saved::No;
                }
                let all_saved = saved.iter().all(Option::is_some);
                let mut nodes = Vec::with_capacity(8);
                for (child, saved) in children.iter().zip(saved) {
                    nodes.push(match saved {
                        Some(node) => node,
                        None => match self.sampled_plain(*child) {
                            Some(node) => node,
                            // An Earth child waits for its tiles; the saved ones are not
                            // replaced by a node of generated terrain meanwhile.
                            None if self.is_earth() => return Saved::Later,
                            None => return Saved::No,
                        },
                    });
                }
                let air = BlockStateId(self.air);
                let refs: [&CubeNode; 8] = std::array::from_fn(|i| &nodes[i]);
                let node = downsample(refs, air, |s| self.kind(s));
                if self.is_earth() {
                    // Exact whenever the surfaces are known (else it is later).
                    return match self.earth_covered(key, node) {
                        Some(node) => Saved::Node(node, all_saved || !self.in_band(key)),
                        None => Saved::Later,
                    };
                }
                let (cover, exact) = self.cover_of(key);
                // Inside vanilla's range, cubes not saved yet are the far
                // columns' guess: the node waits until they are.
                let keep = exact && (all_saved || !self.in_band(key));
                Saved::Node(node.with_covered(cover), keep)
            }
            _ => Saved::No,
        }
    }

    /// `node` with the sky cover of its place.
    fn covered(&mut self, node: CubeNode) -> CubeNode {
        let started = std::time::Instant::now();
        let (cover, _) = self.cover_of(node.key);
        if crate::lod::cube::profile::on() {
            crate::lod::cube::profile::add(&crate::lod::cube::profile::S_COVER, started);
        }
        node.with_covered(cover)
    }

    /// Which columns of node `key` have something solid over the node, and
    /// whether that is certain (vanilla's far columns can be missing yet).
    ///
    /// In a Hybrid world, below the vanilla band everything is under its
    /// terrain, and inside it a column is covered when the vanilla far
    /// column rises above the node. From the node's top (or the band's top)
    /// upward the generator is asked for blocks at a few heights
    /// ([`COVER_LOOKS`]): terrain, overhangs, floating land. Coarse nodes
    /// are not shaded.
    fn cover_of(&mut self, key: CubeKey) -> (Option<Box<CoverMask>>, bool) {
        if self.is_earth() {
            // From the surfaces the node's columns read; without them the node is not kept.
            let generator = self.wg.generator.clone();
            let found = generator
                .earth_generator()
                .and_then(|earth| earth::cover(earth, key).ok());
            return match found {
                Some(mask) => (mask, true),
                None => (None, false),
            };
        }
        let hybrid = self.wg.kind == CubicKind::Hybrid;
        let origin = key.origin();
        let top = origin[1].saturating_add(key.size());
        if hybrid && top <= VANILLA.start {
            return (Some(Box::new([u64::MAX; 4])), true);
        }
        if key.level > COVER_LEVEL {
            return (None, true);
        }
        let mut mask = Box::new([0u64; 4]);
        let mut exact = true;
        if hybrid && origin[1] < VANILLA.end {
            let grid = self.grid(key);
            if grid.len() == 256 {
                for (i, column) in grid.iter().enumerate() {
                    if column.spans.iter().any(|span| i32::from(span.max) > top) {
                        mask[i >> 6] |= 1 << (i & 63);
                    }
                }
            } else {
                exact = false;
            }
        }
        let generator = self.wg.generator.clone();
        let (air, fluids) = (self.air, self.fluids.clone());
        let resolution = 1i32 << key.level;
        let start = if hybrid { top.max(VANILLA.end) } else { top };
        // The density bound proves most tiles of 4 x 4 columns free of land
        // at every look: no probe is made over those.
        let tile = 4 * resolution;
        let (low, high) = (
            start.saturating_add(COVER_LOOKS[0]),
            start.saturating_add(COVER_LOOKS[COVER_LOOKS.len() - 1]),
        );
        // Then each look's slab of a tile that is not: the slabs high over the
        // terrain are proved free too (most of the probes left were there, and
        // a probe is a whole `block_at`), the same bound over less of the box.
        // Which columns come out covered does not change.
        let air_box = |min: [i32; 3], max: [i32; 3]| {
            generator.classify_box(min, max) == horizon_world::cubic::custom::BoxClass::Air
        };
        let boxes = std::time::Instant::now();
        let mut open = [[false; COVER_LOOKS.len()]; 16];
        for (i, open) in open.iter_mut().enumerate() {
            let x = origin[0] + (i as i32 & 3) * tile;
            let z = origin[2] + (i as i32 >> 2) * tile;
            if air_box([x, low, z], [x + tile - 1, high, z + tile - 1]) {
                continue;
            }
            for (j, &up) in COVER_LOOKS.iter().enumerate() {
                let y = start.saturating_add(up);
                open[j] = !air_box([x, y, z], [x + tile - 1, y, z + tile - 1]);
            }
        }
        if crate::lod::cube::profile::on() {
            crate::lod::cube::profile::add(&crate::lod::cube::profile::S_COVER_BOX, boxes);
        }
        let solid = |state: u32| state != 0 && state != air && !fluids.contains(&state);
        let check = crate::lod::cube::far_knob("HORIZON_FAR_COVER_CHECK", 0) != 0;
        // Each column's looks that are left in one probe of the generator: the
        // column's noise and biome are worked out once for them all
        // (`first_at_column`, the same answer as `block_at` at each height).
        let step = resolution;
        let quarters = [step / 4, step * 3 / 4];
        let middle = [step / 2];
        let offsets: &[i32] = if step >= 32 { &quarters } else { &middle };
        let mut ys = Vec::with_capacity(COVER_LOOKS.len());
        for z in 0..16usize {
            for x in 0..16usize {
                let bit = z << 4 | x;
                if mask[bit >> 6] >> (bit & 63) & 1 == 1 {
                    continue;
                }
                let covered = offsets.iter().any(|&dz| {
                    offsets.iter().any(|&dx| {
                        let wx = origin[0] + x as i32 * step + dx;
                        let wz = origin[2] + z as i32 * step + dz;
                        let tx = ((wx - origin[0]) / tile).clamp(0, 3);
                        let tz = ((wz - origin[2]) / tile).clamp(0, 3);
                        let open = &open[(tz * 4 + tx) as usize];
                        ys.clear();
                        ys.extend(
                            COVER_LOOKS
                                .iter()
                                .enumerate()
                                .filter(|&(j, _)| open[j])
                                .map(|(_, &up)| start.saturating_add(up)),
                        );
                        let found = !ys.is_empty()
                            && generator
                                .first_at_column(wx, wz, &ys, resolution, |b| solid(b))
                                .is_some();
                        if check {
                            let old = COVER_LOOKS.iter().any(|&up| {
                                solid(generator.block_at(wx, start.saturating_add(up), wz, resolution))
                            });
                            if old != found {
                                log::warn!(
                                    "Horizon far cover: column {wx} {wz} over {start} (level {}) is {found}, per-height probes say {old}",
                                    key.level
                                );
                            }
                        }
                        found
                    })
                });
                if covered {
                    mask[bit >> 6] |= 1 << (bit & 63);
                }
            }
        }
        (Some(mask), exact)
    }

    /// Hands `node` to the writer thread ([`Keeper`]), which stores it and
    /// whatever nodes it then completes (a parent whose eight children are
    /// stored), unless a cube under it was saved since `since` (the cache's
    /// cursor when the node's building started). Never writes here: a full
    /// queue drops the write.
    fn keep(&mut self, node: &CubeNode, since: u64) {
        let started = std::time::Instant::now();
        if let Some(keeper) = &self.keeper {
            if self.wait_writes {
                keeper.send_or_wait((node.clone(), since, false), true);
            } else {
                keeper.queue(node.clone(), since);
            }
        }
        if crate::lod::cube::profile::on() {
            crate::lod::cube::profile::add(&crate::lod::cube::profile::S_KEEP, started);
        }
    }

    /// [`Self::keep`] for a coarse node (an Earth node's tree-less first pass):
    /// stored as coarse, so a revisit draws it at once from disk; never as
    /// final (the whole node replaces it once made).
    fn keep_coarse(&mut self, node: &CubeNode, since: u64) {
        if let Some(keeper) = &self.keeper {
            if self.wait_writes {
                keeper.send_or_wait((node.clone(), since, true), true);
            } else {
                keeper.queue_coarse(node.clone(), since);
            }
        }
    }

    /// [`Self::keep`] for a far generator's answer: a node the CPU made is
    /// kept, a slot of the GPU pool never (see the module's docs).
    fn keep_answer(&mut self, answer: Option<Resident>, since: u64) -> Option<Resident> {
        if let Some(Resident::Node(node)) = &answer {
            self.keep(node, since);
        }
        answer
    }

    /// Level `key` made of its eight stored children, handed to the writer to
    /// be stored itself.
    fn of_cached_children(&mut self, key: CubeKey, since: u64) -> Option<CubeNode> {
        let cache = self.cache.clone()?;
        if key.level < 2 || key.level > MAX_CACHED_LEVEL {
            return None;
        }
        let mut nodes = Vec::with_capacity(8);
        for child in key.children() {
            nodes.push(cache.get(child)?);
        }
        let air = BlockStateId(self.air);
        let refs: [&CubeNode; 8] = std::array::from_fn(|i| &nodes[i]);
        let node = downsample(refs, air, |s| self.kind(s));
        self.keep(&node, since);
        Some(node)
    }

    /// What the cache says of node `key` when its class cannot be worked out
    /// (an Earth node whose tiles are missing): uniform air is air; any other
    /// stored node is `Mixed`, which the planner asks for, and the store
    /// answers. Rock and water are not answered from here: a stored node is
    /// the final voxels, `Mixed` is always safe, and the classifier says
    /// `Rock` (a closed shell) and `Air` for water from the elevation once the
    /// tiles come.
    fn cached_class(&self, key: CubeKey) -> Option<NodeClass> {
        let (node, coarse) = self.cache.as_ref()?.get_any(key)?;
        // A coarse node lacks the trees the whole one may stand in its air.
        Some(if coarse {
            NodeClass::Mixed
        } else {
            stored_class(&node, self.air)
        })
    }
}

/// What [`CubicLodSampler::of_saved_cubes`] made of node `key`.
enum Saved {
    /// None of its cubes was saved.
    No,
    /// Some were, but what it still needs (an Earth world's tiles) is not in.
    Later,
    /// The node, and whether it is worth keeping.
    Node(CubeNode, bool),
}

/// [`CubicLodSampler::cached_class`]'s rule for a stored `node`.
fn stored_class(node: &CubeNode, air: u32) -> NodeClass {
    match node.as_uniform() {
        Some(v) if v.state.0 == air => NodeClass::Air,
        _ => NodeClass::Mixed,
    }
}

/// Whether a node just made is final, so worth keeping on disk: not in a
/// Hybrid world's vanilla band (the far columns' guess), not the coarse first
/// pass of an Earth node (refined later; the whole node is stored then) and not
/// made after the level shut down (built of air in place of data it could not
/// read). A "later" answer (`None`) never gets here.
fn final_node(in_band: bool, coarse: bool, cancelled: bool) -> bool {
    !in_band && !coarse && !cancelled
}

/// Whether a stored node is drawn as it is: a whole one always; a coarse one
/// (`record_coarse`) only while the node is still to be made coarse
/// (`pass_coarse`: not handed out to be refined), so a node being refined is
/// built whole instead of drawn coarse again.
fn draw_stored(record_coarse: bool, pass_coarse: bool) -> bool {
    !record_coarse || pass_coarse
}

/// The writes of [`CubicLodSampler::keep`] on a thread of their own ("Cube far
/// writer"): the far workers queue each node they made, the thread takes
/// whatever is queued (up to `BATCH`), stores them with one append per bucket
/// file, then builds and stores each parent whose eight children are now
/// stored ([`keep_batch`]). The writes took the far workers 2 to 13 s of
/// every 40 in a fill after a teleport (research/far-fill); nothing they write
/// is needed for the nodes being made, only by later lookups. A full queue
/// (`QUEUE`) drops the write and counts it: a worker never writes.
pub struct Keeper {
    tx: Option<std::sync::mpsc::SyncSender<Queued>>,
    thread: Option<std::thread::JoinHandle<()>>,
    dropped: std::sync::atomic::AtomicU64,
    /// Nodes handed to the thread, and those it has done with (stored or
    /// passed over): [`Self::settle`] waits for the second to reach the first.
    sent: std::sync::atomic::AtomicU64,
    done: Arc<std::sync::atomic::AtomicU64>,
}

/// A node for the writer: the node, the cache's cursor when its building
/// started, and whether it is coarse.
type Queued = (CubeNode, u64, bool);

impl Keeper {
    const QUEUE: usize = 4096;
    /// Nodes the thread takes at once.
    const BATCH: usize = 256;

    fn start(cache: Arc<CubeLodCache>, air: u32, fluids: Vec<u32>) -> Option<Arc<Self>> {
        let kind = move |state: BlockStateId| {
            if state.0 == air {
                Kind::Air
            } else if fluids.contains(&state.0) {
                Kind::Fluid
            } else {
                Kind::Solid
            }
        };
        Self::spawn(Self::QUEUE, move |batch| {
            keep_batch(&cache, air, &kind, batch);
        })
    }

    /// A writer thread that hands each batch it takes to `work`.
    fn spawn(
        queue: usize,
        mut work: impl FnMut(Vec<Queued>) + Send + 'static,
    ) -> Option<Arc<Self>> {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Queued>(queue);
        let done = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let finished = done.clone();
        let thread = std::thread::Builder::new()
            .name("Cube far writer".into())
            .spawn(move || {
                horizon_threads::far_below_main();
                // Blocks for one node, then takes what else is queued.
                while let Ok(first) = rx.recv() {
                    let mut batch = vec![first];
                    while batch.len() < Self::BATCH
                        && let Ok(next) = rx.try_recv()
                    {
                        batch.push(next);
                    }
                    let n = batch.len() as u64;
                    work(batch);
                    finished.fetch_add(n, std::sync::atomic::Ordering::Release);
                }
            })
            .ok()?;
        Some(Arc::new(Self {
            tx: Some(tx),
            thread: Some(thread),
            dropped: std::sync::atomic::AtomicU64::new(0),
            sent: std::sync::atomic::AtomicU64::new(0),
            done,
        }))
    }

    /// Hands `node` to the thread without waiting: false (and counted) when
    /// its queue is full, and the write is dropped.
    fn queue(&self, node: CubeNode, since: u64) -> bool {
        self.send((node, since, false))
    }

    /// [`Self::queue`] for a coarse node (stored as coarse).
    fn queue_coarse(&self, node: CubeNode, since: u64) -> bool {
        self.send((node, since, true))
    }

    /// [`Self::send`], or when `wait` a send that waits for room (nothing
    /// is dropped).
    fn send_or_wait(&self, item: Queued, wait: bool) -> bool {
        if !wait {
            return self.send(item);
        }
        let sent = self.tx.as_ref().is_some_and(|tx| tx.send(item).is_ok());
        if sent {
            self.sent.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        }
        sent
    }

    /// Waits until the thread has done with every node handed to it so far
    /// (at most `limit`); whether it has.
    pub fn settle(&self, limit: std::time::Duration) -> bool {
        use std::sync::atomic::Ordering;
        let until = std::time::Instant::now() + limit;
        let target = self.sent.load(Ordering::Acquire);
        while self.done.load(Ordering::Acquire) < target {
            if std::time::Instant::now() >= until {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        true
    }

    fn send(&self, item: Queued) -> bool {
        let sent = self.tx.as_ref().is_some_and(|tx| tx.try_send(item).is_ok());
        if sent {
            self.sent.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        } else {
            let n = self
                .dropped
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                + 1;
            if n == 1 || n % 4096 == 0 {
                log::warn!("Horizon: cube far writer is behind: {n} nodes not kept");
            }
        }
        sent
    }

    /// Writes dropped for want of room.
    pub fn dropped(&self) -> u64 {
        self.dropped.load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl Drop for Keeper {
    /// The last fork is gone: the thread finishes what is queued and ends.
    fn drop(&mut self) {
        self.tx.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// [`Keeper`]'s work for a batch: stores the nodes (each unless a cube under
/// it was saved since its `since`) in one batch, then each parent they
/// complete (all eight children stored, itself not: a stored parent is never
/// overwritten), level by level, one batch each.
fn keep_batch(
    cache: &CubeLodCache,
    air: u32,
    kind: &impl Fn(BlockStateId) -> Kind,
    batch: Vec<Queued>,
) {
    let mut nodes = Vec::with_capacity(batch.len());
    let mut coarse = Vec::new();
    // The parents to look at, with the oldest `since` of the children.
    let mut parents: std::collections::HashMap<CubeKey, u64> = std::collections::HashMap::new();
    for (node, since, is_coarse) in batch {
        if !unchanged(cache, node.key, since) {
            continue;
        }
        // Coarse nodes complete no parent (parents are made of whole ones).
        if is_coarse {
            coarse.push(node);
            continue;
        }
        let key = node.key;
        if key.level < MAX_CACHED_LEVEL && key.level >= 1 {
            let at = parents.entry(key.parent()).or_insert(since);
            *at = (*at).min(since);
        }
        nodes.push(node);
    }
    cache.put_many(&nodes);
    if !coarse.is_empty() {
        cache.put_coarse(&coarse);
    }
    while !parents.is_empty() {
        let mut built = Vec::new();
        let mut next: std::collections::HashMap<CubeKey, u64> = std::collections::HashMap::new();
        for (parent, since) in parents {
            if cache.contains(parent) {
                continue;
            }
            let children: Option<Vec<CubeNode>> =
                parent.children().iter().map(|&c| cache.get(c)).collect();
            let Some(children) = children else {
                continue;
            };
            let refs: [&CubeNode; 8] = std::array::from_fn(|i| &children[i]);
            let node = downsample(refs, BlockStateId(air), kind);
            if !unchanged(cache, parent, since) {
                continue;
            }
            if parent.level < MAX_CACHED_LEVEL {
                let at = next.entry(parent.parent()).or_insert(since);
                *at = (*at).min(since);
            }
            built.push(node);
        }
        cache.put_many(&built);
        parents = next;
    }
}

/// Whether node `key` overlaps vanilla's generated range (-64..320).
fn in_vanilla(key: CubeKey) -> bool {
    let low = key.origin()[1];
    low.saturating_add(key.size()) > VANILLA.start && low < VANILLA.end
}

/// Whether no cube under `key` was saved since the cache's `since`.
fn unchanged(cache: &CubeLodCache, key: CubeKey, since: u64) -> bool {
    let mut cursor = since;
    match cache.changes_since(&mut cursor) {
        Changes::None => true,
        Changes::Cubes(cubes) => !cubes.iter().any(|&c| key.contains_cube(c)),
        Changes::All => false,
    }
}

/// Sets the bit of each column of the node at `origin` (`16 << level` blocks
/// wide) that has a solid block (`solid(x, y, z)`) at one of the
/// [`COVER_LOOKS`] heights over `start`. A voxel wider than 32 blocks is
/// looked at in its four quarters.
/// The cover's rule with one probe per height (`cover_of` asks a column's
/// looks in one probe now): for the tests.
#[cfg(test)]
fn cover_columns(
    origin: [i32; 3],
    level: u8,
    start: i32,
    mask: &mut CoverMask,
    solid: impl Fn(i32, i32, i32) -> bool,
) {
    let step = 1i32 << level;
    let quarters = [step / 4, step * 3 / 4];
    let middle = [step / 2];
    let offsets: &[i32] = if step >= 32 { &quarters } else { &middle };
    for z in 0..16usize {
        for x in 0..16usize {
            let bit = z << 4 | x;
            if mask[bit >> 6] >> (bit & 63) & 1 == 1 {
                continue;
            }
            let covered = offsets.iter().any(|&dz| {
                offsets.iter().any(|&dx| {
                    let wx = origin[0] + x as i32 * step + dx;
                    let wz = origin[2] + z as i32 * step + dz;
                    COVER_LOOKS
                        .iter()
                        .any(|&up| solid(wx, start.saturating_add(up), wz))
                })
            });
            if covered {
                mask[bit >> 6] |= 1 << (bit & 63);
            }
        }
    }
}

impl CubeSampler for CubicLodSampler {
    fn node(&mut self, key: CubeKey) -> Option<CubeNode> {
        let since = self.cache.as_ref().map_or(0, |c| c.cursor());
        // A stored whole node; a stored coarse one while the node is still to be
        // drawn coarse (`refine` hands it out to be made whole later).
        if let Some((node, coarse)) = self.cache.as_ref().and_then(|c| c.get_any(key))
            && draw_stored(coarse, self.is_coarse(key))
        {
            if coarse {
                if let Some(refine) = &self.refine {
                    refine.made(key, false, true);
                }
            } else {
                self.made_whole(key);
            }
            return Some(node);
        }
        if let Some(node) = self.of_cached_children(key, since) {
            self.made_whole(key);
            return Some(node);
        }
        if key.level <= 1 {
            match self.of_saved_cubes(key) {
                Saved::Node(node, keep) => {
                    if keep {
                        self.keep(&node, since);
                    }
                    // The world's own cubes, trees and all: whole. Without this a node
                    // handed out to be refined waited out its time in the batch.
                    self.made_whole(key);
                    return Some(node);
                }
                // Saved cubes under it, and the tiles its cover and water tops read are not in:
                // later, not a generated node in place of them.
                Saved::Later => return None,
                Saved::No => {}
            }
        }
        let node = self.sampled(key)?;
        // An Earth node made after the level shut down is built of air in
        // place of tiles it could not read: neither kept nor drawn.
        if self.level.generation_cancelled() {
            return None;
        }
        let node = self.with_structures(node);
        // The generator is exact outside a Hybrid world's band (and
        // everywhere in the others): every level is kept, level 0 included (a
        // generated cube; one read from a save returned above). A coarse node
        // (refined later) is not.
        if final_node(
            self.in_band(key),
            self.is_coarse(key),
            self.level.generation_cancelled(),
        ) {
            self.keep(&node, since);
        } else if final_node(self.in_band(key), false, self.level.generation_cancelled()) {
            // Coarse: kept as coarse, drawn at once on a revisit.
            self.keep_coarse(&node, since);
        }
        Some(node)
    }

    /// Levels 2 and up outside the band stay in the GPU pool when the far
    /// generator runs on the renderer's device; saved cubes and kept nodes
    /// still come first.
    fn resident(&mut self, key: CubeKey) -> Option<Resident> {
        if self.far_makes(key) {
            let since = self.cache.as_ref().map_or(0, |c| c.cursor());
            if let Some(node) = self.cache.as_ref().and_then(|c| c.get(key)) {
                return Some(Resident::Node(node));
            }
            if let Some(node) = self.of_cached_children(key, since) {
                return Some(Resident::Node(node));
            }
            if self.has_structures(key)
                && let Some(node) = self.structure_node(key)
            {
                self.keep(&node, since);
                return Some(Resident::Node(node));
            }
            let answer = self.far.as_mut()?.resident(key);
            return self.keep_answer(answer, since);
        }
        self.node(key).map(Resident::Node)
    }

    /// The far generator's nodes in one request (it batches them on the
    /// GPU); kept nodes, saved cubes and the rest one by one, as `resident`.
    fn resident_many(&mut self, keys: &[CubeKey]) -> Vec<Option<Resident>> {
        let mut out: Vec<Option<Resident>> = (0..keys.len()).map(|_| None).collect();
        let mut far_keys = Vec::new();
        let mut far_places = Vec::new();
        // Before any of the batch is made: a cube saved meanwhile voids the writes.
        let batch_since = self.cache.as_ref().map_or(0, |c| c.cursor());
        for (i, &key) in keys.iter().enumerate() {
            if self.far_makes(key) {
                let started = std::time::Instant::now();
                let since = self.cache.as_ref().map_or(0, |c| c.cursor());
                if let Some(node) = self.cache.as_ref().and_then(|c| c.get(key)) {
                    out[i] = Some(Resident::Node(node));
                } else if let Some(node) = self.of_cached_children(key, since) {
                    out[i] = Some(Resident::Node(node));
                } else if self.has_structures(key)
                    && let Some(node) = self.structure_node(key)
                {
                    // Drawn with a structure's voxels: sampled here.
                    self.keep(&node, since);
                    out[i] = Some(Resident::Node(node));
                } else {
                    far_keys.push(key);
                    far_places.push(i);
                }
                if crate::lod::cube::profile::on() {
                    crate::lod::cube::profile::add(&crate::lod::cube::profile::S_CACHE, started);
                }
            } else {
                out[i] = self.node(key).map(Resident::Node);
            }
        }
        if !far_keys.is_empty()
            && let Some(far) = self.far.as_mut()
        {
            let started = std::time::Instant::now();
            let answers = far.resident_many(&far_keys);
            if crate::lod::cube::profile::on() {
                crate::lod::cube::profile::add(&crate::lod::cube::profile::S_FAR, started);
            }
            for (i, answer) in far_places.into_iter().zip(answers) {
                out[i] = self.keep_answer(answer, batch_since);
            }
        }
        out
    }

    fn classify(&mut self, key: CubeKey) -> NodeClass {
        if self.is_earth() {
            return self.earth_class(key).unwrap_or(NodeClass::Mixed);
        }
        if self.far_makes(key) {
            return self
                .far
                .as_mut()
                .map_or(NodeClass::Mixed, |far| far.classify(key));
        }
        NodeClass::Mixed
    }

    /// An Earth world's nodes are classified from the elevation bounds, with no GPU.
    fn classifies(&self) -> bool {
        self.is_earth()
    }

    /// An Earth node whose tiles are missing is not classified yet (and its tiles are asked for), rather than
    /// filed as unknown for good.
    fn classify_ready(&mut self, key: CubeKey) -> Option<NodeClass> {
        if self.is_earth() {
            return self.earth_class(key);
        }
        Some(self.classify(key))
    }

    fn gpu(&self) -> Option<GpuBackend> {
        if let Some(pool) = &self.pool {
            return Some(pool.clone());
        }
        self.far.as_ref()?.gpu()
    }

    /// Surface tiles reproduce CubicWorldGen's main terrain from the GPU
    /// climate pass: a Custom world (not Hybrid's vanilla band) without
    /// `cubeAreas`, whose far generator runs on the GPU with its climate.
    fn surface(&self) -> bool {
        self.wg.kind == CubicKind::Custom
            && !self.wg.generator.has_areas()
            && self.gpu().is_some_and(|b| b.biome_params.is_some())
    }

    fn descent(&self) -> Option<std::sync::Arc<crate::gfx::cube_descent::GpuDescent>> {
        self.far.as_ref()?.descent()
    }

    fn sea_surface(&self) -> Option<i32> {
        self.far.as_ref()?.sea_surface()
    }

    /// Earth's sea tops at `sea_level - 1` (its surface `sea_level`); its far water's own
    /// tops say nothing under a node whose water goes on over it.
    fn water_surface(&self) -> Option<i32> {
        if let Some(earth) = self.wg.generator.earth_generator() {
            return Some(earth.sea_level());
        }
        self.sea_surface()
    }

    fn changes(&mut self) -> Changes {
        match &self.cache {
            Some(cache) => cache.changes_since(&mut self.cursor),
            None => Changes::None,
        }
    }

    fn fork(&self) -> Option<Box<dyn CubeSampler>> {
        Some(Box::new(self.fork_sampler()?))
    }

    fn late(&self) -> Option<Arc<dyn crate::lod::cube::LateContent>> {
        self.late.clone()
    }
}

impl CubicLodSampler {
    /// Whether a structure the far search found reaches node `key`.
    fn has_structures(&self, key: CubeKey) -> bool {
        self.structures.as_ref().is_some_and(|s| s.touches(key))
    }

    /// A node the far generator would leave in the GPU pool, sampled here
    /// to take a structure's voxels, or `None` when they change nothing (the
    /// GPU then makes it as before: a node the CPU made over the sea draws
    /// its water and floor a little unlike the GPU's own). Like the GPU's
    /// nodes, it carries no sky cover (they are drawn lit).
    fn structure_node(&mut self, key: CubeKey) -> Option<CubeNode> {
        let node = self.sampled_plain(key)?;
        let (node, changed) = self.structures.as_ref()?.overlay(node);
        changed.then_some(node)
    }

    /// A sampled node with the voxels of the structures over it.
    fn with_structures(&self, node: CubeNode) -> CubeNode {
        match &self.structures {
            Some(s) => s.overlay(node).0,
            None => node,
        }
    }

    /// A node sampled from the generators at its own resolution, with its
    /// sky cover.
    fn sampled(&mut self, key: CubeKey) -> Option<CubeNode> {
        let started = std::time::Instant::now();
        let node = self.sampled_plain(key);
        if crate::lod::cube::profile::on() {
            crate::lod::cube::profile::add(&crate::lod::cube::profile::S_SAMPLE, started);
        }
        let node = if self.is_earth() {
            // Its sky cover reads the same tiles: a node without it is later.
            let node = node?;
            self.earth_covered(key, node)?
        } else {
            self.covered(node?)
        };
        // Likewise its sky cover, which probes the generator too.
        (!self.level.generation_cancelled()).then_some(node)
    }

    /// Cube `key` (level 0) as the generator makes it whole: terrain and
    /// carvers (`generate`, on its lattice), not 4,096 point queries.
    fn generated_cube(&self, key: CubeKey) -> CubeNode {
        let mut blocks = Box::new([0u32; 4096]);
        let pos = SectionPos::new(key.x, key.y, key.z);
        self.wg.generator.generate(pos, &mut blocks);
        // Biomes vary by 4 x 4 columns.
        let mut biomes = [0u16; 16];
        for (i, biome) in biomes.iter_mut().enumerate() {
            let x = key.x * 16 + (i as i32 & 3) * 4;
            let z = key.z * 16 + (i as i32 >> 2) * 4;
            *biome = self.level.biome_id_at(x, z);
        }
        let air = self.air;
        CubeNode::from_fn(key, |x, y, z| {
            let state = blocks[y << 8 | z << 4 | x];
            Voxel {
                state: BlockStateId(if state == 0 { air } else { state }),
                biome: biomes[(z >> 2) << 2 | (x >> 2)],
            }
        })
    }

    /// [`Self::sampled`] without the sky cover.
    fn sampled_plain(&mut self, key: CubeKey) -> Option<CubeNode> {
        if self.is_earth() {
            return self.earth_plain(key);
        }
        // Levels 2 and up outside the band: the far generator.
        if self.far_makes(key)
            && let Some(node) = self.far.as_mut().and_then(|far| far.node(key))
        {
            return Some(node);
        }
        let origin = key.origin();
        let size = key.size();
        let step = 1i32 << key.level;
        let half = step / 2;
        let low = origin[1];
        let high = origin[1].saturating_add(size);
        let band = self.wg.kind == CubicKind::Hybrid;
        let grid = (band && high > VANILLA.start && low < VANILLA.end).then(|| self.grid(key));
        if let Some(grid) = &grid
            && grid.len() < 256
        {
            // The vanilla columns aren't ready: try again later.
            return None;
        }
        // Outside a Hybrid band the finest nodes are whole cubes (level 1:
        // its eight, downsampled).
        if grid.is_none() && key.level == 0 {
            return Some(self.generated_cube(key));
        }
        if grid.is_none() && key.level == 1 {
            let nodes: Vec<CubeNode> = key
                .children()
                .iter()
                .map(|c| self.generated_cube(*c))
                .collect();
            let air = BlockStateId(self.air);
            let refs: [&CubeNode; 8] = std::array::from_fn(|i| &nodes[i]);
            return Some(downsample(refs, air, |s| self.kind(s)));
        }
        let generator = self.wg.generator.clone();
        let air = self.air;
        let level = self.level.clone();
        let node = CubeNode::from_fn(key, |x, y, z| {
            let wy = low + y as i32 * step + half;
            if let Some(grid) = &grid
                && VANILLA.contains(&wy)
            {
                return self.vanilla_voxel(&grid[z * 16 + x], wy, step);
            }
            let wx = origin[0] + x as i32 * step + half;
            let wz = origin[2] + z as i32 * step + half;
            let state = generator.block_at(wx, wy, wz, step);
            Voxel {
                state: BlockStateId(if state == 0 { air } else { state }),
                biome: level.biome_id_at(wx, wz),
            }
        });
        Some(node)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn covered(mask: &CoverMask, x: usize, z: usize) -> bool {
        let bit = z << 4 | x;
        mask[bit >> 6] >> (bit & 63) & 1 == 1
    }

    #[test]
    fn land_over_a_node_shades_the_columns_under_it() {
        // A thick slab over x, z 40..80, 90 to 400 blocks over the node's top.
        let slab = |x: i32, y: i32, z: i32| {
            (40..80).contains(&x) && (40..80).contains(&z) && (154..464).contains(&y)
        };
        // Level 2: voxels 4 blocks wide, the node 64 blocks, top at 64.
        let mut mask = [0u64; 4];
        cover_columns([0, 0, 0], 2, 64, &mut mask, slab);
        for z in 0..16 {
            for x in 0..16 {
                // A voxel's middle is at 4 * i + 2.
                let under = (40..80).contains(&(4 * x + 2)) && (40..80).contains(&(4 * z + 2));
                assert_eq!(covered(&mask, x as usize, z as usize), under, "{x} {z}");
            }
        }
        // Looking from above the slab finds nothing.
        let mut mask = [0u64; 4];
        cover_columns([0, 0, 0], 2, 600, &mut mask, slab);
        assert_eq!(mask, [0; 4]);
        // Beyond the looks' reach nothing counts.
        let mut mask = [0u64; 4];
        let far = |_: i32, y: i32, _: i32| y > 64 + COVER_LOOKS[5] + 100;
        cover_columns([0, 0, 0], 2, 64, &mut mask, far);
        assert_eq!(mask, [0; 4]);
    }

    #[test]
    fn a_wide_voxel_is_shaded_by_land_over_part_of_it() {
        // Level 6: voxels 64 blocks wide, looked at in quarters (16 and 48).
        let pillar =
            |x: i32, y: i32, z: i32| (10..20).contains(&x) && (10..20).contains(&z) && y > 1000;
        let mut mask = [0u64; 4];
        cover_columns([0, 0, 0], 6, 1024 - 3, &mut mask, pillar);
        assert!(covered(&mask, 0, 0));
        assert!(!covered(&mask, 1, 0));
    }

    fn dense(key: CubeKey, salt: u32) -> CubeNode {
        CubeNode::from_fn(key, |x, y, z| Voxel {
            state: BlockStateId(((x + 2 * y + 3 * z) as u32 + salt) % 5),
            biome: (x ^ z) as u16,
        })
    }
    fn kind(state: BlockStateId) -> Kind {
        if state.0 == 0 { Kind::Air } else { Kind::Solid }
    }
    fn scratch(name: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("horizon-cubic-lod-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }
    fn same(a: &CubeNode, b: &CubeNode) {
        assert_eq!(a.key, b.key);
        assert_eq!(a.fluid_tops(), b.fluid_tops());
        assert!((0..4096).all(|i| a.at(i) == b.at(i)));
    }

    #[test]
    fn only_final_nodes_are_kept_a_coarse_one_never_and_the_whole_one_after_it() {
        // Not a Hybrid band's guess, not made after the level shut down.
        assert!(final_node(false, false, false));
        assert!(!final_node(true, false, false));
        assert!(!final_node(false, false, true));
        // The Earth refine pass: coarse until it is made whole.
        let refine = refine::Refine::default();
        let key = CubeKey::new(3, 4, 0, 1);
        let coarse = |r: &refine::Refine| r.pass(key) == refine::Pass::Coarse;
        // Asked for the first time: made coarse (and not kept).
        assert!(!final_node(false, coarse(&refine), false));
        refine.made(key, false, true);
        assert!(!final_node(false, coarse(&refine), false));
        // Handed out to be refined and made whole: kept.
        refine.made(key, true, true);
        assert!(final_node(false, coarse(&refine), false));
        // Read whole from the cache once: whole from then on.
        let other = CubeKey::new(2, 0, 0, 0);
        refine.made(other, true, true);
        assert!(final_node(
            false,
            refine.pass(other) == refine::Pass::Coarse,
            false
        ));
    }

    #[test]
    fn a_stored_coarse_node_is_drawn_until_it_is_handed_out_then_built_whole() {
        let refine = refine::Refine::default();
        let key = CubeKey::new(2, 7, 1, -4);
        let pass_coarse = |r: &refine::Refine| r.pass(key) == refine::Pass::Coarse;
        // A stored whole node is always drawn.
        assert!(draw_stored(false, pass_coarse(&refine)));
        // A reopen: the stored coarse node is drawn (and noted coarse, to be refined).
        assert!(draw_stored(true, pass_coarse(&refine)));
        refine.made(key, false, true);
        assert!(draw_stored(true, pass_coarse(&refine)));
        // Handed out to be made whole: built, not drawn coarse again.
        crate::lod::cube::LateContent::view(&refine, [0.0; 3], [1.0, 0.0, 0.0], 1e6, true);
        let handed = crate::lod::cube::LateContent::take_refreshes(&refine);
        assert_eq!(handed.len(), 1);
        assert!(!draw_stored(true, pass_coarse(&refine)));
        // Made whole: a coarse record left behind is never drawn again; the whole one is.
        refine.made(key, true, true);
        assert!(!draw_stored(true, pass_coarse(&refine)));
        assert!(draw_stored(false, pass_coarse(&refine)));
    }

    #[test]
    fn the_writer_stores_coarse_nodes_as_coarse_and_makes_no_parent_of_them() {
        let dir = scratch("writer-coarse");
        let cache = CubeLodCache::open_with_cap(&dir, "t", 0).unwrap();
        let parent = CubeKey::new(3, 0, 0, 0);
        let since = cache.cursor();
        let batch: Vec<Queued> = parent
            .children()
            .into_iter()
            .map(|c| (dense(c, 1), since, true))
            .collect();
        keep_batch(&cache, 0, &kind, batch);
        for child in parent.children() {
            let (node, coarse) = cache.get_any(child).unwrap();
            assert!(coarse);
            same(&node, &dense(child, 1));
            assert!(cache.get(child).is_none());
        }
        assert!(cache.get_any(parent).is_none(), "no parent of coarse nodes");
        // The whole children replace them and complete the parent.
        let batch: Vec<Queued> = parent
            .children()
            .into_iter()
            .map(|c| (dense(c, 2), since, false))
            .collect();
        keep_batch(&cache, 0, &kind, batch);
        for child in parent.children() {
            same(&cache.get(child).unwrap(), &dense(child, 2));
        }
        assert!(cache.contains(parent));
        // A late coarse write does not undo a whole node.
        let child = parent.children()[0];
        keep_batch(&cache, 0, &kind, vec![(dense(child, 3), since, true)]);
        same(&cache.get(child).unwrap(), &dense(child, 2));
        // Through the thread too.
        let keeper = Keeper::start(cache.clone(), 0, Vec::new()).unwrap();
        let fresh = CubeKey::new(2, 40, 0, 40);
        assert!(keeper.queue_coarse(dense(fresh, 4), cache.cursor()));
        drop(keeper);
        assert!(cache.get_any(fresh).unwrap().1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_stored_node_classifies_as_air_or_mixed_never_as_rock_or_water() {
        let key = CubeKey::new(4, 0, 0, 0);
        let voxel = |state| Voxel {
            state: BlockStateId(state),
            biome: 0,
        };
        assert_eq!(
            stored_class(&CubeNode::uniform(key, voxel(0)), 0),
            NodeClass::Air
        );
        // Rock, water (state 9 is a fluid for the caller) and a mixed node: asked for.
        assert_eq!(
            stored_class(&CubeNode::uniform(key, voxel(1)), 0),
            NodeClass::Mixed
        );
        assert_eq!(
            stored_class(&CubeNode::uniform(key, voxel(9)), 0),
            NodeClass::Mixed
        );
        assert_eq!(stored_class(&dense(key, 0), 0), NodeClass::Mixed);
    }

    #[test]
    fn the_writer_stores_every_level_and_completes_parents_without_overwriting_one() {
        let dir = scratch("writer");
        let cache = CubeLodCache::open_with_cap(&dir, "t", 0).unwrap();
        let keeper = Keeper::start(cache.clone(), 0, Vec::new()).unwrap();
        let since = cache.cursor();
        // Level 0 and a high level go in like any other.
        let (low, high) = (CubeKey::new(0, 3, -2, 5), CubeKey::new(11, 1, 0, -1));
        assert!(keeper.queue(dense(low, 1), since));
        assert!(keeper.queue(dense(high, 2), since));
        // The eight children of a level 3 node complete it.
        let parent = CubeKey::new(3, 0, 0, 0);
        for child in parent.children() {
            assert!(keeper.queue(dense(child, 3), since));
        }
        // Another level 3 node was stored whole before; its children arrive later.
        let direct = CubeKey::new(3, 4, 0, 0);
        cache.put(&dense(direct, 7));
        for child in direct.children() {
            assert!(keeper.queue(dense(child, 3), since));
        }
        // A node made before a cube under it was saved is stale.
        let stale = CubeKey::new(5, 9, 9, 9);
        let cube = SectionPos::new(9 * 32 + 3, 9 * 32, 9 * 32);
        assert!(stale.contains_cube(cube));
        cache.invalidate(cube);
        assert!(keeper.queue(dense(stale, 4), since));
        assert_eq!(keeper.dropped(), 0);
        // The last handle ends the thread once it has written everything.
        drop(keeper);
        same(&cache.get(low).unwrap(), &dense(low, 1));
        same(&cache.get(high).unwrap(), &dense(high, 2));
        for child in parent.children() {
            same(&cache.get(child).unwrap(), &dense(child, 3));
        }
        let built = cache
            .get(parent)
            .expect("the parent of eight stored children is stored");
        assert_eq!(built.key, parent);
        same(&cache.get(direct).unwrap(), &dense(direct, 7));
        assert!(!cache.contains(stale), "a stale node was kept");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_batch_is_one_append_per_bucket_and_its_parents_one_more() {
        let dir = scratch("batch");
        let cache = CubeLodCache::open_with_cap(&dir, "t", 0).unwrap();
        let parent = CubeKey::new(3, 0, 0, 0);
        let batch: Vec<Queued> = parent
            .children()
            .into_iter()
            .map(|c| (dense(c, 1), cache.cursor(), false))
            .collect();
        keep_batch(&cache, 0, &kind, batch);
        // The eight share a bucket (one write); the parent is another (one more).
        assert_eq!(cache.writes(), 2);
        assert!(cache.contains(parent));
        // Seven of eight: no parent.
        let other = CubeKey::new(3, 1, 0, 0);
        let batch: Vec<Queued> = other
            .children()
            .into_iter()
            .take(7)
            .map(|c| (dense(c, 1), cache.cursor(), false))
            .collect();
        keep_batch(&cache, 0, &kind, batch);
        assert!(!cache.contains(other));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn settle_waits_for_every_node_handed_over_including_passed_over_ones() {
        let dir = scratch("settle");
        let cache = CubeLodCache::open_with_cap(&dir, "t", 0).unwrap();
        let keeper = Keeper::start(cache.clone(), 0, Vec::new()).unwrap();
        let parent = CubeKey::new(3, 0, 0, 0);
        for child in parent.children() {
            assert!(keeper.send_or_wait((dense(child, 1), cache.cursor(), false), true));
        }
        assert!(keeper.settle(std::time::Duration::from_secs(30)));
        assert!(parent.children().iter().all(|&c| cache.contains(c)));
        assert!(cache.contains(parent), "the writer built the parent before settling");
        // Nothing handed over since: settles at once.
        assert!(keeper.settle(std::time::Duration::ZERO));
        drop(keeper);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_full_queue_drops_the_write_and_never_blocks_the_caller() {
        use std::sync::mpsc;
        let (started_tx, started) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();
        let (done_tx, done) = mpsc::channel();
        // A writer stuck on its first batch, with room for two more nodes.
        let keeper = Keeper::spawn(2, move |batch| {
            let _ = started_tx.send(());
            if done_tx.send(batch.len()).is_ok() {
                // Only the first batch waits.
                let _ = released.recv();
            }
        })
        .unwrap();
        let node = |i: i32| dense(CubeKey::new(0, i, 0, 0), 1);
        assert!(keeper.queue(node(0), 0));
        started.recv().unwrap();
        assert!(keeper.queue(node(1), 0));
        assert!(keeper.queue(node(2), 0));
        let at = std::time::Instant::now();
        // Full: dropped at once, counted.
        assert!(!keeper.queue(node(3), 0));
        assert!(!keeper.queue(node(4), 0));
        assert!(at.elapsed() < std::time::Duration::from_millis(500));
        assert_eq!(keeper.dropped(), 2);
        let _ = release.send(());
        drop(release);
        drop(keeper);
        // What was queued was written: the first alone, then the two together.
        let sizes: Vec<usize> = done.try_iter().collect();
        assert_eq!(sizes.iter().sum::<usize>(), 3, "{sizes:?}");
        assert_eq!(sizes[0], 1);
    }
}
