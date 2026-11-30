//! Far cube terrain, generated, meshed and drawn on the GPU.
//!
//! The CPU only decides which nodes exist (`lod::cube::plan`, `CubeLod`). A node
//! arrives as a slot of the GPU node pool (generated there, or a CPU-sampled
//! node uploaded into one), the mesher (`cube_mesh`) turns it into quads in the
//! geometry arena, and every frame a compute pass culls the nodes and writes one
//! indirect draw per (node, direction, pass) that the vertex-pulling pipelines
//! of `cube_far.wgsl` draw, shaded by terrain.wgsl as the far tiles are.
//!
//! # Per frame
//!
//! 1. [`CubeFar::upload`] (the call that replaces `upload_cube_lods` for these
//!    nodes): polls the mesher, installs meshed nodes in the node table, hands
//!    the next batch to the mesher, and fades new nodes in and replaced ones
//!    out set by set (`lod::swap`): as soon as nothing overlapping them is
//!    pending or in the mesher, as `Renderer::upload_cube_lods` does.
//! 2. [`CubeFar::prepare`]: the culling pass (`cube_cull.wgsl`), before the
//!    world pass.
//! 3. [`CubeFar::draw`]: in the world pass, solid after the terrain, then the
//!    water in the translucent stage. One `multi_draw_indirect_count` per pass
//!    where the device draws counts the GPU wrote, else a `multi_draw_indirect`
//!    over the cleared (zero-sized) tail.
//!
//! # Node table
//!
//! [`NODE_WORDS`] words per node id: origin, level, fade times, flags, and the
//! twelve `(first quad, quads)` ranges. The ids are the draws' first instances.
use super::{
    cube_gen::{GpuBackend, PoolHandle, SLOT_BYTES},
    cube_mesh::{
        CubeMesher, MATERIAL_STRIDE, MAX_JOBS, MaterialTable, MeshJob, Meshed, NONE, cover_words,
        uniform_quads,
    },
};
use crate::{
    fast_hash::FxHashMap,
    lod::{
        cube::{CubeKey, GpuContent, GpuNode},
        swap::{OverlapStats, Overlaps, Swap},
        water_depth,
    },
};
use glam::{DVec3, Vec4};
use std::{borrow::Cow, collections::VecDeque, time::Instant};

/// Words per node in the node table.
pub const NODE_WORDS: usize = 32;
/// Nodes the table holds: a plan of `lod::cube::NODE_BUDGET` nodes and the nodes it
/// replaces while it comes in (about 350 bytes of buffers each).
pub const MAX_NODES: u32 = 1 << 18;
/// Fade time in milliseconds (`lod::FADE`).
const FADE_MS: u32 = 600;
const NOT_SET: u32 = u32::MAX;
/// The arena is at most this many quads (256 MiB), or what the device binds.
const MAX_ARENA_QUADS: u32 = 32 << 20;

/// Counters for `CubeLodStats` and the overlay.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FarStats {
    /// Nodes in the node table (including empty ones).
    pub nodes: usize,
    /// Waiting for the mesher.
    pub pending: usize,
    /// Nodes meshed on the GPU, ever.
    pub meshed: u64,
    /// Uniform nodes that needed no GPU work, ever.
    pub uniform: u64,
    /// Nodes the arena or table had no room for, ever.
    pub failed: u64,
    pub arena_bytes: u64,
    pub arena_capacity_bytes: u64,
    /// Pool bytes in use (slots not free).
    pub pool_bytes: u64,
    /// Whether a mesher batch is in flight.
    pub meshing: bool,
    /// Nodes not drawn yet that wait for the mesher or are in its batch
    /// (a drawn node made again is not counted: its old one shows).
    pub waiting_new: usize,
}

struct Held {
    id: Option<u32>,
    start: u32,
    total: u32,
    shown: Option<u32>,
    dying: Option<u32>,
}

/// `cube_cull.wgsl`'s `Frame`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FrameUniform {
    planes: [[f32; 4]; 6],
    cam_int: [i32; 4],
    cam_frac: [f32; 4],
    now: u32,
    nodes: u32,
    /// The sea's surface (sea level + 1): far water is drawn up to it.
    water_top: i32,
    pad: u32,
}

/// The state a [`CubeFar`] needs from the renderer to build its pipelines.
pub struct DrawSetup<'a> {
    /// Group 0 of the terrain pipelines.
    pub bindings: &'a wgpu::BindGroupLayout,
    pub format: wgpu::TextureFormat,
    /// `SPRITE_ARRAYS` and `SPRITE_SPLIT`.
    pub sprite_constants: [f64; 2],
    /// `multi_draw_indirect_count` is available and safe on this backend.
    pub counts: bool,
}

impl DrawSetup<'_> {
    /// The fragment constants of terrain.wgsl's stages, as the renderer's terrain pipelines
    /// give them: the sprite arrays, and `HDR_WRITE_LIGHT` on the float frame
    /// (`LINEAR_FRAME`), whose world shaders write their own light rather than a mark.
    pub fn constants(&self) -> [(&'static str, f64); 3] {
        [
            ("SPRITE_ARRAYS", self.sprite_constants[0]),
            ("SPRITE_SPLIT", self.sprite_constants[1]),
            (
                "HDR_WRITE_LIGHT",
                f64::from(u8::from(self.format == super::LINEAR_FRAME)),
            ),
        ]
    }
}

pub struct CubeFar {
    device: wgpu::Device,
    queue: wgpu::Queue,
    mesher: CubeMesher,
    pool: PoolHandle,
    table: MaterialTable,
    air: u32,
    /// The generator's sea level + 1 (`FrameUniform::water_top`).
    water_top: i32,
    node_buffer: wgpu::Buffer,
    biomes: wgpu::Buffer,
    solid_args: wgpu::Buffer,
    translucent_args: wgpu::Buffer,
    draw_counts: wgpu::Buffer,
    frame_buffer: wgpu::Buffer,
    cull: wgpu::ComputePipeline,
    cull_group: wgpu::BindGroup,
    draw_group: wgpu::BindGroup,
    solid: wgpu::RenderPipeline,
    translucent: wgpu::RenderPipeline,
    /// The terrain visibility buffer's pipelines (`vis_terrain`), where the device took them.
    vis: Option<super::vis_terrain::FamilyPipelines>,
    counts: bool,
    nodes: FxHashMap<CubeKey, Held>,
    free_ids: Vec<u32>,
    next_id: u32,
    pending: FxHashMap<CubeKey, GpuNode>,
    order: VecDeque<CubeKey>,
    /// Which nodes show and fade, and when: pending and meshing ones wait.
    swap: Swap,
    /// The nodes drawn, and how many pairs of them overlap (`lod::swap`).
    overlaps: Overlaps,
    /// The batch in the mesher belongs to a forgotten plan (`clear`).
    discard: bool,
    /// Keys of the batch in flight not drawn when it began.
    meshing_new: usize,
    epoch: Instant,
    stats: FarStats,
}

/// The terrain shader (with the HDR light it writes, `terrain_shader`) and the
/// vertex-pulling entry point appended.
pub fn shader_source() -> String {
    format!(
        "{}\n{}",
        super::terrain_shader(),
        include_str!("cube_far.wgsl")
    )
}

impl CubeFar {
    /// The GPU far terrain on the sampler's device, or `None` when it cannot
    /// run (too few storage buffers, shader errors, no room for the buffers).
    pub fn new(
        backend: &GpuBackend,
        states: usize,
        air: u32,
        setup: &DrawSetup<'_>,
    ) -> Option<Self> {
        let (device, queue) = (&backend.device, &backend.queue);
        let limits = device.limits();
        if limits.max_storage_buffers_per_shader_stage < 5 {
            return None;
        }
        let arena_quads =
            (limits.max_storage_buffer_binding_size / 8).min(u64::from(MAX_ARENA_QUADS)) as u32;
        let mesher = CubeMesher::new(
            device,
            queue,
            backend.pool.buffer(),
            arena_quads,
            states as u32,
            air,
        )?;
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let buffer = |label, size: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let st = wgpu::BufferUsages::STORAGE;
        let dst = wgpu::BufferUsages::COPY_DST;
        let node_buffer = buffer(
            "Cube far nodes",
            u64::from(MAX_NODES) * (NODE_WORDS as u64) * 4,
            st | dst,
        );
        let instances = buffer("Cube far instances", u64::from(MAX_NODES) * 32, st);
        let biomes = buffer("Cube far biomes", 256 * 16, st | dst);
        let args_bytes = u64::from(MAX_NODES) * 6 * 16;
        let indirect = wgpu::BufferUsages::INDIRECT;
        let solid_args = buffer("Cube far solid draws", args_bytes, st | indirect | dst);
        let translucent_args = buffer("Cube far water draws", args_bytes, st | indirect | dst);
        let draw_counts = buffer("Cube far draw counts", 8, st | indirect | dst);
        let frame_buffer = buffer(
            "Cube far frame",
            std::mem::size_of::<FrameUniform>() as u64,
            wgpu::BufferUsages::UNIFORM | dst,
        );

        // Culling.
        let cull_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Cube far culling"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("cube_cull.wgsl"))),
        });
        let compute_entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let storage = |read_only| wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let cull_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Cube far culling"),
            entries: &[
                compute_entry(
                    0,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                compute_entry(1, storage(true)),
                compute_entry(2, storage(false)),
                compute_entry(3, storage(false)),
                compute_entry(4, storage(false)),
                compute_entry(5, storage(false)),
            ],
        });
        let cull = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Cube far culling"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("Cube far culling"),
                    bind_group_layouts: &[Some(&cull_layout)],
                    ..Default::default()
                }),
            ),
            module: &cull_module,
            entry_point: Some("cull_main"),
            compilation_options: Default::default(),
            cache: None,
        });
        fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            }
        }
        let cull_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Cube far culling"),
            layout: &cull_layout,
            entries: &[
                entry(0, &frame_buffer),
                entry(1, &node_buffer),
                entry(2, &instances),
                entry(3, &solid_args),
                entry(4, &translucent_args),
                entry(5, &draw_counts),
            ],
        });

        // Drawing: group 0 is the terrain's, group 1 the pulled buffers.
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Cube far terrain"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(shader_source())),
        });
        // The visibility buffer's resolve reads the quads in its fragment stage.
        let vertex_storage = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: storage(true),
            count: None,
        };
        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Cube far draws"),
            entries: &[
                vertex_storage(30),
                vertex_storage(31),
                vertex_storage(32),
                vertex_storage(33),
            ],
        });
        let draw_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Cube far draws"),
            layout: &draw_layout,
            entries: &[
                entry(30, mesher.arena()),
                entry(31, &instances),
                entry(32, mesher.materials()),
                entry(33, &biomes),
            ],
        });
        let draw_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Cube far terrain"),
            bind_group_layouts: &[Some(setup.bindings), Some(&draw_layout)],
            ..Default::default()
        });
        let constants = setup.constants();
        let pipeline = |label: &str, fragment: &str, blend: Option<wgpu::BlendState>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&draw_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_cube_quads"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fragment),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &constants,
                        ..Default::default()
                    },
                    targets: &[Some(wgpu::ColorTargetState {
                        format: setup.format,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let solid = pipeline("Cube far solid", "fs_solid", None);
        let translucent = pipeline(
            "Cube far water",
            "fs_translucent",
            Some(wgpu::BlendState::ALPHA_BLENDING),
        );
        let vis = super::vis_terrain::env_allows()
            .then(|| {
                super::vis_terrain::family_pipelines(
                    device,
                    &super::vis_terrain::FamilyDesc {
                        label: "Cube far visibility",
                        source: super::vis_terrain::source(
                            &shader_source(),
                            super::vis_terrain::CUBE,
                        ),
                        terrain: setup.bindings,
                        group1: &draw_layout,
                        buffers: &[],
                        cull: Some(wgpu::Face::Back),
                        id_entry: "vs_vis_cube",
                        resolve_entry: "fs_vis_resolve_cube",
                        constants: &constants,
                        hdr_constants: None,
                        format: setup.format,
                    },
                )
            })
            .flatten();
        if let Some(error) = pollster::block_on(validation.pop()) {
            log::warn!("Horizon renderer: far terrain not drawn on the GPU ({error})");
            return None;
        }
        Some(Self {
            device: device.clone(),
            queue: queue.clone(),
            mesher,
            pool: backend.pool.clone(),
            table: MaterialTable::new(states),
            air,
            // A world with no sea surface passes a huge sea level (Earth:
            // `i32::MAX / 4`); `cube_cull.wgsl` clamps before subtracting.
            water_top: backend.params.sea_level.saturating_add(1),
            node_buffer,
            biomes,
            solid_args,
            translucent_args,
            draw_counts,
            frame_buffer,
            cull,
            cull_group,
            draw_group,
            solid,
            translucent,
            vis,
            counts: setup.counts,
            nodes: FxHashMap::default(),
            free_ids: Vec::new(),
            next_id: 0,
            pending: FxHashMap::default(),
            order: VecDeque::new(),
            swap: Swap::default(),
            overlaps: Overlaps::default(),
            discard: false,
            meshing_new: 0,
            epoch: Instant::now(),
            stats: FarStats::default(),
        })
    }

    /// The device the nodes must be generated on.
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Whether this draws the nodes of `backend`'s generator: the same device
    /// and the same node pool (its slots are read from that pool's buffer).
    pub fn serves(&self, backend: &GpuBackend) -> bool {
        self.device == backend.device && self.pool.same_pool(&backend.pool)
    }

    /// The material table (`cube_far.wgsl`'s `cf_materials`), for other
    /// far-terrain draws that share it (`gfx::surface_tile`).
    pub fn material_buffer(&self) -> &wgpu::Buffer {
        self.mesher.materials()
    }

    /// The biome colour table (`cf_biomes`).
    pub fn biome_buffer(&self) -> &wgpu::Buffer {
        &self.biomes
    }

    fn now_ms(&self) -> u32 {
        (self.epoch.elapsed().as_millis() as u32).min(NOT_SET - 1)
    }

    /// Stores material records (and the biome colours, when they changed).
    pub fn set_materials(
        &mut self,
        records: &[(u32, [u32; MATERIAL_STRIDE])],
        biomes: Option<&[u32]>,
    ) {
        for (state, record) in records {
            self.table.set(*state, record);
        }
        self.mesher.write_materials(records);
        if let Some(biomes) = biomes {
            let n = biomes.len().min(256 * 4);
            self.queue
                .write_buffer(&self.biomes, 0, bytemuck::cast_slice(&biomes[..n]));
        }
    }

    /// Takes in nodes to mesh and the keys to retire once they are in.
    pub fn queue(&mut self, nodes: Vec<GpuNode>, removed: Vec<CubeKey>) {
        for node in nodes {
            let key = node.key;
            self.swap.queued(key);
            if let Some(old) = self.pending.insert(key, node) {
                self.release(&old);
            } else {
                self.order.push_back(key);
            }
        }
        for key in removed {
            if let Some(old) = self.pending.remove(&key) {
                self.release(&old);
                self.swap.unwait(key);
            }
            self.swap.retire(key);
        }
    }

    /// `key` stops waiting for the mesher (installed, failed or discarded),
    /// unless a newer node of it is pending.
    fn unwait(&mut self, key: CubeKey) {
        self.swap.unwait(key);
        if self.pending.contains_key(&key) {
            self.swap.queued(key);
        }
    }

    fn release(&self, node: &GpuNode) {
        if let GpuContent::Slot(slot) = node.content {
            self.pool.free(slot);
        }
    }

    fn write_node(&self, id: u32, words: &[u32; NODE_WORDS]) {
        self.queue.write_buffer(
            &self.node_buffer,
            u64::from(id) * (NODE_WORDS as u64) * 4,
            bytemuck::cast_slice(words),
        );
    }

    fn word(&self, id: u32, word: usize, value: u32) {
        self.queue.write_buffer(
            &self.node_buffer,
            (u64::from(id) * NODE_WORDS as u64 + word as u64) * 4,
            bytemuck::bytes_of(&value),
        );
    }

    fn take_id(&mut self) -> Option<u32> {
        self.free_ids.pop().or_else(|| {
            (self.next_id < MAX_NODES).then(|| {
                self.next_id += 1;
                self.next_id - 1
            })
        })
    }

    /// Puts a meshed (or CPU-made) node in the table, replacing the key's
    /// old one (which keeps its fade state).
    fn install(&mut self, key: CubeKey, start: u32, total: u32, ranges: [(u32, u32); 12]) {
        let shown = self.nodes.remove(&key).and_then(|old| {
            self.drop_held(&old);
            old.shown.filter(|_| old.dying.is_none())
        });
        let id = if total == 0 {
            None
        } else {
            match self.take_id() {
                Some(id) => Some(id),
                None => {
                    self.mesher.free(start, total);
                    self.stats.failed += 1;
                    self.swap.forget(key);
                    self.unwait(key);
                    return;
                }
            }
        };
        if let Some(id) = id {
            let mut words = [0u32; NODE_WORDS];
            let o = key.origin();
            words[0] = o[0] as u32;
            words[1] = o[1] as u32;
            words[2] = o[2] as u32;
            words[3] = u32::from(key.level);
            words[4] = shown.unwrap_or(NOT_SET);
            words[5] = NOT_SET;
            words[6] = 1;
            for (k, (first, count)) in ranges.iter().enumerate() {
                words[8 + 2 * k] = *first;
                words[9 + 2 * k] = *count;
            }
            self.write_node(id, &words);
        }
        self.nodes.insert(
            key,
            Held {
                id,
                start,
                total,
                shown,
                dying: None,
            },
        );
        self.swap.installed(key, shown.is_some());
        if self.pending.contains_key(&key) {
            self.swap.queued(key);
        }
        self.track(key);
    }

    /// Notes whether `key` draws now, for the overlap counter.
    fn track(&mut self, key: CubeKey) {
        let drawn = self
            .nodes
            .get(&key)
            .is_some_and(|held| held.id.is_some() && held.shown.is_some());
        self.overlaps.set(key, drawn);
    }

    /// The overlap counter: pairs of drawn nodes one holding the other.
    pub fn overlap_stats(&self) -> OverlapStats {
        self.overlaps.stats()
    }

    fn drop_held(&mut self, held: &Held) {
        if let Some(id) = held.id {
            self.word(id, 6, 0);
            self.free_ids.push(id);
        }
        self.mesher.free(held.start, held.total);
    }

    fn remove(&mut self, key: CubeKey) {
        if let Some(held) = self.nodes.remove(&key) {
            self.drop_held(&held);
        }
        self.overlaps.set(key, false);
    }

    /// Whether `key`'s top is the sea's surface (`MeshJob::sea_top`).
    fn sea_top(&self, key: CubeKey) -> bool {
        i64::from(key.origin()[1]) + i64::from(key.size()) == i64::from(self.water_top)
    }

    /// A uniform node needs no GPU work: air draws nothing, a fluid its top
    /// where it ends on the node's top (the sea's surface, or columns with
    /// fluid `tops`), rock its six faces, written by the CPU.
    fn install_uniform(
        &mut self,
        key: CubeKey,
        state: u32,
        biome: u16,
        tops: Option<&[u16; 256]>,
        water: Option<i32>,
    ) {
        self.stats.uniform += 1;
        let (solid, translucent) = if state == self.air {
            (Vec::new(), Vec::new())
        } else {
            let sea_top = self.sea_top(key);
            let water = water.map(|w| water_depth::node_local(w, key.origin()[1]));
            uniform_quads(
                &self.table,
                state,
                biome.min(255) as u8,
                sea_top,
                tops,
                key.level,
                water,
            )
        };
        // One range per (dir, pass), solid quads first in dir order.
        let mut all: Vec<[u32; 2]> = Vec::new();
        let mut ranges = [(0u32, 0u32); 12];
        let mut by_dir: [(Vec<[u32; 2]>, Vec<[u32; 2]>); 6] = Default::default();
        for quad in solid {
            by_dir[(quad[0] >> 20 & 7) as usize].0.push(quad);
        }
        for (dir, quad) in translucent {
            by_dir[dir as usize].1.push(quad);
        }
        let mut counts = [0u32; 12];
        for (dir, (s, t)) in by_dir.iter().enumerate() {
            counts[dir * 2] = s.len() as u32;
            counts[dir * 2 + 1] = t.len() as u32;
            all.extend(s);
            all.extend(t);
        }
        let total = all.len() as u32;
        let Some(first) = self.mesher.write_quads(&all) else {
            self.stats.failed += 1;
            self.unwait(key);
            return;
        };
        let mut at = first;
        for k in 0..12 {
            ranges[k] = (at, counts[k]);
            at += counts[k];
        }
        // The order written is dir 0 solid, dir 0 translucent, dir 1 ...: matches `k`.
        self.install(key, first, total, ranges);
    }

    /// Polls the mesher, starts the next batch, and fades the nodes in and
    /// out as their sets are in (`Swap::step`). Call every frame.
    pub fn upload(&mut self) {
        let now = self.now_ms();
        let faded: Vec<CubeKey> = self
            .nodes
            .iter()
            .filter(|(_, n)| n.dying.is_some_and(|d| now.saturating_sub(d) >= FADE_MS))
            .map(|(&k, _)| k)
            .collect();
        for key in faded {
            self.remove(key);
            self.swap.forget(key);
        }
        if let Some(meshed) = self.mesher.poll() {
            for Meshed {
                key,
                slot,
                start,
                ranges,
                failed,
                ..
            } in meshed
            {
                // The emit pass is submitted: the slot can be regenerated.
                self.pool.free(slot);
                if self.discard {
                    if !failed {
                        self.mesher.free(start, ranges.iter().map(|r| r.1).sum());
                    }
                    continue;
                }
                if failed {
                    self.stats.failed += 1;
                    self.unwait(key);
                    continue;
                }
                self.stats.meshed += 1;
                let total = ranges.iter().map(|r| r.1).sum();
                self.install(key, start, total, ranges);
            }
        }
        if self.mesher.idle() {
            self.discard = false;
            self.meshing_new = 0;
        }
        if !self.pending.is_empty() {
            let idle = self.mesher.idle();
            let mut jobs = Vec::new();
            let mut keep = VecDeque::new();
            // Nodes not drawn yet go first: a drawn node made again (late
            // content) already shows, and waiting behind those left the
            // far view's new nodes undrawn for seconds.
            if idle {
                let (new, old): (VecDeque<CubeKey>, VecDeque<CubeKey>) =
                    std::mem::take(&mut self.order)
                        .into_iter()
                        .partition(|k| !self.nodes.contains_key(k));
                self.order = new;
                self.order.extend(old);
            }
            while let Some(key) = self.order.pop_front() {
                let Some(node) = self.pending.remove(&key) else {
                    continue;
                };
                match node.content {
                    // Uniform nodes need no mesher: they go in at once.
                    GpuContent::Uniform(voxel) => self.install_uniform(
                        key,
                        voxel.state.0,
                        voxel.biome,
                        node.fluid_tops.as_deref(),
                        node.water,
                    ),
                    GpuContent::Slot(slot) if idle && jobs.len() < MAX_JOBS => jobs.push(MeshJob {
                        key,
                        slot,
                        cover: node.cover.as_deref().map(cover_words),
                        neighbours: [NONE; 6],
                        sea_top: self.sea_top(key),
                        fluid_tops: node.fluid_tops,
                        water: node
                            .water
                            .map(|w| water_depth::node_local(w, key.origin()[1])),
                    }),
                    GpuContent::Slot(_) => {
                        self.pending.insert(key, node);
                        keep.push_back(key);
                    }
                }
            }
            self.order = keep;
            if !jobs.is_empty() {
                self.meshing_new = jobs
                    .iter()
                    .filter(|j| !self.nodes.contains_key(&j.key))
                    .count();
                self.mesher.begin(jobs);
            }
        }
        let step = self.swap.step();
        let now = self.now_ms();
        // Replaced, a fade cut short, or never shown: gone this frame.
        for key in step.drop {
            self.remove(key);
        }
        // Nothing drawn over their place: they fade out alone.
        for key in step.fade {
            let Some(held) = self.nodes.get_mut(&key) else {
                continue;
            };
            if held.dying.is_some() {
                continue;
            }
            match held.id {
                Some(id) if held.shown.is_some() => {
                    held.dying = Some(now);
                    self.word(id, 5, now);
                    // Live and alone (cube_cull.wgsl): it fades out.
                    self.word(id, 6, 3);
                }
                // Nothing drawn, or never shown: nothing to fade.
                _ => self.remove(key),
            }
        }
        // In place of the nodes dropped above: whole at once, no cross-fade
        // over them. Over nothing drawn: they fade in.
        let whole = now.saturating_sub(FADE_MS);
        let shows = step.show.iter().map(|&k| (k, whole));
        for (key, since) in shows.chain(step.fade_in.iter().map(|&k| (k, now))) {
            let Some(held) = self.nodes.get_mut(&key) else {
                continue;
            };
            held.shown = Some(since);
            if let Some(id) = held.id {
                self.word(id, 4, since);
            }
            self.track(key);
        }
        self.overlaps.frame();
    }

    /// Whether node `key` is drawn whole now: shown, faded in, not going
    /// (`Renderer::cube_node_whole`).
    pub fn whole(&self, key: CubeKey) -> bool {
        let now = self.now_ms();
        self.nodes.get(&key).is_some_and(|held| {
            held.dying.is_none()
                && held
                    .shown
                    .is_some_and(|since| since != NOT_SET && now.saturating_sub(since) >= FADE_MS.min(now))
        })
    }

    /// Whether any node is in the table (`Renderer::far_view_drawn`).
    pub fn has_nodes(&self) -> bool {
        !self.nodes.is_empty()
    }

    /// Whether `key` is meshed and in the table (drawn or known empty).
    pub fn has(&self, key: CubeKey) -> bool {
        self.nodes.contains_key(&key)
    }

    /// The counters.
    pub fn stats(&self) -> FarStats {
        let free = self.pool.free_slots() as u64;
        FarStats {
            nodes: self.nodes.len(),
            pending: self.pending.len(),
            arena_bytes: self.mesher.arena_used_bytes(),
            arena_capacity_bytes: u64::from(self.mesher.arena_capacity_quads()) * 8,
            pool_bytes: (u64::from(self.pool.capacity()) - free) * SLOT_BYTES,
            meshing: !self.mesher.idle(),
            waiting_new: self.meshing_new
                + self
                    .pending
                    .keys()
                    .filter(|k| !self.nodes.contains_key(k))
                    .count(),
            ..self.stats
        }
    }

    /// Forgets every node and what waits.
    pub fn clear(&mut self) {
        for (_, node) in std::mem::take(&mut self.pending) {
            self.release(&node);
        }
        self.order.clear();
        self.swap.clear();
        self.discard = !self.mesher.idle();
        let keys: Vec<CubeKey> = self.nodes.keys().copied().collect();
        for key in keys {
            self.remove(key);
        }
    }

    /// The culling pass for this frame: `planes` the camera-relative frustum.
    pub fn prepare(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        camera: DVec3,
        planes: [Vec4; 6],
    ) {
        if self.next_id == 0 {
            return;
        }
        let floor = camera.floor();
        let frame = FrameUniform {
            planes: planes.map(|p| p.to_array()),
            cam_int: [floor.x as i32, floor.y as i32, floor.z as i32, 0],
            cam_frac: [
                (camera.x - floor.x) as f32,
                (camera.y - floor.y) as f32,
                (camera.z - floor.z) as f32,
                0.0,
            ],
            now: self.now_ms(),
            nodes: self.next_id,
            water_top: self.water_top,
            pad: 0,
        };
        self.queue
            .write_buffer(&self.frame_buffer, 0, bytemuck::bytes_of(&frame));
        encoder.clear_buffer(&self.draw_counts, 0, None);
        if !self.counts {
            // Draws past the count are empty ones.
            let bytes = u64::from(self.next_id) * 6 * 16;
            encoder.clear_buffer(&self.solid_args, 0, Some(bytes));
            encoder.clear_buffer(&self.translucent_args, 0, Some(bytes));
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Cube far culling"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.cull);
        pass.set_bind_group(0, &self.cull_group, &[]);
        pass.dispatch_workgroups(self.next_id.div_ceil(64), 1, 1);
    }

    /// Draws the solid nodes (`water` false) or the water of the nodes, in the
    /// world pass with the terrain's group 0 bound.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, water: bool) {
        if self.next_id == 0 || self.nodes.is_empty() {
            return;
        }
        pass.set_pipeline(if water {
            &self.translucent
        } else {
            &self.solid
        });
        self.draw_nodes(pass, water);
    }

    /// Whether the solid nodes go through the terrain visibility buffer (its pipelines made).
    pub fn draws_ids(&self) -> bool {
        self.vis.is_some()
    }

    /// The solid nodes into the visibility buffer's ID pass (`draws_ids`).
    pub fn draw_ids(&self, pass: &mut wgpu::RenderPass<'_>) {
        if let Some(vis) = &self.vis
            && self.next_id != 0
            && !self.nodes.is_empty()
        {
            pass.set_pipeline(&vis.ids);
            self.draw_nodes(pass, false);
        }
    }

    /// The visibility buffer's resolve of the solid nodes' pixels (`group` its group 2).
    pub fn resolve(&self, pass: &mut wgpu::RenderPass<'_>, hdr: bool, group: &wgpu::BindGroup) {
        if let Some(vis) = &self.vis
            && self.next_id != 0
            && !self.nodes.is_empty()
        {
            vis.resolve_draw(pass, hdr, &self.draw_group, group);
        }
    }

    fn draw_nodes(&self, pass: &mut wgpu::RenderPass<'_>, water: bool) {
        pass.set_bind_group(1, &self.draw_group, &[]);
        let args = if water {
            &self.translucent_args
        } else {
            &self.solid_args
        };
        let max = self.next_id * 6;
        if self.counts {
            pass.multi_draw_indirect_count(args, 0, &self.draw_counts, u64::from(water) * 4, max);
        } else {
            pass.multi_draw_indirect(args, 0, max);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_drawing_shader_validates_with_the_terrain_shader() {
        let module = naga::front::wgsl::parse_str(&shader_source()).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
    }

    #[test]
    fn the_culling_shader_validates() {
        let module = naga::front::wgsl::parse_str(include_str!("cube_cull.wgsl")).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
    }

    #[test]
    fn the_frame_uniform_matches_the_shaders_layout() {
        // 6 planes, then vec4<i32> and vec4<f32> on 16-byte boundaries, then 4 words.
        assert_eq!(std::mem::size_of::<FrameUniform>(), 96 + 16 + 16 + 16);
        assert_eq!(NODE_WORDS, 8 + 12 * 2);
    }

    /// cube_cull.wgsl's direction test, camera at the origin: which of Down, Up, North,
    /// South, West, East a node from `lo` to `hi` (camera-relative) draws.
    fn front(lo: [f32; 3], hi: [f32; 3]) -> [bool; 6] {
        [
            0.0 < hi[1],
            0.0 > lo[1],
            0.0 < hi[2],
            0.0 > lo[2],
            0.0 < hi[0],
            0.0 > lo[0],
        ]
    }

    #[test]
    fn the_direction_test_is_the_shaders() {
        let source: String = include_str!("cube_cull.wgsl").split_whitespace().collect();
        assert!(
            source.contains(
                "front=array<bool,6>(0.0<hi.y,0.0>lo.y,0.0<hi.z,0.0>lo.z,0.0<hi.x,0.0>lo.x);"
            )
        );
        assert!(source.contains("if!front[dir]{continue;}"));
    }

    /// Every face a node's mesh can hold (cube_far.wgsl's `vs_main`: direction `dir`, axis
    /// `dir >> 1` of y, z, x, on the plane `coord + (dir & 1)` voxels, or an Up face on a
    /// fluid top inside its voxel) that faces a camera at the origin is in a direction the
    /// cull pass draws.
    #[test]
    fn the_direction_skip_is_conservative() {
        let mut seed = 0x853c_49e6_748f_ea9bu64;
        let mut next = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        let (mut faced, mut skipped) = (0, 0);
        for _ in 0..20_000 {
            let level = next(6) as u32;
            let size = (16u32 << level) as f32;
            let scale = (1u32 << level) as f32;
            // The camera near the node: inside it, on its faces, or a few nodes out.
            let lo: [f32; 3] = std::array::from_fn(|_| {
                let span = 3 * (16i64 << level);
                (next(2 * span as u64 + 1) as i64 - span) as f32
                    - if next(4) == 0 { 0.0 } else { 0.5 }
            });
            let hi = lo.map(|v| v + size);
            let shown = front(lo, hi);
            for _ in 0..16 {
                let dir = next(6) as usize;
                let voxel: [f32; 3] = std::array::from_fn(|_| next(16) as f32);
                // Axis 0 is y, 1 z, 2 x; a face's plane in camera-relative blocks.
                let (axis, along) = match dir >> 1 {
                    0 => (1, voxel[1]),
                    1 => (2, voxel[2]),
                    _ => (0, voxel[0]),
                };
                let up = (dir & 1) as f32;
                let mut plane = lo[axis] + (along + up) * scale;
                if dir == 1 && next(3) == 0 {
                    plane = lo[axis] + (along + (1 + next(255)) as f32 / 256.0) * scale;
                }
                // The camera faces it: on its front side.
                let faces = if dir & 1 == 1 {
                    0.0 > plane
                } else {
                    0.0 < plane
                };
                if faces {
                    faced += 1;
                    assert!(shown[dir], "dir {dir} plane {plane} box {lo:?} {hi:?}");
                }
                skipped += usize::from(!shown[dir]);
            }
        }
        assert!(faced > 10_000 && skipped > 10_000, "{faced} {skipped}");
    }
}
