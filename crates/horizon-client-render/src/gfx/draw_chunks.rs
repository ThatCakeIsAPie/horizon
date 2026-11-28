//! Count draws cut into chunks with a count each, for lists whose room is far larger than
//! what they draw.
//!
//! `far_cull` draws each page's list with one `multi_draw_indexed_indirect_count` whose
//! largest count is the page's whole region (`RUNS` draws for each of its records: about
//! 360k draws at 90k far records). On the GTX 1070 Ti such a draw costs in proportion to
//! that largest count, not to the count the GPU wrote: phase 2, drawing a few thousand
//! triangles, cost 1.33 ms at every view. Here each region is cut into chunks of at most
//! [`chunk_env`] draws, a compute pass writes each chunk's own count from the page's
//! (`min(len, count - start)`, 0 past the end), and the page is drawn chunk by chunk, each
//! with its chunk's room as its largest count. The draws and their order are the same.

use std::num::NonZeroU64;
use std::ops::Range;

const SHADER: &str = "
struct Params { chunks: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<storage, read> counts: array<u32>;
@group(0) @binding(1) var<storage, read_write> chunk_counts: array<u32>;
@group(0) @binding(2) var<storage, read> chunks: array<vec4<u32>>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(64)
fn chunk(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.y * 65535u * 64u + id.x;
    if i >= params.chunks {
        return;
    }
    let c = chunks[i];
    let total = counts[c.x];
    chunk_counts[i] = min(c.z, total - min(total, c.y));
}
";

/// Largest count of a chunk: `HORIZON_DRAW_CHUNK=<n>`, e.g. 4096 (a few dozen draws a frame
/// at 90k records). Off by default (0: each region in one call, as before): on the GTX 1070
/// Ti it measured no change (far_cull's phase 2 draws 1.33 ms either way), so the cost is
/// not the largest count alone.
pub fn chunk_env() -> u32 {
    static CHUNK: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *CHUNK.get_or_init(|| {
        std::env::var("HORIZON_DRAW_CHUNK")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    })
}

/// One chunk: `[count word, start in the region, room, 0]`.
type ChunkWords = [u32; 4];

/// The chunks of regions `(first draw, size)`, each with its count's word, in order:
/// their words and, per region, its chunks as `(chunk index, first draw, room)`.
pub fn cut(
    regions: impl IntoIterator<Item = (u32, u32, u32)>,
    chunk: u32,
) -> (Vec<ChunkWords>, Vec<Vec<(u32, u32, u32)>>) {
    let mut words = Vec::new();
    let mut per_region = Vec::new();
    for (count_word, first, size) in regions {
        let mut here = Vec::new();
        let mut start = 0;
        while start < size {
            let room = (size - start).min(chunk.max(1));
            here.push((words.len() as u32, first + start, room));
            words.push([count_word, start, room, 0]);
            start += room;
        }
        per_region.push(here);
    }
    (words, per_region)
}

/// What the GPU writes for `words` with `counts`, on the CPU.
#[cfg(test)]
pub fn reference(words: &[ChunkWords], counts: &[u32]) -> Vec<u32> {
    words
        .iter()
        .map(|&[w, start, room, _]| {
            let total = counts[w as usize];
            room.min(total - total.min(start))
        })
        .collect()
}

struct Group {
    counts: wgpu::Buffer,
    group: wgpu::BindGroup,
}

pub struct DrawChunks {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    chunks: wgpu::Buffer,
    /// One count per chunk.
    pub chunk_counts: wgpu::Buffer,
    capacity: u64,
    n: u32,
    /// Per region of the last `prepare`, its chunks: `(chunk index, first draw, room)`.
    pub regions: Vec<Vec<(u32, u32, u32)>>,
    group: Option<Group>,
}

fn buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

const COUNTS_USAGE: wgpu::BufferUsages = wgpu::BufferUsages::INDIRECT
    .union(wgpu::BufferUsages::STORAGE)
    .union(if cfg!(test) {
        wgpu::BufferUsages::COPY_SRC
    } else {
        wgpu::BufferUsages::empty()
    });
const IN_USAGE: wgpu::BufferUsages =
    wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_DST);

impl DrawChunks {
    pub fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Draw chunks"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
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
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Draw chunks"),
            entries: &[
                entry(0, storage(true)),
                entry(1, storage(false)),
                entry(2, storage(true)),
                entry(
                    3,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(16),
                    },
                ),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Draw chunks"),
            bind_group_layouts: &[Some(&layout)],
            ..Default::default()
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Draw chunks"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("chunk"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self {
            pipeline,
            layout,
            params: buffer(
                device,
                "Draw chunk parameters",
                16,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            chunks: buffer(device, "Draw chunks", 16, IN_USAGE),
            chunk_counts: buffer(device, "Draw chunk counts", 4, COUNTS_USAGE),
            capacity: 1,
            n: 0,
            regions: Vec::new(),
            group: None,
        }
    }

    /// Stage a frame: regions `(count word in counts, first draw, size)`.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        uploads: &mut super::upload::Uploads,
        encoder: &mut wgpu::CommandEncoder,
        counts: &wgpu::Buffer,
        regions: impl IntoIterator<Item = (u32, u32, u32)>,
        chunk: u32,
    ) {
        let (words, per_region) = cut(regions, chunk);
        let n = words.len() as u64;
        if n > self.capacity {
            self.capacity = n.next_power_of_two();
            self.chunks = buffer(device, "Draw chunks", self.capacity * 16, IN_USAGE);
            self.chunk_counts =
                buffer(device, "Draw chunk counts", self.capacity * 4, COUNTS_USAGE);
            self.group = None;
        }
        if self.group.as_ref().is_none_or(|g| g.counts != *counts) {
            fn whole(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
                wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                }
            }
            self.group = Some(Group {
                counts: counts.clone(),
                group: device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Draw chunks"),
                    layout: &self.layout,
                    entries: &[
                        whole(0, counts),
                        whole(1, &self.chunk_counts),
                        whole(2, &self.chunks),
                        whole(3, &self.params),
                    ],
                }),
            });
        }
        if n > 0 {
            uploads.buffer(encoder, &self.chunks, 0, bytemuck::cast_slice(&words));
        }
        uploads.buffer(
            encoder,
            &self.params,
            0,
            bytemuck::cast_slice(&[n as u32, 0, 0, 0]),
        );
        self.n = n as u32;
        self.regions = per_region;
    }

    /// The chunks' counts from `counts` as they stand (after the pass that wrote them).
    pub fn dispatch(&self, pass: &mut wgpu::ComputePass<'_>) {
        let Some(group) = self.group.as_ref().filter(|_| self.n > 0) else {
            return;
        };
        let groups = self.n.div_ceil(64);
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group.group, &[]);
        pass.dispatch_workgroups(groups.min(65535), groups.div_ceil(65535), 1);
    }

    /// Region `region`'s chunks, drawn from `draws` with the caller's buffers bound.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, draws: &wgpu::Buffer, region: usize) {
        for &(index, first, room) in self.regions.get(region).into_iter().flatten() {
            pass.multi_draw_indexed_indirect_count(
                draws,
                u64::from(first) * 20,
                &self.chunk_counts,
                u64::from(index) * 4,
                room,
            );
        }
    }

    /// The chunk indices of region `region`.
    #[cfg(test)]
    pub fn chunk_range(&self, region: usize) -> Range<u32> {
        match self.regions.get(region).map(|r| (r.first(), r.last())) {
            Some((Some(a), Some(b))) => a.0..b.0 + 1,
            _ => 0..0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx::test_gpu;

    #[test]
    fn cut_tiles_each_region_in_order() {
        let (words, per) = cut([(9, 0, 10), (10, 10, 0), (11, 10, 4)], 4);
        assert_eq!(
            words,
            vec![[9, 0, 4, 0], [9, 4, 4, 0], [9, 8, 2, 0], [11, 0, 4, 0]]
        );
        assert_eq!(
            per,
            vec![
                vec![(0, 0, 4), (1, 4, 4), (2, 8, 2)],
                vec![],
                vec![(3, 10, 4)]
            ]
        );
        // A chunk of 0 counts as 1.
        let (words, _) = cut([(0, 5, 3)], 0);
        assert_eq!(words, vec![[0, 0, 1, 0], [0, 1, 1, 0], [0, 2, 1, 0]]);
    }

    #[test]
    fn chunk_counts_add_up_to_the_page_count() {
        let (words, per) = cut([(0, 0, 10), (1, 10, 9)], 4);
        for counts in [[0, 0], [3, 9], [10, 1], [4, 8]] {
            let got = reference(&words, &counts);
            for (r, chunks) in per.iter().enumerate() {
                let sum: u32 = chunks.iter().map(|c| got[c.0 as usize]).sum();
                assert_eq!(sum, counts[r]);
                // Only a prefix of chunks is full, then one partial, then empty.
                let drawn: Vec<u32> = chunks.iter().map(|c| got[c.0 as usize]).collect();
                let full = drawn.iter().take_while(|&&d| d == 4).count();
                assert!(drawn[full..].iter().skip(1).all(|&d| d == 0), "{drawn:?}");
            }
        }
    }

    /// On a real device: the chunk counts the GPU writes are `reference`'s, so the chunked
    /// draws read exactly the page's first `count` commands, in order.
    #[test]
    fn gpu_chunk_counts_match_the_reference() {
        let _gpu = test_gpu::lock();
        let Ok(adapter) = pollster::block_on(test_gpu::instance().request_adapter(
            &wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            },
        )) else {
            eprintln!("skipped: no adapter");
            return;
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))
            .expect("GPU test device creation failed");
        let counts: Vec<u32> = vec![7, 0, 4096, 4097, 12_000, 1];
        let counts_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test counts"),
            size: (counts.len() * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&counts_buffer, 0, bytemuck::cast_slice(&counts));
        let regions = [
            (0, 0, 8),
            (1, 8, 100),
            (2, 108, 4096),
            (3, 4204, 9000),
            (4, 13_204, 12_000),
            (5, 25_204, 3),
        ];
        let mut chunks = DrawChunks::new(&device);
        let mut uploads = super::super::upload::Uploads::new(&device);
        let mut encoder = device.create_command_encoder(&Default::default());
        chunks.prepare(
            &device,
            &mut uploads,
            &mut encoder,
            &counts_buffer,
            regions,
            4096,
        );
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            chunks.dispatch(&mut pass);
        }
        uploads.finish(&encoder);
        queue.submit([encoder.finish()]);
        let n = chunks.n as u64;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: n * 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&chunks.chunk_counts, 0, &staging, 0, n * 4);
        queue.submit([encoder.finish()]);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let got: Vec<u32> =
            bytemuck::pod_collect_to_vec(&staging.slice(..).get_mapped_range().unwrap());
        let (words, _) = cut(regions, 4096);
        assert_eq!(got, reference(&words, &counts));
        // Each region draws min(count, size) commands in all.
        for (r, &(_, _, size)) in regions.iter().enumerate() {
            let sum: u32 = chunks.chunk_range(r).map(|i| got[i as usize]).sum();
            assert_eq!(sum, counts[r].min(size));
        }
    }
}
