//! Compaction of an indexed indirect draw list whose instance counts a GPU test zeroed.
//!
//! Occlusion culling's phase 2 replays every section draw the last result did not see, and
//! its box test sets the instance count of the ones it sees to 1; the rest stay 0. On
//! NVIDIA's Pascal (GTX 1070 Ti) the front end pays for each of those empty commands about
//! what it pays for a real one, so a list of thousands that draws a few dozen costs over a
//! millisecond. This pass copies each segment's non-empty commands, in their order, to the
//! front of the segment's own range in a second buffer and writes the segment's count, so
//! the draw is `multi_draw_indexed_indirect_count` over the same range, reading only the
//! kept commands.
//!
//! A segment is a run of draws the caller draws with one call (one page's run of the list);
//! [`segments`] cuts them. One workgroup per segment scans its flags in steps of 256 (its
//! threads), so the order inside a segment is kept.

use std::num::NonZeroU64;

/// Workgroups per row of the dispatch (the rows go in `y`).
const ROW: u32 = 65535;
/// Bytes of one indexed indirect command.
const COMMAND: u64 = 20;

const SHADER: &str = "
struct Params { segments: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<storage, read_write> counts: array<u32>;
@group(0) @binding(3) var<storage, read> segments: array<vec2<u32>>;
@group(0) @binding(4) var<uniform> params: Params;

var<workgroup> scan: array<u32, 256>;

@compute @workgroup_size(256)
fn compact(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let s = group.y * 65535u + group.x;
    if s >= params.segments {
        return;
    }
    let segment = segments[s];
    var kept = 0u;
    for (var start = 0u; start < segment.y; start += 256u) {
        let i = start + lane;
        var keep = 0u;
        if i < segment.y && src[(segment.x + i) * 5u + 1u] != 0u {
            keep = 1u;
        }
        scan[lane] = keep;
        workgroupBarrier();
        for (var off = 1u; off < 256u; off <<= 1u) {
            var add = 0u;
            if lane >= off {
                add = scan[lane - off];
            }
            workgroupBarrier();
            scan[lane] += add;
            workgroupBarrier();
        }
        if keep == 1u {
            let dst_at = (segment.x + kept + scan[lane] - 1u) * 5u;
            let src_at = (segment.x + i) * 5u;
            for (var w = 0u; w < 5u; w++) {
                dst[dst_at + w] = src[src_at + w];
            }
        }
        kept += scan[255];
        workgroupBarrier();
    }
    if lane == 0u {
        counts[s] = kept;
    }
}
";

/// The segments of a draw list with per-draw `pages` (one entry per draw, as
/// `SectionLists`' pages): maximal runs of one page, also cut at `cut` (a split between
/// two pipelines' parts of the list). `[first, len]` each, tiling the list in order.
pub fn segments<P: PartialEq>(pages: &[P], cut: usize) -> Vec<[u32; 2]> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < pages.len() {
        let end = if i < cut {
            cut.min(pages.len())
        } else {
            pages.len()
        };
        let run = pages[i..end].iter().take_while(|p| **p == pages[i]).count();
        out.push([i as u32, run as u32]);
        i += run;
    }
    out
}

/// What [`segments`]' segments compact to on the GPU, on the CPU: per segment, its
/// commands with a non-zero instance count in order, at the front of its range, and its
/// count. Commands past a segment's count are left as they were (here: zeroed).
#[cfg(test)]
pub fn reference(commands: &[[u32; 5]], segments: &[[u32; 2]]) -> (Vec<[u32; 5]>, Vec<u32>) {
    let mut out = vec![[0; 5]; commands.len()];
    let mut counts = Vec::with_capacity(segments.len());
    for &[first, len] in segments {
        let (first, len) = (first as usize, len as usize);
        let kept: Vec<_> = commands[first..first + len]
            .iter()
            .filter(|c| c[1] != 0)
            .collect();
        for (k, c) in kept.iter().enumerate() {
            out[first + k] = **c;
        }
        counts.push(kept.len() as u32);
    }
    (out, counts)
}

/// The segments that tile draws `[first, first + len)` of the list exactly, as a range of
/// segment indices; `None` where a segment crosses either end (or the range is empty).
pub fn covering(segments: &[[u32; 2]], first: u32, len: u32) -> Option<std::ops::Range<usize>> {
    let start = segments.binary_search_by_key(&first, |s| s[0]).ok()?;
    let end_draw = first + len;
    let mut end = start;
    while end < segments.len() && segments[end][0] < end_draw {
        end += 1;
    }
    let last = segments[end.checked_sub(1)?];
    (end > start && last[0] + last[1] == end_draw).then_some(start..end)
}

/// Whether the device can draw a compacted list: count draws (no DirectX 12, as
/// `far_cull`), first instances and compute shaders.
pub fn supported(
    info: &wgpu::AdapterInfo,
    features: wgpu::Features,
    downlevel: wgpu::DownlevelFlags,
) -> bool {
    info.backend != wgpu::Backend::Dx12
        && features.contains(
            wgpu::Features::MULTI_DRAW_INDIRECT_COUNT | wgpu::Features::INDIRECT_FIRST_INSTANCE,
        )
        && downlevel.contains(wgpu::DownlevelFlags::COMPUTE_SHADERS)
}

/// `HORIZON_PHASE2_COMPACT=0` leaves phase 2's list uncompacted (A/B checks); on by default
/// where [`supported`].
pub fn env_on() -> bool {
    std::env::var("HORIZON_PHASE2_COMPACT").as_deref() != Ok("0")
}

/// `HORIZON_PHASE2_LOG=1`: whether to log phase 2's list now (about every 5 s).
pub fn log_due() -> bool {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};
    static ON: OnceLock<bool> = OnceLock::new();
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    static NEXT: AtomicU64 = AtomicU64::new(0);
    if !*ON.get_or_init(|| std::env::var("HORIZON_PHASE2_LOG").as_deref() == Ok("1")) {
        return false;
    }
    let now = START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_secs();
    let next = NEXT.load(Ordering::Relaxed);
    now >= next
        && NEXT
            .compare_exchange(next, now + 5, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
}

struct Group {
    src: wgpu::Buffer,
    group: wgpu::BindGroup,
}

/// The pass and its buffers, kept between frames.
pub struct DrawCompact {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    /// The compacted commands, each segment's at the front of its own range.
    pub draws: wgpu::Buffer,
    draws_capacity: u64,
    /// One count per segment.
    pub counts: wgpu::Buffer,
    segments_buffer: wgpu::Buffer,
    segments_capacity: u64,
    /// This frame's segments, `[first, len]` in the source list.
    pub segments: Vec<[u32; 2]>,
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

const OUT_USAGE: wgpu::BufferUsages = wgpu::BufferUsages::INDIRECT
    .union(wgpu::BufferUsages::STORAGE)
    .union(if cfg!(test) {
        wgpu::BufferUsages::COPY_SRC
    } else {
        wgpu::BufferUsages::empty()
    });
const IN_USAGE: wgpu::BufferUsages =
    wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_DST);

impl DrawCompact {
    pub fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Draw list compaction"),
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
            label: Some("Draw list compaction"),
            entries: &[
                entry(0, storage(true)),
                entry(1, storage(false)),
                entry(2, storage(false)),
                entry(3, storage(true)),
                entry(
                    4,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(16),
                    },
                ),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Draw list compaction"),
            bind_group_layouts: &[Some(&layout)],
            ..Default::default()
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Draw list compaction"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("compact"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self {
            pipeline,
            layout,
            params: buffer(
                device,
                "Draw list compaction parameters",
                16,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            draws: buffer(device, "Compacted draws", COMMAND, OUT_USAGE),
            draws_capacity: 1,
            counts: buffer(device, "Compacted draw counts", 4, OUT_USAGE),
            segments_buffer: buffer(device, "Draw list segments", 8, IN_USAGE),
            segments_capacity: 1,
            segments: Vec::new(),
            group: None,
        }
    }

    /// Stage a frame: `src` holds `commands` draws, cut into `segments`.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        uploads: &mut super::upload::Uploads,
        encoder: &mut wgpu::CommandEncoder,
        src: &wgpu::Buffer,
        commands: usize,
        segments: Vec<[u32; 2]>,
    ) {
        let commands = commands as u64;
        if commands > self.draws_capacity {
            self.draws_capacity = commands.next_power_of_two();
            self.draws = buffer(
                device,
                "Compacted draws",
                self.draws_capacity * COMMAND,
                OUT_USAGE,
            );
            self.group = None;
        }
        let n = segments.len() as u64;
        if n > self.segments_capacity {
            self.segments_capacity = n.next_power_of_two();
            self.segments_buffer = buffer(
                device,
                "Draw list segments",
                self.segments_capacity * 8,
                IN_USAGE,
            );
            self.counts = buffer(
                device,
                "Compacted draw counts",
                self.segments_capacity * 4,
                OUT_USAGE,
            );
            self.group = None;
        }
        if self.group.as_ref().is_none_or(|g| g.src != *src) {
            fn whole(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
                wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                }
            }
            self.group = Some(Group {
                src: src.clone(),
                group: device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Draw list compaction"),
                    layout: &self.layout,
                    entries: &[
                        whole(0, src),
                        whole(1, &self.draws),
                        whole(2, &self.counts),
                        whole(3, &self.segments_buffer),
                        whole(4, &self.params),
                    ],
                }),
            });
        }
        if n > 0 {
            uploads.buffer(
                encoder,
                &self.segments_buffer,
                0,
                bytemuck::cast_slice(&segments),
            );
        }
        let params = [n as u32, 0, 0, 0];
        uploads.buffer(encoder, &self.params, 0, bytemuck::cast_slice(&params));
        self.segments = segments;
    }

    /// The compaction, after the test that wrote the source's instance counts.
    pub fn dispatch(&self, pass: &mut wgpu::ComputePass<'_>) {
        let (Some(group), n) = (&self.group, self.segments.len() as u32) else {
            return;
        };
        if n == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group.group, &[]);
        pass.dispatch_workgroups(n.min(ROW), n.div_ceil(ROW), 1);
    }

    /// What a draw reads of this frame's compaction of `source`.
    pub fn lists<'a>(&'a self, source: &'a wgpu::Buffer) -> Compacted<'a> {
        Compacted {
            source,
            draws: &self.draws,
            counts: &self.counts,
            segments: &self.segments,
        }
    }
}

/// A frame's compacted list, for the draws that would have read `source`.
#[derive(Clone, Copy)]
pub struct Compacted<'a> {
    pub source: &'a wgpu::Buffer,
    pub draws: &'a wgpu::Buffer,
    pub counts: &'a wgpu::Buffer,
    pub segments: &'a [[u32; 2]],
}

impl Compacted<'_> {
    /// [`covering`] of this frame's segments.
    pub fn covering(&self, first: u32, len: u32) -> Option<std::ops::Range<usize>> {
        covering(self.segments, first, len)
    }

    /// Draws the segments `range`, with the caller's buffers bound.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, range: std::ops::Range<usize>) {
        for s in range {
            let [first, len] = self.segments[s];
            pass.multi_draw_indexed_indirect_count(
                self.draws,
                u64::from(first) * COMMAND,
                self.counts,
                s as u64 * 4,
                len,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx::test_gpu;

    #[test]
    fn segments_are_page_runs_cut_at_the_split() {
        let pages = [3, 3, 3, 5, 5, 3, 3, 7];
        assert_eq!(segments(&pages, 8), vec![[0, 3], [3, 2], [5, 2], [7, 1]]);
        // A cut inside a run splits it; a cut at a page change adds nothing.
        assert_eq!(
            segments(&pages, 2),
            vec![[0, 2], [2, 1], [3, 2], [5, 2], [7, 1]]
        );
        assert_eq!(segments(&pages, 3), vec![[0, 3], [3, 2], [5, 2], [7, 1]]);
        assert_eq!(segments::<u32>(&[], 0), Vec::<[u32; 2]>::new());
    }

    #[test]
    fn covering_finds_exact_tilings_only() {
        let segments = [[0, 3], [3, 2], [5, 2], [7, 1]];
        assert_eq!(covering(&segments, 0, 8), Some(0..4));
        assert_eq!(covering(&segments, 3, 4), Some(1..3));
        assert_eq!(covering(&segments, 7, 1), Some(3..4));
        assert_eq!(covering(&segments, 1, 2), None);
        assert_eq!(covering(&segments, 0, 4), None);
        assert_eq!(covering(&segments, 3, 0), None);
    }

    /// The pinning test: on a real device, the compacted list is the non-zero commands of
    /// the old list, in order, per segment, with the right count.
    #[test]
    fn gpu_compaction_keeps_the_nonzero_commands_in_order() {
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
        if !supported(
            &adapter.get_info(),
            adapter.features(),
            adapter.get_downlevel_capabilities().flags,
        ) {
            eprintln!(
                "skipped: the adapter ({:?}) cannot draw a compacted list",
                adapter.get_info()
            );
            return;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::MULTI_DRAW_INDIRECT_COUNT
                | wgpu::Features::INDIRECT_FIRST_INSTANCE,
            ..Default::default()
        }))
        .expect("GPU test device creation failed");

        // Pages with runs longer than a workgroup step, a run of one, and a cut; about a
        // tenth of the commands kept, as phase 2 after its test.
        let mut pages = Vec::new();
        for (page, run) in [(0u32, 700usize), (1, 1), (2, 256), (3, 3000), (1, 37)] {
            pages.extend(std::iter::repeat_n(page, run));
        }
        let mut seed = 0x2545_f491u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let commands: Vec<[u32; 5]> = (0..pages.len() as u32)
            .map(|i| {
                let keep = u32::from(next() % 10 == 0 || i == 0 || i == 700);
                [6 * (i % 50 + 1), keep, 36 * i, 0, i]
            })
            .collect();
        let segs = segments(&pages, 1200);

        let src = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test phase 2"),
            size: (commands.len() * 20) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&src, 0, bytemuck::cast_slice(&commands));
        let mut compact = DrawCompact::new(&device);
        let mut uploads = super::super::upload::Uploads::new(&device);
        let mut encoder = device.create_command_encoder(&Default::default());
        compact.prepare(
            &device,
            &mut uploads,
            &mut encoder,
            &src,
            commands.len(),
            segs.clone(),
        );
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            compact.dispatch(&mut pass);
        }
        uploads.finish(&encoder);
        queue.submit([encoder.finish()]);

        let read = |buffer: &wgpu::Buffer, bytes: u64| -> Vec<u32> {
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback"),
                size: bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, bytes);
            queue.submit([encoder.finish()]);
            staging
                .slice(..)
                .map_async(wgpu::MapMode::Read, |r| r.unwrap());
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            let words =
                bytemuck::pod_collect_to_vec(&staging.slice(..).get_mapped_range().unwrap());
            staging.unmap();
            words
        };
        let counts = read(&compact.counts, segs.len() as u64 * 4);
        let draws = read(&compact.draws, commands.len() as u64 * 20);
        let draws = draws.as_chunks::<5>().0;

        let (want, want_counts) = reference(&commands, &segs);
        assert_eq!(counts, want_counts);
        // Independent of `reference`: each segment's kept commands are its non-zero ones.
        for (&[first, len], &count) in segs.iter().zip(&counts) {
            let (first, len, count) = (first as usize, len as usize, count as usize);
            let nonzero: Vec<[u32; 5]> = commands[first..first + len]
                .iter()
                .copied()
                .filter(|c| c[1] != 0)
                .collect();
            assert_eq!(
                &draws[first..first + count],
                &nonzero[..],
                "segment at {first}"
            );
            assert_eq!(&draws[first..first + count], &want[first..first + count]);
        }
        assert_eq!(
            counts.iter().sum::<u32>() as usize,
            commands.iter().filter(|c| c[1] != 0).count()
        );
    }
}
