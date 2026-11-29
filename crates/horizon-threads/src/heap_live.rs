//! `horizon-ctl heap-live`: a heap session the control socket starts and reads, to see which
//! allocations made since it started are still live (by call stack). Started at the title and read
//! after a world was left, what it lists is what the world left behind.
use std::collections::HashMap;
use std::sync::Mutex;

use crate::heap_sample::{self, HeapProfile, Session};
use crate::profile::{Frame, State, symbolize};

static SESSION: Mutex<Option<Session>> = Mutex::new(None);

/// One call stack's sampled live bytes.
#[derive(Clone, Debug, PartialEq)]
pub struct LiveStack {
    /// Estimated live bytes (sample weights).
    pub bytes: u64,
    pub thread: String,
    /// Function names, innermost first, the allocator's own frames left out.
    pub frames: Vec<String>,
}

/// Starts the control socket's heap session at one sample per `interval` bytes on average.
/// False when a session already runs (this one, or a perf capture's).
pub fn start(interval: usize) -> bool {
    let mut held = SESSION.lock().unwrap_or_else(|e| e.into_inner());
    if held.is_some() {
        return false;
    }
    *held = heap_sample::start(heap_sample::Config {
        interval,
        block_s: 1.0,
    });
    held.is_some()
}

/// Stops the control socket's heap session; false when none ran.
pub fn stop() -> bool {
    SESSION
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
        .is_some_and(|s| s.stop().is_some())
}

/// The session's profile now, sampling going on.
pub fn snapshot() -> Option<HeapProfile> {
    SESSION
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(Session::snapshot)
}

/// Frames that are the allocator's or a container's growth, not who holds the memory.
fn plumbing(name: &str) -> bool {
    const SKIP: &[&str] = &[
        "horizon_threads::heap_sample",
        "<horizon_threads::heap_sample",
        "horizon_threads::heap_census",
        "<horizon_threads::heap_census",
        "horizon_threads::alloc_count",
        "<horizon_threads::alloc_count",
        "__rust_alloc",
        "__rust_realloc",
        "__rustc::",
        "alloc::alloc::",
        "alloc::raw_vec::",
        "<alloc::raw_vec::",
        "core::alloc::",
        "mimalloc::",
        "<mimalloc::",
        "mi_",
        "_mi_",
        "hashbrown::raw::",
        "<hashbrown::raw::",
    ];
    SKIP.iter().any(|s| name.starts_with(s))
}

/// The `top` stacks holding the most sampled live bytes, `depth` frames each.
pub fn live_stacks(profile: &HeapProfile, top: usize, depth: usize) -> Vec<LiveStack> {
    let agg = &profile.agg;
    let mut by_node: HashMap<u32, u64> = HashMap::new();
    for (key, &n) in &agg.counts {
        if key.state == State::Live {
            *by_node.entry(key.node).or_default() += n;
        }
    }
    let mut nodes: Vec<(u32, u64)> = by_node.into_iter().collect();
    nodes.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    nodes.truncate(top);
    let paths: Vec<(u64, Vec<u32>)> = nodes
        .into_iter()
        .map(|(node, bytes)| (bytes, agg.path(node)))
        .collect();
    let symbols = symbolize(paths.iter().flat_map(|(_, p)| {
        p.iter().filter_map(|&n| match agg.frame(n) {
            Frame::Addr(a) => Some(a),
            _ => None,
        })
    }));
    paths
        .into_iter()
        .map(|(bytes, path)| {
            let mut thread = String::new();
            let mut frames = Vec::new();
            // Innermost first: the path runs from the thread's root down.
            for &n in path.iter().rev() {
                match agg.frame(n) {
                    Frame::Thread(t) => {
                        thread = agg.threads.get(usize::from(t)).cloned().unwrap_or_default();
                    }
                    Frame::Addr(a) => {
                        let syms = symbols.frames(a);
                        if syms.is_empty() {
                            frames.push(format!("{a:#x}"));
                        }
                        for s in syms {
                            frames.push(s.name.clone());
                        }
                    }
                    Frame::Wall(_) => {}
                }
            }
            let frames = frames
                .into_iter()
                .skip_while(|f| plumbing(f))
                .take(depth)
                .collect();
            LiveStack {
                bytes,
                thread,
                frames,
            }
        })
        .collect()
}

/// Live bytes by function: each stack's bytes go to every distinct function in its first `depth`
/// frames (so a holder's total covers what all its callees allocated). The top `top`.
pub fn live_by_function(stacks: &[LiveStack], top: usize) -> Vec<(String, u64)> {
    let mut by: HashMap<&str, u64> = HashMap::new();
    for s in stacks {
        let mut seen: Vec<&str> = Vec::new();
        for f in &s.frames {
            if !seen.contains(&f.as_str()) {
                seen.push(f);
                *by.entry(f).or_default() += s.bytes;
            }
        }
    }
    let mut out: Vec<(String, u64)> = by.into_iter().map(|(k, v)| (k.to_owned(), v)).collect();
    out.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    out.truncate(top);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plumbing_frames_are_skipped() {
        assert!(plumbing("alloc::raw_vec::RawVec<T>::grow_one"));
        assert!(plumbing("<horizon_threads::heap_sample::SamplingAllocator as core::alloc::global::GlobalAlloc>::alloc"));
        assert!(!plumbing("horizon_client_render::lod::cube::CubeLod::new"));
    }

    #[test]
    fn functions_sum_every_stack_once() {
        let s = |bytes, frames: &[&str]| LiveStack {
            bytes,
            thread: "t".into(),
            frames: frames.iter().map(|f| (*f).to_owned()).collect(),
        };
        let stacks = [s(10, &["a", "b", "a"]), s(5, &["c", "b"])];
        let by = live_by_function(&stacks, 10);
        assert_eq!(by[0], ("b".to_owned(), 15));
        assert_eq!(by.iter().find(|(f, _)| f == "a").unwrap().1, 10);
    }
}
