//! Fast-flight counters (`horizon-ctl status`'s `flight`): what the near pipeline of a cubic level
//! spends per cube while a player flies, and what sends the player back.
//!
//! Plain process-wide atomics, bumped with `Relaxed` where the work happens (a few nanoseconds each),
//! so a harness can sample them twice and divide: cubes per second, microseconds per stage, how many
//! of the cubes were air, how many corrections the server sent and why.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// One counter.
pub struct Counter(AtomicU64);

impl Counter {
    pub const fn new() -> Self {
        Self(AtomicU64::new(0))
    }
    pub fn add(&self, n: u64) {
        self.0.fetch_add(n, Relaxed);
    }
    pub fn bump(&self) {
        self.add(1);
    }
    /// Adds the time since `start`, in nanoseconds.
    pub fn add_since(&self, start: std::time::Instant) {
        self.add(start.elapsed().as_nanos() as u64);
    }
    pub fn get(&self) -> u64 {
        self.0.load(Relaxed)
    }
}

impl Default for Counter {
    fn default() -> Self {
        Self::new()
    }
}

/// Whether the server has near work in flight for its players (generation, light, or cubes waiting to be
/// sent), so that far-view builders in the same process back off (`set_near_loading`).
static SERVER_NEAR_PENDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_server_near_pending(pending: bool) {
    SERVER_NEAR_PENDING.store(pending, Relaxed);
}

pub fn server_near_pending() -> bool {
    SERVER_NEAR_PENDING.load(Relaxed)
}

/// The near-before-far rule: far work waits while any near work is pending, the client's own (`own`,
/// its streaming's terrain in flight), the server's ([`server_near_pending`]), or cubes the client is
/// still waiting for (`placeholders`).
pub fn near_work_pending(own: bool, server: bool, placeholders: usize) -> bool {
    own || server || placeholders > 0
}

/// The far pieces' upload time this frame: 2 ms, or 1 ms while near sections still wait for theirs.
pub fn far_upload_budget(near_waiting: bool) -> std::time::Duration {
    std::time::Duration::from_millis(if near_waiting { 1 } else { 2 })
}

/// Counts one piece of work in `count` and its time in `nanos` when dropped.
pub struct Timed(&'static Counter, &'static Counter, std::time::Instant);

impl Timed {
    pub fn start(count: &'static Counter, nanos: &'static Counter) -> Self {
        Self(count, nanos, std::time::Instant::now())
    }
}

impl Drop for Timed {
    fn drop(&mut self) {
        self.0.bump();
        self.1.add_since(self.2);
    }
}

macro_rules! counters {
    ($($(#[$doc:meta])* $name:ident),* $(,)?) => {
        $($(#[$doc])* pub static $name: Counter = Counter::new();)*
        /// Every counter by its lower-case name.
        pub fn snapshot() -> serde_json::Map<String, serde_json::Value> {
            let mut out = serde_json::Map::new();
            $(out.insert(stringify!($name).to_ascii_lowercase(), $name.get().into());)*
            out
        }
    };
}

counters! {
    /// Cubes the generator made (terrain before population), and how long it took.
    GEN_CUBES,
    GEN_NANOS,
    /// Of `GEN_CUBES`, those that came out a single block of air.
    GEN_AIR,
    /// Populations run (a 2 x 2 x 2 region each), and how long they took.
    POP_RUNS,
    POP_NANOS,
    /// Populations proven empty (their region and margins all air, no structure near): not run,
    /// not recorded. And how long the proofs took.
    AIR_PROVEN,
    AIR_PROOF_NANOS,
    /// Proofs asked that did not hold (terrain, a feature or a structure may reach the cube).
    AIR_UNPROVEN,
    /// Cube records queued for the store (populations' and edits').
    RECORDS_QUEUED,
    /// Columns assembled from cubes for the server's level, and how long that took.
    COLUMNS_ASSEMBLED,
    COLUMN_NANOS,
    /// `horizon:cubes` payloads (a column's cubes each) sent to clients after a window moved, and their bytes.
    CUBE_PAYLOADS_SENT,
    CUBE_BYTES_SENT,
    /// Server corrections (a teleport back): "moved too quickly", a refused collision
    /// ("moved wrongly" or a new block in the way), and every resend for any reason.
    SERVER_TOO_QUICKLY,
    SERVER_REFUSED,
    SERVER_RESENDS,
    /// Cubes the client received after a window moved.
    CUBES_RECEIVED,
    /// Client ticks whose move stopped at the edge of what the client has loaded (instead of
    /// flying into space the server holds and being sent back).
    EDGE_HOLDS,
    /// Client ticks that went on in a column not lit yet because the player's cubes are proven air.
    KNOWN_AIR_TICKS,
}

#[cfg(test)]
mod tests {
    #[test]
    fn far_work_waits_for_any_near_work() {
        use super::near_work_pending as p;
        assert!(!p(false, false, 0));
        assert!(p(true, false, 0));
        assert!(p(false, true, 0));
        assert!(p(false, false, 3));
        assert!(super::far_upload_budget(true) < super::far_upload_budget(false));
    }

    #[test]
    fn the_snapshot_names_every_counter_in_lower_case() {
        super::EDGE_HOLDS.bump();
        let s = super::snapshot();
        assert!(s["edge_holds"].as_u64().unwrap() >= 1);
        assert!(s.contains_key("gen_cubes") && s.contains_key("air_proven"));
    }
}
