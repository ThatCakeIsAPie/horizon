//! Altitude-scaled flight (branch `earth/worldmap`): in a cubic level, which has no height limit, creative
//! and spectator flight speed grows with the height above the ground. Near the ground it is vanilla's; at
//! 10 million blocks up the whole world map is crossed in seconds.
//!
//! The scale is `max(1, height / FLIGHT_SCALE_HEIGHT)`, capped at [`MAX_FLIGHT_SCALE`]. Vanilla creative
//! flight is about 10.9 blocks a second (21.8 sprinting); scaled:
//!
//! | above ground | scale   | flying (blocks/s) |
//! |--------------|---------|-------------------|
//! | 32 or less   | 1       | 10.9              |
//! | 100          | 3.1     | 34                |
//! | 10,000       | 312     | 3,400             |
//! | 1,000,000    | 31,250  | 340,000           |
//! | 10,000,000   | 312,500 | 3,400,000         |
//!
//! So at 10 M blocks up the 40 M-block map is crossed in about 12 s (6 s sprinting). Climbing uses the same
//! scale, so the height grows by about a quarter each second: the top takes about a minute.
//!
//! The sky of a cubic level ends at [`flight_ceiling`], 8,387,583 blocks up (block positions past the cube
//! range do not pack): there the scale is 262,000 and the 40 M-block map takes about 14 s (7 s sprinting).
//! Server and client compute it alike from the blocks they hold, so prediction and the server agree.

/// The height above the ground (blocks) up to which flight is vanilla, and per which it then scales.
pub const FLIGHT_SCALE_HEIGHT: f64 = 32.0;
/// The largest scale: at the top of the cube range and above.
pub const MAX_FLIGHT_SCALE: f64 = 400_000.0;

/// How far under the top of the cube range ([`horizon_world::cubic::MAX_Y`], 8,388,607) flight stops: block
/// positions above the range do not pack, so a cubic level's sky ends here (8,387,583).
pub const CEILING_MARGIN: i32 = 1024;

/// The highest a flying player's feet go in a cubic level.
pub const fn flight_ceiling() -> f64 {
    (horizon_world::cubic::MAX_Y - CEILING_MARGIN) as f64
}

/// The upward velocity a flying player at `y` keeps this tick: what reaches [`flight_ceiling`] at most.
pub fn capped_climb(y: f64, velocity_y: f64) -> f64 {
    velocity_y.min((flight_ceiling() - y).max(0.0))
}

/// The flight speed scale `height_above_ground` blocks over the ground: 1 near it, linear above
/// [`FLIGHT_SCALE_HEIGHT`], at most [`MAX_FLIGHT_SCALE`]. Never below 1, never NaN.
pub fn flight_speed_scale(height_above_ground: f64) -> f32 {
    if !(height_above_ground > FLIGHT_SCALE_HEIGHT) {
        return 1.0;
    }
    (height_above_ground / FLIGHT_SCALE_HEIGHT).min(MAX_FLIGHT_SCALE) as f32
}

/// What is known of the ground under a flying player, each an upper bound of it (the scale is from the
/// lowest of them that is known, [`ground_y`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GroundFacts {
    /// One above the highest block of the loaded column under the player.
    pub top_of_loaded: Option<i32>,
    /// The bottom of cubes known to be all air down to it (from a caller that knows; the client's
    /// loaded column does not: [`ground_facts`]).
    pub under_loaded_air: Option<i32>,
    /// What the generator proves: the lowest height from which the air around the player is proven
    /// up to them, plus [`FEATURE_ALLOWANCE`] for what population grows ([`proven_floor`]).
    pub proven: Option<i32>,
}

/// How far over the terrain the generator's bounds prove trees, meteors and huge mushrooms reach: the
/// proven floor is the terrain's, the ground for flight is over them.
pub const FEATURE_ALLOWANCE: i32 = 32;

/// Where the ground under the player is taken to be: the lowest upper bound of it known, or `None` when
/// nothing is known (a column not loaded and nothing proven), which flies at vanilla speed. It used to fall
/// back to y 0 there, which over a mountain or a column not yet loaded scaled flight by the absolute height
/// (8,749 up on Everest: 270 times, 3,000 blocks a second), so the player outran loading, flew into cubes the
/// server held stone in, and was sent back again and again.
pub fn ground_y(facts: GroundFacts) -> Option<i32> {
    let bounds = [facts.top_of_loaded, facts.under_loaded_air, facts.proven];
    bounds.into_iter().flatten().min()
}

/// How far around the player the generator's proof looks: a ridge this near counts as the ground.
pub const PROOF_REACH: i32 = 24;

/// What `world` (a client's or the server's) and the generator know of the ground under feet at `at`.
pub fn ground_facts(world: &crate::world::World, at: [f64; 3]) -> GroundFacts {
    let (x, z) = (at[0].floor() as i32, at[2].floor() as i32);
    let air = world.air;
    let bottom = world.layout().min_y();
    let loaded = world.chunks.contains_key(&(x >> 4, z >> 4));
    let top = world.motion_blocking(x, z, |b| b != air);
    // A loaded column with no block says nothing of the ground: its cubes may be placeholders still
    // on their way, and its bottom is the bottom of the world (a ground there flew 400,000 times faster).
    GroundFacts {
        top_of_loaded: (loaded && top > bottom).then_some(top),
        under_loaded_air: None,
        proven: proven_floor(at[0], at[1], at[2], PROOF_REACH).map(|f| f.saturating_add(FEATURE_ALLOWANCE)),
    }
}

/// The flight speed scale of a player with feet at `at` in `world`.
pub fn scale_over(world: &crate::world::World, at: [f64; 3]) -> f32 {
    match ground_y(ground_facts(world, at)) {
        Some(ground) => flight_speed_scale(at[1] - f64::from(ground)),
        None => 1.0,
    }
}

/// The allowed distance squared of one move (`limit` the vanilla one) of a player flying `scale` times
/// faster: the server's moved-too-quickly check grows with the scale (twice it, for the client's view of
/// the ground differing from the server's by a cube in transit).
pub fn allowed_move_squared(limit: f64, scale: f32) -> f64 {
    let s = 2.0 * f64::from(scale.max(1.0));
    limit * s * s
}

/// The generator of the cubic level in this process, and its air block: what [`proven_floor`] proves with.
/// The server thread's level sets it; its window and the server's checks read the same one.
static PROVER: std::sync::RwLock<Option<(std::sync::Weak<horizon_world::cubic::custom::CustomCubicGenerator>, u32)>> =
    std::sync::RwLock::new(None);

/// Proves the ground for altitude flight with `generator` from now on (a cubic level opening).
pub fn set_prover(generator: &std::sync::Arc<horizon_world::cubic::custom::CustomCubicGenerator>, air: u32) {
    let mut p = PROVER.write().unwrap_or_else(|e| e.into_inner());
    *p = Some((std::sync::Arc::downgrade(generator), air));
}

/// The lowest block height `floor` such that every block from `floor` up to the player's head (feet at
/// `y`), `reach` blocks around them, is proven air by the generator's bounds alone (no population: see
/// [`FEATURE_ALLOWANCE`]), to 8 blocks; `None` with no prover, tiles not in, or terrain at the player.
/// Never waits for anything.
pub fn proven_floor(x: f64, y: f64, z: f64, reach: i32) -> Option<i32> {
    let (generator, air) = {
        let p = PROVER.read().unwrap_or_else(|e| e.into_inner());
        let (weak, air) = p.as_ref()?;
        (weak.upgrade()?, *air)
    };
    let prove = |min: [i32; 3], max: [i32; 3]| generator.uniform_block_now(min, max) == Some(air);
    floor_by(x, y, z, reach, prove)
}

/// [`proven_floor`] over `prove` (whether a box is proven air), cached for the column and height.
fn floor_by(x: f64, y: f64, z: f64, reach: i32, prove: impl Fn([i32; 3], [i32; 3]) -> bool) -> Option<i32> {
    if !(x.is_finite() && y.is_finite() && z.is_finite()) {
        return None;
    }
    let (bx, bz) = (x.floor() as i32, z.floor() as i32);
    let top = (y.floor() as i64 + 2).clamp(i64::from(horizon_world::cubic::MIN_Y), i64::from(horizon_world::cubic::MAX_Y)) as i32;
    let key = (bx >> 3, bz >> 3, top >> 3, reach);
    thread_local! {
        static CACHE: std::cell::Cell<Option<((i32, i32, i32, i32), Option<i32>)>> = const { std::cell::Cell::new(None) };
    }
    if let Some((k, v)) = CACHE.get()
        && k == key
    {
        return v;
    }
    let lo = |floor: i64| {
        let floor = floor.max(i64::from(horizon_world::cubic::MIN_Y)) as i32;
        prove([bx - reach, floor, bz - reach], [bx + reach, top, bz + reach])
    };
    let floor = (|| {
        if !lo(i64::from(top) - 2) {
            return None;
        }
        // Down in doubling steps while proven, then halve the step between the last proven and the first not.
        let (mut good, mut step) = (i64::from(top) - 2, 8i64);
        let bottom = i64::from(horizon_world::cubic::MIN_Y);
        loop {
            let next = good - step;
            if next < bottom {
                return Some(good as i32);
            }
            if !lo(next) {
                break;
            }
            good = next;
            step *= 2;
        }
        let mut bad = good - step;
        while good - bad > 8 {
            let mid = bad + (good - bad) / 2;
            if lo(mid) {
                good = mid;
            } else {
                bad = mid;
            }
        }
        Some(good as i32)
    })();
    CACHE.set(Some((key, floor)));
    floor
}

/// The height (over 0, where [`ground_y`] puts a column not loaded) from which a flying player in a
/// cubic level stops waiting for the column under it before it moves. `LocalPlayer.tick` waits until the player's chunk is there; at the scaled speed a
/// tick's move (about 1.1 x the scale, 560 blocks at this height, 10^5 at 6 million up) lands past every
/// loaded column, so the player waited for a new one every tick and stood still for seconds at a time
/// (Lyle's "couldn't move" at Y 6.2 million). Up here there is nothing to land on: Earth's ground is
/// within 9 km of the sea.
pub const NO_WAIT_HEIGHT: f64 = 16_384.0;

/// Whether the player's tick waits for its column (`LocalPlayer.tick`'s `hasChunkAt`): always, but for
/// a flying player in a cubic level whose feet are at [`NO_WAIT_HEIGHT`] or higher.
pub fn waits_for_its_column(cubic: bool, flying: bool, feet_y: f64) -> bool {
    !(cubic && flying && feet_y >= NO_WAIT_HEIGHT)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_high_flyer_in_a_cubic_level_does_not_wait_for_its_column() {
        // Lyle's spot over Europe on the World Map.
        assert!(!waits_for_its_column(true, true, 6_185_189.0));
        assert!(!waits_for_its_column(true, true, 16_384.0));
        // Near the ground, walking, or in a level with a height limit: vanilla's wait.
        assert!(waits_for_its_column(true, true, 9_000.0));
        assert!(waits_for_its_column(true, false, 6_185_189.0));
        assert!(waits_for_its_column(false, true, 6_185_189.0));
        assert!(waits_for_its_column(true, true, f64::NAN));
        // Up there a tick's sprint-flight move is past any loaded column (a view of 32 chunks is 512
        // blocks): this is where the wait would hold the player every tick.
        let tick_move = 0.1 / (1.0 - 0.91) * f64::from(flight_speed_scale(NO_WAIT_HEIGHT));
        assert!(tick_move > 512.0, "{tick_move}");
    }

    #[test]
    fn flight_is_vanilla_near_the_ground_and_scales_with_height_above_it() {
        for h in [f64::NAN, -100.0, 0.0, 1.0, 32.0] {
            assert_eq!(flight_speed_scale(h), 1.0, "{h}");
        }
        assert!((flight_speed_scale(100.0) - 3.125).abs() < 1e-6);
        assert!((flight_speed_scale(10_000.0) - 312.5).abs() < 1e-3);
        assert!((flight_speed_scale(1_000_000.0) - 31_250.0).abs() < 1e-2);
        assert_eq!(flight_speed_scale(10_000_000.0), 312_500.0);
        assert_eq!(flight_speed_scale(1e12), MAX_FLIGHT_SCALE as f32);
        assert_eq!(flight_speed_scale(f64::INFINITY), MAX_FLIGHT_SCALE as f32);
        // It only grows.
        let mut last = 0.0;
        for h in (0..2_000).map(|i| f64::from(i) * 7_919.0) {
            let s = flight_speed_scale(h);
            assert!(s >= last);
            last = s;
        }
    }

    #[test]
    fn at_ten_million_up_the_world_map_is_crossed_in_seconds() {
        // Vanilla creative flight: 0.05 a tick of acceleration against 0.91 drag, 20 ticks a second.
        let vanilla = 0.05 * 0.98 / (1.0 - 0.91) * 20.0;
        let speed = vanilla * f64::from(flight_speed_scale(10_000_000.0));
        let period = horizon_earth::worldmap::map_period(1.0) as f64;
        let seconds = period / speed;
        assert!((5.0..30.0).contains(&seconds), "{seconds} s");
    }

    #[test]
    fn flight_stops_under_the_top_of_the_cube_range() {
        let top = flight_ceiling();
        assert!(top > 8_000_000.0 && top < f64::from(horizon_world::cubic::MAX_Y));
        assert_eq!(capped_climb(0.0, 5.0), 5.0);
        assert_eq!(capped_climb(top - 2.0, 100_000.0), 2.0);
        assert_eq!(capped_climb(top, 3.0), 0.0);
        assert_eq!(capped_climb(top + 10.0, 3.0), 0.0);
        // Down is always free.
        assert_eq!(capped_climb(top, -40.0), -40.0);
    }

    #[test]
    fn the_ground_is_the_lowest_bound_known_and_nothing_known_flies_at_vanilla_speed() {
        let facts = |t, u, p| GroundFacts {
            top_of_loaded: t,
            under_loaded_air: u,
            proven: p,
        };
        assert_eq!(ground_y(facts(Some(1_234), None, None)), Some(1_234));
        assert_eq!(ground_y(facts(None, Some(8_620), Some(5_000))), Some(5_000));
        assert_eq!(ground_y(facts(Some(8_700), None, Some(8_800))), Some(8_700));
        // Over a column not loaded and nothing proven: no ground, no scale (it was y 0: 270 times on
        // Everest).
        assert_eq!(ground_y(GroundFacts::default()), None);
    }

    /// Terrain whose top is `ground` everywhere: a box is proven air when it is all over it.
    fn flat(ground: i32) -> impl Fn([i32; 3], [i32; 3]) -> bool {
        move |min: [i32; 3], _max: [i32; 3]| min[1] > ground
    }

    #[test]
    fn the_proven_floor_finds_the_terrain_under_a_player_far_above_it() {
        for (ground, y) in [(8_700, 8_749.0), (60, 5_000.0), (-3_000, 10_000_000.0), (100, 104.0)] {
            let floor = floor_by(1.5, y, -7.5, 32, flat(ground)).expect("proven");
            assert!(floor > ground && floor <= ground + 9, "{ground} {y}: {floor}");
        }
        // At the terrain, or with nothing proven, no floor.
        assert_eq!(floor_by(0.0, 100.0, 0.0, 32, flat(100)), None);
        assert_eq!(floor_by(0.0, 100.0, 0.0, 32, |_, _| false), None);
        assert_eq!(floor_by(f64::NAN, 100.0, 0.0, 32, flat(0)), None);
    }

    #[test]
    fn the_server_allows_what_the_ramp_flies() {
        // Vanilla creative flight a tick, sprinting, at each height, against the server's allowance.
        let vanilla_tick = 0.05 * 0.98 / (1.0 - 0.91) * 2.0;
        for height in [0.0, 50.0, 1_000.0, 100_000.0, 8_749.0] {
            let scale = flight_speed_scale(height);
            let step = vanilla_tick * f64::from(scale);
            assert!(step * step <= allowed_move_squared(100.0, scale), "{height}");
        }
        // Near the ground nothing changes: the vanilla limit, with headroom.
        assert_eq!(allowed_move_squared(100.0, 1.0), 400.0);
    }
}
