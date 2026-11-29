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

/// Where the ground under `(x, z)` is taken to be: one above the highest block of the loaded column there,
/// else the sea level `fallback` (a level above its loaded cubes, or over a column not loaded, judges height
/// from there: the ground on Earth is within 9 km of it).
pub fn ground_y(top_of_loaded: Option<i32>, fallback: i32) -> i32 {
    top_of_loaded.unwrap_or(fallback)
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
    fn the_ground_is_the_loaded_top_or_the_sea() {
        assert_eq!(ground_y(Some(1_234), 63), 1_234);
        assert_eq!(ground_y(None, 63), 63);
    }
}
