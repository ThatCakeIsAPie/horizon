//! Holding a moving player at the edge of the cubes the client has (docs/cubic-chunks.md).
//!
//! In a cubic level a cube the client has not received yet (a placeholder the window left, a column
//! not sent, a layer past the window) reads as air, but the server may hold stone there. A client
//! that flies or falls into it collides with nothing, while the server's move check finds a new block
//! in the way, refuses the move and teleports the player back: the rubber band, again every time the
//! player tries while the cube is still on its way. Instead the client stops the move at the edge of
//! what it has, as at a wall, and goes on once the cubes are in. A body already touching such space
//! (at a join, after a teleport) moves freely, so it can never be trapped.

/// The cubic generation of the level this process serves (single player): what it has proven air the
/// client flies into at once, without waiting for the cubes to come ([`known_air`]).
static GENERATION: std::sync::RwLock<Option<std::sync::Weak<crate::cubic_gen::Generation>>> =
    std::sync::RwLock::new(None);

/// The level opening in this process proves air for the client from now on.
pub fn set_generation(generation: &std::sync::Arc<crate::cubic_gen::Generation>) {
    *GENERATION.write().unwrap_or_else(|e| e.into_inner()) = Some(std::sync::Arc::downgrade(generation));
}

/// Whether cube (`x`, `y`, `z`) is proven air for good by this process's generation (none in a LAN
/// client: nothing is).
pub fn known_air(x: i32, y: i32, z: i32) -> bool {
    let generation = GENERATION.read().unwrap_or_else(|e| e.into_inner());
    generation
        .as_ref()
        .and_then(std::sync::Weak::upgrade)
        .is_some_and(|g| g.cube_known_air(horizon_core::position::SectionPos::new(x, y, z)))
}

/// The side of a cube in blocks.
const CUBE: f64 = 16.0;
/// How far short of a pending cube's face the body stops.
const GAP: f64 = 1.0e-4;

/// Whether the box `min..max` touches a cube for which `pending(x, y, z)` holds (cube coordinates).
pub fn touches_pending(
    min: [f64; 3],
    max: [f64; 3],
    pending: &mut impl FnMut(i32, i32, i32) -> bool,
) -> bool {
    let lo = min.map(|v| (v / CUBE).floor() as i32);
    // The box's far faces are open: a body standing exactly on a cube's face is not in it.
    let hi = [0, 1, 2].map(|k| (((max[k] - 1.0e-7).max(min[k])) / CUBE).floor() as i32);
    for x in lo[0]..=hi[0] {
        for y in lo[1]..=hi[1] {
            for z in lo[2]..=hi[2] {
                if pending(x, y, z) {
                    return true;
                }
            }
        }
    }
    false
}

/// A body of half width `half` and `height` whose feet were at `from`, moved to `to` by its tick.
/// When the box on its way touches pending space and the one at `from` did not, the move is cut, axis
/// by axis (vertical first, as collisions are), at the face of the first pending cube on its way.
/// Returns the position it may have and which axes were cut, or `None` when the move stands.
pub fn hold_move(
    from: [f64; 3],
    to: [f64; 3],
    half: f64,
    height: f64,
    pending: &mut impl FnMut(i32, i32, i32) -> bool,
) -> Option<([f64; 3], [bool; 3])> {
    let bounds = |p: [f64; 3]| {
        (
            [p[0] - half, p[1], p[2] - half],
            [p[0] + half, p[1] + height, p[2] + half],
        )
    };
    // (A move ending in loaded space is swept too: a fast one may pass through pending cubes on its way.)
    let (lo, hi) = bounds(from);
    if touches_pending(lo, hi, pending) {
        return None;
    }
    let mut at = from;
    let mut cut = [false; 3];
    for k in [1, 0, 2] {
        let d = to[k] - at[k];
        if d == 0.0 {
            continue;
        }
        let (below, above) = if k == 1 { (0.0, height) } else { (half, half) };
        // The leading face of the box, and where it is to end.
        let (lead, end) = if d > 0.0 {
            (at[k] + above, to[k] + above)
        } else {
            (at[k] - below, to[k] - below)
        };
        // Every cube face the leading face crosses, nearest first: the first one past which the
        // box touches pending space is where it stops.
        let mut stop = None;
        // (A leading face lying on a cube face crosses that one first.)
        let mut face = if d > 0.0 {
            (lead / CUBE).ceil() * CUBE
        } else {
            (lead / CUBE).floor() * CUBE
        };
        while (d > 0.0 && face < end) || (d < 0.0 && face > end) {
            let mut probe = at;
            // The box just over the face.
            probe[k] = if d > 0.0 {
                face - above + GAP
            } else {
                face + below - GAP
            };
            let (lo, hi) = bounds(probe);
            if touches_pending(lo, hi, pending) {
                stop = Some(if d > 0.0 {
                    face - above - GAP
                } else {
                    face + below + GAP
                });
                break;
            }
            face += if d > 0.0 { CUBE } else { -CUBE };
        }
        match stop {
            Some(v) => {
                // Never backwards: a face behind the start keeps the start.
                at[k] = if d > 0.0 { v.max(at[k]) } else { v.min(at[k]) };
                cut[k] = true;
            }
            None => {
                let mut probe = at;
                probe[k] = to[k];
                let (lo, hi) = bounds(probe);
                if touches_pending(lo, hi, pending) {
                    cut[k] = true;
                } else {
                    at[k] = to[k];
                }
            }
        }
    }
    cut.iter().any(|&c| c).then_some((at, cut))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Everything at cube x >= 2 is pending (a wall of unloaded cubes from block x = 32).
    fn wall(x: i32, _: i32, _: i32) -> bool {
        x >= 2
    }

    #[test]
    fn a_move_inside_loaded_space_stands() {
        assert_eq!(hold_move([1.0, 64.0, 1.0], [20.0, 70.0, 3.0], 0.3, 1.8, &mut wall), None);
    }

    #[test]
    fn a_fast_flight_into_unloaded_cubes_stops_at_their_face_and_keeps_the_other_axes() {
        // 60 blocks a tick east, 2 up: stopped at x = 32 - half, the climb kept.
        let (at, cut) = hold_move([10.0, 64.0, 5.0], [70.0, 66.0, 5.0], 0.3, 1.8, &mut wall).unwrap();
        assert!((at[0] - (32.0 - 0.3)).abs() < 1e-3, "{at:?}");
        assert!(at[0] < 32.0 - 0.3);
        assert_eq!(at[1], 66.0);
        assert_eq!(at[2], 5.0);
        assert_eq!(cut, [true, false, false]);
        // Held there, the next tick's move into the wall goes nowhere, and it is not trapped:
        // moving away stands.
        let (again, _) = hold_move(at, [at[0] + 5.0, at[1], at[2]], 0.3, 1.8, &mut wall).unwrap();
        assert!((again[0] - at[0]).abs() < 1e-3);
        assert_eq!(hold_move(at, [at[0] - 5.0, at[1], at[2]], 0.3, 1.8, &mut wall), None);
    }

    #[test]
    fn a_move_many_cubes_long_stops_at_the_first_pending_cube_on_its_way() {
        // Only cube y = 10 (blocks 160..176) is pending; a fall from y = 300 to 0 stops on its top.
        let mut layer = |_: i32, y: i32, _: i32| y == 10;
        let (at, cut) = hold_move([5.0, 300.0, 5.0], [5.0, 0.0, 5.0], 0.3, 1.8, &mut layer).unwrap();
        assert!((at[1] - 176.0).abs() < 1e-3 && at[1] >= 176.0, "{at:?}");
        assert_eq!(cut, [false, true, false]);
        // Upwards into it: the head stops under its floor.
        let (at, _) = hold_move([5.0, 100.0, 5.0], [5.0, 200.0, 5.0], 0.3, 1.8, &mut layer).unwrap();
        assert!((at[1] + 1.8 - 160.0).abs() < 1e-3 && at[1] + 1.8 <= 160.0, "{at:?}");
    }

    #[test]
    fn a_pending_cube_passed_on_the_way_stops_the_move() {
        // Only cube x = 3 (blocks 48..64) is pending; a move from 10 to 100 ends in loaded space.
        let mut gap = |x: i32, _: i32, _: i32| x == 3;
        let (at, cut) = hold_move([10.0, 64.0, 5.0], [100.0, 64.0, 5.0], 0.3, 1.8, &mut gap).unwrap();
        assert!((at[0] - (48.0 - 0.3)).abs() < 1e-3, "{at:?}");
        assert_eq!(cut, [true, false, false]);
    }

    #[test]
    fn outrunning_loading_never_moves_back_and_goes_on_as_it_loads() {
        // The player asks 250 blocks a tick; loading brings one cube (16 blocks) a tick, then stops.
        let mut x = 10.0;
        let mut frontier = 2;
        for tick in 0..60 {
            if tick < 40 {
                frontier += 1;
            }
            let mut ahead = |cx: i32, _: i32, _: i32| cx >= frontier;
            let to = [x + 250.0, 64.0, 5.0];
            let next = hold_move([x, 64.0, 5.0], to, 0.3, 1.8, &mut ahead).map_or(to[0], |(at, _)| at[0]);
            assert!(next >= x, "tick {tick}: back from {x} to {next}");
            assert!(next + 0.3 <= f64::from(frontier * 16), "tick {tick}: into pending space at {next}");
            x = next;
        }
        // Held at the face of the last cube loaded, still there once loading stopped: no loop.
        assert!((x - (f64::from(frontier * 16) - 0.3)).abs() < 1e-3, "{x}");
    }

    #[test]
    fn a_body_already_in_pending_space_is_never_held() {
        assert_eq!(hold_move([40.0, 64.0, 5.0], [45.0, 64.0, 5.0], 0.3, 1.8, &mut wall), None);
    }

    #[test]
    fn a_body_on_a_face_is_not_in_the_cube_beyond() {
        // Feet at x = 32 - 0.3 exactly: the box ends on the face.
        assert!(!touches_pending([31.4, 64.0, 0.0], [32.0, 65.8, 0.6], &mut wall));
        assert!(touches_pending([31.4, 64.0, 0.0], [32.01, 65.8, 0.6], &mut wall));
    }

    #[test]
    fn negative_coordinates_hold_too() {
        // Pending: cube x <= -3 (blocks below -32).
        let mut west = |x: i32, _: i32, _: i32| x <= -3;
        let (at, cut) = hold_move([-10.0, 64.0, 0.0], [-80.0, 64.0, 0.0], 0.3, 1.8, &mut west).unwrap();
        assert!((at[0] - (-32.0 + 0.3)).abs() < 1e-3 && at[0] >= -32.0 + 0.3, "{at:?}");
        assert_eq!(cut, [true, false, false]);
    }
}
