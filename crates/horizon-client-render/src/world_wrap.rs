//! The world map's east-west wrap (branch `earth/worldmap`, docs/earth.md "World map").
//!
//! An Earth world-map level repeats east-west with a period of `period` blocks (a multiple of
//! 16, `horizon_earth::Projection::period`). The canonical strip is block x in
//! `[-period / 2, period / 2)` (chunk x in `[-period / 32, period / 32)`): what is stored and
//! generated at chunk x is stored and generated at its canonical copy. When a player crosses
//! `x = period / 2` (east) or `x = -period / 2` (west) the server moves the player, and what it
//! holds around them, by `dx = -period` (east) or `+period` (west) and sends
//! `horizon_protocol::cubic::Wrap`; the client moves everything it holds by the same `dx`.
//! The far view keeps a continuous frame ([`FarFrame`]): it never sees the jump.

/// The canonical copy of chunk x `cx` of a level whose period is `period_chunks` chunks (an
/// even number): in `[-period_chunks / 2, period_chunks / 2)`.
pub fn canonical_chunk_x(cx: i32, period_chunks: i32) -> i32 {
    let half = period_chunks / 2;
    (cx + half).rem_euclid(period_chunks) - half
}

/// The canonical copy of block x `x` of a level whose period is `period` blocks: in
/// `[-period / 2, period / 2)`.
pub fn canonical_block_x(x: i64, period: i64) -> i64 {
    let half = period / 2;
    (x + half).rem_euclid(period) - half
}

/// The blocks to add to `x` to bring it back into the canonical strip, when it left it:
/// `-period` at or past `period / 2`, `+period` below `-period / 2`, `None` inside. A player
/// further out than one period (a teleport) is moved by whole periods.
pub fn crossing_dx(x: f64, period: i64) -> Option<i64> {
    let half = (period / 2) as f64;
    if (-half..half).contains(&x) || !x.is_finite() {
        return None;
    }
    let laps = ((x + half) / period as f64).floor() as i64;
    (laps != 0).then_some(-laps * period)
}

/// The far view's continuous east-west frame on a client: the blocks the far view adds to
/// every x the client holds, so a wrap that moves everything by `dx` does not move what the
/// far view sees. `laps * period` after `laps` eastward crossings (each a `dx` of `-period`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FarFrame {
    /// Blocks added to x for the far view (a multiple of 16).
    pub x: i64,
}

impl FarFrame {
    /// After a wrap that moved everything the client holds by `dx` blocks.
    pub fn after_wrap(&mut self, dx: i32) {
        self.x -= i64::from(dx);
    }

    /// The far frame's offset in chunks.
    pub fn chunks(&self) -> i64 {
        self.x >> 4
    }

    /// Laps around the world east of where the client started, for a level of `period` blocks.
    pub fn laps(&self, period: i64) -> i64 {
        self.x.div_euclid(period)
    }

    // world map wrap hook (earth/worldmap): the far planner's adapter.
    /// A camera (or any point) the client holds, in the far frame (f64: exact to well past a
    /// few periods).
    pub fn far_point(&self, client: [f64; 3]) -> [f64; 3] {
        [client[0] + self.x as f64, client[1], client[2]]
    }

    /// The client's chunk x of far-frame chunk x `far_cx` (what the far planner asks about,
    /// looked up in what the client holds).
    pub fn client_chunk_x(&self, far_cx: i32) -> i32 {
        (i64::from(far_cx) - self.chunks()) as i32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const P: i64 = 40_108_032;

    #[test]
    fn canonical_copies_wrap_into_the_strip() {
        let pc = (P / 16) as i32;
        assert_eq!(canonical_chunk_x(0, pc), 0);
        assert_eq!(canonical_chunk_x(pc / 2, pc), -pc / 2);
        assert_eq!(canonical_chunk_x(-pc / 2, pc), -pc / 2);
        assert_eq!(canonical_chunk_x(-pc / 2 - 1, pc), pc / 2 - 1);
        assert_eq!(canonical_chunk_x(5 + 3 * pc, pc), 5);
        assert_eq!(canonical_block_x(P / 2, P), -P / 2);
        assert_eq!(canonical_block_x(-P / 2 - 1, P), P / 2 - 1);
    }

    #[test]
    fn a_crossing_moves_back_into_the_strip() {
        assert_eq!(crossing_dx(0.0, P), None);
        assert_eq!(crossing_dx((P / 2) as f64 - 0.5, P), None);
        assert_eq!(crossing_dx((P / 2) as f64, P), Some(-P));
        assert_eq!(crossing_dx(-(P / 2) as f64 - 0.5, P), Some(P));
        assert_eq!(crossing_dx(-(P / 2) as f64, P), None);
    }

    #[test]
    fn the_far_frame_counts_laps() {
        let mut f = FarFrame::default();
        f.after_wrap(-(P as i32));
        assert_eq!((f.x, f.laps(P)), (P, 1));
        f.after_wrap(P as i32);
        f.after_wrap(P as i32);
        assert_eq!(f.laps(P), -1);
    }
    #[test]
    fn the_far_planners_input_is_continuous_across_a_crossing() {
        // Just west of the seam, before the crossing...
        let before = FarFrame::default();
        let camera = [(P / 2) as f64 - 0.5, 70.25, -3.75];
        // ...and the same place after the wrap moved the client by -P.
        let mut after = before;
        after.after_wrap(-(P as i32));
        assert_eq!(after.x, P);
        let moved = [camera[0] - P as f64, camera[1], camera[2]];
        assert_eq!(before.far_point(camera), after.far_point(moved));
        // The near centre and every column the planner asks about name the same client
        // column before and after, moved by the wrap.
        let pc = (P / 16) as i32;
        for far_cx in [pc / 2 - 1, pc / 2, pc / 2 + 3] {
            assert_eq!(
                after.client_chunk_x(far_cx),
                before.client_chunk_x(far_cx) - pc
            );
        }
        let near = (camera[0].floor() as i64 >> 4) as i32;
        let near_after = (moved[0].floor() as i64 >> 4) as i32;
        assert_eq!(
            near_after as i64 + after.chunks(),
            near as i64 + before.chunks()
        );
        assert_eq!(after.client_chunk_x(near), near_after);
        // Exact at a few laps out.
        let far = FarFrame { x: 3 * P };
        assert_eq!(far.far_point([-0.5, 0.0, 0.0])[0], (3 * P) as f64 - 0.5);
    }
}
