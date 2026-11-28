//! The world map's seam crossing on the server (`world_wrap`): a guest who left the canonical
//! strip [-P/2, P/2) of a wrapping level is moved by `dx` = -+P blocks with everything the hub
//! keeps of them, and told so with one `horizon:cubic_wrap`. The game moved the columns and
//! entities around them first (`Game::shift_held_columns`); the client moves its own copies when
//! the payload arrives, so nothing is sent again for the move. Every packet before the payload is
//! in the old coordinates, every one after it in the new.
use super::*;
use crate::fast_hash::FxHashSet;

/// The chunk of a block coordinate, as a column key.
fn column_of_block(x: i32, z: i32) -> (i32, i32) {
    (x >> 4, z >> 4)
}

impl Hub {
    /// The columns a guest's client may hold: within its view distance and the far ring of the
    /// chunk it is in, plus `margin` chunks, and every column it was sent.
    pub fn wrap_reach(&self, i: usize, margin: i32) -> (i32, i32, i32) {
        let g = &self.guests[i];
        let (cx, cz) = g.chunk();
        let mut r = g.view_distance.max(self.reach(g));
        for &(x, z) in g.sent_chunks.iter().chain(&g.far_sent_chunks) {
            r = r.max((x - cx).abs()).max((z - cz).abs());
        }
        (cx, cz, r + margin)
    }

    /// Moves guest `i` `dx` blocks along x (a multiple of 16) after the game moved the columns
    /// `moved` (their keys before the move) and the entities `entities` by the same: their
    /// position, the positions they were last told of and reported, the chunks and cubes they
    /// hold and are due, their tickets, the entities they track; then it awaits the client's
    /// acceptance as a teleport does (`teleport_relative`) and sends `Wrap` instead of a
    /// `PlayerPosition`. A column the client holds that did not move (another guest holds it
    /// where it is) is forgotten first, in the old coordinates, and is sent again where it is
    /// once loaded there. Returns the teleport id awaited.
    pub fn wrap_guest(
        &mut self,
        i: usize,
        dx: i32,
        moved: &FxHashSet<(i32, i32)>,
        entities: &[u32],
    ) -> i32 {
        debug_assert_eq!(dx % 16, 0, "the wrap moves whole columns");
        let dcx = dx >> 4;
        let fdx = f64::from(dx);
        let ticks = self.ticks;
        let shift_column = |(x, z): (i32, i32)| (x + dcx, z);
        let shift_block = |pos: &mut [i32; 3]| {
            if moved.contains(&column_of_block(pos[0], pos[2])) {
                pos[0] += dx;
            }
        };
        let chunk_watches = &mut self.chunk_watches;
        let id = self.guests.update(i, |g| {
            // What the client holds and did not move: forgotten now, in the old coordinates.
            let stale: Vec<(i32, i32)> = g
                .sent_chunks
                .iter()
                .copied()
                .filter(|key| !moved.contains(key))
                .collect();
            for (x, z) in stale {
                g.sent_chunks.remove(&(x, z));
                g.far_sent_chunks.remove(&(x, z));
                g.cube_queue.retain(|due| due.column != (x, z));
                super::super::chunk_watch::unwatch(chunk_watches, g, (x, z));
                g.send(&C::ForgetLevelChunk(play::ForgetLevelChunk { pos: [x, z] }));
            }
            // The chunks and cubes it holds, is due and watches.
            let shift_set = |set: &mut FxHashSet<(i32, i32)>| {
                *set = set
                    .iter()
                    .map(|&key| {
                        if moved.contains(&key) {
                            shift_column(key)
                        } else {
                            key
                        }
                    })
                    .collect();
            };
            shift_set(&mut g.sent_chunks);
            shift_set(&mut g.far_sent_chunks);
            shift_set(&mut g.watched);
            for key in g.chunk_queue.iter_mut().chain(g.far_queue.iter_mut()) {
                *key = shift_column(*key);
            }
            for due in &mut g.cube_queue {
                due.column = shift_column(due.column);
            }
            g.center = g.center.map(shift_column);
            g.center_sent = g.center_sent.map(shift_column);
            g.held_ticket_chunk = g.held_ticket_chunk.map(shift_column);
            // Where it is, was, and said it was.
            g.position[0] += fdx;
            g.previous_position[0] += fdx;
            g.last_reported.0[0] += fdx;
            g.first_good[0] += fdx;
            if let Some(good) = &mut g.vehicle_good {
                good[0] += fdx;
            }
            for (at, _) in &mut g.moves {
                at[0] += fdx;
            }
            if let Some(motion) = &mut g.motion {
                motion.shift_x(dx);
            }
            if let Some(at) = &mut g.anticheat.ground_refused {
                at[0] += fdx;
            }
            // The blocks it names, when they moved with it.
            for pos in [&mut g.bed, &mut g.woke_from, &mut g.sent_bed]
                .into_iter()
                .flatten()
            {
                shift_block(pos);
            }
            // Its moves sent before the payload are in the old coordinates: ignored, as a
            // teleport's are; the prediction's replay starts again at the acceptance.
            g.pending_move = None;
            g.move_packet_queue.clear();
            g.replay = None;
            // `teleport_relative`'s bookkeeping, with `Wrap` for the `PlayerPosition`.
            g.teleport_tick = ticks;
            g.held_ticket_chunk = Some(g.ticket_chunk());
            g.last_reported = (g.position, [g.yaw, g.pitch]);
            g.teleport_counter = (g.teleport_counter + 1) & 0x7FFF_FFFF;
            let id = g.teleport_counter;
            g.awaiting_teleport = Some((id, g.position));
            g.awaiting_keeps_motion = true;
            g.send(&wrap_payload(dx, id));
            id
        });
        // What the clients were told of the entities that moved: only this guest's client holds
        // their columns (the game keeps a column another guest holds in place), and it moves
        // them itself. The guest's own player is not among them: another client that sees it
        // is told of its move as of any teleport.
        let ids: FxHashSet<i32> = entities.iter().map(|&id| id as i32).collect();
        let key = self.level_key();
        if let Some(level) = self.entities.get_mut(&key) {
            level.shift_x(&ids, dx);
        }
        id
    }
}

/// `horizon:cubic_wrap`: the client moves everything it holds `dx` blocks along x and accepts
/// teleport `teleport_id` from there.
fn wrap_payload(dx: i32, teleport_id: i32) -> C {
    C::CustomPayload(horizon_protocol::packets::configuration::CustomPayload {
        channel: horizon_protocol::cubic::WRAP_CHANNEL.into(),
        data: horizon_protocol::cubic::Wrap { dx, teleport_id }.encode(),
    })
}
