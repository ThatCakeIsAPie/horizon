//! The world map's wrap (`world_wrap`), for what the active level's `Game` keeps by place:
//! [`Game::shift_level_state`] goes through the fields of `Game` and what they hold (the
//! checklist is `levels::Parked`, which a level change keeps aside, plus the fields of `Game`
//! itself), and for each field keyed or valued by a position it moves the entries in the
//! columns that moved by `dx`, clears a cache that is read again, or leaves it.
//!
//! Moved (the entry's own column picks it; `moved` holds the columns' keys before the move):
//! scheduled block and fluid ticks, block events, moving pistons, comparator outputs, pending
//! neighbour updates (`block_ticks`); the tick registration of the chunks (`tick_chunks`, which
//! the map's deltas of the move then find in place); portal tickets; the raids' centres; the
//! level events and the guests' queues of events, sounds and block events; hoppers, jukeboxes,
//! lecterns, lid openers; the block entity animations; sculk's blocks and listeners; the
//! creaking hearts scanned; the portal process of each entity; the fence knots' places; far
//! beacons and the chunks far terrain has yet to observe.
//!
//! Cleared (rebuilt from the world): the random-tick and portal section caches.
//!
//! Left: what is not a place of the level (counters, ids, settings, the renderer's, the
//! local player's, particles, the far frame's); the spawn chunks and the world border; the
//! guests' encoded `guest_packets` (already bytes: the server flushes them before it
//! sends `Wrap`); the entity states a server keeps to tell its guests (`lan_states`: they
//! follow their entities when they are told next); village sieges and mob step history.
//!
//! The block log the server tells its guests the changes by is the world's (`World::shift_columns`
//! moves it). The queues here that hold positions the guests are told (`lan_*`,
//! `guest_*_sounds`) are moved in place, so they reach the guests in the new coordinates:
//! flush them after sending `Wrap`, and anything already encoded (`guest_packets`) before it.
use super::Game;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, Hash};

/// Moves the keys `shift` returns a new key for, each to it. Every key leaves before any
/// arrives, so columns that trade places do not collide.
fn rekey<K: Eq + Hash + Copy, V, S: BuildHasher>(
    map: &mut HashMap<K, V, S>,
    shift: impl Fn(K) -> Option<K>,
) {
    let moving: Vec<K> = map
        .keys()
        .copied()
        .filter(|&k| shift(k).is_some())
        .collect();
    let taken: Vec<(K, V)> = moving.iter().filter_map(|k| map.remove_entry(k)).collect();
    for (key, value) in taken {
        if let Some(to) = shift(key) {
            map.insert(to, value);
        }
    }
}

/// Which columns move, and by how much.
struct Shift<'a> {
    dx: i32,
    moved: &'a HashSet<(i32, i32)>,
}

impl Shift<'_> {
    fn column(&self, x: i32, z: i32) -> bool {
        self.moved.contains(&(x >> 4, z >> 4))
    }
    fn point(&self, at: &[f64; 3]) -> bool {
        self.column(at[0].floor() as i32, at[2].floor() as i32)
    }
    fn block(&self, at: [i32; 3]) -> Option<[i32; 3]> {
        self.column(at[0], at[2])
            .then(|| [at[0].wrapping_add(self.dx), at[1], at[2]])
    }
    fn triple(&self, at: (i32, i32, i32)) -> Option<(i32, i32, i32)> {
        self.column(at.0, at.2)
            .then(|| (at.0.wrapping_add(self.dx), at.1, at.2))
    }
    fn move_block(&self, at: &mut [i32; 3]) {
        if let Some(to) = self.block(*at) {
            *at = to;
        }
    }
    fn move_triple(&self, at: &mut (i32, i32, i32)) {
        if let Some(to) = self.triple(*at) {
            *at = to;
        }
    }
    fn move_point(&self, at: &mut [f64; 3]) {
        if self.point(at) {
            at[0] += f64::from(self.dx);
        }
    }
}

impl Game<'_> {
    /// Moves the position-keyed state of the active level for the columns in `moved` (their
    /// keys before the move), `dx` blocks along x (see the module).
    pub(in crate::game) fn shift_level_state(&mut self, dx: i32, moved: &HashSet<(i32, i32)>) {
        debug_assert_eq!(dx % 16, 0);
        let dcx = dx >> 4;
        let by = Shift { dx, moved };

        // Ticks, block events, pistons, neighbour updates; the chunk registration; tickets.
        self.block_ticks.shift_columns(dcx, moved);
        self.tick_chunks.shift_columns(dcx, moved);
        self.tickets.shift_columns(dcx, moved);
        // Caches of what the palettes hold: read again.
        self.random_tick_sections.clear();
        self.portals.sections.clear();

        // Level events the tick has yet to handle, and those the guests are to be told of.
        for event in &mut self.level_events {
            let pos = event.pos_mut();
            if by.column(pos.x, pos.z) {
                *pos = pos.offset(dx, 0, 0);
            }
        }
        for event in &mut self.lan_events {
            by.move_block(&mut event.pos);
        }
        for (pos, _, _, _) in &mut self.lan_block_events {
            by.move_block(pos);
        }
        for (pos, _) in &mut self.lan_songs {
            by.move_block(pos);
        }
        for (_, at) in &mut self.lan_cushion_breaks {
            by.move_point(at);
        }
        for (_, _, pos, _) in &mut self.lan_global_events {
            by.move_block(pos);
        }
        if let Some(pos) = &mut self.lan_break_pos {
            by.move_block(pos);
        }
        for (_, at, _, _) in self
            .guest_block_sounds
            .iter_mut()
            .chain(self.guest_player_sounds.iter_mut())
        {
            by.move_point(at);
        }
        for sound in &mut self.bound_sounds {
            by.move_point(&mut sound.at);
        }
        if let Some(pos) = &mut self.tnt_refused
            && by.column(pos.x, pos.z)
        {
            *pos = pos.offset(dx, 0, 0);
        }

        // Block-keyed maps.
        rekey(&mut self.hoppers, |k| by.triple(k));
        rekey(&mut self.jukebox_sounds, |k| by.triple(k));
        rekey(&mut self.lid_openers, |k| by.triple(k));
        for (pos, _) in &mut self.lectern_pulses {
            by.move_triple(pos);
        }
        rekey(&mut self.far_beacons, |k| by.triple(k));
        rekey(&mut self.knot_ids, |k| by.block(k));
        for fence in self.remote_knots.values_mut() {
            by.move_block(fence);
        }
        for pos in self
            .spawner_tick_positions
            .iter_mut()
            .chain(self.trial_spawner_tick_positions.iter_mut())
        {
            by.move_triple(pos);
        }
        rekey(&mut self.test_highlights, |k| by.triple(k));
        for (_, pos) in &mut self.contents_changing {
            if by.column(pos.x, pos.z) {
                *pos = pos.offset(dx, 0, 0);
            }
        }
        rekey(&mut self.mod_container_viewers, |(kind, pos)| {
            by.triple(pos).map(|to| (kind, to))
        });

        // What the entities in a column hold of the portals they stand in.
        for state in self.portals.entities.values_mut() {
            if let Some(process) = &mut state.process
                && by.column(process.entry.x, process.entry.z)
            {
                process.entry = process.entry.offset(dx, 0, 0);
            }
        }

        // The raids' centres.
        for raid in self.raiding.raids.map.values_mut() {
            if by.column(raid.center[0], raid.center[2]) {
                raid.shift_x(dx);
            }
        }

        // Sculk's blocks and listeners; the creaking hearts scanned.
        self.sculk.shift_columns(dcx, moved);
        self.creaking.shift_columns(dcx, moved);

        // The block entities' animations.
        let anims = &mut self.be_anims;
        rekey(&mut anims.chests, |k| by.block(k));
        rekey(&mut anims.books, |k| by.block(k));
        rekey(&mut anims.shulkers, |k| by.block(k));
        rekey(&mut anims.bells, |k| by.block(k));
        rekey(&mut anims.conduits, |k| by.block(k));
        rekey(&mut anims.skulls, |k| by.block(k));
        rekey(&mut anims.pots, |k| by.block(k));
        rekey(&mut anims.gateways, |k| by.block(k));
        rekey(&mut anims.gateway_servers, |k| by.block(k));
        rekey(&mut anims.conduit_servers, |k| by.block(k));
        for (pos, _) in &mut anims.present {
            by.move_block(pos);
        }
        anims.present_revision = None;

        // Far terrain: the chunks it is yet to observe, where it last covered.
        self.lod_observe = self
            .lod_observe
            .iter()
            .map(|&(x, z)| {
                if moved.contains(&(x, z)) {
                    (x + dcx, z)
                } else {
                    (x, z)
                }
            })
            .collect();
        if let Some((_, (x, _), _)) = &mut self.lod_covered_at {
            *x += dcx;
        }
    }
}
