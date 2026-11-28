//! The world map's east-west wrap in a `Game` (branch `earth/worldmap`, `world_wrap`): the
//! columns, entities and position-keyed state a level holds, moved along x in place. The
//! server moves what it holds around a crossing player (`lan/hub` crossing), a client moves
//! everything it holds on `horizon:cubic_wrap` (`game/network/remote/wrap.rs`); both call
//! [`Game::shift_held_columns`].
use super::Game;
use std::collections::HashSet;

/// What [`Game::shift_held_columns`] moved.
#[derive(Debug, Default)]
pub(in crate::game) struct Shifted {
    /// The columns moved, by their keys before the move.
    pub columns: Vec<(i32, i32)>,
    /// The ids of the entities moved.
    pub entities: Vec<u32>,
}

impl Game<'_> {
    /// Moves the loaded columns `filter` picks (keys before the move) `dx` blocks along x (a
    /// multiple of 16), in place, with what this game holds of them and in them: the world's
    /// columns (`World::shift_columns`), streaming (`Streaming::shift_columns`, its loading
    /// centre too when `move_centre`), every entity whose column is picked (position, previous
    /// and interpolation positions, the positions its state keeps), scheduled block and fluid
    /// ticks, block events, points of interest and every other map of positions in those
    /// columns. The local player (`self.player`), the renderer and a server's guests are the
    /// callers' (they differ between a server and a client). Nothing is unloaded, saved,
    /// reloaded or sent for the move.
    pub(in crate::game) fn shift_held_columns(
        &mut self,
        dx: i32,
        filter: &dyn Fn((i32, i32)) -> bool,
        move_centre: bool,
    ) -> Shifted {
        debug_assert_eq!(dx % 16, 0, "the wrap moves whole columns");
        let dcx = dx >> 4;
        // The columns the filter picks that are not loaded: their entities (a client's, over
        // columns that have not arrived yet) still move with the others. A loaded column the
        // world keeps in place (its destination is loaded) keeps its entities too.
        let loaded_before: HashSet<(i32, i32)> = self.world.chunks.keys().copied().collect();
        let columns = self.world.shift_columns(dcx, filter);
        self.streaming.shift_columns(dcx, &columns, move_centre);
        let moved: HashSet<(i32, i32)> = columns.iter().copied().collect();
        let pick = |key: (i32, i32)| {
            moved.contains(&key) || (filter(key) && !loaded_before.contains(&key))
        };
        let entities = self.shift_entities_of(dx, &pick);
        self.shift_level_state(dx, &moved);
        Shifted { columns, entities }
    }
}
