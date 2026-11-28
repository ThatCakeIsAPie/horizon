//! The world map's seam crossing on a server (`world_wrap`): a guest of a wrapping level (an
//! Earth world map, `CubicLevel::wrap_period`) whose position left the canonical strip
//! [-P/2, P/2) is moved back into it by `dx` = -+P, with the columns and entities the server
//! holds around them (`Game::shift_held_columns`) and the hub's state of that guest
//! (`Hub::wrap_guest`, which sends `horizon:cubic_wrap`). Singleplayer joins its integrated
//! server as a guest, so this one path covers singleplayer and LAN.
//!
//! It runs once a tick for the level in place, after the guests' packets were applied and their
//! actions ticked and before the entity states of the tick are taken (`tick_lan`): what the
//! tracker sends next is in the new coordinates, after the payload.
use super::Game;
use horizon_client::fast_hash::FxHashSet;

/// Chunks past the columns a guest's client holds that move with them: the ticket border the
/// server keeps loaded around a player beyond what it sends.
const WRAP_COLUMN_MARGIN: i32 = 2;

#[cfg(test)]
thread_local! {
    /// Tests: the period of the level in place, as if it were a world map (an Earth level is
    /// too heavy to open in a test).
    pub(in crate::game) static TEST_WRAP_PERIOD: std::cell::Cell<Option<i64>> =
        const { std::cell::Cell::new(None) };
}

impl Game<'_> {
    /// The east-west period of the level in place, if it wraps.
    fn level_wrap_period(&self) -> Option<i64> {
        #[cfg(test)]
        if let Some(period) = TEST_WRAP_PERIOD.with(std::cell::Cell::get) {
            return Some(period);
        }
        self.save.cubic.get().and_then(|level| level.wrap_period())
    }

    /// Moves every guest of the level in place who crossed its seam (see the module). A guest
    /// still awaiting a teleport (a wrap's included) is not moved again until it accepts.
    pub(in crate::game) fn lan_world_wraps(&mut self) {
        let Some(period) = self.level_wrap_period() else {
            return;
        };
        let Some(host) = self.lan.as_ref() else {
            return;
        };
        let crossing: Vec<(u32, i32)> = host
            .hub
            .guests
            .iter()
            .filter(|g| host.hub.here(g) && g.awaiting_teleport.is_none() && !g.landing && g.placed)
            .filter_map(|g| {
                let dx = horizon_client::world_wrap::crossing_dx(g.position[0], period)?;
                Some((g.conn, i32::try_from(dx).ok()?))
            })
            .collect();
        for (conn, dx) in crossing {
            self.wrap_lan_guest(conn, dx);
        }
    }

    /// The crossing of guest `conn` by `dx` blocks.
    fn wrap_lan_guest(&mut self, conn: u32, dx: i32) {
        let Some(host) = self.lan.as_ref() else {
            return;
        };
        let Some(i) = host.hub.guests.iter().position(|g| g.conn == conn) else {
            return;
        };
        let (cx, cz, r) = host.hub.wrap_reach(i, WRAP_COLUMN_MARGIN);
        // The columns another guest of the level holds stay where they are, for them: the
        // crossing guest's client forgets its copies and is sent them again where they are.
        let others: FxHashSet<(i32, i32)> = host
            .hub
            .guests
            .iter()
            .filter(|g| g.conn != conn && host.hub.here(g))
            .flat_map(|g| g.sent_chunks.iter().copied())
            .collect();
        let near = move |(x, z): (i32, i32)| (x - cx).abs() <= r && (z - cz).abs() <= r;
        let filter = |key: (i32, i32)| near(key) && !others.contains(&key);
        // The server's loading centre follows a guest: it moves when it was this one's.
        let move_centre = near(self.streaming.center);
        let shifted = self.shift_held_columns(dx, &filter, move_centre);
        let moved: FxHashSet<(i32, i32)> = shifted.columns.iter().copied().collect();
        let Some(host) = self.lan.as_mut() else {
            return;
        };
        host.hub.wrap_guest(i, dx, &moved, &shifted.entities);
    }
}
