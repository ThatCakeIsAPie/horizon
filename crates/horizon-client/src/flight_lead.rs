//! Velocity-led prefetch: a fast-moving player's terrain is generated ahead of them, along where they
//! are going, before they get there.
//!
//! The server follows each loading player's position from tick to tick, smooths it into a velocity, and
//! while the player moves faster than [`MIN_SPEED`] it keeps one more loading area (`Streaming::extra`)
//! [`LEAD_SECONDS`] of flight ahead of them: a square of [`AREA_RADIUS`] chunks, at most the view distance
//! ahead. A player who stops, turns or teleports drops it at once.
use std::collections::HashMap;
use std::sync::Mutex;

/// Below this (blocks a second) no area runs ahead: walking and sprinting load in time as they are.
pub const MIN_SPEED: f64 = 12.0;
/// How far ahead the area is: where the player will be this many seconds on.
pub const LEAD_SECONDS: f64 = 3.0;
/// The ahead area's half side, in chunks.
pub const AREA_RADIUS: i32 = 3;
/// A move longer than this (blocks a tick) is a teleport, not flight.
const TELEPORT: f64 = 400.0;
/// The smoothing of the velocity, per tick (an average over about 5 ticks).
const SMOOTHING: f64 = 0.2;

/// One player's smoothed velocity.
#[derive(Clone, Copy, Debug, Default)]
pub struct Lead {
    last: Option<[f64; 2]>,
    velocity: [f64; 2],
}

impl Lead {
    /// Takes the player's position (x, z) this tick; `ticks_per_second` is the server's rate.
    pub fn observe(&mut self, at: [f64; 2], ticks_per_second: f64) {
        if let Some(last) = self.last {
            let step = [at[0] - last[0], at[1] - last[1]];
            if step[0].hypot(step[1]) > TELEPORT {
                self.velocity = [0.0; 2];
            } else {
                for k in 0..2 {
                    let v = step[k] * ticks_per_second;
                    self.velocity[k] += (v - self.velocity[k]) * SMOOTHING;
                }
            }
        }
        self.last = Some(at);
    }

    /// Blocks a second.
    pub fn speed(&self) -> f64 {
        self.velocity[0].hypot(self.velocity[1])
    }

    /// The chunk the ahead area is centred on, from the player's chunk `chunk`, with the view
    /// distance `view` (chunks): `None` while slower than [`MIN_SPEED`].
    pub fn ahead(&self, chunk: (i32, i32), view: i32) -> Option<(i32, i32)> {
        ahead_of(chunk, self.velocity, view)
    }
}

/// The centre of the area ahead of a player in `chunk` moving at `velocity` (blocks a second, x and
/// z): [`LEAD_SECONDS`] of the move, at most `view` chunks and never under one area from the player.
pub fn ahead_of(chunk: (i32, i32), velocity: [f64; 2], view: i32) -> Option<(i32, i32)> {
    let speed = velocity[0].hypot(velocity[1]);
    if !(speed >= MIN_SPEED) || view <= 0 {
        return None;
    }
    let chunks = (speed * LEAD_SECONDS / 16.0).clamp(f64::from(AREA_RADIUS), f64::from(view.max(AREA_RADIUS)));
    let (ux, uz) = (velocity[0] / speed, velocity[1] / speed);
    Some((
        chunk.0 + (ux * chunks).round() as i32,
        chunk.1 + (uz * chunks).round() as i32,
    ))
}

/// The players' leads, by UUID, kept across the server's ticks.
static LEADS: Mutex<Option<HashMap<u128, Lead>>> = Mutex::new(None);

/// Updates the leads with the loading players' (UUID, position x and z, chunk) of this tick and
/// returns the areas ahead (centre, radius). Players not given are forgotten.
pub fn areas_ahead(
    players: impl IntoIterator<Item = (u128, [f64; 2], (i32, i32))>,
    view: i32,
    ticks_per_second: f64,
) -> Vec<((i32, i32), i32)> {
    if std::env::var("HORIZON_FLIGHT_PREFETCH").is_ok_and(|v| v == "0") {
        return Vec::new();
    }
    let mut leads = LEADS.lock().unwrap_or_else(|e| e.into_inner());
    let leads = leads.get_or_insert_with(HashMap::new);
    let mut seen = Vec::new();
    let mut out = Vec::new();
    for (uuid, at, chunk) in players {
        let lead = leads.entry(uuid).or_default();
        lead.observe(at, ticks_per_second);
        if let Some(centre) = lead.ahead(chunk, view) {
            out.push((centre, AREA_RADIUS));
        }
        seen.push(uuid);
    }
    leads.retain(|uuid, _| seen.contains(uuid));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slow_player_has_no_area_ahead() {
        assert_eq!(ahead_of((0, 0), [5.0, 5.0], 12), None);
        assert_eq!(ahead_of((0, 0), [f64::NAN, 0.0], 12), None);
        assert_eq!(ahead_of((0, 0), [100.0, 0.0], 0), None);
    }

    #[test]
    fn the_area_runs_ahead_in_the_flight_direction_scaled_with_speed() {
        // 40 blocks a second east: 3 s = 120 blocks = 7.5 chunks.
        assert_eq!(ahead_of((10, 10), [40.0, 0.0], 12), Some((18, 10)));
        // Faster goes further, up to the view distance.
        assert_eq!(ahead_of((10, 10), [60.0, 0.0], 12), Some((21, 10)));
        assert_eq!(ahead_of((10, 10), [600.0, 0.0], 12), Some((22, 10)));
        // North-west, diagonal.
        let (x, z) = ahead_of((0, 0), [-30.0, -30.0], 12).unwrap();
        assert!(x < 0 && z < 0 && x == z, "{x} {z}");
        // Just over the threshold it still clears the player's own area.
        let (x, _) = ahead_of((0, 0), [12.5, 0.0], 12).unwrap();
        assert!(x >= AREA_RADIUS);
    }

    #[test]
    fn the_lead_follows_the_moves_and_forgets_a_teleport() {
        let mut lead = Lead::default();
        for t in 0..40 {
            lead.observe([f64::from(t) * 2.0, 0.0], 20.0);
        }
        // 2 blocks a tick = 40 blocks a second.
        assert!((lead.speed() - 40.0).abs() < 1.0, "{}", lead.speed());
        assert!(lead.ahead((5, 0), 12).is_some_and(|(x, z)| x > 5 && z == 0));
        lead.observe([1.0e6, 0.0], 20.0);
        assert_eq!(lead.speed(), 0.0);
        // Stopping lets the area go within a few ticks.
        let mut lead = Lead::default();
        for t in 0..40 {
            lead.observe([f64::from(t) * 2.0, 0.0], 20.0);
        }
        for _ in 0..20 {
            lead.observe([78.0, 0.0], 20.0);
        }
        assert_eq!(lead.ahead((5, 0), 12), None);
    }
}
