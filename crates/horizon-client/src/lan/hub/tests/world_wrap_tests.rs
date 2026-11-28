//! The world map's seam crossing on the wire (`world_wrap`): a guest who left the strip
//! [-P/2, P/2) is moved by -+P with the chunks it holds, told so with one `horizon:cubic_wrap`,
//! and sent nothing again for the move.
use super::*;

/// The east-west period of a world map at a metre a block (`WorldMap::period`).
const P: i64 = 40_108_032;

/// What a player was sent that the wrap concerns, in order.
#[derive(Debug, PartialEq)]
enum Seen {
    Chunk(i32, i32),
    Forget(i32, i32),
    Wrap { dx: i32, teleport_id: i32 },
    Position { teleport: i32, x: f64 },
}

fn seen(rx: &std::sync::mpsc::Receiver<crate::lan::Out>) -> Vec<Seen> {
    let mut out = Vec::new();
    let mut one = |body: &[u8]| {
        let mut r = horizon_protocol::buf::Reader::new(body);
        let id = r.varint().unwrap();
        match C::decode(id, r.rest()) {
            Ok(C::LevelChunkWithLight(p)) => out.push(Seen::Chunk(p.x, p.z)),
            Ok(C::ForgetLevelChunk(p)) => out.push(Seen::Forget(p.pos[0], p.pos[1])),
            Ok(C::PlayerPosition(p)) => out.push(Seen::Position {
                teleport: p.teleport,
                x: p.position[0],
            }),
            Ok(C::CustomPayload(p)) if p.channel == horizon_protocol::cubic::WRAP_CHANNEL => {
                let w = horizon_protocol::cubic::Wrap::decode(&p.data).unwrap();
                out.push(Seen::Wrap {
                    dx: w.dx,
                    teleport_id: w.teleport_id,
                });
            }
            _ => {}
        }
    };
    while let Ok(o) = rx.try_recv() {
        match o {
            crate::lan::Out::Packet(b) => one(&b),
            crate::lan::Out::Packets(bs) => bs.iter().for_each(|b| one(b)),
            _ => {}
        }
    }
    out
}

/// A lit world with the columns within `r` chunks of `(cx, 0)`, and one far column.
fn world_around(cx: i32, r: i32, far: (i32, i32)) -> World {
    let mut world = World::new(horizon_world::registry::BlockStateId(0), 0);
    for z in -r..=r {
        for x in cx - r..=cx + r {
            let mut chunk = crate::chunk::Chunk::empty(x, z);
            chunk.lit = true;
            world.chunks.insert((x, z), std::sync::Arc::new(chunk));
        }
    }
    let mut chunk = crate::chunk::Chunk::empty(far.0, far.1);
    chunk.lit = true;
    world.chunks.insert(far, std::sync::Arc::new(chunk));
    world
}

fn ctx<'a>(
    world: &'a mut World,
    next: &'a mut u32,
    border: &'a crate::worldborder::WorldBorder,
    spawn: [f64; 3],
) -> TickCtx<'a> {
    TickCtx {
        sea_level: 63,
        world,
        entities: &[],
        next_entity: next,
        spawn,
        spawn_angle: [0.0; 2],
        spawn_dimension: "minecraft:overworld",
        difficulty: 2,
        difficulty_locked: false,
        clock_rate: 1.0,
        tick_rate: 20.0,
        tick_frozen: false,
        tick_steps: Default::default(),
        collision: None,
        border,
        streaming: None,
    }
}

/// A guest 0.5 blocks past x = P/2 is moved by -P: one `Wrap` (dx -P) is its whole news, its
/// position and the chunks it holds move by -P with the world's columns, no chunk is sent or
/// forgotten for it then or in the next ticks, a far column stays, the teleport is awaited,
/// and the teleport sent again after 20 ticks is a `PlayerPosition` at the new place, never a
/// second `Wrap`.
#[test]
fn world_wrap_cross_moves_a_guest_past_the_seam_with_one_wrap_and_nothing_sent_again() {
    let half = (P / 2) as i32;
    let seam_chunk = half >> 4;
    let (mut hub, rx) = hub_with_a_guest();
    let view = hub.guests[0].view_distance;
    let r = view + 3;
    let far = (seam_chunk, 200);
    let mut world = world_around(seam_chunk - 1, r, far);
    let border = crate::worldborder::WorldBorder::default();
    let mut next = 100;
    let start = [f64::from(half) - 8.0, 65.0, 8.5];
    {
        let mut c = ctx(&mut world, &mut next, &border, start);
        hub.guests.update(0, |g| g.position = start);
        hub.place_new_player(1, &mut c);
        for _ in 0..60 {
            hub.ticks += 1;
            hub.update_chunks(&c);
            hub.guests.update(0, |g| g.unacknowledged = 0);
        }
    }
    let sent: Vec<_> = seen(&rx);
    assert!(
        sent.iter().filter(|s| matches!(s, Seen::Chunk(..))).count() > 20,
        "the view was sent"
    );
    let before = hub.guests[0].sent_chunks.clone();
    assert!(!before.contains(&far), "the far column is not held");

    // The guest crosses x = P/2.
    let crossed = f64::from(half) + 0.5;
    hub.guests.update(0, |g| {
        g.previous_position = g.position;
        g.position[0] = crossed;
    });
    let dx = horizon_client_world_wrap_dx(crossed);
    assert_eq!(i64::from(dx), -P);
    // The game's part: the columns near the guest move (Game::shift_held_columns).
    let (cx, cz, reach) = hub.wrap_reach(0, 2);
    let near = |(x, z): (i32, i32)| (x - cx).abs() <= reach && (z - cz).abs() <= reach;
    let moved: crate::fast_hash::FxHashSet<(i32, i32)> =
        world.shift_columns(dx >> 4, &near).into_iter().collect();
    assert!(
        before.iter().all(|key| moved.contains(key)),
        "every held column moved"
    );
    assert!(world.chunks.contains_key(&far), "the far column stays");
    let id = hub.wrap_guest(0, dx, &moved, &[]);

    let g = &hub.guests[0];
    assert_eq!(g.position[0], crossed - P as f64);
    assert_eq!(g.previous_position[0], f64::from(half) - 8.0 - P as f64);
    assert_eq!(g.awaiting_teleport, Some((id, g.position)));
    let shifted: crate::fast_hash::FxHashSet<(i32, i32)> =
        before.iter().map(|&(x, z)| (x + (dx >> 4), z)).collect();
    assert_eq!(
        g.sent_chunks, shifted,
        "the held chunks are where they moved to"
    );
    assert_eq!(
        seen(&rx),
        vec![Seen::Wrap {
            dx,
            teleport_id: id
        }],
        "one wrap, nothing else"
    );

    // The next ticks send nothing for the move: the view is where the guest is.
    let c = ctx(&mut world, &mut next, &border, start);
    let mut later = Vec::new();
    for _ in 0..10 {
        hub.ticks += 1;
        hub.update_chunks(&c);
        hub.guests.update(0, |g| g.unacknowledged = 0);
        later.extend(seen(&rx));
    }
    assert!(
        !later.iter().any(|s| matches!(s, Seen::Wrap { .. })),
        "no second wrap: {later:?}"
    );
    // Crossing x = P/2 is also a step of one chunk east (chunk P/32 - 1 to -P/32), so the view's west
    // edge may drop out as on any step: a column forgotten is one held that the step took farther away,
    // never one the wrap itself lost.
    let old_centre = ((start[0].floor() as i32 >> 4) + (dx >> 4), 0);
    let new_centre = (((crossed - P as f64).floor() as i32) >> 4, 0);
    assert_eq!(new_centre.0, old_centre.0 + 1);
    let d2 = |(x, z): (i32, i32), (cx, cz): (i32, i32)| {
        i64::from(x - cx).pow(2) + i64::from(z - cz).pow(2)
    };
    for s in &later {
        if let Seen::Forget(x, z) = *s {
            assert!(
                shifted.contains(&(x, z)),
                "forgot a column not held: {x},{z}"
            );
            assert!(
                d2((x, z), new_centre) > d2((x, z), old_centre),
                "forgot a column the step did not take away: {x},{z}"
            );
        }
    }
    let resent: Vec<_> = later
        .iter()
        .filter_map(|s| match s {
            Seen::Chunk(x, z) => Some((*x, *z)),
            _ => None,
        })
        .filter(|key| shifted.contains(key))
        .collect();
    assert!(resent.is_empty(), "no held chunk sent again: {resent:?}");

    // A move while the wrap awaits its acceptance is ignored; after 20 ticks the teleport is
    // sent again as a PlayerPosition at the new place (the movement path's resend).
    hub.ticks += 21;
    let at = hub.guests[0].awaiting_teleport.unwrap().1;
    hub.resend_teleport(0, Some(at));
    let again = seen(&rx);
    assert_eq!(
        again,
        vec![Seen::Position {
            teleport: id + 1,
            x: crossed - P as f64
        }],
        "a PlayerPosition at the new place, not a second wrap"
    );
}

/// `crossing_dx` of the shared wrap module, as the game's detection calls it.
fn horizon_client_world_wrap_dx(x: f64) -> i32 {
    crate::world_wrap::crossing_dx(x, P).unwrap() as i32
}
