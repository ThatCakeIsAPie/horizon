//! `Game::shift_held_columns` (the world map's wrap, `world_wrap`): the picked columns move
//! with the entities in them; a column whose destination is loaded and stays keeps its
//! entities; a far column is untouched.

use super::Game;
use super::boats::Boat;
use super::game_tests::tests::server_game;
use horizon_client::chunk::Chunk;
use horizon_client::entities::ItemEntity;
use horizon_client::items::ItemStack;
use horizon_client::mobs::Mob;
use horizon_core::geometry::Vec3;
use std::sync::Arc;

fn load(game: &mut Game<'_>, key: (i32, i32)) {
    let mut chunk = Chunk::empty(key.0, key.1);
    chunk.lit = true;
    game.world.chunks.insert(key, Arc::new(chunk));
}

fn zombie(game: &Game<'_>, id: u32, at: Vec3) -> Mob {
    let kind = game
        .res
        .mob_types()
        .get("minecraft:zombie")
        .unwrap()
        .clone();
    Mob::new(id, kind, at, 0.0)
}

/// Columns x -2..=2, z -1..=1 move 4 chunks east (onto each other: the move is simultaneous)
/// with a zombie, an item and a boat in them, their last positions too; column (10, 0), whose
/// destination (14, 0) is loaded and not moving, stays with its zombie; a far zombie stays.
#[test]
fn world_wrap_held_moves_the_picked_columns_with_their_entities() {
    let mut resources = None;
    let mut game = server_game(&mut resources);
    for x in -2..=2 {
        for z in -1..=1 {
            load(&mut game, (x, z));
        }
    }
    for key in [(10, 0), (14, 0), (50, 0)] {
        load(&mut game, key);
    }
    let near = zombie(&game, 1, Vec3::new(8.5, 65.0, 8.5));
    game.mobs.push(near);
    let mut item = ItemEntity::new(
        2,
        ItemStack::new("minecraft:stone", 1),
        Vec3::new(24.5, 65.0, 8.5),
        Vec3::ZERO,
        0.0,
    );
    item.previous = Vec3::new(23.5, 65.0, 8.5);
    game.dropped.push(item);
    game.boats
        .push(Boat::new(3, "oak".into(), Vec3::new(-8.5, 63.0, -8.5), 0.0));
    let kept = zombie(&game, 4, Vec3::new(168.5, 65.0, 8.5));
    game.mobs.push(kept);
    let far = zombie(&game, 5, Vec3::new(808.5, 65.0, 8.5));
    game.mobs.push(far);

    let dx = 64;
    let picked =
        |(x, z): (i32, i32)| ((-2..=2).contains(&x) && (-1..=1).contains(&z)) || (x, z) == (10, 0);
    let shifted = game.shift_held_columns(dx, &picked, false);

    let mut columns = shifted.columns.clone();
    columns.sort_unstable();
    let mut expected: Vec<(i32, i32)> = (-2..=2)
        .flat_map(|x| (-1..=1).map(move |z| (x, z)))
        .collect();
    expected.sort_unstable();
    assert_eq!(
        columns, expected,
        "the picked columns but the one that collides"
    );
    for x in 2..=6 {
        for z in -1..=1 {
            assert!(
                game.world.chunks.contains_key(&(x, z)),
                "({x}, {z}) is loaded"
            );
        }
    }
    assert!(
        !game.world.chunks.contains_key(&(-2, 0)),
        "the westmost moved away"
    );
    assert!(
        game.world.chunks.contains_key(&(10, 0)),
        "the colliding column stays"
    );
    assert!(
        game.world.chunks.contains_key(&(50, 0)),
        "the far column stays"
    );

    let mut ids = shifted.entities.clone();
    ids.sort_unstable();
    assert_eq!(ids, vec![1, 2, 3]);
    let mob = |id: u32| game.mobs.iter().find(|m| m.id == id).unwrap().position;
    assert_eq!(mob(1), Vec3::new(72.5, 65.0, 8.5));
    assert_eq!(mob(4), Vec3::new(168.5, 65.0, 8.5), "its column stayed");
    assert_eq!(mob(5), Vec3::new(808.5, 65.0, 8.5), "far");
    let item = game.dropped.iter().find(|e| e.id == 2).unwrap();
    assert_eq!(item.position, Vec3::new(88.5, 65.0, 8.5));
    assert_eq!(item.previous, Vec3::new(87.5, 65.0, 8.5));
    let boat = game.boats.iter().find(|e| e.id == 3).unwrap();
    assert_eq!(boat.position, Vec3::new(55.5, 63.0, -8.5));
}

/// A guest of a wrapping level 0.5 blocks past x = P/2 (the period injected: an Earth level is
/// too heavy for a test) is moved by -P in one tick with the columns and entities around it:
/// its position, the zombie beside it and the columns near it move, a far column and its
/// zombie stay, the guest awaits the wrap's teleport, and its client is sent one `Wrap`.
#[test]
fn world_wrap_held_crossing_guest_moves_with_what_is_around_it() {
    use horizon_client::lan::{Joined, NetConfig, PlayerSender, guest::Guest, hub::HubConfig};
    use horizon_protocol::packets::configuration::ClientInformation;
    const P: i64 = 40_108_032;
    let half = (P / 2) as i32;
    let seam = half >> 4;
    let mut resources = None;
    let mut game = server_game(&mut resources);
    for x in seam - 4..=seam + 3 {
        for z in -3..=3 {
            load(&mut game, (x, z));
        }
    }
    load(&mut game, (seam, 100));
    let beside = zombie(&game, 1, Vec3::new(f64::from(half) - 8.5, 65.0, 8.5));
    game.mobs.push(beside);
    let far = zombie(&game, 2, Vec3::new(f64::from(half) + 8.5, 65.0, 1608.5));
    game.mobs.push(far);
    game.next_entity = 10;
    let net = NetConfig {
        announce: false,
        ..NetConfig::lan(0, "world-wrap-test".into(), 2)
    };
    let settings = super::lan::LanSettings {
        port: 0,
        guest_commands: true,
        force_game_mode: false,
    };
    let hub = HubConfig {
        default_game_mode: 0,
        guest_commands: true,
        force_game_mode: false,
        hardcore: false,
        view_distance: 2,
        simulation_distance: 2,
        dimension: "minecraft:overworld".into(),
        allow_flight: false,
        seed: 0,
        max_players: 2,
        integrated: false,
        levels: Default::default(),
        level_seeds: Default::default(),
    };
    game.lan_host(settings, net, hub).unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let joined = Joined {
        conn: 2,
        uuid: 2,
        name: "WrapGuest".into(),
        properties: Vec::new(),
        info: ClientInformation::new(2),
        brand: "test".into(),
        sender: PlayerSender::new(tx, Arc::default()),
        latency: Arc::new(std::sync::atomic::AtomicI32::new(0)),
        address: "127.0.0.1:25565".parse().unwrap(),
        expected: false,
    };
    let crossed = [f64::from(half) + 0.5, 65.0, 8.5];
    let mut guest = Guest::new(joined, 11, crossed, 0);
    guest.placed = true;
    guest.loaded = true;
    game.lan.as_mut().unwrap().hub.guests.push(guest);

    super::lan_world_wrap::TEST_WRAP_PERIOD.with(|p| p.set(Some(P)));
    game.lan_world_wraps();

    let dcx = (-P / 16) as i32;
    let g = &game.lan.as_ref().unwrap().hub.guests[0];
    assert_eq!(g.position[0], crossed[0] - P as f64);
    let (id, at) = g.awaiting_teleport.expect("the wrap awaits its acceptance");
    assert_eq!(at, g.position);
    let mob = |id: u32| game.mobs.iter().find(|m| m.id == id).unwrap().position;
    assert_eq!(
        mob(1).x,
        f64::from(half) - 8.5 - P as f64,
        "the zombie beside moved"
    );
    assert_eq!(mob(2).x, f64::from(half) + 8.5, "the far zombie stayed");
    assert!(
        game.world.chunks.contains_key(&(seam + dcx, 0)),
        "the guest's column moved"
    );
    assert!(
        !game.world.chunks.contains_key(&(seam, 0)),
        "and is not also where it was"
    );
    assert!(
        game.world.chunks.contains_key(&(seam, 100)),
        "a far column stays"
    );

    let mut wraps = Vec::new();
    while let Ok(out) = rx.try_recv() {
        let bodies = match out {
            horizon_client::lan::Out::Packet(b) => vec![b],
            horizon_client::lan::Out::Packets(bs) => bs.to_vec(),
            _ => Vec::new(),
        };
        for body in bodies {
            let mut r = horizon_protocol::buf::Reader::new(&body);
            let packet_id = r.varint().unwrap();
            if let Ok(horizon_protocol::packets::play::Clientbound::CustomPayload(p)) =
                horizon_protocol::packets::play::Clientbound::decode(packet_id, r.rest())
                && p.channel == horizon_protocol::cubic::WRAP_CHANNEL
            {
                wraps.push(horizon_protocol::cubic::Wrap::decode(&p.data).unwrap());
            }
        }
    }
    assert_eq!(wraps.len(), 1, "one wrap");
    assert_eq!(i64::from(wraps[0].dx), -P);
    assert_eq!(wraps[0].teleport_id, id);
    // Awaiting, the guest is not moved again.
    game.lan_world_wraps();
    super::lan_world_wrap::TEST_WRAP_PERIOD.with(|p| p.set(None));
    let g = &game.lan.as_ref().unwrap().hub.guests[0];
    assert_eq!(g.position[0], crossed[0] - P as f64);
}
