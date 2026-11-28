//! A window receiving `horizon:cubic_wrap` (the world map's east-west wrap): everything it holds moves
//! by the packet's `dx` in one call, nothing is dropped or asked for again, the far view's frame counts
//! the lap, and the server gets one `AcceptTeleportation` for the packet's id.
use super::tests::connect_menu_test;
use crate::game::native_entity_refs::tests::with_client_game;
use horizon_client::chunk::Chunk;
use horizon_core::geometry::Vec3;
use horizon_protocol::connection::ConnReader;
use horizon_protocol::cubic::{WRAP_CHANNEL, Wrap};
use horizon_protocol::packets::configuration::CustomPayload;
use horizon_protocol::packets::play::{self, Clientbound as C, Serverbound as S};
use std::sync::Arc;

/// The world map's east-west period at 1 m/block, in blocks.
const PERIOD: i32 = 40_108_032;
/// The same in chunks.
const PERIOD_CHUNKS: i32 = PERIOD / 16;

/// What the window sent since the last call, as play packets.
fn sent(reader: &mut ConnReader) -> Vec<S> {
    reader
        .set_read_timeout(Some(std::time::Duration::from_millis(200)))
        .unwrap();
    let mut packets = Vec::new();
    while let Ok((id, body)) = reader.recv() {
        packets.extend(S::decode(id, &body).ok());
    }
    packets
}

/// The wrap as the server sends it.
fn wrap_packet(wrap: Wrap) -> C {
    C::CustomPayload(CustomPayload {
        channel: WRAP_CHANNEL.into(),
        data: wrap.encode(),
    })
}

/// A player 16 blocks short of the east edge, in the overworld, with three columns around it, a pig
/// beside it, a dig in progress, a block prediction and the view centred where it stands.
#[test]
#[ignore = "daily"]
fn a_wrap_moves_everything_held_in_one_call_and_is_answered_once() {
    with_client_game(|game| {
        let (mut reader, _server) = connect_menu_test(game);
        game.handle_packet(C::Login(play::Login {
            player_id: 7,
            hardcore: false,
            levels: vec!["minecraft:overworld".into()],
            max_players: 20,
            chunk_radius: 8,
            simulation_distance: 8,
            reduced_debug_info: false,
            show_death_screen: true,
            limited_crafting: false,
            spawn: play::SpawnInfo {
                dimension_type: 0,
                dimension: "minecraft:overworld".into(),
                seed: 1,
                game_type: 0,
                previous_game_type: None,
                debug: false,
                flat: false,
                last_death: None,
                portal_cooldown: 0,
                sea_level: 63,
            },
            online_mode: false,
            enforces_secure_chat: false,
        }))
        .unwrap();
        game.handle_packet(C::PlayerPosition(play::PlayerPosition {
            teleport: 1,
            position: [20_054_000.5, 65.0, 8.5],
            delta: [0.0; 3],
            yaw: 0.0,
            pitch: 0.0,
            relatives: 0,
        }))
        .unwrap();
        // The columns the player stands in and beside: chunk x 1_253_375 is blocks 20_054_000 on.
        let columns = [(1_253_375, 0), (1_253_374, 0), (1_253_375, 1)];
        for (x, z) in columns {
            game.world
                .chunks
                .insert((x, z), Arc::new(Chunk::empty(x, z)));
        }
        let pig = game
            .remote
            .as_ref()
            .unwrap()
            .builtin
            .get("minecraft:entity_type")
            .unwrap()
            .id("minecraft:pig")
            .unwrap();
        game.handle_packet(C::AddEntity(play::AddEntity {
            id: 31,
            uuid: 9,
            kind: pig,
            position: [20_054_005.0, 64.0, 12.0],
            velocity: [0.0; 3],
            pitch: 0,
            yaw: 64,
            head_yaw: 64,
            data: 0,
        }))
        .unwrap();
        game.previous_position = Vec3::new(20_053_999.5, 65.0, 8.5);
        game.player.as_mut().unwrap().velocity = Vec3::new(0.25, 0.0, 0.0);
        game.mining = Some(crate::game::Mining {
            pos: [20_054_002, 64, 8],
            progress: 0.3,
            per_tick: 0.1,
            ticks: 3,
        });
        let r = game.remote.as_mut().unwrap();
        r.chunk_center = (1_253_375, 0);
        r.predictions.insert(
            [20_054_001, 64, 9],
            super::Prediction {
                sequence: 4,
                state: 1,
                player_pos: [20_054_000.5, 65.0, 8.5],
            },
        );
        sent(&mut reader);
        let held = game.world.chunks.len();

        game.handle_packet(wrap_packet(Wrap {
            dx: -PERIOD,
            teleport_id: 9,
        }))
        .unwrap();

        // Every column moved a period of chunks west, none dropped, the chunks name their new place.
        assert_eq!(game.world.chunks.len(), held);
        for (x, z) in columns {
            let moved = (x - PERIOD_CHUNKS, z);
            let chunk = game.world.chunks.get(&moved).expect("column moved");
            assert_eq!((chunk.x, chunk.z), moved);
            assert!(!game.world.chunks.contains_key(&(x, z)), "left behind");
        }
        // The entity, the player and everything that remembers where it was.
        let pig = game.entity(31).unwrap();
        assert_eq!(pig.position(game), Some([-20_054_027.0, 64.0, 12.0]));
        assert_eq!(
            game.remote.as_ref().unwrap().entities[&31].position,
            [-20_054_027.0, 64.0, 12.0]
        );
        let player = game.player.as_ref().unwrap();
        assert_eq!(player.position, Vec3::new(-20_054_031.5, 65.0, 8.5));
        assert_eq!(player.velocity, Vec3::new(0.25, 0.0, 0.0));
        assert_eq!(game.previous_position, Vec3::new(-20_054_032.5, 65.0, 8.5));
        assert_eq!(game.mining.as_ref().unwrap().pos, [-20_054_030, 64, 8]);
        let r = game.remote.as_ref().unwrap();
        assert_eq!(r.chunk_center, (-1_253_377, 0));
        let prediction = r.predictions[&[-20_054_031, 64, 9]];
        assert_eq!(prediction.player_pos, [-20_054_031.5, 65.0, 8.5]);
        assert_eq!(r.predictions.len(), 1);
        // The far view's frame counts the lap: everything moved -P, so the far view adds +P.
        assert_eq!(game.far_frame.x, i64::from(PERIOD));

        // One answer for the packet's id, from where the player now is, and nothing else: no chunk
        // asked for again, no position jump reported.
        let answers = sent(&mut reader);
        assert_eq!(answers.len(), 1, "{answers:?}");
        assert!(matches!(
            &answers[0],
            S::AcceptTeleportation(a)
                if a.id == 9 && [a.x, a.y, a.z] == [-20_054_031.5, 65.0, 8.5]
        ));

        // A wrap back, the other way: everything is where it was and the far frame is back at 0.
        game.handle_packet(wrap_packet(Wrap {
            dx: PERIOD,
            teleport_id: 10,
        }))
        .unwrap();
        for (x, z) in columns {
            assert!(game.world.chunks.contains_key(&(x, z)));
        }
        assert_eq!(
            game.player.as_ref().unwrap().position,
            Vec3::new(20_054_000.5, 65.0, 8.5)
        );
        assert_eq!(game.far_frame.x, 0);
        let answers = sent(&mut reader);
        assert!(matches!(answers.as_slice(), [S::AcceptTeleportation(a)] if a.id == 10));
    });
}
