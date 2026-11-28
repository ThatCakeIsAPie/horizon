//! A world-map level's east-west wrap in its storage (branch `earth/worldmap`, `world_wrap`): a
//! cube or column at chunk x outside the canonical strip `[-period / 32, period / 32)` is the
//! same stored data as its canonical copy. `CubicLevel` reads, writes and generates it there and
//! relabels what it reads or writes by the whole periods between the two copies: the record's
//! column position, its block entities' and ticks' positions, and its entities' positions (with
//! the block positions an entity's save keeps, listed below). Block positions kept inside a
//! block entity's own data (a beehive's flower, an end gateway's exit) are not relabelled: they
//! point at the other copy, a whole lap away.
//!
//! Generation of a non-canonical cube is the canonical cube's (the generator is asked at the
//! canonical position), so terrain, ores and features seeded by position are the same on both
//! copies. A feature or structure spanning the seam line is cut there (each side is made from
//! its own canonical position): Earth levels place none of vanilla's.
use horizon_core::nbt::{NamedTag, Tag};
use horizon_core::position::SectionPos;

/// The list of a cube record's entities (`cubic.rs` `ENTITIES_KEY`).
const ENTITIES_KEY: &str = "horizon:entities";

/// Block positions an entity's save keeps as `[I; x, y, z]`.
const INT_ARRAY_POSITIONS: &[&str] = &[
    "block_pos",
    "sleeping_pos",
    "hive_pos",
    "flower_pos",
    "leash",
    "home_pos",
    "anchor_pos",
    "bound_pos",
    "beam_target",
    "patrol_target",
    "wander_target",
];

/// Block x an entity's save keeps as one int (older names).
const INT_X_POSITIONS: &[&str] = &[
    "TileX",
    "HomePosX",
    "TravelPosX",
    "TreasurePosX",
    "BoundX",
    "SleepingX",
];

/// Block positions an entity's save keeps as `{X, Y, Z}`.
const XYZ_POSITIONS: &[&str] = &[
    "leash",
    "Leash",
    "BeamTarget",
    "PatrolTarget",
    "WanderTarget",
];

/// The wrap of a level of `period_chunks` chunks for cube `pos`: its canonical copy and the
/// blocks from that copy to `pos` (a multiple of the period), or `None` when `pos` is
/// canonical.
pub(crate) fn canonical(pos: SectionPos, period_chunks: i32) -> Option<(SectionPos, i32)> {
    let x = crate::world_wrap::canonical_chunk_x(pos.x, period_chunks);
    (x != pos.x).then(|| (SectionPos::new(x, pos.y, pos.z), (pos.x - x) * 16))
}

/// Adds `dx` to an int tag.
fn add_int(tag: &mut Tag, dx: i32) {
    match tag {
        Tag::Int(v) => *v = v.wrapping_add(dx),
        Tag::Long(v) => *v = v.wrapping_add(i64::from(dx)),
        _ => {}
    }
}

/// Moves a cube record (a one-section vanilla chunk record with its entities) `dx` blocks
/// along x: its column (`xPos`), block entities, block and fluid ticks and entities.
pub(crate) fn relabel_record(root: &mut NamedTag, dx: i32) {
    if dx == 0 {
        return;
    }
    let Tag::Compound(_) = &root.tag else {
        return;
    };
    if let Some(x) = root.tag.get_mut("xPos") {
        add_int(x, dx >> 4);
    }
    for key in ["block_entities", "block_ticks", "fluid_ticks"] {
        if let Some(Tag::List(list)) = root.tag.get_mut(key) {
            for item in list {
                relabel_block_entity(item, dx);
            }
        }
    }
    if let Some(Tag::List(list)) = root.tag.get_mut(ENTITIES_KEY) {
        for entity in list {
            relabel_entity(entity, dx);
        }
    }
}

/// Moves a saved block entity (or a saved tick: both keep `x`) `dx` blocks along x.
pub(crate) fn relabel_block_entity(tag: &mut Tag, dx: i32) {
    if let Some(x) = tag.get_mut("x") {
        add_int(x, dx);
    }
}

/// Moves a saved entity `dx` blocks along x: its `Pos`, the block positions its save keeps
/// (`INT_ARRAY_POSITIONS`, `INT_X_POSITIONS`, `XYZ_POSITIONS`, its brain's remembered
/// positions) and its passengers.
pub(crate) fn relabel_entity(tag: &mut Tag, dx: i32) {
    if dx == 0 {
        return;
    }
    if let Some(Tag::List(pos)) = tag.get_mut("Pos")
        && let Some(x) = pos.first_mut()
    {
        match x {
            Tag::Double(bits) => *bits = (f64::from_bits(*bits) + f64::from(dx)).to_bits(),
            Tag::Float(bits) => *bits = (f32::from_bits(*bits) + dx as f32).to_bits(),
            _ => {}
        }
    }
    for key in INT_ARRAY_POSITIONS {
        if let Some(Tag::IntArray(p)) = tag.get_mut(key)
            && p.len() == 3
        {
            p[0] = p[0].wrapping_add(dx);
        }
    }
    for key in INT_X_POSITIONS {
        if let Some(x) = tag.get_mut(key) {
            add_int(x, dx);
        }
    }
    for key in XYZ_POSITIONS {
        if let Some(x) = tag.get_mut(key).and_then(|t| t.get_mut("X")) {
            add_int(x, dx);
        }
    }
    // Brain memories of a place (`GlobalPos`: `{dimension, pos: [I; x, y, z]}`).
    if let Some(memories) = tag.get_mut("Brain").and_then(|b| b.get_mut("memories"))
        && let Tag::Compound(map) = memories
    {
        for memory in map.values_mut() {
            let value = match memory.get_mut("value") {
                Some(value) => value,
                None => continue,
            };
            if let Some(Tag::IntArray(p)) = value.get_mut("pos")
                && p.len() == 3
            {
                p[0] = p[0].wrapping_add(dx);
            }
        }
    }
    if let Some(Tag::List(riders)) = tag.get_mut("Passengers") {
        for rider in riders {
            relabel_entity(rider, dx);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entity(x: f64) -> Tag {
        Tag::compound([
            (
                "Pos",
                Tag::List(vec![
                    Tag::Double(x.to_bits()),
                    Tag::Double(70.0f64.to_bits()),
                    Tag::Double(5.0f64.to_bits()),
                ]),
            ),
            ("sleeping_pos", Tag::IntArray(vec![x as i32, 70, 5])),
            (
                "Passengers",
                Tag::List(vec![Tag::compound([(
                    "Pos",
                    Tag::List(vec![
                        Tag::Double(x.to_bits()),
                        Tag::Double(71.0f64.to_bits()),
                        Tag::Double(5.0f64.to_bits()),
                    ]),
                )])]),
            ),
        ])
    }

    fn pos_x(tag: &Tag) -> f64 {
        match tag.get("Pos") {
            Some(Tag::List(p)) => match p[0] {
                Tag::Double(bits) => f64::from_bits(bits),
                _ => f64::NAN,
            },
            _ => f64::NAN,
        }
    }

    #[test]
    fn a_non_canonical_cube_names_its_canonical_copy() {
        let pc = 2_506_752;
        assert_eq!(canonical(SectionPos::new(3, 4, 5), pc), None);
        assert_eq!(
            canonical(SectionPos::new(3 + pc, 4, 5), pc),
            Some((SectionPos::new(3, 4, 5), pc * 16))
        );
        assert_eq!(
            canonical(SectionPos::new(-pc / 2 - 1, 0, 0), pc),
            Some((SectionPos::new(pc / 2 - 1, 0, 0), -pc * 16))
        );
    }

    #[test]
    fn an_entity_moves_with_its_riders_and_kept_places() {
        let mut e = entity(100.5);
        relabel_entity(&mut e, 1600);
        assert_eq!(pos_x(&e), 1700.5);
        assert_eq!(
            e.get("sleeping_pos"),
            Some(&Tag::IntArray(vec![1700, 70, 5]))
        );
        let Some(Tag::List(riders)) = e.get("Passengers") else {
            panic!("riders kept");
        };
        assert_eq!(pos_x(&riders[0]), 1700.5);
    }

    #[test]
    fn a_record_moves_its_column_block_entities_ticks_and_entities() {
        let mut root = NamedTag {
            name: Default::default(),
            tag: Tag::compound([
                ("xPos", Tag::Int(2)),
                (
                    "block_entities",
                    Tag::List(vec![Tag::compound([
                        ("x", Tag::Int(33)),
                        ("y", Tag::Int(1)),
                    ])]),
                ),
                (
                    "block_ticks",
                    Tag::List(vec![Tag::compound([("x", Tag::Int(40))])]),
                ),
                (ENTITIES_KEY, Tag::List(vec![entity(35.0)])),
            ]),
        };
        relabel_record(&mut root, -32);
        assert_eq!(root.tag.get("xPos"), Some(&Tag::Int(0)));
        let first = |key: &str| match root.tag.get(key) {
            Some(Tag::List(l)) => l[0].clone(),
            _ => Tag::End,
        };
        assert_eq!(first("block_entities").get("x"), Some(&Tag::Int(1)));
        assert_eq!(first("block_ticks").get("x"), Some(&Tag::Int(8)));
        assert_eq!(pos_x(&first(ENTITIES_KEY)), 3.0);
    }
}
