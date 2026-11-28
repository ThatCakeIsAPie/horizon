//! The world map's wrap on a client (`Renderer::shift_columns`): what moving every resident
//! section `dcx` chunks along x does to the renderer's tables, without a GPU. A table keyed by
//! section or column is keyed by the moved key afterwards, with every value it held; a table
//! that holds absolute block positions has those moved by `dcx * 16` blocks. Nothing is
//! dropped, so the counts do not change.
use super::{SectionKey, block_light::SectionLights};
use crate::fast_hash::{FxHashMap, FxHashSet};
use std::sync::Arc;

/// Blocks in a chunk along x.
const CHUNK_BLOCKS: i32 = 16;

/// The section `key` stood at, moved `dcx` chunks along x.
pub(super) fn section((x, y, z): SectionKey, dcx: i32) -> SectionKey {
    (x + dcx, y, z)
}

/// The chunk column `(x, z)` moved `dcx` chunks along x.
pub(super) fn column((x, z): (i32, i32), dcx: i32) -> (i32, i32) {
    (x + dcx, z)
}

/// `dcx` chunks as blocks.
pub(super) fn blocks(dcx: i32) -> i32 {
    dcx * CHUNK_BLOCKS
}

/// A table by section, every key moved.
pub(super) fn rekey_sections<V>(table: &mut FxHashMap<SectionKey, V>, dcx: i32) {
    *table = std::mem::take(table)
        .into_iter()
        .map(|(key, value)| (section(key, dcx), value))
        .collect();
}

/// A table by chunk column, every key moved.
pub(super) fn rekey_columns<V>(table: &mut FxHashMap<(i32, i32), V>, dcx: i32) {
    *table = std::mem::take(table)
        .into_iter()
        .map(|(key, value)| (column(key, dcx), value))
        .collect();
}

/// A set of chunk columns, every one moved.
pub(super) fn rekey_column_set(set: &mut FxHashSet<(i32, i32)>, dcx: i32) {
    *set = std::mem::take(set)
        .into_iter()
        .map(|key| column(key, dcx))
        .collect();
}

/// A set of sections, every one moved.
pub(super) fn rekey_section_set(set: &mut FxHashSet<SectionKey>, dcx: i32) {
    *set = std::mem::take(set)
        .into_iter()
        .map(|key| section(key, dcx))
        .collect();
}

/// Sections with a time (`lod_leaving`), every one moved, in the order they were in.
pub(super) fn rekey_timed<T>(list: &mut [(SectionKey, T)], dcx: i32) {
    for (key, _) in list {
        *key = section(*key, dcx);
    }
}

/// Blocks listed by their absolute position and state, moved `dcx` chunks along x.
pub(super) fn shift_blocks(blocks_of: &[([i32; 3], u32)], dcx: i32) -> Vec<([i32; 3], u32)> {
    let dx = blocks(dcx);
    blocks_of
        .iter()
        .map(|&([x, y, z], state)| ([x + dx, y, z], state))
        .collect()
}

/// The block entities of each section (`Renderer::block_entities`): the sections move, and the
/// absolute positions listed in them with them.
pub(super) fn rekey_block_entities(
    table: &mut FxHashMap<SectionKey, Vec<([i32; 3], u32)>>,
    dcx: i32,
) {
    *table = std::mem::take(table)
        .into_iter()
        .map(|(key, listed)| (section(key, dcx), shift_blocks(&listed, dcx)))
        .collect();
}

/// The light sources of each section (`Renderer::light_blocks`), as the block entities.
pub(super) fn rekey_lights(table: &mut SectionLights, dcx: i32) {
    *table = std::mem::take(table)
        .into_iter()
        .map(|(key, listed)| {
            let moved: Arc<[([i32; 3], u32)]> = shift_blocks(&listed, dcx).into();
            (section(key, dcx), moved)
        })
        .collect();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    /// -40,108,032 blocks (a world map's period at 1 m a block) in chunks.
    const WRAP: i32 = -2_506_752;

    fn sample() -> FxHashMap<SectionKey, u32> {
        [
            ((156_672, 3, -7), 1),
            ((156_673, 0, -7), 2),
            ((-5, 31, 9), 3),
        ]
        .into_iter()
        .collect()
    }

    #[test]
    fn a_table_by_section_moves_every_key_along_x_and_keeps_its_values() {
        let mut table = sample();
        rekey_sections(&mut table, WRAP);
        assert_eq!(table.len(), 3);
        assert_eq!(table[&(156_672 + WRAP, 3, -7)], 1);
        assert_eq!(table[&(156_673 + WRAP, 0, -7)], 2);
        assert_eq!(table[&(-5 + WRAP, 31, 9)], 3);
        // The other way brings every one home.
        rekey_sections(&mut table, -WRAP);
        assert_eq!(table, sample());
    }

    #[test]
    fn columns_and_sets_move_along_x_only() {
        let mut columns: FxHashMap<(i32, i32), u8> =
            [((4, -9), 7), ((5, -9), 8)].into_iter().collect();
        rekey_columns(&mut columns, -10);
        assert_eq!(columns.len(), 2);
        assert_eq!(columns[&(-6, -9)], 7);
        assert_eq!(columns[&(-5, -9)], 8);

        let mut set: FxHashSet<(i32, i32)> = [(1, 2), (3, 4)].into_iter().collect();
        rekey_column_set(&mut set, 100);
        assert_eq!(set, [(101, 2), (103, 4)].into_iter().collect());

        let mut sections: FxHashSet<SectionKey> = [(1, 2, 3)].into_iter().collect();
        rekey_section_set(&mut sections, -1);
        assert_eq!(sections, [(0, 2, 3)].into_iter().collect());

        let now = Instant::now();
        let mut timed = vec![((1, 2, 3), now), ((9, 9, 9), now + Duration::from_secs(1))];
        rekey_timed(&mut timed, 5);
        assert_eq!(timed[0], ((6, 2, 3), now));
        assert_eq!(timed[1], ((14, 9, 9), now + Duration::from_secs(1)));
    }

    /// The positions a section lists are absolute blocks: a section moved 3 chunks lists its
    /// blocks 48 further, so `(key.0 * 16 .. +16)` still holds them.
    #[test]
    fn block_entities_and_lights_move_their_sections_and_their_absolute_positions() {
        let mut entities: FxHashMap<SectionKey, Vec<([i32; 3], u32)>> = FxHashMap::default();
        entities.insert((2, 4, 6), vec![([33, 70, 100], 5), ([47, -3, 96], 6)]);
        rekey_block_entities(&mut entities, 3);
        assert_eq!(
            entities[&(5, 4, 6)],
            vec![([81, 70, 100], 5), ([95, -3, 96], 6)]
        );
        for (key, listed) in &entities {
            for (at, _) in listed {
                assert_eq!(at[0] >> 4, key.0, "the block is inside its section");
                assert_eq!(at[2] >> 4, key.2);
            }
        }

        let mut lights = SectionLights::default();
        let listed: Arc<[([i32; 3], u32)]> = Arc::from([([-16, 5, 5], 9u32)]);
        lights.insert((-1, 0, 0), listed);
        rekey_lights(&mut lights, WRAP);
        assert_eq!(lights.len(), 1);
        assert_eq!(
            &*lights[&(-1 + WRAP, 0, 0)],
            &[([-16 + WRAP * 16, 5, 5], 9u32)]
        );
    }

    #[test]
    fn the_period_in_blocks_is_the_chunks_times_sixteen() {
        assert_eq!(blocks(WRAP), -40_108_032);
        assert_eq!(section((1, 2, 3), -4), (-3, 2, 3));
        assert_eq!(column((1, 3), -4), (-3, 3));
    }
}
