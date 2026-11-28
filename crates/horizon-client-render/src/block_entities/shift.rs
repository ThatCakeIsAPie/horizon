//! The world map's wrap (`world_wrap`) for the block entity store: the block entities of some
//! columns move `dcx` chunks along x in place, with every index, slot and attachment holder.
use super::*;
use std::hash::BuildHasher;

/// Takes the entries of `map` whose position `goes` out and puts them back `dx` blocks along x,
/// `each` given the value on the way. All are taken out before any goes back, so sources and
/// destinations may overlap. Returns the new positions.
fn rekey_pos<V, S: BuildHasher>(
    map: &mut HashMap<Pos, V, S>,
    goes: &impl Fn(&Pos) -> bool,
    dx: i32,
    mut each: impl FnMut(&mut V),
) -> Vec<Pos> {
    let gone: Vec<Pos> = map.keys().filter(|p| goes(p)).copied().collect();
    let taken: Vec<(Pos, V)> = gone
        .into_iter()
        .filter_map(|p| map.remove(&p).map(|v| (p, v)))
        .collect();
    let mut placed = Vec::with_capacity(taken.len());
    for (p, mut v) in taken {
        each(&mut v);
        let at = (p.0 + dx, p.1, p.2);
        map.insert(at, v);
        placed.push(at);
    }
    placed
}

/// [`rekey_pos`] for a set of positions.
fn rekey_set<S: BuildHasher>(
    set: &mut std::collections::HashSet<Pos, S>,
    goes: &impl Fn(&Pos) -> bool,
    dx: i32,
) {
    let gone: Vec<Pos> = set.iter().filter(|p| goes(p)).copied().collect();
    for p in &gone {
        set.remove(p);
    }
    for p in gone {
        set.insert((p.0 + dx, p.1, p.2));
    }
}

/// A per-chunk index of positions: the chunks `moved` moves `dcx` over, their positions `dx`
/// blocks.
fn rekey_by_chunk(
    index: &mut FxHashMap<(i32, i32), FxHashSet<Pos>>,
    moved: &FxHashSet<(i32, i32)>,
    dcx: i32,
) {
    let taken: Vec<((i32, i32), FxHashSet<Pos>)> = moved
        .iter()
        .filter_map(|chunk| index.remove(chunk).map(|set| (*chunk, set)))
        .collect();
    for (chunk, set) in taken {
        let set = set
            .into_iter()
            .map(|(x, y, z)| (x + dcx * 16, y, z))
            .collect();
        index.insert((chunk.0 + dcx, chunk.1), set);
    }
}

impl BlockEntities {
    /// The block entities of the columns in `moved` (keys before the move) move `dcx` chunks
    /// along x, in place: each keeps its identity (generation), ticker slot, sleep, sign editor
    /// and listing, and what it remembers of world positions moves with it
    /// ([`BlockEntity::shift_x`]). Attachment maps are retired under their old holder and bound
    /// again under the new one, their values untouched. Moves within the set are simultaneous.
    /// Not moved: a block entity out for its tick (`out`, its lease names the old position: a
    /// wrap happens between ticks), and the attachment maps a transaction defers retiring
    /// (`retiring`) of moved positions, which are retired now instead.
    pub fn shift_columns(&mut self, dcx: i32, moved: &FxHashSet<(i32, i32)>) {
        if dcx == 0 || moved.is_empty() {
            return;
        }
        let dx = dcx * 16;
        let goes = |p: &Pos| moved.contains(&chunk_of(*p));
        // The old holders of the moved attachment maps leave the index.
        if let Some(observer) = &self.attachment_observer {
            for pos in self.attachments.keys().filter(|p| goes(p)) {
                if let Some(&generation) = self.generations.get(pos) {
                    observer.unload(BlockEntityIdentity {
                        position: [pos.0, pos.1, pos.2],
                        generation,
                    });
                }
            }
        }
        if let Some(retiring) = &mut self.retiring {
            let observer = self.attachment_observer.as_ref();
            retiring.retain(|(pos, generation, _)| {
                if !goes(pos) {
                    return true;
                }
                if let Some(observer) = observer {
                    observer.unload(BlockEntityIdentity {
                        position: [pos.0, pos.1, pos.2],
                        generation: *generation,
                    });
                }
                false
            });
        }
        let mut signs = false;
        rekey_pos(&mut self.map, &goes, dx, |entity| {
            signs |= matches!(entity, BlockEntity::Sign(_));
            entity.shift_x(dx);
        });
        rekey_pos(&mut self.generations, &goes, dx, |_| {});
        let attached = rekey_pos(&mut self.attachments, &goes, dx, |_| {});
        rekey_pos(&mut self.live, &goes, dx, |_| {});
        rekey_pos(&mut self.pending, &goes, dx, |_| {});
        rekey_pos(&mut self.client_snapshots, &goes, dx, |_| {});
        rekey_pos(&mut self.carried, &goes, dx, |carried| {
            carried.entity.shift_x(dx);
        });
        rekey_set(&mut self.replaced, &goes, dx);
        rekey_set(&mut self.asleep, &goes, dx);
        rekey_set(&mut self.sign_editors, &goes, dx);
        rekey_set(&mut self.boxes, &goes, dx);
        for set in &mut self.listed {
            rekey_set(set, &goes, dx);
        }
        rekey_by_chunk(&mut self.by_chunk, moved, dcx);
        rekey_by_chunk(&mut self.mods, moved, dcx);
        let mut slot = |(pos, _): &mut (Pos, u32)| {
            if goes(pos) {
                pos.0 += dx;
            }
        };
        if self.tickers.iter().any(|(pos, _)| goes(pos)) {
            Arc::make_mut(&mut self.tickers)
                .iter_mut()
                .for_each(&mut slot);
        }
        self.added.iter_mut().for_each(&mut slot);
        for (pos, _) in &mut self.on_load {
            if goes(pos) {
                pos.0 += dx;
            }
        }
        if let Some(broken) = &mut self.broken
            && goes(&broken.pos)
        {
            broken.pos.0 += dx;
        }
        // The moved maps are bound again under their new position, the same generation.
        if let Some(observer) = &self.attachment_observer {
            for pos in attached {
                if let Some(map) = self.attachments.get_mut(&pos) {
                    map.unbind_index();
                    if map.has_index_entries() {
                        let _ = observer.bind(identity(pos, &self.generations), map);
                    }
                }
            }
        }
        if signs {
            self.bump_sign_revision();
        }
    }
}
