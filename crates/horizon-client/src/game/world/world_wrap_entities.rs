//! The world map's wrap (`world_wrap`), for entities: every entity whose column is picked goes
//! `dx` blocks along x with its last position, its interpolation targets and the positions its
//! state keeps.
//!
//! Which entities move: an entity moves when its chunk (the floor of its position, divided by
//! 16) is picked. A rider is not picked on its own: it moves when its vehicle does, and stays
//! when its vehicle stays (the vehicle relation wins), so a boat's riders, a minecart's, a
//! horse's and a chain of them are always together. What an entity names by place (a fence
//! knot its lead hangs on, a mob's home, bed, hive, the memories of its brain) is a block of
//! the world, so it moves with the world: when its column is picked, whether or not the entity
//! moves.
//!
//! Every store of entities in `Game` is gone through (the same ones `persist` saves): mobs,
//! dropped items, orbs, projectiles, falling blocks, primed TNT, boats, minecarts, armor
//! stands, paintings, item frames, cushions, fireworks, tridents, the dragon with its parts,
//! end crystals and dragon's breath, evoker fangs, ominous item spawners, lightning, fishing
//! hooks, lead knots, general rows, displays, interactions, the `others` of commands, the
//! objects kept off the level or removed with their vehicle (`persist`), and the compounds
//! remembered of entities (`persist`).
//!
//! Not reached: the opaque payload of a general row (the type's own bytes); the private goal
//! state of a running mob goal (see `mobs::wrap_shift`); the local player (the caller's);
//! `lent_mobs` (mobs a mod holds for the length of a call).
use super::Game;
use horizon_core::fast_hash::{FxHashMap, FxHashSet};
use horizon_core::geometry::Vec3;

/// The chunk a point is in.
fn column(at: Vec3) -> (i32, i32) {
    ((at.x.floor() as i32) >> 4, (at.z.floor() as i32) >> 4)
}

/// The chunk a point is in.
fn column_of(at: [f64; 3]) -> (i32, i32) {
    ((at[0].floor() as i32) >> 4, (at[2].floor() as i32) >> 4)
}

/// The chunk a block is in.
fn column_block(at: [i32; 3]) -> (i32, i32) {
    (at[0] >> 4, at[2] >> 4)
}

/// Where every entity is and what each rides, before anything moves.
#[derive(Default)]
struct Census {
    place: FxHashMap<u32, (i32, i32)>,
    mount: FxHashMap<u32, u32>,
}

impl Census {
    /// The ids whose root vehicle (or they themselves, when they ride nothing known) is in a
    /// picked column.
    fn moving(&self, pick: &dyn Fn((i32, i32)) -> bool) -> FxHashSet<u32> {
        let mut moving = FxHashSet::default();
        for (&id, &own) in &self.place {
            let (mut at, mut root) = (own, id);
            // A ring of mounts (never saved) ends at the guard.
            for _ in 0..64 {
                let Some(&vehicle) = self.mount.get(&root) else {
                    break;
                };
                let Some(&there) = self.place.get(&vehicle) else {
                    break;
                };
                (root, at) = (vehicle, there);
            }
            if pick(at) {
                moving.insert(id);
            }
        }
        moving
    }
}

impl Game<'_> {
    /// Moves every entity whose chunk `pick` picks (a rider with its vehicle), `dx` blocks
    /// along x, with what it keeps by place (see the module). Returns the ids moved, each once.
    pub(in crate::game) fn shift_entities_of(
        &mut self,
        dx: i32,
        pick: &dyn Fn((i32, i32)) -> bool,
    ) -> Vec<u32> {
        let mut census = Census::default();
        self.census_entities(&mut census);
        let moving = census.moving(pick);
        let places = |block: [i32; 3]| pick(column_block(block));
        let fdx = f64::from(dx);
        let mut moved: Vec<u32> = Vec::new();
        {
            let moving = &moving;
            let moved = &mut moved;
            macro_rules! go {
                ($list:expr, |$e:ident| $shift:expr) => {
                    $list.for_each_mut(|$e| {
                        if moving.contains(&$e.id) {
                            $shift;
                            moved.push($e.id);
                        }
                    })
                };
            }
            self.mobs.for_each_mut(|m| {
                if moving.contains(&m.id) {
                    m.shift_x(dx, &places);
                    moved.push(m.id);
                } else {
                    m.shift_places_x(dx, &places);
                }
            });
            go!(self.dropped, |e| {
                e.position.x += fdx;
                e.previous.x += fdx;
            });
            go!(self.orbs, |e| {
                e.position.x += fdx;
                e.previous.x += fdx;
            });
            go!(self.falling, |e| {
                e.position.x += fdx;
                e.previous.x += fdx;
                e.start_pos.x += dx;
            });
            go!(self.paintings, |e| e.pos[0] += dx);
            go!(self.item_frames, |e| e.pos[0] += dx);
            go!(self.cushions, |e| {
                e.position.x += fdx;
                e.pos[0] += dx;
            });
            go!(self.armor_stands, |e| {
                e.position.x += fdx;
                e.previous.x += fdx;
                if let Some(block) = &mut e.support.supporting_block {
                    block.x += dx;
                }
                if let Some(block) = &mut e.enchantment_block {
                    block.x += dx;
                }
                // The rest key holds the position the stand last settled at.
                e.rest = None;
            });
            go!(self.others, |e| e.position.x += fdx);
            go!(self.tnts, |e| {
                e.position.x += fdx;
                e.previous.x += fdx;
            });
            go!(self.rockets, |e| {
                e.position.x += fdx;
                e.previous.x += fdx;
            });
            go!(self.tridents, |e| {
                e.position.x += fdx;
                e.previous.x += fdx;
            });
            go!(self.creatures.projectiles, |e| e.shift_x(dx));
            go!(self.boats, |e| {
                e.position.x += fdx;
                e.previous.x += fdx;
            });
            go!(self.carts, |e| {
                e.position.x += fdx;
                e.previous.x += fdx;
                for step in &mut e.lerp_steps {
                    step.position[0] += fdx;
                }
                if let Some(at) = &mut e.fire_move_at {
                    at.x += fdx;
                }
                // The boxes around the cart, taken for its tick: taken again.
                e.near_carts = None;
            });
            go!(self.crystals, |e| {
                e.position.x += fdx;
                if let Some(beam) = &mut e.beam {
                    beam[0] += dx;
                }
            });
            go!(self.breath_clouds, |e| e.at[0] += fdx);
            go!(self.fangs.list, |e| e.pos[0] += fdx);
            go!(self.ominous_spawners, |e| {
                e.position[0] += fdx;
                if let Some(raw) = &mut e.raw {
                    super::persist::shift_saved_pos(raw, dx);
                }
            });
            go!(self.resident_entities.general.rows, |e| {
                e.position.x += fdx;
                e.previous.x += fdx;
            });
            go!(self.resident_entities.knots, |e| e.fence[0] += dx);
            for bolt in &mut self.bolts {
                if moving.contains(&bolt.id) {
                    bolt.at[0] += fdx;
                    moved.push(bolt.id);
                }
            }
            if let Some(dragon) = self.dragon.as_mut()
                && moving.contains(&dragon.id)
            {
                dragon.shift_x(dx);
                moved.push(dragon.id);
            }
            if let Some(hook) = self.hook.as_mut()
                && moving.contains(&hook.id())
            {
                hook.shift_x(dx);
                moved.push(hook.id());
            }
            for hook in &mut self.remote_hooks {
                if moving.contains(&hook.id()) {
                    hook.shift_x(dx);
                    moved.push(hook.id());
                }
            }
            for (key, display) in &mut self.text_displays {
                if moving.contains(&(*key as u32)) {
                    display.shift_x(dx);
                    moved.push(*key as u32);
                }
            }
            for (key, interaction) in &mut self.interactions {
                if moving.contains(&(*key as u32)) {
                    interaction.position.x += fdx;
                    moved.push(*key as u32);
                }
            }
            // The leads' state of this tick, rebuilt by the mob tick that reads it.
            for (id, state) in &mut self.leash_boats {
                if moving.contains(id) {
                    horizon_client::mobs::wrap_shift::shift_holder_state(state, dx);
                }
            }
            // A knot a boat's lead hangs on is a block of the world.
            let places = &places;
            self.boats.for_each_mut(|boat| {
                if let Some(horizon_client::mobs::leash::Holder::Knot(fence)) = &mut boat.leash
                    && places(*fence)
                {
                    fence[0] += dx;
                }
                if let Some(horizon_client::mobs::leash::Pending::Knot(fence)) =
                    &mut boat.leash_pending
                    && places(*fence)
                {
                    fence[0] += dx;
                }
            });
        }
        self.persist.shift_columns_x(dx, &moving, pick);
        let mut seen = FxHashSet::default();
        moved.retain(|id| seen.insert(*id));
        moved
    }

    /// Where every entity is, and what it rides, before anything moves.
    fn census_entities(&self, census: &mut Census) {
        let mut at = |id: u32, place: (i32, i32)| {
            census.place.insert(id, place);
        };
        for e in self.mobs.iter() {
            at(e.id, column(e.position));
        }
        for e in self.dropped.iter() {
            at(e.id, column(e.position));
        }
        for e in self.orbs.iter() {
            at(e.id, column(e.position));
        }
        for e in self.falling.iter() {
            at(e.id, column(e.position));
        }
        for e in self.paintings.iter() {
            at(e.id, column_block(e.pos));
        }
        for e in self.item_frames.iter() {
            at(e.id, column_block(e.pos));
        }
        for e in self.cushions.iter() {
            at(e.id, column(e.position));
        }
        for e in self.armor_stands.iter() {
            at(e.id, column(e.position));
        }
        for e in self.others.iter() {
            at(e.id, column(e.position));
        }
        for e in self.tnts.iter() {
            at(e.id, column(e.position));
        }
        for e in self.rockets.iter() {
            at(e.id, column(e.position));
        }
        for e in self.tridents.iter() {
            at(e.id, column(e.position));
        }
        for e in self.creatures.projectiles.iter() {
            at(e.id, column(e.position));
        }
        for e in self.boats.iter() {
            at(e.id, column(e.position));
        }
        for e in self.carts.iter() {
            at(e.id, column(e.position));
        }
        for e in self.crystals.iter() {
            at(e.id, column(e.position));
        }
        for e in self.breath_clouds.iter() {
            at(e.id, column_of(e.at));
        }
        for e in self.fangs.list.iter() {
            at(e.id, column_of(e.pos));
        }
        for e in self.ominous_spawners.iter() {
            at(e.id, column_of(e.position));
        }
        for e in self.resident_entities.general.rows.iter() {
            at(e.id, column(e.position));
        }
        for e in self.resident_entities.knots.iter() {
            at(e.id, column_block(e.fence));
        }
        for e in &self.bolts {
            at(e.id, column_of(e.at));
        }
        if let Some(e) = self.dragon.as_ref() {
            at(e.id, column(e.position));
        }
        if let Some(e) = self.hook.as_ref() {
            at(e.id(), column(e.position));
        }
        for e in &self.remote_hooks {
            at(e.id(), column(e.position));
        }
        for (key, e) in &self.text_displays {
            let p = e.position();
            at(*key as u32, column_of([p.x, p.y, p.z]));
        }
        for (key, e) in &self.interactions {
            at(*key as u32, column(e.position));
        }
        let mut ride = |rider: u32, vehicle: Option<u32>| {
            if let Some(vehicle) = vehicle {
                census.mount.insert(rider, vehicle);
            }
        };
        for e in self.mobs.iter() {
            ride(e.id, e.extra.mount);
        }
        for e in self.resident_entities.general.rows.iter() {
            ride(e.id, e.mount);
        }
        for e in self.armor_stands.iter() {
            ride(e.id, e.vehicle);
        }
        for (key, e) in &self.text_displays {
            ride(*key as u32, e.vehicle);
        }
        for (key, e) in &self.interactions {
            ride(*key as u32, e.vehicle);
        }
    }
}
