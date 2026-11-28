//! The world map's wrap (`world_wrap`): a mob moved `dx` blocks along x, with everything it
//! keeps by place.
//!
//! Two kinds of place are kept. What goes with the body (the mob's own position and last
//! position, the path it follows, where its navigation and its move and look controls point,
//! its section) moves with the mob. A place the mob only names (a home, a bed, a job site,
//! a hive, a fence knot, a raid's centre, a walk target) is a block of the world, so it moves
//! exactly when the world around it does: the caller's `places` says whether a block's column
//! moves. On a client everything moves; on a server a mob near the crossing player may name a
//! block in a column that stays, and that block is where it was.
//!
//! Not reached: the private state of running goals (a stroll's destination, a flee point):
//! chosen again when the goal next starts, and the goal ends by itself once its navigation
//! stops.
use super::{Mob, animal_brain, leash, path::Path, villager_brain, warden_brain};
use horizon_core::geometry::Vec3;

/// Whether the block at a place is in a column that moves.
pub type Places<'a> = &'a dyn Fn([i32; 3]) -> bool;

/// The block a point is in.
fn block_of(p: [f64; 3]) -> [i32; 3] {
    [
        p[0].floor() as i32,
        p[1].floor() as i32,
        p[2].floor() as i32,
    ]
}

fn block(p: &mut [i32; 3], dx: i32, places: Places) {
    if places(*p) {
        p[0] = p[0].wrapping_add(dx);
    }
}

fn point(p: &mut [f64; 3], dx: i32, places: Places) {
    if places(block_of(*p)) {
        p[0] += f64::from(dx);
    }
}

fn blocks(list: &mut [[i32; 3]], dx: i32, places: Places) {
    for p in list {
        block(p, dx, places);
    }
}

fn opt_block(p: &mut Option<[i32; 3]>, dx: i32, places: Places) {
    if let Some(p) = p {
        block(p, dx, places);
    }
}

/// The two kinds of memory slot, which hold a value apart from their time to live.
trait Held<T> {
    fn held(&mut self) -> Option<&mut T>;
}
impl<T> Held<T> for villager_brain::Slot<T> {
    fn held(&mut self) -> Option<&mut T> {
        self.get_mut()
    }
}
impl<T> Held<T> for animal_brain::Slot<T> {
    fn held(&mut self) -> Option<&mut T> {
        self.get_mut()
    }
}

fn slot_block(slot: &mut impl Held<[i32; 3]>, dx: i32, places: Places) {
    if let Some(p) = slot.held() {
        block(p, dx, places);
    }
}

fn slot_blocks(slot: &mut impl Held<Vec<[i32; 3]>>, dx: i32, places: Places) {
    if let Some(list) = slot.held() {
        blocks(list, dx, places);
    }
}

/// A path is the mob's own: it goes with it.
fn slot_path(slot: &mut impl Held<Path>, dx: i32) {
    if let Some(path) = slot.held() {
        path.shift_x(dx);
    }
}

fn slot_villager_tracker(
    slot: &mut villager_brain::Slot<villager_brain::Tracker>,
    dx: i32,
    places: Places,
) {
    if let Some(tracker) = slot.get_mut() {
        villager_tracker(tracker, dx, places);
    }
}

fn villager_tracker(tracker: &mut villager_brain::Tracker, dx: i32, places: Places) {
    match tracker {
        villager_brain::Tracker::Block(p) => block(p, dx, places),
        villager_brain::Tracker::Point(p) => point(p, dx, places),
        villager_brain::Tracker::Entity(..) => {}
    }
}

fn slot_villager_walk(
    slot: &mut villager_brain::Slot<villager_brain::WalkTarget>,
    dx: i32,
    places: Places,
) {
    if let Some(walk) = slot.get_mut() {
        villager_tracker(&mut walk.target, dx, places);
    }
}

fn animal_tracker(tracker: &mut animal_brain::Tracker, dx: i32, places: Places) {
    if let animal_brain::Tracker::Block(p) = tracker {
        block(p, dx, places);
    }
}

/// The memories of the villager brain, which the warden and the monster brains share the
/// slot, tracker and walk target types of.
fn villager_memories(mem: &mut villager_brain::Memories, dx: i32, places: Places) {
    slot_block(&mut mem.home, dx, places);
    slot_block(&mut mem.job_site, dx, places);
    slot_block(&mut mem.potential_job_site, dx, places);
    slot_block(&mut mem.meeting_point, dx, places);
    slot_block(&mut mem.nearest_bed, dx, places);
    slot_block(&mut mem.hiding_place, dx, places);
    slot_blocks(&mut mem.secondary_job_site, dx, places);
    slot_blocks(&mut mem.doors_to_close, dx, places);
    if let Some(p) = mem.nearest_wanted_item.get_mut() {
        point(p, dx, places);
    }
    slot_villager_walk(&mut mem.walk_target, dx, places);
    slot_villager_tracker(&mut mem.look_target, dx, places);
    slot_path(&mut mem.path, dx);
}

fn animal_memories(mem: &mut animal_brain::Memories, dx: i32, places: Places) {
    slot_block(&mut mem.sniffer_sniffing_target, dx, places);
    slot_blocks(&mut mem.visited_block_positions, dx, places);
    slot_blocks(&mut mem.unreachable_transport_block_positions, dx, places);
    slot_blocks(&mut mem.doors_to_close, dx, places);
    if let Some(walk) = mem.walk_target.get_mut() {
        animal_tracker(&mut walk.target, dx, places);
    }
    if let Some(tracker) = mem.look_target.get_mut() {
        animal_tracker(tracker, dx, places);
    }
    slot_path(&mut mem.path, dx);
}

fn warden_memories(mem: &mut warden_brain::Memories, dx: i32, places: Places) {
    slot_block(&mut mem.disturbance_location, dx, places);
    slot_villager_walk(&mut mem.walk_target, dx, places);
    slot_villager_tracker(&mut mem.look_target, dx, places);
    slot_path(&mut mem.path, dx);
}

fn monster_memories(mem: &mut super::monster_brain::Memories, dx: i32, places: Places) {
    slot_block(&mut mem.breeze_jump_target, dx, places);
    slot_villager_walk(&mut mem.walk_target, dx, places);
    slot_villager_tracker(&mut mem.look_target, dx, places);
    slot_path(&mut mem.path, dx);
}

/// Where the other end of a lead is: a point of the world, moved with it.
pub fn shift_holder_state(state: &mut leash::HolderState, dx: i32) {
    let fdx = f64::from(dx);
    state.position.x += fdx;
    state.center.x += fdx;
}

impl Mob {
    /// The world map's wrap: the mob and everything it keeps by place, `dx` blocks along x: the
    /// body (see [`Mob::shift_body_x`]) and the places it names (see [`Mob::shift_places_x`]).
    /// The riders are not followed here (the caller moves a rider with its vehicle).
    pub fn shift_x(&mut self, dx: i32, places: Places) {
        self.shift_body_x(dx);
        self.shift_places_x(dx, places);
    }

    /// The body, which goes with the mob: position, last position, section, supporting block,
    /// navigation, move and look controls, the seat in a vehicle's box, the aim and source of
    /// the last blow, and the point it looks at.
    pub fn shift_body_x(&mut self, dx: i32) {
        let fdx = f64::from(dx);
        self.position.x += fdx;
        self.previous.x += fdx;
        if let Some(supporting) = &mut self.supporting {
            supporting[0] = supporting[0].wrapping_add(dx);
        }
        self.ai.shift_x(dx);
        if let Some(aim) = &mut self.attacker_aim {
            aim.eye[0] += fdx;
            aim.feet[0] += fdx;
        }
        if let Some((damage, _)) = &mut self.last_damage
            && let Some(from) = &mut damage.from
        {
            from[0] += fdx;
        }
        let extra = &mut self.extra;
        extra.section[0] = extra.section[0].wrapping_add(dx >> 4);
        if let Some(point_to) = &mut extra.point {
            point_to[0] += fdx;
        }
        if let Some((_, _, vehicle)) = &mut extra.seat {
            *vehicle = vehicle.move_by(Vec3::new(fdx, 0.0, 0.0));
        }
        extra.goat.shift_x(dx);
        if let Some(panda) = &mut extra.panda
            && let Some(food) = &mut panda.food_at
        {
            point(food, dx, &|_| true);
        }
        if let Some(raider) = &mut extra.raider
            && let Some(banner) = &mut raider.banner_at
        {
            point(banner, dx, &|_| true);
        }
    }

    /// What the mob names by place, `dx` blocks along x when `places` says the block's column
    /// moves, whether or not the mob does: its home, bed, job site, hive, fence knot,
    /// the raid's centre, the memories of its brain.
    pub fn shift_places_x(&mut self, dx: i32, places: Places) {
        self.ai.shift_places_x(dx, places);
        let extra = &mut self.extra;
        opt_block(&mut extra.party_jukebox, dx, places);
        opt_block(&mut extra.home, dx, places);
        opt_block(&mut extra.opened_chest, dx, places);
        opt_block(&mut extra.repellent, dx, places);
        opt_block(&mut extra.bed, dx, places);
        opt_block(&mut extra.meeting, dx, places);
        blocks(&mut extra.positions, dx, places);
        if let Some(leash::Holder::Knot(fence)) = &mut extra.leash {
            block(fence, dx, places);
        }
        if let Some(leash::Pending::Knot(fence)) = &mut extra.leash_pending {
            block(fence, dx, places);
        }
        if let Some(warden) = &mut extra.warden {
            warden_memories(&mut warden.brain.mem, dx, places);
        }
        if let Some(allay) = &mut extra.allay {
            if let Some(noteblock) = &mut allay.noteblock {
                block(&mut noteblock.pos, dx, places);
            }
            opt_block(&mut allay.jukebox, dx, places);
        }
        if let Some(raider) = &mut extra.raider {
            opt_block(&mut raider.patrol_target, dx, places);
            block(&mut raider.raid_center, dx, places);
            if let Some(homes) = &mut raider.homes
                && homes.iter().any(|home| places(*home))
            {
                blocks(std::sync::Arc::make_mut(homes).as_mut_slice(), dx, places);
            }
        }
        if let Some(villager) = &mut extra.villager {
            opt_block(&mut villager.sleeping_pos, dx, places);
            if let Some(brain) = &mut villager.brain {
                villager_memories(&mut brain.mem, dx, places);
                brain.shift_beds(dx, places);
            }
        }
        if let Some(brain) = &mut extra.animal_brain {
            animal_memories(&mut brain.mem, dx, places);
        }
        if let Some(brain) = &mut extra.brain {
            monster_memories(&mut brain.mem, dx, places);
        }
        if let Some(bee) = &mut extra.bee {
            opt_block(&mut bee.flower, dx, places);
            opt_block(&mut bee.hive, dx, places);
            blocks(&mut bee.hive_blacklist, dx, places);
        }
        for (_, away) in &mut extra.piglin.retreats {
            if places(block_of([away.x, away.y, away.z])) {
                away.x += f64::from(dx);
            }
        }
        extra.frog.shift_x(dx, places);
    }
}
