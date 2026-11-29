//! Entity.collide collection order and step resolution over a collision world.
//! Travel, velocity, grounded flags and inside-block effects remain caller work.
use crate::{
    block_collision_scan::{
        BlockCollisionScan, BlockCollisionWorld, CollisionScanError, scan_cells,
    },
    collision_context::CollisionContext,
    entity_obstruction::EntityIdentity,
};
use horizon_core::geometry::{
    Aabb, Axis, ShapeOp, Vec3, VoxelShape, entity_collision_bounds, try_resolve_step_movement_into,
};
use std::cell::RefCell;

thread_local! {
    static MOVE_SHAPES: RefCell<Vec<VoxelShape>> = const { RefCell::new(Vec::new()) };
}

/// How far below the feet `Entity.getAvailableSpaceBelow` looks for ground.
const GROUND_RANGE: f64 = 1.0;

pub trait EntityMovementWorld {
    type Error;
    /// Return native-selected entity shapes in query order. Selection occurs
    /// once, even for zero movement, and the list is reused during stepping.
    fn entity_collisions(
        &mut self,
        entity: EntityIdentity,
        bounds: Aabb,
    ) -> Result<Vec<VoxelShape>, Self::Error>;
    /// Obtain the border, check isInsideCloseToBorder and fetch its shape only
    /// when applicable. Called before block iteration for each collision query.
    fn movement_border(
        &mut self,
        entity: EntityIdentity,
        bounds: Aabb,
    ) -> Result<Option<VoxelShape>, Self::Error>;
}

pub struct MovementRequest<'a> {
    pub entity: EntityIdentity,
    /// Captured context for this entity. Experimental minecart exclusions need
    /// their separate context layer; ordinary captured contexts are supported.
    pub context: CollisionContext<'a>,
    pub bounds: Aabb,
    pub movement: Vec3,
    pub max_step: f32,
    pub on_ground: bool,
    /// Per block scan, including skipped cursor cells.
    pub candidate_budget: usize,
}

/// The most cells one movement's sweep is scanned as a whole. Past it the movement resolves one
/// axis at a time ([`resolve_by_axis`]): a diagonal at extreme speed (the World Map's high-altitude
/// flight, 10^5 blocks a tick) sweeps billions of cells, which froze the game for seconds a tick
/// ("couldn't move") and then passed Java's int cursor domain and ended the game
/// (`CollisionScanError::TooLarge`, Lyle's crash at Y 6.2 million).
pub const WHOLE_SWEEP_CELLS: usize = 1 << 22;

/// The longest single-axis piece [`resolve_by_axis`] scans at once.
const AXIS_PIECE: f64 = 65_536.0;

pub fn resolve_world_movement<W, E>(
    world: &mut W,
    request: MovementRequest<'_>,
) -> Result<Vec3, CollisionScanError<E>>
where
    W: BlockCollisionWorld<Error = E> + EntityMovementWorld<Error = E>,
{
    let sweep = request
        .bounds
        .expand_towards(request.movement)
        .expand_towards(Vec3::new(0.0, f64::from(request.max_step.max(0.0)), 0.0));
    if request.movement.is_finite()
        && scan_cells(sweep).is_none_or(|cells| cells > WHOLE_SWEEP_CELLS)
    {
        return resolve_by_axis(world, request);
    }
    resolve_whole(world, request, None)
}

/// A movement too big to scan as one box, resolved in `Entity.collideWithShapes`'s own axis order
/// (Y, then the larger horizontal axis, then the other), each axis against the blocks its own
/// sweep crosses. Shapes.collide on an axis only meets shapes in that axis's sweep, all inside the
/// whole box, so a plain collision ends where vanilla's would; the step-up is tried per axis. An
/// axis longer than [`AXIS_PIECE`] goes piece by piece and stops at the first piece that hits.
fn resolve_by_axis<W, E>(
    world: &mut W,
    request: MovementRequest<'_>,
) -> Result<Vec3, CollisionScanError<E>>
where
    W: BlockCollisionWorld<Error = E> + EntityMovementWorld<Error = E>,
{
    let movement = request.movement;
    // The border is asked once, for the whole movement's sweep, as vanilla asks it: a piece's own
    // sweep is shorter than the move, so `isInsideCloseToBorder` (measured from where the entity
    // stands) would miss a border the whole move reaches, and a tick's 10^5-block flight passed it.
    let sweep = request
        .bounds
        .expand_towards(movement)
        .expand_towards(Vec3::new(0.0, f64::from(request.max_step.max(0.0)), 0.0));
    let border = world
        .movement_border(request.entity, sweep)
        .map_err(CollisionScanError::World)?;
    let mut bounds = request.bounds;
    let mut on_ground = request.on_ground;
    let mut done = Vec3::ZERO;
    for axis in Axis::step_order(movement) {
        let wanted = movement.component(axis);
        let mut left = wanted;
        while left != 0.0 {
            let piece = left.clamp(-AXIS_PIECE, AXIS_PIECE);
            let step = match axis {
                Axis::X => Vec3::new(piece, 0.0, 0.0),
                Axis::Y => Vec3::new(0.0, piece, 0.0),
                Axis::Z => Vec3::new(0.0, 0.0, piece),
            };
            let resolved = resolve_whole(
                world,
                MovementRequest {
                    entity: request.entity,
                    context: request.context,
                    bounds,
                    movement: step,
                    max_step: request.max_step,
                    on_ground,
                    candidate_budget: request.candidate_budget,
                },
                Some(border.as_ref()),
            )?;
            bounds = bounds.move_by(resolved);
            done = done.add_vector(resolved);
            if axis == Axis::Y && resolved.y != step.y && step.y < 0.0 {
                // Landed: the horizontal axes may step up, as vanilla's onGround || below.
                on_ground = true;
            }
            if resolved != step {
                break;
            }
            left -= piece;
        }
    }
    Ok(done)
}

/// `border`: `None` asks the world for the border of each query's own box (vanilla); `Some` is the
/// border decided for a whole movement split into pieces.
fn resolve_whole<W, E>(
    world: &mut W,
    request: MovementRequest<'_>,
    border: Option<Option<&VoxelShape>>,
) -> Result<Vec3, CollisionScanError<E>>
where
    W: BlockCollisionWorld<Error = E> + EntityMovementWorld<Error = E>,
{
    let entities = world
        .entity_collisions(
            request.entity,
            entity_collision_bounds(request.movement, request.bounds, request.max_step),
        )
        .map_err(CollisionScanError::World)?;
    if request.movement.length_squared() == 0.0 {
        return Ok(request.movement);
    }
    // Vanilla walks the whole box a movement expands to with no candidate
    // counter, so a movement big enough to pass the caller's budget is slow
    // there, never fatal (#6124: a legal movement_speed of 400 crossed more
    // than a million cells on a diagonal and aborted the game). The budget
    // only has to cover the cells both queries of a step can visit: the
    // sweep, and the step's own box raised by max_step.
    let sweep = request
        .bounds
        .expand_towards(request.movement)
        .expand_towards(Vec3::new(0.0, f64::from(request.max_step.max(0.0)), 0.0));
    let candidate_budget = scan_cells(sweep).map_or(request.candidate_budget, |cells| {
        cells.max(request.candidate_budget)
    });
    let mut shapes = MOVE_SHAPES.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
    let result = try_resolve_step_movement_into(
        request.movement,
        request.bounds,
        request.max_step,
        request.on_ground,
        &mut shapes,
        |bounds, shapes| {
            // A box's blocks are a few dozen shapes at most: reuse thread-local storage across ticks.
            let needed = entities.len() + 16;
            if shapes.capacity() < needed {
                shapes.reserve(needed - shapes.len());
            }
            shapes.extend_from_slice(&entities);
            match border {
                Some(decided) => shapes.extend(decided.cloned()),
                None => {
                    if let Some(border) = world
                        .movement_border(request.entity, bounds)
                        .map_err(CollisionScanError::World)?
                    {
                        shapes.push(border);
                    }
                }
            }
            for hit in
                BlockCollisionScan::new(world, request.context, bounds, false, candidate_budget)?
            {
                shapes.push(hit?.shape);
            }
            Ok(())
        },
    );
    shapes.clear();
    if shapes.capacity() <= 256 {
        MOVE_SHAPES.with(|cell| *cell.borrow_mut() = shapes);
    }
    result
}

/// Entity-bearing CollisionGetter.noCollision, with block/context selection
/// supplied by the caller (including an always-fluid context when requested).
/// Native short-circuits blocks, then entity selection, then border geometry.
pub struct CollisionCheckRequest<'a> {
    pub entity: EntityIdentity,
    pub context: CollisionContext<'a>,
    pub bounds: Aabb,
    pub candidate_budget: usize,
}
pub fn no_world_collision<W, E>(
    world: &mut W,
    request: CollisionCheckRequest<'_>,
) -> Result<bool, CollisionScanError<E>>
where
    W: BlockCollisionWorld<Error = E> + EntityMovementWorld<Error = E>,
{
    if BlockCollisionScan::any_collision(
        world,
        request.context,
        request.bounds,
        false,
        request.candidate_budget,
    )? {
        return Ok(false);
    }
    if !world
        .entity_collisions(request.entity, request.bounds)
        .map_err(CollisionScanError::World)?
        .is_empty()
    {
        return Ok(false);
    }
    if let Some(border) = world
        .movement_border(request.entity, request.bounds)
        .map_err(CollisionScanError::World)?
    {
        let entity = VoxelShape::from_box(request.bounds).map_err(CollisionScanError::Shape)?;
        return border
            .join_is_not_empty(&entity, ShapeOp::AND)
            .map(|overlap| !overlap)
            .map_err(CollisionScanError::Shape);
    }
    Ok(true)
}

/// `ServerPlayerGameMode.isInRangeOfGround`: nothing collides with the body and
/// `Entity.getAvailableSpaceBelow(1.0)` is less than a block, so a player who
/// keeps flying through a game mode change lands when standing on the ground.
///
/// shortcut: entity colliders stay out, as in the rest of this collision world,
/// so standing on a boat counts as air; upgrade when that must count as ground.
pub fn in_range_of_ground<W, E>(world: &mut W, bounds: Aabb) -> bool
where
    W: BlockCollisionWorld<Error = E> + EntityMovementWorld<Error = E>,
{
    // getAvailableSpaceBelow collects the colliders of the box one block under
    // the feet up to them; the body's own colliders come with that box.
    let below = bounds.move_by(Vec3::new(0.0, -GROUND_RANGE, 0.0));
    let reach = Aabb::new(below.min_position(), bounds.max_position());
    let Ok(scan) = BlockCollisionScan::new(
        world,
        // collectAllColliders without the body's own context, as
        // no_collision_empty: it changes only powder snow and a strider's
        // fluids, neither of which holds a flying player up.
        CollisionContext::empty(false),
        reach,
        false,
        1_000_000,
    ) else {
        return false;
    };
    let mut colliders = Vec::new();
    for hit in scan {
        let Ok(hit) = hit else {
            return false;
        };
        colliders.push(hit.shape);
    }
    in_range_of_ground_among(bounds, &colliders)
}

/// The collider half: `collectAllColliders(body).isEmpty()` and `Shapes.collide`
/// one block down from the body.
fn in_range_of_ground_among(bounds: Aabb, colliders: &[VoxelShape]) -> bool {
    let Ok(body) = VoxelShape::from_box(bounds) else {
        return false;
    };
    if colliders
        .iter()
        .any(|shape| shape.join_is_not_empty(&body, ShapeOp::AND).unwrap_or(true))
    {
        return false;
    }
    -VoxelShape::collide_all(Axis::Y, bounds, colliders, -GROUND_RANGE) < GROUND_RANGE
}

#[cfg(test)]
mod ground_range_tests {
    use super::*;

    /// A full block's collision shape, in world coordinates.
    fn block(x: f64, y: f64, z: f64) -> VoxelShape {
        let corner = |dx, dy, dz| Vec3::new(x + dx, y + dy, z + dz);
        VoxelShape::from_box(Aabb::new(corner(0.0, 0.0, 0.0), corner(1.0, 1.0, 1.0)))
            .expect("a unit cube")
    }

    /// A player's box, feet at `y`.
    fn body(y: f64) -> Aabb {
        Aabb::new(Vec3::new(0.0, y, 0.0), Vec3::new(0.6, y + 1.8, 0.6))
    }

    /// The floor is within the block below the feet: in range, so a flying
    /// player lands.
    #[test]
    fn a_body_on_or_near_the_floor_is_in_range_of_ground() {
        assert!(in_range_of_ground_among(body(1.0), &[block(0.0, 0.0, 0.0)]));
        // Hovering half a block up: the ground is still within its reach.
        assert!(in_range_of_ground_among(body(1.5), &[block(0.0, 0.0, 0.0)]));
    }

    /// Nothing within a block below the feet: mid-air, so the player keeps
    /// flying.
    #[test]
    fn a_body_high_in_the_air_is_not_in_range_of_ground() {
        assert!(!in_range_of_ground_among(
            body(10.0),
            &[block(0.0, 0.0, 0.0)]
        ));
        assert!(!in_range_of_ground_among(body(10.0), &[]));
    }

    /// A body inside a block is not standing on ground.
    #[test]
    fn a_body_inside_a_block_is_not_in_range_of_ground() {
        assert!(!in_range_of_ground_among(
            body(0.5),
            &[block(0.0, 0.0, 0.0)]
        ));
    }
}
