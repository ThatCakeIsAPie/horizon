//! The candidate budget bounds a scan, never a movement: a movement big enough
//! to pass the caller's budget is walked in full, as vanilla's uncounted
//! collision walk does (#6124).
use horizon_core::{
    geometry::{Aabb, Vec3, VoxelShape},
    position::{BlockPos, ChunkPos},
};
use horizon_world::{
    block_collision_scan::{BlockCollisionWorld, CollisionBlock, scan_cells},
    collision_context::CollisionContext,
    entity_obstruction::EntityIdentity,
    registry::BlockStateId,
    world_movement::{EntityMovementWorld, MovementRequest, resolve_world_movement},
};
use std::io;

/// Open air: every cell is reachable and has no shape, so a scan visits all of
/// them and the element count is the walk it performed.
struct OpenAir {
    cells: usize,
}
impl BlockCollisionWorld for OpenAir {
    type Error = io::Error;
    type Chunk = ();
    fn collision_chunk(&mut self, _: ChunkPos) -> io::Result<Option<()>> {
        Ok(Some(()))
    }
    fn collision_block(&mut self, _: (), _: BlockPos) -> io::Result<CollisionBlock> {
        self.cells += 1;
        Ok(CollisionBlock {
            state: BlockStateId(0),
            large_collision_shape: false,
            moving_piston: false,
            empty_shape: true,
        })
    }
    fn is_suffocating(&mut self, _: (), _: CollisionBlock, _: BlockPos) -> io::Result<bool> {
        unreachable!()
    }
    fn context_shape(
        &mut self,
        _: CollisionBlock,
        _: BlockPos,
        _: &CollisionContext<'_>,
    ) -> io::Result<VoxelShape> {
        unreachable!()
    }
}
impl EntityMovementWorld for OpenAir {
    type Error = io::Error;
    fn entity_collisions(&mut self, _: EntityIdentity, _: Aabb) -> io::Result<Vec<VoxelShape>> {
        Ok(Vec::new())
    }
    fn movement_border(&mut self, _: EntityIdentity, _: Aabb) -> io::Result<Option<VoxelShape>> {
        Ok(None)
    }
}

fn player() -> Aabb {
    Aabb::new(Vec3::new(0.5, 64.0, 0.5), Vec3::new(1.1, 65.8, 1.1))
}

fn resolve(movement: Vec3, candidate_budget: usize) -> (Vec3, OpenAir) {
    let mut world = OpenAir { cells: 0 };
    let resolved = resolve_world_movement(
        &mut world,
        MovementRequest {
            entity: EntityIdentity(0),
            context: CollisionContext::empty(false),
            bounds: player(),
            movement,
            max_step: 0.6,
            on_ground: true,
            candidate_budget,
        },
    )
    .expect("a movement is never aborted by the candidate budget");
    (resolved, world)
}

#[test]
fn a_diagonal_sweep_past_the_budget_is_walked_in_full() {
    // 40 blocks each way pads to about 42 x 4 x 42 cells, far past the budget.
    let movement = Vec3::new(40.0, 0.0, 40.0);
    let sweep = scan_cells(player().expand_towards(movement)).expect("a scannable box");
    assert!(sweep > 1_000, "the sweep is {sweep} cells");
    let (resolved, world) = resolve(movement, 10);
    assert_eq!(resolved, movement);
    assert!(
        world.cells > 0,
        "the whole sweep was walked: {} cells",
        world.cells
    );
}

#[test]
fn scan_cells_covers_what_the_scan_visits() {
    // The count includes the corners the cursor skips, so it is an upper bound
    // on the walk that is never short of it by more than the eight corners.
    for movement in [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, -0.5, 2.0),
        Vec3::new(40.0, 3.0, 40.0),
    ] {
        let (_, world) = resolve(movement, 0);
        let sweep = scan_cells(player().expand_towards(movement)).expect("a scannable box");
        if movement.length_squared() == 0.0 {
            // A zero movement is never scanned.
            assert_eq!(world.cells, 0);
        } else {
            assert!(world.cells <= sweep, "movement {movement:?}");
            assert!(sweep - world.cells <= 8, "movement {movement:?}");
        }
    }
}

#[test]
fn ordinary_movements_are_unchanged() {
    // Resolved movement does not depend on the budget once it covers the sweep.
    for movement in [
        Vec3::new(0.2, -0.0784, 0.1),
        Vec3::new(1.0, 0.0, -3.0),
        Vec3::new(0.0, -0.5, 0.0),
    ] {
        assert_eq!(
            resolve(movement, 1_000_000).0,
            resolve(movement, 1).0,
            "movement {movement:?}"
        );
    }
}

/// Open air with a wall of full blocks filling the plane `x == wall`, or none.
struct Wall {
    wall: Option<i32>,
    cells: usize,
}
impl BlockCollisionWorld for Wall {
    type Error = io::Error;
    type Chunk = ();
    fn collision_chunk(&mut self, _: ChunkPos) -> io::Result<Option<()>> {
        Ok(Some(()))
    }
    fn collision_block(&mut self, _: (), p: BlockPos) -> io::Result<CollisionBlock> {
        self.cells += 1;
        Ok(CollisionBlock {
            state: BlockStateId(1),
            large_collision_shape: false,
            moving_piston: false,
            empty_shape: Some(p.x) != self.wall,
        })
    }
    fn is_suffocating(&mut self, _: (), _: CollisionBlock, _: BlockPos) -> io::Result<bool> {
        unreachable!()
    }
    fn context_shape(
        &mut self,
        _: CollisionBlock,
        _: BlockPos,
        _: &CollisionContext<'_>,
    ) -> io::Result<VoxelShape> {
        Ok(VoxelShape::block())
    }
}
impl EntityMovementWorld for Wall {
    type Error = io::Error;
    fn entity_collisions(&mut self, _: EntityIdentity, _: Aabb) -> io::Result<Vec<VoxelShape>> {
        Ok(Vec::new())
    }
    fn movement_border(&mut self, _: EntityIdentity, _: Aabb) -> io::Result<Option<VoxelShape>> {
        Ok(None)
    }
}

/// A player's box with its feet at `at`.
fn player_at(at: Vec3) -> Aabb {
    Aabb::new(at, Vec3::new(at.x + 0.6, at.y + 1.8, at.z + 0.6))
}

fn resolve_in(world: &mut Wall, bounds: Aabb, movement: Vec3) -> Vec3 {
    resolve_world_movement(
        world,
        MovementRequest {
            entity: EntityIdentity(0),
            context: CollisionContext::empty(false),
            bounds,
            movement,
            max_step: 0.6,
            on_ground: false,
            candidate_budget: 1_000_000,
        },
    )
    .expect("a movement of any size resolves")
}

/// Lyle's crash (World Map, world Manaco, Y 6.2 million over Europe): sprint-flying at
/// high-altitude speed moved the player about 2 x 10^5 blocks a tick on a diagonal, whose sweep
/// passed Java's int cell cursor and ended the game ("collision scan exceeds the positive
/// Java-int cursor domain"). Such a move now resolves, and walks only its axes' sweeps.
#[test]
fn a_high_altitude_diagonal_flight_tick_moves_instead_of_ending_the_game() {
    let feet = Vec3::new(763_976.0, 6_185_189.0, -4_813_617.0);
    let movement = Vec3::new(-41_000.0, -3.5, -208_000.0);
    assert!(
        scan_cells(player_at(feet).expand_towards(movement)).is_none(),
        "this move's whole sweep is past the cursor domain"
    );
    let mut world = Wall { wall: None, cells: 0 };
    assert_eq!(resolve_in(&mut world, player_at(feet), movement), movement);
    assert!(world.cells < 10_000_000, "{} cells read", world.cells);
    // Big but under the cursor domain (a diagonal at about Y 1 million): split too, so a tick
    // stays quick instead of reading a billion cells.
    let movement = Vec3::new(17_000.0, 0.0, 17_000.0);
    assert!(scan_cells(player_at(feet).expand_towards(movement)).is_some());
    let mut world = Wall { wall: None, cells: 0 };
    assert_eq!(resolve_in(&mut world, player_at(feet), movement), movement);
    assert!(world.cells < 1_000_000, "{} cells read", world.cells);
}

/// The split move still stops at a wall where vanilla's does: the larger horizontal axis first,
/// the wall ends that axis at its face, the other axis then moves in full.
#[test]
fn a_split_move_stops_at_a_wall_on_its_axis() {
    let feet = Vec3::new(0.0, 6_000_000.0, 0.0);
    let movement = Vec3::new(150_000.0, 0.0, 30_000.0);
    let mut world = Wall { wall: Some(100_000), cells: 0 };
    let resolved = resolve_in(&mut world, player_at(feet), movement);
    // The box's east face (x + 0.6) stops at the wall's west face, x = 100000.
    assert!((resolved.x - (100_000.0 - 0.6)).abs() < 1e-6, "{resolved:?}");
    assert_eq!(resolved.y, 0.0);
    assert_eq!(resolved.z, 30_000.0);
    // Past the cursor domain on a diagonal too.
    let movement = Vec3::new(150_000.0, 0.0, 120_000.0);
    let mut world = Wall { wall: Some(100_000), cells: 0 };
    let resolved = resolve_in(&mut world, player_at(feet), movement);
    assert!((resolved.x - (100_000.0 - 0.6)).abs() < 1e-6, "{resolved:?}");
    assert_eq!(resolved.z, 120_000.0);
}

/// A movement small enough to scan whole is resolved as before, wall or not.
#[test]
fn moves_under_the_whole_sweep_limit_resolve_as_one_box() {
    let feet = Vec3::new(10.0, 64.0, 10.0);
    let movement = Vec3::new(40.0, 0.0, 40.0);
    let mut world = Wall { wall: Some(30), cells: 0 };
    let resolved = resolve_in(&mut world, player_at(feet), movement);
    assert!((resolved.x - (30.0 - 10.6)).abs() < 1e-6, "{resolved:?}");
    assert_eq!(resolved.z, 40.0);
}

/// Open air inside a world border, which answers as the client's and the server's worlds do:
/// `WorldBorder.isInsideCloseToBorder` from where the entity stands, for the box it is asked about.
struct Bordered {
    air: Wall,
    border: horizon_core::geometry::border::BorderGeometry,
    at: [f64; 2],
}
impl BlockCollisionWorld for Bordered {
    type Error = io::Error;
    type Chunk = ();
    fn collision_chunk(&mut self, p: ChunkPos) -> io::Result<Option<()>> {
        self.air.collision_chunk(p)
    }
    fn collision_block(&mut self, c: (), p: BlockPos) -> io::Result<CollisionBlock> {
        self.air.collision_block(c, p)
    }
    fn is_suffocating(&mut self, _: (), _: CollisionBlock, _: BlockPos) -> io::Result<bool> {
        unreachable!()
    }
    fn context_shape(
        &mut self,
        _: CollisionBlock,
        _: BlockPos,
        _: &CollisionContext<'_>,
    ) -> io::Result<VoxelShape> {
        Ok(VoxelShape::block())
    }
}
impl EntityMovementWorld for Bordered {
    type Error = io::Error;
    fn entity_collisions(&mut self, _: EntityIdentity, _: Aabb) -> io::Result<Vec<VoxelShape>> {
        Ok(Vec::new())
    }
    fn movement_border(&mut self, _: EntityIdentity, bounds: Aabb) -> io::Result<Option<VoxelShape>> {
        let [x, z] = self.at;
        if !self.border.is_inside_close_to_border(x, z, bounds) {
            return Ok(None);
        }
        self.border.collision_shape().map(Some).map_err(io::Error::other)
    }
}

/// A tick's high-altitude flight toward the world border stops at it, as one vanilla sweep would:
/// the split move asks for the border with the whole move's box, not each piece's (a piece's box
/// is shorter than the distance to the border, so the flight went through it, out to Z -90 million).
#[test]
fn a_split_move_still_stops_at_the_world_border() {
    let border = horizon_core::geometry::border::BorderGeometry::new([0.0, 0.0], 59_999_968.0, 29_999_984)
        .expect("vanilla's border");
    let feet = Vec3::new(500_000.0, 6_185_189.0, -29_900_000.0);
    let movement = Vec3::new(-70_000.0, 0.0, -180_000.0);
    let mut world = Bordered {
        air: Wall { wall: None, cells: 0 },
        border,
        at: [feet.x + 0.3, feet.z + 0.3],
    };
    let resolved = resolve_world_movement(
        &mut world,
        MovementRequest {
            entity: EntityIdentity(0),
            context: CollisionContext::empty(false),
            bounds: player_at(feet),
            movement,
            max_step: 0.6,
            on_ground: false,
            candidate_budget: 1_000_000,
        },
    )
    .expect("resolves");
    // The box's north face (its min z) stops on the border's line, z = -29,999,984.
    assert!((feet.z + resolved.z - -29_999_984.0).abs() < 1e-6, "{resolved:?}");
    assert_eq!(resolved.x, movement.x);
}
