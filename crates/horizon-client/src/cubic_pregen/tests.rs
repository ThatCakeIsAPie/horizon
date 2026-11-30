use super::*;
use crate::lod::cube_cache::MAX_CACHED_LEVEL;

#[test]
fn the_band_runs_from_the_proven_air_ceiling_to_depth_under_the_lowest_ground() {
    // Ground 70..=100 around the column; air proven from cube 12 up.
    let (b, t) = band((70, 100), 64, |cy| cy >= 12).unwrap();
    // The top: the cube under the first proven-air one, never under the
    // features' reach (100 + 32 = 132, cube 8) nor the cube over the ground.
    assert_eq!(t, 11);
    // The bottom: 64 under the lowest ground (6), cube floor(6 / 16) = 0.
    assert_eq!(b, 0);
    // Air proven right over the ground: the top is still the features' reach.
    let (_, t) = band((70, 100), 64, |_| true).unwrap();
    assert_eq!(t, (100 + FEATURE_UP).div_euclid(16));
    // Negative heights floor down.
    let (b, _) = band((-10, 5), 64, |_| true).unwrap();
    assert_eq!(b, (-74i32).div_euclid(16));
    // Depth is a setting.
    let (b, _) = band((70, 100), 128, |_| true).unwrap();
    assert_eq!(b, (70 - 128i32).div_euclid(16));
    // A column with no ground has no band.
    assert_eq!(band((NO_TOP, NO_TOP), 64, |_| true), None);
    // An unproven sky is walked up a bounded way, not forever.
    let (_, t) = band((70, 100), 64, |_| false).unwrap();
    assert!(t <= (100 + FEATURE_UP).div_euclid(16) + CEILING_WALK);
}

#[test]
fn the_band_holds_every_block_a_population_of_its_ground_can_write() {
    // A population at cube p writes cubes p..=p + 1. The ground's own cube
    // and the one under it populate, so their writes reach the cube over
    // the ground; trees reach FEATURE_UP over it.
    for high in [-40, -1, 0, 15, 16, 63, 64, 100, 255, 1000] {
        let (_, top) = band((high - 20, high), 64, |_| true).unwrap();
        let ground = high.div_euclid(16);
        assert!(top > ground, "{high}: top {top} over the ground's cube");
        assert!(top * 16 + 15 >= high + FEATURE_UP, "{high}: {top}");
        // The populations of the band's cubes write at most one cube over it,
        // and the cube over the top is proven air (nothing to place on).
        assert!(top >= ground + 1);
    }
}

#[test]
fn proven_air_and_rock_cubes_are_skipped_mixed_ones_made() {
    let pos = SectionPos::new(2, 5, -3);
    let seen = std::cell::Cell::new(([0; 3], [0; 3]));
    assert!(skips(pos, |min, max| {
        seen.set((min, max));
        BoxClass::Air
    }));
    // The box is the cube and the cubes round it: what its eight
    // populations read and write.
    let (min, max) = seen.get();
    assert_eq!(min, [16, 64, -64]);
    assert_eq!(max, [63, 111, -17]);
    assert!(skips(pos, |_, _| BoxClass::Solid));
    assert!(!skips(pos, |_, _| BoxClass::Mixed));
}

#[test]
fn an_area_is_its_square_or_circle_of_cube_columns() {
    let square = Area {
        center: (8, 8),
        radius: 512,
        shape: Shape::Square,
    };
    let cols = square.columns();
    assert_eq!(cols.len(), 65 * 65);
    let mut unique = cols.clone();
    unique.sort();
    unique.dedup();
    assert_eq!(unique.len(), cols.len());
    let circle = Area {
        shape: Shape::Circle,
        ..square
    };
    let round = circle.columns();
    assert!(round.len() < cols.len() && round.len() > cols.len() * 3 / 4);
    assert!(round.iter().all(|c| cols.contains(c)));
}

#[test]
fn progress_is_monotone_from_0_to_100_with_the_right_totals() {
    let p = Progress::new(true);
    assert_eq!(p.fraction(), 0.0);
    let mut last = 0.0;
    let mut check = |p: &Progress| {
        let f = p.fraction();
        assert!(f >= last, "{f} after {last}");
        assert!((0.0..=1.0).contains(&f));
        last = f;
    };
    p.plan(Phase::Tiles, 10);
    for _ in 0..10 {
        p.tick(Phase::Tiles, 1);
        check(&p);
    }
    assert_eq!(p.counts(Phase::Tiles), (10, 10));
    // Found along the way: the total grows, the bar does not go back.
    p.add_total(Phase::Tiles, 10);
    check(&p);
    p.enter(Phase::Terrain);
    p.plan(Phase::Terrain, 3000);
    assert_eq!(p.line(), "Building terrain 0 / 3,000");
    for _ in 0..30 {
        p.tick(Phase::Terrain, 100);
        check(&p);
    }
    assert_eq!(p.line(), "Building terrain 3,000 / 3,000");
    p.enter(Phase::Far);
    assert_eq!(p.line(), "Planning far view");
    p.plan(Phase::Far, 50);
    p.far_levels.store(12, Relaxed);
    p.far_level.store(6, Relaxed);
    assert_eq!(p.line(), "Far view level 6 of 12");
    for _ in 0..50 {
        p.tick(Phase::Far, 1);
        check(&p);
    }
    p.enter(Phase::Done);
    assert_eq!(p.fraction(), 1.0);
    // A world that is not Earth fetches no tiles: terrain starts at 0.
    let q = Progress::new(false);
    assert_eq!(q.phase(), Phase::Terrain);
    q.plan(Phase::Terrain, 4);
    q.tick(Phase::Terrain, 2);
    let f = q.fraction();
    assert!((f - 0.6 / 0.85 * 0.5).abs() < 1e-3, "{f}");
    assert_eq!(grouped(1_240), "1,240");
    assert_eq!(grouped(999), "999");
    assert_eq!(grouped(1_000_000), "1,000,000");
}

#[test]
fn far_keys_reach_down_to_level_1_over_the_saved_cubes_only() {
    let root = CubeKey::new(4, 0, 0, 0); // blocks 0..256
    // Saved cubes: x, z 0..64, y 0..64; the surface everywhere (mixed).
    let (min, max) = ([0, 0, 0], [63, 63, 63]);
    let levels = far_keys([root], min, max, &|_| NodeClass::Mixed);
    assert!(levels[4].contains(&root));
    // Level 1 nodes (32 blocks) over the saved box: 2 x 2 x 2 of them,
    // each with its siblings (a parent is built from all eight children).
    for x in 0..2 {
        for y in 0..2 {
            for z in 0..2 {
                assert!(levels[1].contains(&CubeKey::new(1, x, y, z)));
            }
        }
    }
    // Nothing under level 1, and nothing far from the saved box expanded.
    assert!(levels[0].is_empty());
    assert!(!levels[1].contains(&CubeKey::new(1, 7, 7, 7)));
    assert_eq!(levels[3].len(), 8);
    // A proven rock node is kept but not expanded; proven air is left out.
    let levels = far_keys([root], min, max, &|_| NodeClass::Rock);
    assert_eq!(levels[4].len(), 1);
    assert!(levels[3].is_empty());
    let levels = far_keys([root], min, max, &|_| NodeClass::Air);
    assert!(levels.iter().all(|l| l.is_empty()));
}

#[test]
fn only_cubic_worlds_other_than_hybrid_take_the_cube_sweep() {
    // Vanilla levels and a Hybrid world's (vanilla's band of columns) keep
    // vanilla's /pregen.
    assert!(!applies(None));
    assert!(!applies(Some(CubicKind::Hybrid)));
    assert!(applies(Some(CubicKind::Custom)));
    assert!(applies(Some(CubicKind::Earth)));
    assert!(applies(Some(CubicKind::Flat)));
}

/// A Custom Cubic level in a fresh folder, with the 26.3 resources
/// (`HORIZON_TEST_RESOURCES`); `None` without them.
fn custom_level(
    name: &str,
) -> Option<(
    Arc<CubicLevel>,
    &'static horizon_world::registry::BlockRegistry,
    std::path::PathBuf,
)> {
    let root = std::path::PathBuf::from(std::env::var_os("HORIZON_TEST_RESOURCES")?);
    let assets = crate::assets::Assets::load(&root).expect("assets");
    let biomes = Arc::new(
        crate::biome::Biomes::load(
            &horizon_assets::resource_source::ResourceRoot::directory(root.clone()),
        )
        .expect("biomes"),
    );
    let tables = Arc::new(crate::save::SaveTables::new(&assets));
    let dir = std::env::temp_dir().join(format!("horizon-pregen-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let window = crate::chunk::LevelShape::cubic_window(
        crate::chunk::LevelShape::OVERWORLD,
        -192,
        512,
    );
    let generation = crate::cubic_gen::CubicGeneration {
        kind: CubicKind::Custom,
        settings_json: String::new(),
    };
    let level = CubicLevel::new(
        &dir,
        1,
        assets.registry,
        &biomes,
        window,
        &generation,
        None,
    )
    .expect("level");
    level.set_tables(tables);
    Some((level, assets.registry, dir))
}

struct NoVanilla;
impl crate::streaming::LodSampler for NoVanilla {
    fn fork(&self) -> Option<Box<dyn crate::streaming::LodSampler>> {
        Some(Box::new(NoVanilla))
    }
    fn sample(&mut self, _x: i32, _z: i32) -> Option<crate::lod::Surface> {
        None
    }
}

#[test]
fn a_custom_area_is_saved_and_its_far_view_stored_at_every_level() {
    let Some((level, registry, dir)) = custom_level("area") else {
        return;
    };
    let request = Request {
        area: Area {
            center: (8, 8),
            radius: 8,
            shape: Shape::Square,
        },
        depth: 16,
        far: Far::Area,
        background: false,
    };
    let sampler = level.lod_sampler(Box::new(NoVanilla), registry);
    let mut job = Job::start(level.clone(), sampler, request);
    let report = job.join();
    let p = &job.progress;
    assert!(!report.cancelled);
    assert_eq!(p.fraction(), 1.0);
    let (done, total) = p.counts(Phase::Terrain);
    assert_eq!(done, total);
    assert_eq!(report.made + report.skipped, total);
    assert!(report.made > 0, "{report:?}");
    assert_eq!(report.columns, 4);
    // The cubes are saved: a fresh read runs no population.
    let generator = level.generation().generator.clone();
    let ground = generator.chunk_tops(0, 0)[0];
    let surface = SectionPos::new(0, ground.div_euclid(16), 0);
    assert!(level.read(surface).is_some(), "{surface:?} saved");
    // Every level of the far cache over the surface holds a node.
    let cache = level.lod_sampler(Box::new(NoVanilla), registry);
    let cache = cache.far_cache().expect("a far cache").clone();
    for l in 1..=MAX_CACHED_LEVEL {
        let key = CubeKey::containing(l, surface);
        assert!(cache.contains(key), "level {l}: {key:?}; {report:?}");
    }
    drop(job);
    drop(level);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_custom_spawn_with_gpu_far_terrain_stores_the_nodes_the_cpu_makes() {
    // The far plan starts outside the near cubes; with the far terrain on
    // the GPU, the CPU's nodes beside it (levels 0 and 1, structures) are
    // the ones built and stored, not none.
    let Some((level, registry, dir)) = custom_level("view") else {
        return;
    };
    let ground = level.generation().generator.chunk_tops(0, 0)[0];
    let fov = 70f64.to_radians();
    let request = Request {
        area: Area {
            center: (8, 8),
            radius: 16,
            shape: Shape::Circle,
        },
        depth: 16,
        far: Far::View {
            camera: [8.5, f64::from(ground) + 2.0, 8.5],
            distance: 256.0,
            view: FarView {
                forward: [0.0, 0.0, 1.0],
                fov_y: fov,
                base_fov_y: fov,
                aspect: 16.0 / 9.0,
                height_px: 1080.0,
                target_px: 16.0,
            },
            loaded: LoadedBox {
                horizontal: 3,
                vertical: 24,
            },
            gpu: true,
        },
        background: false,
    };
    let sampler = level.lod_sampler(Box::new(NoVanilla), registry);
    let mut job = Job::start(level.clone(), sampler, request);
    let report = job.join();
    assert!(report.far_nodes > 0, "{report:?}");
    assert!(report.far_levels.iter().any(|&l| l <= 1), "{report:?}");
    assert_eq!(job.progress.fraction(), 1.0);
    drop(job);
    drop(level);
    let _ = std::fs::remove_dir_all(&dir);
}
