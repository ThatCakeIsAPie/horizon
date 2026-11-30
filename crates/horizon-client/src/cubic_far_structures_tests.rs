//! Tests of the far sketch of ore meteors (Custom Cubic and Earth) and of
//! Earth's structures: the far pieces are the near world's blocks, coarse
//! voxels follow the structures' 1/64 rule, and the kept nodes under a sketch
//! are erased.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use horizon_core::position::{ChunkPos, SectionPos};
use horizon_earth::TileStore;
use horizon_earth::testing::{MemoryFetcher, TempDir};
use horizon_world::cubic::custom::testing::{MapWorld, default_block_names, registry_of};
use horizon_world::cubic::custom::{CustomCubicGenerator, CustomGeneratorSettings, FixedBiome};
use horizon_world::cubic::earth::EarthSettings;
use horizon_world::cubic::earth::ores::EarthOres;
use horizon_world::cubic::ores::{MeteorKind, MeteorSettings, OreGenSettings};
use horizon_world::registry::{BlockRegistry, BlockStateId};

use super::*;

const SEED: i64 = 20_261_128;

/// The test registry: the generator's blocks and the meteors' raw blocks.
fn registry() -> &'static BlockRegistry {
    static REG: std::sync::OnceLock<&'static BlockRegistry> = std::sync::OnceLock::new();
    REG.get_or_init(|| {
        let mut names = default_block_names();
        for n in [
            "iron_ore",
            "deepslate_iron_ore",
            "copper_ore",
            "deepslate_copper_ore",
            "raw_iron_block",
            "raw_copper_block",
        ] {
            let n = format!("minecraft:{n}");
            if !names.contains(&n) {
                names.push(n);
            }
        }
        registry_of(&names)
    })
}

fn id(name: &str) -> u32 {
    registry()
        .default_state(&format!("minecraft:{name}"))
        .unwrap_or_else(|| panic!("no block {name}"))
        .0
}

/// Every region has a surface meteor of diameter 25 (iron, with copper).
fn ore_gen() -> OreGenSettings {
    let mut s = OreGenSettings {
        enabled: false,
        ..OreGenSettings::default()
    };
    let m: &mut MeteorSettings = &mut s.meteors;
    m.enabled = true;
    m.per_square_km = 1000.0;
    m.min_diameter = 25;
    m.max_diameter = 25;
    m.surface_share = 1.0;
    m.sunk_share = 0.0;
    m.buried_share = 0.0;
    m.mix_share = 0.0;
    m.kinds = vec![MeteorKind {
        ore: "iron".into(),
        second: "copper".into(),
        weight: 1.0,
    }];
    s
}

/// A Custom Cubic generator of the default terrain with only meteors on
/// (no ores, lakes or caves: its population writes nothing else).
fn custom() -> Arc<CustomCubicGenerator> {
    let mut settings = CustomGeneratorSettings::defaults_without_structures();
    settings.ore_gen = Some(ore_gen());
    settings.standard_ores.clear();
    settings.periodic_gaussian_ores.clear();
    settings.lakes.clear();
    settings.caves.clear();
    settings.dungeons = false;
    Arc::new(
        CustomCubicGenerator::new(
            SEED,
            &settings,
            registry(),
            Arc::new(FixedBiome::new("minecraft:plains")),
        )
        .expect("generator"),
    )
}

/// Gentle synthetic land well over the sea.
fn hills(lat: f64, lon: f64) -> f64 {
    120.0 + 6.0 * (lat * 900.0).sin() + 5.0 * (lon * 700.0).cos()
}

/// An Earth generator over [`hills`] with only meteors on.
fn earth(registry: &'static BlockRegistry) -> (Arc<CustomCubicGenerator>, TempDir) {
    let dir = TempDir::new();
    let store = Arc::new(TileStore::new(
        dir.path(),
        Arc::new(MemoryFetcher::new(hills)),
        64,
    ));
    let settings = EarthSettings::local_at(45.0, 7.0);
    let generator = CustomCubicGenerator::earth(&settings, store, registry)
        .expect("earth")
        .with_seed(SEED)
        .with_earth_ores(EarthOres::new(SEED, &ore_gen(), registry).expect("ores"));
    (Arc::new(generator), dir)
}

/// The 2 x 2 x 2 generated cubes from `cube` up.
fn window(generator: &CustomCubicGenerator, cube: SectionPos) -> MapWorld {
    let mut world = MapWorld::new(0);
    for d in 0..8 {
        let pos = SectionPos::new(
            cube.x + (d & 1),
            cube.y + (d >> 1 & 1),
            cube.z + (d >> 2 & 1),
        );
        let mut out = [0u32; 4096];
        generator.generate(pos, &mut out);
        world.insert([pos.x, pos.y, pos.z], out);
    }
    world
}

/// Every block of `after` that differs from `before`: (position, state).
fn changes(before: &MapWorld, after: &MapWorld) -> HashMap<[i32; 3], u32> {
    let mut out = HashMap::new();
    for (c, blocks) in &after.cubes {
        let old = &before.cubes[c];
        for (i, (&b, &o)) in blocks.iter().zip(old.iter()).enumerate() {
            if b != o {
                let i = i as i32;
                let p = [
                    c[0] * 16 + (i & 15),
                    c[1] * 16 + (i >> 8),
                    c[2] * 16 + (i >> 4 & 15),
                ];
                out.insert(p, b);
            }
        }
    }
    out
}

/// The far sketch of region `region`'s meteor is the near world's meteor:
/// the owner cube's whole population over the generated terrain writes
/// exactly the sketched blocks, the crater's dug air too, and the core is
/// there in both.
fn meteor_matches_near(generator: &Arc<CustomCubicGenerator>, region: (i32, i32), what: &str) {
    let air = id("air");
    let far = FarStructures::new(None, None, generator.clone(), None, air, None).expect("meteors");
    let (owner, spot) = generator
        .meteor_of_region(region.0, region.1)
        .expect("a meteor");
    assert_eq!(
        (owner.x >> 1, owner.z >> 1),
        region,
        "{what}: its own region"
    );
    assert!(
        (region.0 * 32..region.0 * 32 + 32).contains(&spot.x)
            && (region.1 * 32..region.1 * 32 + 32).contains(&spot.z),
        "{what}: centred in its region"
    );
    assert!(far.sketch_meteor_now(region), "{what}: sketched");

    let terrain = window(generator, owner);
    let mut near = window(generator, owner);
    generator.populate(owner, &mut near);
    let near_changes = changes(&terrain, &near);
    let dug = near_changes.values().filter(|&&s| s == air).count();

    let (lo, hi) = (
        [owner.x * 16, owner.y * 16, owner.z * 16],
        [owner.x * 16 + 31, owner.y * 16 + 31, owner.z * 16 + 31],
    );
    let sketched: HashMap<[i32; 3], u32> = far.sketched(lo, hi).into_iter().collect();
    assert!(
        sketched.len() > 1000,
        "{what}: a diameter-25 meteor ({} blocks)",
        sketched.len()
    );
    assert_eq!(
        sketched, near_changes,
        "{what}: the near world's blocks, where they are"
    );
    let core = id("raw_iron_block");
    let has_core = |m: &HashMap<[i32; 3], u32>| {
        m.iter()
            .any(|(p, &s)| s == core && (p[0] - spot.x).abs() <= 3 && (p[2] - spot.z).abs() <= 3)
    };
    assert!(
        has_core(&sketched) && has_core(&near_changes),
        "{what}: the raw core at the centre"
    );
    assert!(dug > 0, "{what}: a crater is dug in the near world");
    let far_dug = sketched.values().filter(|&&s| s == air).count();
    assert_eq!(far_dug, dug, "{what}: the same crater far");
    // Nothing of it leaves the region's columns.
    assert!(
        sketched
            .keys()
            .all(|p| p[0].div_euclid(32) == region.0 && p[2].div_euclid(32) == region.1),
        "{what}: inside its region"
    );
}

#[test]
fn custom_meteors_in_the_far_sketch_are_the_near_worlds() {
    let generator = custom();
    assert!(generator.has_meteors());
    for region in [(0, 0), (3, -2), (-5, 7)] {
        meteor_matches_near(&generator, region, &format!("custom {region:?}"));
    }
}

#[test]
fn earth_meteors_in_the_far_sketch_are_the_near_worlds() {
    let (generator, _dir) = earth(registry());
    assert!(generator.has_meteors());
    for region in [(0, 0), (-4, 2)] {
        meteor_matches_near(&generator, region, &format!("earth {region:?}"));
    }
}

/// A sketched meteor in coarse voxels: the most common of its blocks where
/// they fill 1/64 of a voxel, the terrain elsewhere (the structures' rule).
/// Its crater ring (1.5 blocks wide, 2-3 deep for this size) half fills
/// 2-block voxels, so it shows at level 1 and fades out above.
#[test]
fn a_far_meteor_follows_the_one_in_64_rule_at_coarse_levels() {
    let generator = custom();
    let air = id("air");
    let far = FarStructures::new(None, None, generator.clone(), None, air, None).unwrap();
    let region = (1, 1);
    assert!(far.sketch_meteor_now(region));
    let (owner, _) = generator.meteor_of_region(region.0, region.1).unwrap();
    let base = Voxel {
        state: BlockStateId(id("stone")),
        biome: 0,
    };
    let mut crater = 0;
    // Level 1 nodes are 32 blocks tall: the ring may reach the node above or below.
    let around = [-2, 0, 2].map(|dy| SectionPos::new(owner.x, owner.y + dy, owner.z));
    for (level, at) in [1u8, 1, 1, 2, 3, 4, 5]
        .into_iter()
        .zip(around.into_iter().chain(std::iter::repeat(owner).take(4)))
    {
        let key = CubeKey::containing(level, at);
        let (min, max) = key_box(key);
        let (node, changed) = far.overlay(CubeNode::uniform(key, base));
        assert!(changed || at != owner, "level {level}: the meteor shows");
        let mut counts: HashMap<usize, HashMap<u32, u32>> = HashMap::new();
        for (p, s) in far.sketched(min, max) {
            let v = [0, 1, 2].map(|a| ((p[a] - min[a]) >> level) as usize);
            *counts
                .entry(CubeNode::index(v[0], v[1], v[2]))
                .or_default()
                .entry(s)
                .or_default() += 1;
        }
        let volume = 1u64 << (3 * level);
        let need = (volume / 64).max(1);
        let (mut shown, mut emptied) = (0, 0);
        for index in 0..VOLUME {
            let got = node.at(index).state.0;
            let Some(states) = counts.get(&index) else {
                assert_eq!(got, base.state.0, "level {level}: untouched voxel");
                continue;
            };
            let best = states.values().copied().max().unwrap();
            let dug = u64::from(states.get(&air).copied().unwrap_or(0));
            if dug * 2 >= volume && dug == u64::from(best) {
                assert_eq!(got, air, "level {level}: half dug is emptied");
                emptied += 1;
                continue;
            }
            let built: HashMap<u32, u32> = (states.iter())
                .filter(|e| *e.0 != air)
                .map(|(&s, &c)| (s, c))
                .collect();
            let total: u64 = built.values().map(|&c| u64::from(c)).sum();
            if total < need {
                assert_eq!(got, base.state.0, "level {level}: too few blocks");
                continue;
            }
            let best = built.values().copied().max().unwrap();
            let top: Vec<u32> = (built.iter())
                .filter(|e| *e.1 == best)
                .map(|e| *e.0)
                .collect();
            assert!(top.contains(&got), "level {level}: the most common block");
            shown += 1;
        }
        assert!(shown > 0 || at != owner, "level {level}: built blocks show");
        if level == 1 {
            crater += emptied;
        }
    }
    assert!(crater > 0, "level 1: the crater shows");
}

/// A sketch erases the kept nodes under it, at every level, and no other.
#[test]
fn a_meteor_sketch_erases_the_kept_nodes_under_it() {
    let dir = TempDir::new();
    let cache = CubeLodCache::open(dir.path(), "test").expect("cache");
    let generator = custom();
    let air = id("air");
    let far = FarStructures::new(None, None, generator.clone(), Some(cache.clone()), air, None).unwrap();
    let region = (2, -3);
    let (owner, _) = generator.meteor_of_region(region.0, region.1).unwrap();
    let stone = Voxel {
        state: BlockStateId(id("stone")),
        biome: 0,
    };
    let under: Vec<CubeKey> = [0u8, 1, 3, 6]
        .iter()
        .map(|&l| CubeKey::containing(l, owner))
        .collect();
    let away = CubeKey::containing(0, SectionPos::new(owner.x + 40, owner.y, owner.z));
    for &key in under.iter().chain([&away]) {
        cache.put(&CubeNode::from_fn(key, |x, y, z| Voxel {
            state: BlockStateId(stone.state.0 + ((x + y + z) % 2) as u32),
            biome: 0,
        }));
    }
    for &key in under.iter().chain([&away]) {
        assert!(cache.contains(key), "kept before");
    }
    assert!(far.sketch_meteor_now(region));
    for key in under {
        assert!(cache.get(key).is_none(), "{key:?} erased");
    }
    assert!(cache.get(away).is_some(), "a node away from it is kept");
    assert!(!far.take_refreshes().is_empty(), "its nodes are made again");
}

/// The far view's search over an Earth world finds the starts the near world
/// places (but the underground sets), and a start's far blocks are the near
/// world's. Needs the 26.3 worldgen bundle (`HORIZON_TEST_RESOURCES`).
#[test]
fn earth_structure_sketch_finds_and_places_the_near_worlds_starts() {
    use horizon_world::cubic::custom::structures::CubicStructures;
    use horizon_world::worldgen::generator::GeneratorData;
    let Some(root) = std::env::var_os("HORIZON_TEST_RESOURCES").map(std::path::PathBuf::from)
    else {
        eprintln!("skipping: no HORIZON_TEST_RESOURCES");
        return;
    };
    let registry: &'static BlockRegistry = Box::leak(Box::new(
        horizon_world::level::data::load_registry(&root).expect("registry"),
    ));
    let data = GeneratorData::load(&root.join("worldgen"), registry).expect("worldgen data");
    let (generator, _dir) = earth(registry);
    let structures = Arc::new(
        CubicStructures::new(
            &data,
            SEED,
            &CustomGeneratorSettings::default(),
            generator.clone(),
            Arc::new(FixedBiome::new(horizon_world::cubic::earth::BIOME)),
        )
        .expect("structures"),
    );
    let air = registry.default_state("minecraft:air").unwrap().0;
    let far = FarStructures::new(Some(structures.clone()), None, generator.clone(), None, air, None)
        .expect("far structures");

    // A square of 96 x 96 chunks (villages are 34 apart).
    let (min, max) = (ChunkPos::new(-48, -48), ChunkPos::new(47, 47));
    let underground = |name: &str| name.contains("mineshaft") || name.contains("buried_treasure");
    let mut near: HashSet<(usize, i32, i32)> = HashSet::new();
    for cx in min.x..=max.x {
        for cz in min.z..=max.z {
            for s in structures.starts_at(ChunkPos::new(cx, cz)).iter() {
                if !underground(structures.structure_name(s.structure)) {
                    near.insert((s.structure, s.chunk.x, s.chunk.z));
                }
            }
        }
    }
    let mut found: HashSet<(usize, i32, i32)> = HashSet::new();
    let mut village = None;
    for c in structures.candidates(min, max, MIN_SPACING) {
        for s in structures.starts_at(c).iter() {
            found.insert((s.structure, s.chunk.x, s.chunk.z));
            if village.is_none() && structures.structure_name(s.structure).contains("village") {
                village = Some(s.clone());
            }
        }
    }
    assert!(!near.is_empty(), "the area has structures");
    assert_eq!(found, near, "the far search finds the near world's starts");

    // A village's far blocks are those the near population places there.
    let village = village.expect("a village in the area");
    assert!(far.sketch_now(&village), "the village is sketched");
    let b = village.bounding_box;
    let sketched = far.sketched([b.min[0], -4096, b.min[2]], [b.max[0], 4096, b.max[2]]);
    assert!(sketched.len() > 100, "{} village blocks", sketched.len());
    let cubes: HashSet<SectionPos> = (sketched.iter())
        .map(|(p, _)| SectionPos::new(p[0] >> 4, p[1] >> 4, p[2] >> 4))
        .collect();
    // Near: every population window that reaches those cubes, over the
    // generated terrain, placing the structures.
    let mut near_world = MapWorld::new(0);
    let reach = |v: i32| (v - 1)..=v;
    let mut windows = HashSet::new();
    for c in &cubes {
        for x in reach(c.x) {
            for y in reach(c.y) {
                for z in reach(c.z) {
                    windows.insert(SectionPos::new(x, y, z));
                }
            }
        }
    }
    for w in &windows {
        for d in 0..8 {
            let p = [w.x + (d & 1), w.y + (d >> 1 & 1), w.z + (d >> 2 & 1)];
            near_world.cubes.entry(p).or_insert_with(|| {
                let mut out = Box::new([0u32; 4096]);
                generator.generate(SectionPos::new(p[0], p[1], p[2]), &mut out);
                out
            });
        }
    }
    let mut ordered: Vec<SectionPos> = windows.into_iter().collect();
    ordered.sort_by_key(|p| (p.y, p.z, p.x));
    for w in ordered {
        structures.place(w, &mut near_world);
    }
    let same = (sketched.iter())
        .filter(|(p, s)| near_world.block(*p) == *s)
        .count();
    // Pieces several windows write can differ in order; nearly all agree.
    assert!(
        same * 100 >= sketched.len() * 98,
        "{same} of {} far blocks are the near world's",
        sketched.len()
    );
}

/// With a second pass (Earth's), a sketch's box is handed out as the node
/// extents crossing it; only the second pass's boxes reach it again, and a
/// sketch's node given back comes back later.
#[test]
fn with_a_second_pass_sketch_boxes_go_out_as_node_extents() {
    #[derive(Default)]
    struct Pass {
        boxes: Mutex<Vec<Box3>>,
        told: Mutex<Vec<Box3>>,
    }
    impl LateContent for Pass {
        fn view(&self, _: [f64; 3], _: [f64; 3], _: f64, _: bool) {}
        fn take_refreshes(&self) -> Vec<Box3> {
            std::mem::take(&mut *self.boxes.lock().unwrap())
        }
        fn exact(&self) -> bool {
            true
        }
        fn not_drawn(&self, boxes: &[Box3]) {
            self.told.lock().unwrap().extend_from_slice(boxes);
        }
        fn not_now(&self, boxes: &[Box3]) {
            self.told.lock().unwrap().extend_from_slice(boxes);
        }
    }
    let generator = custom();
    let far = FarStructures::new(None, None, generator.clone(), None, id("air"), None).unwrap();
    let pass = Arc::new(Pass::default());
    let own = key_box(CubeKey::new(3, 9, 9, 9));
    pass.boxes.lock().unwrap().push(own);
    let both = WithSecondPass::new(pass.clone(), far.clone());
    assert!(far.sketch_meteor_now((0, 0)));
    let out = both.take_refreshes();
    assert!(out.contains(&own));
    assert!(out.len() > 2);
    assert!(
        out.iter().all(|b| CubeKey::of_box(b.0, b.1).is_some()),
        "every box is a node's extent"
    );
    let (owner, _) = generator.meteor_of_region(0, 0).unwrap();
    let held = key_box(CubeKey::containing(2, owner));
    assert!(out.contains(&held), "the meteor's level-2 node");
    both.not_drawn(&out);
    both.not_now(&[held]);
    assert_eq!(*pass.told.lock().unwrap(), vec![own], "only its own box");
    assert!(both.take_refreshes().is_empty(), "given back: not at once");
    std::thread::sleep(SKETCH_DEFER);
    assert_eq!(both.take_refreshes(), vec![held], "given back: later");
}
