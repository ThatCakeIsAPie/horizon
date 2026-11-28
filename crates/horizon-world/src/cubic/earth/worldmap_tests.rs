//! Earth generation on the world map is periodic east-west: the terrain at block x is the terrain at
//! x + k * period for every lap k, block for block, near (cubes, columns) and far (node columns, decorated
//! cubes), and right across the seam (the antimeridian) both sides meet as one map.
//!
//! The map is coarse (1,000 m a block, a period of about 40,000 blocks) so laps are cheap and a few low-zoom
//! synthetic tiles cover the world.

use horizon_core::position::SectionPos;
use horizon_earth::WorldMap;

use super::land_tests::LandRig;
use super::*;

/// Metres a block of the test maps.
pub(super) const MPB: f64 = 1000.0;

/// The period of the test maps, in blocks.
pub(super) fn period() -> i32 {
    WorldMap::new(MPB).period() as i32
}

/// A world-map world at 1,000 m a block whose heights are a hundred times exaggerated (1,500 m is 150
/// blocks), finest zoom 7, origin `(lat, lon)` (only the spawn).
pub(super) fn world_settings(lat: f64, lon: f64) -> EarthSettings {
    let mut s = EarthSettings::at(lat, lon);
    assert_eq!(s.map, EarthMap::World);
    s.metres_per_block = MPB;
    s.vertical_exaggeration = 100.0;
    s.max_zoom = 7;
    s
}

/// Rolling terrain with sea and land everywhere, ridges a few blocks wide, and nothing special at the seam:
/// a function of latitude and longitude only, so the map itself is periodic.
pub(super) fn rolling(lat: f64, lon: f64) -> f64 {
    let (a, o) = (lat.to_radians(), lon.to_radians());
    900.0 * (3.0 * o).sin() * (2.0 * a).cos()
        + 400.0 * (41.0 * o + 13.0 * a).sin()
        + 150.0 * (97.0 * a).cos()
        - 100.0
}

/// Land cover codes in patches a few blocks across, every class of the map somewhere.
fn patches(lat: f64, lon: f64) -> u8 {
    const CODES: [u8; 11] = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100];
    let (a, b) = ((lat * 40.0).floor() as i64, (lon * 40.0).floor() as i64);
    CODES[(a * 7 + b * 13).rem_euclid(11) as usize]
}

/// A land-cover world at the seam (latitude 10, longitude 179.5), with trees and snow.
fn seam_rig() -> LandRig {
    let mut s = world_settings(10.0, 179.5);
    s.vegetation = true;
    // Land cover on both sides of the seam.
    let mut land = horizon_earth::testing::MemoryLandCover::new();
    let files: std::collections::BTreeSet<_> = super::land_tests::files_near(10.0, 179.5)
        .into_iter()
        .chain(super::land_tests::files_near(10.0, -179.5))
        .collect();
    assert!(files.len() >= 2, "{files:?}");
    for file in files {
        land = land.with_classes(file, 384, 96, 2, patches);
    }
    LandRig::over(&mut s, rolling, std::sync::Arc::new(land))
}

/// The block row of latitude 10 on the test map.
fn z_at_lat10(g: &EarthGenerator) -> i32 {
    let m = g.field().projection().as_world_map().unwrap();
    (-10.0 / m.degrees_per_block()).floor() as i32
}

fn cube_blocks(g: &EarthGenerator, c: SectionPos) -> Box<[u32; 4096]> {
    let mut out = Box::new([0u32; 4096]);
    g.generate_blocking(c, &mut out);
    out
}

/// The cube y range around the surface of column `(x, z)`.
fn cube_ys(g: &EarthGenerator, x: i32, z: i32) -> std::ops::RangeInclusive<i32> {
    let s = g.surface_y_blocking(x, z).unwrap();
    (s >> 4) - 2..=(s >> 4) + 1
}

#[test]
fn cubes_are_the_same_on_every_lap_and_across_the_seam_without_land_cover() {
    let s = world_settings(0.0, 0.0);
    let dir = horizon_earth::testing::TempDir::new();
    let store = std::sync::Arc::new(horizon_earth::TileStore::new(
        dir.path(),
        std::sync::Arc::new(horizon_earth::testing::MemoryFetcher::new(rolling)),
        4096,
    ));
    let blocks =
        EarthBlocks::from_registry(crate::cubic::custom::testing::default_registry()).unwrap();
    let g = EarthGenerator::new(&s, store, blocks).unwrap();
    let p = period();
    let laps = p / 16;
    // Cubes across the seam (blocks p/2 - 16 .. p/2 + 15) and one in the middle of the map, at latitude 10.
    let cz = z_at_lat10(&g) >> 4;
    for cx in [(p / 2 - 16) >> 4, (p / 2) >> 4, (-p / 2 - 16) >> 4, 37] {
        for cy in cube_ys(&g, cx * 16 + 8, cz * 16 + 8) {
            let here = cube_blocks(&g, SectionPos::new(cx, cy, cz));
            for k in [-1, 1, 3] {
                let there = cube_blocks(&g, SectionPos::new(cx + k * laps, cy, cz));
                assert!(here[..] == there[..], "cube {cx},{cy},{cz} lap {k}");
            }
        }
    }
    // Column by column right at the seam: x = p/2 - 8 .. p/2 + 8 against -p/2 - 8 .. -p/2 + 8.
    let z = cz * 16 + 3;
    for dx in -8..=8 {
        let (east, west) = (p / 2 + dx, -p / 2 + dx);
        let se = g.surface_y_blocking(east, z).unwrap();
        assert_eq!(
            se,
            g.surface_y_blocking(west, z).unwrap(),
            "surface at seam {dx}"
        );
        for y in se - 6..=se + 2 {
            assert_eq!(
                g.block_at_blocking(east, y, z, 1),
                g.block_at_blocking(west, y, z, 1),
                "block at seam {dx}, y {y}"
            );
        }
    }
}

#[test]
fn land_cover_cubes_and_trees_are_the_same_on_every_lap_and_across_the_seam() {
    let rig = seam_rig();
    let g = &rig.generator;
    let p = period();
    let laps = p / 16;
    let cz = z_at_lat10(g) >> 4;
    let decor = FarDecor {
        trees: true,
        snow: true,
    };
    let mut kinds_seen = std::collections::HashSet::new();
    for cx in [(p / 2 - 16) >> 4, (p / 2) >> 4] {
        for cy in cube_ys(g, cx * 16 + 8, cz * 16 + 8) {
            let at = |cx: i32| {
                let c = SectionPos::new(cx, cy, cz);
                rig.loaded(|g| {
                    let mut out = Box::new([0u32; 4096]);
                    g.generate(c, &mut out)?;
                    g.decorate_cube(c, &mut out, decor)?;
                    Ok(out)
                })
            };
            let here = at(cx);
            kinds_seen.extend(here.iter().copied());
            for k in [-1, 1, 3] {
                assert!(
                    here[..] == at(cx + k * laps)[..],
                    "cube {cx},{cy},{cz} lap {k}"
                );
            }
        }
    }
    // The cubes hold more than one kind of block: the comparison is not of empty air.
    assert!(kinds_seen.len() > 3, "{kinds_seen:?}");
    // Column by column across the seam, with the classes' surfaces and kinds.
    let z = cz * 16 + 5;
    for dx in -8..=8 {
        let (east, west) = (p / 2 + dx, -p / 2 + dx);
        let a = rig.loaded(|g| g.columns_at(east, z, 1, 1));
        let b = rig.loaded(|g| g.columns_at(west, z, 1, 1));
        assert_eq!(a.surfaces, b.surfaces, "seam {dx}");
        for i in 0..256 {
            assert_eq!(a.kind(i), b.kind(i), "seam {dx} column {i}");
            assert_eq!(a.class(i), b.class(i), "seam {dx} column {i}");
        }
    }
}

#[test]
fn far_node_columns_are_the_same_on_every_lap() {
    let rig = seam_rig();
    let p = period();
    let z = z_at_lat10(&rig.generator);
    let decor = FarDecor {
        trees: true,
        snow: true,
    };
    for stride in [1, 4, 64] {
        // A node across the seam and one in the middle of the canonical map, and their copies laps away.
        for x0 in [p / 2 - 8 * stride, -p / 2 - 8 * stride, 100] {
            let read = |x0: i32| {
                rig.loaded(|g| {
                    let mut c = g.columns_at(x0, z, stride, stride)?;
                    if stride > 2 {
                        g.decorate_columns(&mut c, decor)?;
                    }
                    Ok(c)
                })
            };
            let here = read(x0);
            for k in [-1, 1, 3] {
                let there = read(x0 + k * p);
                assert_eq!(
                    here.surfaces, there.surfaces,
                    "stride {stride} x0 {x0} lap {k}"
                );
                for i in 0..256 {
                    assert_eq!(here.kind(i), there.kind(i));
                    assert_eq!(here.class(i), there.class(i));
                    if stride > 2 {
                        for lo in [
                            here.surfaces[i] - stride,
                            here.surfaces[i],
                            here.surfaces[i] + stride,
                        ] {
                            assert_eq!(
                                rig.generator.far_voxel(&here, i, lo),
                                rig.generator.far_voxel(&there, i, lo),
                                "stride {stride} x0 {x0} lap {k} column {i} voxel {lo}"
                            );
                        }
                    }
                }
            }
        }
    }
    // The far view's own read of a node by its index: a level 0 node is 16 blocks, so the copy one period
    // east is `period / 16` nodes on.
    let a = rig.loaded(|g| g.node_columns(0, (p / 2) >> 4, z >> 4));
    let b = rig.loaded(|g| g.node_columns(0, ((p / 2) >> 4) + p / 16, z >> 4));
    assert_eq!(a.surfaces, b.surfaces);
}

#[test]
fn the_column_hash_is_canonical_on_the_world_map_and_the_column_itself_on_a_local_map() {
    let world = seam_rig();
    let p = period();
    for x in [0, 1, p / 2 - 1, p / 2, -p / 2, 12_345] {
        let h = world.generator.hash_x(x);
        assert!((-p / 2..p / 2).contains(&h), "{x} -> {h}");
        for k in [-2, 1, 3] {
            assert_eq!(world.generator.hash_x(x + k * p), h);
        }
    }
    let local = LandRig::new(
        EarthSettings::local_at(super::tests::LAT0, super::tests::LON0),
        rolling,
        patches,
    );
    for x in [0, 1, -5, p, 3 * p + 7] {
        assert_eq!(local.generator.hash_x(x), x);
    }
}
