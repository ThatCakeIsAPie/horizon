//! The poles of the world map: the polar ice band past the end of the elevation data (85.05 degrees) and
//! nothing past the pole lines.

use std::sync::Arc;

use horizon_core::position::SectionPos;
use horizon_earth::testing::{MemoryFetcher, TempDir};
use horizon_earth::{TileStore, WorldMap};

use super::land_tests::LandRig;
use super::polar::{PolarRow, VOID_SURFACE_Y};
use super::worldmap_tests::{MPB, period, world_settings};
use super::*;
use crate::cubic::custom::testing::default_registry;

/// Far north: deep sea west of -90, shallow sea from -90 to 0, land at 1,800 m east of 0. Far south: land at
/// 600 m west of 0, a 3,500 m plateau east of it. In between rolling ground.
fn poles(lat: f64, lon: f64) -> f64 {
    if lat > 80.0 {
        if lon < -90.0 {
            -800.0
        } else if lon < 0.0 {
            -100.0
        } else {
            1800.0
        }
    } else if lat < -80.0 {
        if lon < 0.0 { 600.0 } else { 3500.0 }
    } else {
        super::worldmap_tests::rolling(lat, lon)
    }
}

struct Plain {
    generator: EarthGenerator,
    fetcher: Arc<MemoryFetcher>,
    blocks: EarthBlocks,
    _dir: TempDir,
}

/// A world-map generator without land cover over [`poles`].
fn plain() -> Plain {
    let dir = TempDir::new();
    let fetcher = Arc::new(MemoryFetcher::new(poles));
    let store = Arc::new(TileStore::new(dir.path(), fetcher.clone(), 4096));
    let blocks = EarthBlocks::from_registry(default_registry()).unwrap();
    let generator = EarthGenerator::new(&world_settings(0.0, 0.0), store, blocks).unwrap();
    Plain {
        generator,
        fetcher,
        blocks,
        _dir: dir,
    }
}

fn map() -> WorldMap {
    WorldMap::new(MPB)
}

/// The block row whose middle is nearest latitude `lat`.
fn row(lat: f64) -> i32 {
    (-lat / map().degrees_per_block() - 0.5).round() as i32
}

/// The block column whose middle is nearest longitude `lon`.
fn col(lon: f64) -> i32 {
    (lon / map().degrees_per_block() - 0.5).round() as i32
}

fn pole() -> i32 {
    map().pole_block_z() as i32
}

#[test]
fn rows_are_the_map_then_polar_ice_then_nothing() {
    let p = plain();
    let g = &p.generator;
    let pole = pole();
    assert_eq!(pole * 4, period());
    for lat in [0.0, 45.0, -60.0, 84.9, -84.9] {
        assert_eq!(g.polar_row(row(lat)), PolarRow::Map, "{lat}");
    }
    for lat in [85.2, 86.0, 89.9, -86.0, -89.9] {
        assert_eq!(g.polar_row(row(lat)), PolarRow::Ice, "{lat}");
    }
    // The pole lines: the last rows of the map are ice, the next ones are past the pole.
    assert_eq!(g.polar_row(-pole), PolarRow::Ice);
    assert_eq!(g.polar_row(pole - 1), PolarRow::Ice);
    for z in [
        -pole - 1,
        -12_000,
        -1_000_000,
        pole,
        20_000,
        i32::MAX,
        i32::MIN,
    ] {
        assert_eq!(g.polar_row(z), PolarRow::Past, "{z}");
    }
    // The band starts exactly where the data ends.
    let edge = (0..pole)
        .find(|&z| g.polar_row(z) == PolarRow::Ice)
        .unwrap();
    let lat = |z: i32| g.lat_lon_at(0, z).0;
    assert!(lat(edge).abs() > horizon_earth::projection::MAX_LATITUDE);
    assert!(lat(edge - 1).abs() <= horizon_earth::projection::MAX_LATITUDE);
    // A local map has no poles.
    let local = super::land_tests::LandRig::level(45.0, 100.0, 30);
    for z in [-1_000_000, 0, 20_000_000] {
        assert_eq!(local.generator.polar_row(z), PolarRow::Map);
    }
}

#[test]
fn latitudes_and_heights_stay_finite_up_to_the_pole_and_past_it() {
    let p = plain();
    let g = &p.generator;
    let pole = pole();
    for z in [
        row(86.0),
        row(89.9),
        -pole,
        pole - 1,
        -pole - 1,
        -12_000,
        pole,
        20_000,
        i32::MIN / 4,
    ] {
        for x in [0, col(179.99), col(-180.0), 3 * period() + 5] {
            let (lat, lon) = g.lat_lon_at(x, z);
            assert!(lat.is_finite() && lon.is_finite(), "{x},{z}");
            assert!((-90.0..=90.0).contains(&lat), "{x},{z}: {lat}");
            let s = g.surface_y_blocking(x, z).unwrap();
            if g.polar_row(z) == PolarRow::Past {
                assert_eq!(s, VOID_SURFACE_Y);
            } else {
                // The band reads the last data row: the far north's or the far south's heights.
                assert!((-81..=351).contains(&s), "{x},{z}: {s}");
            }
        }
    }
}

#[test]
fn polar_sea_is_sea_ice_and_polar_land_an_ice_sheet() {
    let p = plain();
    let g = &p.generator;
    let b = &p.blocks;
    let z = row(87.0);
    let top = g.sea_level() - 1;
    // Deep sea: the sea's top block is ice, then packed ice to POLAR_SEA_ICE_DEPTH, then water down to the
    // sand bed at the last data row's floor (-800 m = -80 blocks), stone under the sand.
    let x = col(-120.0);
    // The surface is the ground under the water (the sea floor), as everywhere.
    let s = g.surface_y_blocking(x, z).unwrap();
    assert!((-82..=-78).contains(&s), "{s}");
    let block = |y: i32| g.block_at_blocking(x, y, z, 1);
    assert_eq!(block(top + 1), b.air);
    assert_eq!(block(top), b.far.ice);
    for d in polar::POLAR_SEA_ICE_TOP..polar::POLAR_SEA_ICE_DEPTH {
        assert_eq!(block(top - d as i32), b.packed_ice, "{d} under the top");
    }
    assert_eq!(block(top - polar::POLAR_SEA_ICE_DEPTH as i32), b.water);
    let floor = (-82..-60).find(|&y| block(y) == b.water).unwrap() - 1;
    assert!((-82..=-78).contains(&floor), "{floor}");
    assert_eq!(block(floor), b.sand);
    assert_eq!(block(floor - 10), b.stone);
    // Land: snow on top, packed ice under it, stone under the ice.
    let x = col(90.0);
    let s = g.surface_y_blocking(x, z).unwrap();
    assert!((178..=182).contains(&s), "{s}");
    let block = |y: i32| g.block_at_blocking(x, y, z, 1);
    assert_eq!(block(s + 1), b.air);
    assert_eq!(block(s), b.snow_block);
    for y in s - surface::GLACIER_ICE_DEPTH as i32..s {
        assert_eq!(block(y), b.packed_ice, "y {y}");
    }
    assert_eq!(block(s - surface::GLACIER_ICE_DEPTH as i32 - 1), b.stone);
    // The far columns say the same.
    let cols = loaded(g, |g| g.columns_at(x - 8, z - 8, 1, 1));
    assert_eq!(cols.kind(8 * 16 + 8), SurfaceKind::Glacier);
    let cols = loaded(g, |g| g.columns_at(col(-120.0) - 8, z - 8, 1, 1));
    assert!(matches!(cols.kind(8 * 16 + 8), SurfaceKind::SeaIce { .. }));
    // A whole cube at the sea's top holds the ice: a box there is not proven water.
    let (cx, cz) = (col(-120.0) >> 4, z >> 4);
    let mut cube = [0u32; 4096];
    g.generate_blocking(SectionPos::new(cx, top >> 4, cz), &mut cube);
    let ly = (top & 15) as usize;
    assert_eq!(cube[ly << 8], b.far.ice);
    if ly >= polar::POLAR_SEA_ICE_DEPTH as usize {
        assert_eq!(
            cube[(ly - polar::POLAR_SEA_ICE_DEPTH as usize) << 8],
            b.water
        );
    }
    assert_ne!(
        g.classify_box_blocking(
            [cx * 16, top - 15, cz * 16],
            [cx * 16 + 15, top, cz * 16 + 15],
            1
        ),
        Fill::Water
    );
}

/// `read` once every elevation tile it lacks is loaded.
fn loaded<T>(g: &EarthGenerator, read: impl Fn(&EarthGenerator) -> Result<T, NotReady>) -> T {
    for _ in 0..200 {
        match read(g) {
            Ok(v) => return v,
            Err(missing) => {
                for &id in &missing.tiles {
                    g.field().store().load(id).unwrap();
                }
            }
        }
    }
    panic!("never ready");
}

/// The first block row, a multiple of 16, of 16 rows past the north pole; of 16 past the south pole; both
/// clear of the pole walls (the first row past each pole line).
fn past_rows() -> [i32; 2] {
    let pole = pole();
    [(((-pole - 1) >> 4) - 1) * 16, ((pole >> 4) + 1) * 16]
}

#[test]
fn nothing_is_past_the_pole_and_nothing_is_read_for_it() {
    let p = plain();
    let g = &p.generator;
    let b = &p.blocks;
    let pole = pole();
    for z in [-pole - 1, -pole - 16, -12_000, pole, pole + 15, 20_000] {
        for x in [0, col(90.0), col(-120.0), period() * 2 + 3] {
            for y in [-200, -81, -1, 0, 100, 400] {
                assert_eq!(g.block_at_blocking(x, y, z, 1), b.air, "{x},{y},{z}");
            }
        }
    }
    // Wholly past the pole nothing is fetched: a fresh generator answers there without one tile.
    let fresh = plain();
    let g = &fresh.generator;
    for z in past_rows() {
        let mut cube = [1u32; 4096];
        for cy in [-6, -1, 0, 3] {
            assert_eq!(
                g.generate(SectionPos::new(5, cy, z >> 4), &mut cube)
                    .unwrap(),
                Some(b.air)
            );
            assert!(cube.iter().all(|&id| id == b.air));
        }
        let cols = g.columns_at(160, z, 1, 1).unwrap();
        assert!(cols.surfaces.iter().all(|&s| s == VOID_SURFACE_Y));
        assert!((0..256).all(|i| cols.kind(i) == SurfaceKind::Void));
        assert_eq!(g.chunk_tops(10, z >> 4).unwrap(), vec![VOID_SURFACE_Y; 256]);
        assert_eq!(g.surface_y(3, z).unwrap(), VOID_SURFACE_Y);
        assert_eq!(
            g.classify_box([0, -64, z], [15, 63, z + 15]).unwrap(),
            Fill::Air
        );
    }
    // Far reads at a coarse stride wholly past a pole, and a far node of level 6 (1,024 blocks).
    for z in [-pole - 2048, pole + 1024] {
        assert!(
            g.surfaces_at(160, z, 64, 64)
                .unwrap()
                .iter()
                .all(|&s| s == VOID_SURFACE_Y)
        );
        let far = g.columns_at(160, z, 64, 64).unwrap();
        assert!((0..256).all(|i| far.kind(i) == SurfaceKind::Void));
    }
    let node_z = (-pole - 1024).div_euclid(1024);
    for y in [-1, 0] {
        assert_eq!(g.classify_node(6, 0, y, node_z).unwrap(), Fill::Air);
    }
    assert_eq!(fresh.fetcher.fetch_count(), 0);
}

#[test]
fn polar_columns_never_wait_for_land_cover_and_take_polar_biomes() {
    // Land cover files are served only near the origin (the equator): the polar band must not ask for any.
    let mut s = world_settings(0.0, 0.0);
    s.vegetation = true;
    let rig = LandRig::new(s, poles, |_, _| 10);
    let asked = rig.land.fetch_count();
    let z = row(87.0);
    for (lon, kind_is) in [(-120.0, "sea"), (-45.0, "sea"), (90.0, "land")] {
        let x = col(lon);
        let cols = rig.loaded(|g| g.columns_at(x - 8, z - 8, 1, 1));
        let i = 8 * 16 + 8;
        match kind_is {
            "sea" => assert!(
                matches!(cols.kind(i), SurfaceKind::SeaIce { .. }),
                "{lon}: {:?}",
                cols.kind(i)
            ),
            _ => assert_eq!(cols.kind(i), SurfaceKind::Glacier, "{lon}"),
        }
        // A far node in the band, decorated: no trees on ice.
        let far = rig.loaded(|g| {
            let mut c = g.columns_at(x - 8 * 16, z - 8 * 16, 16, 16)?;
            g.decorate_columns(
                &mut c,
                FarDecor {
                    trees: true,
                    snow: true,
                },
            )?;
            Ok(c)
        });
        assert!(
            (0..256).all(|i| !matches!(far.kind(i), SurfaceKind::Grass | SurfaceKind::Moss(_)))
        );
    }
    // Past the pole too.
    let far = rig.generator.columns_at(0, past_rows()[0], 1, 1).unwrap();
    assert!((0..256).all(|i| far.kind(i) == SurfaceKind::Void));
    assert_eq!(
        rig.land.fetch_count(),
        asked,
        "the polar band asked for land cover"
    );
    // Biomes by height: deep and shallow polar sea, snowy slopes on the 1,800 m land, frozen peaks on the
    // 3,500 m plateau and snowy plains on the 600 m land in the south.
    let biome = |lon: f64, lat: f64| {
        rig.generator
            .biome_at_quart_blocking(col(lon) >> 2, row(lat) >> 2)
    };
    assert_eq!(biome(-120.0, 87.0), Biome::DeepFrozenOcean);
    assert_eq!(biome(-45.0, 87.0), Biome::FrozenOcean);
    assert_eq!(biome(90.0, 87.0), Biome::SnowySlopes);
    assert_eq!(biome(90.0, -87.0), Biome::FrozenPeaks);
    assert_eq!(biome(-90.0, -87.0), Biome::SnowyPlains);
    assert_eq!(
        rig.land.fetch_count(),
        asked,
        "a polar biome asked for land cover"
    );
    // Nothing grows on the ice.
    use crate::cubic::custom::vegetation::VegetationMask;
    let mask = EarthVegetationMask::new(Arc::new(rig.generator));
    assert!(!mask.allows(col(90.0), row(87.0), "minecraft:oak"));
    assert!(!mask.allows(col(90.0), past_rows()[1], "minecraft:oak"));
}

#[test]
fn a_barrier_wall_stands_one_row_past_each_pole_line_the_whole_height() {
    let p = plain();
    let g = &p.generator;
    let b = &p.blocks;
    let pole = pole();
    let rows = polar::pole_wall_rows(g.field().projection()).unwrap();
    assert_eq!(rows, [-pole - 1, pole]);
    for z in rows {
        for cy in [-6, 0, 3, 200_000] {
            for cx in [0, 7, (period() >> 4) * 2 + 1] {
                let mut cube = [0u32; 4096];
                assert_eq!(
                    g.generate_blocking(SectionPos::new(cx, cy, z >> 4), &mut cube),
                    None
                );
                let lz = (z & 15) as usize;
                for y in 0..16 {
                    for x in 0..16 {
                        assert_eq!(cube[y << 8 | lz << 4 | x], b.barrier, "{cx},{cy},{z}");
                    }
                }
                // The rows past the wall are air; the map's own rows are terrain or air, never the wall.
                for lz2 in (0..16).filter(|&l| l != lz) {
                    assert!(
                        (0..256).all(|i| cube[(i >> 4) << 8 | lz2 << 4 | (i & 15)] != b.barrier)
                    );
                }
            }
        }
        // A box holding the wall is not proven air.
        assert_ne!(
            g.classify_box_blocking([0, 1000, z], [15, 1015, z], 1),
            Fill::Air
        );
    }
    // A local map has no walls.
    let local = super::land_tests::LandRig::level(45.0, 100.0, 30);
    assert_eq!(
        polar::pole_wall_rows(local.generator.field().projection()),
        None
    );
}
