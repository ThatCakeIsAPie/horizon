//! Tests of the far view's coarse levels ([`super::coarse`]) over synthetic whole-world elevation and climate:
//! no network, no real data.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

use horizon_earth::projection::EARTH_RADIUS_M;
use horizon_earth::testing::{MemoryClimate, SMALL_CLIMATE_GRID, TempDir};
use horizon_earth::{ClimateFetcher, ClimateStore, ClimateVar, LandClass, TileId};

use super::coarse::COARSE_FROM_M;
use super::land_tests::LandRig;
use super::surface::SurfaceKind;
use super::*;

const LAT: f64 = 45.0;
const LON: f64 = 0.0;

/// A whole-world synthetic Earth, continuous everywhere (also across the antimeridian): one continent around
/// longitude 0 rising to 2 km, an ocean 4 km deep around longitude 180, ripples by latitude.
fn world(lat: f64, lon: f64) -> f64 {
    3000.0 * lon.to_radians().cos() - 1000.0 + 200.0 * (lat * 3.0).to_radians().sin()
}

/// A land-cover rig over [`world`] centred on `(lat, lon)` with the coarse path from [`COARSE_FROM_M`].
fn rig_at(lat: f64, lon: f64) -> LandRig {
    // The local map: these tests follow its laps and its poles (the world map's are below).
    let rig = LandRig::new(EarthSettings::local_at(lat, lon), world, |_, _| 10);
    rig.generator.set_coarse_from_m(COARSE_FROM_M);
    rig
}

/// The block column index of the node at `level` holding the block `(x, z)`.
fn node_at(level: u32, x: i64, z: i64) -> (i32, i32) {
    let size = 16_i64 << level;
    (x.div_euclid(size) as i32, z.div_euclid(size) as i32)
}

/// Every tile id a read named before it answered, loading them as it goes.
fn asked(
    rig: &LandRig,
    read: impl Fn(&EarthGenerator) -> Result<far::NodeColumns, NotReady>,
) -> (far::NodeColumns, BTreeSet<TileId>) {
    let mut ids = BTreeSet::new();
    for _ in 0..50 {
        match read(&rig.generator) {
            Ok(cols) => return (cols, ids),
            Err(missing) => {
                assert!(
                    !missing.tiles.is_empty(),
                    "a coarse read lacking no tiles waits for nothing"
                );
                for &id in &missing.tiles {
                    ids.insert(id);
                    rig.store.load(id).unwrap();
                }
            }
        }
    }
    panic!("a coarse read never became ready");
}

/// The coarse sea mask built from the loaded set.
fn prepared(rig: &LandRig) {
    let missing = rig.generator.coarse_tiles_missing((0, 0));
    for id in missing {
        rig.store.load(id).unwrap();
    }
    rig.generator.prepare_coarse().unwrap();
    assert!(rig.generator.coarse_ready());
}

#[test]
fn the_data_level_follows_the_voxel_size() {
    let rig = rig_at(LAT, LON);
    let g = &rig.generator;
    assert!(!g.is_coarse_step(1));
    assert!(!g.is_coarse_step(2048));
    assert!(g.is_coarse_step(4096));
    assert!(g.is_coarse_step(1 << 22));
    // The zoom falls with the step: a level-20 voxel (1000 km) reads zoom 0.
    let zooms: Vec<u8> = (12..=22).map(|l| g.zoom_for_step(1 << l)).collect();
    assert!(zooms.windows(2).all(|w| w[1] <= w[0]), "{zooms:?}");
    assert!(zooms[0] <= 6, "{zooms:?}");
    assert_eq!(g.zoom_for_step(1 << 20), 0);
    // Without land cover the elevation-only far view stays as it is.
    let mut off = rig.settings.clone();
    off.land_cover = false;
    let plain = EarthGenerator::new(&off, rig.store.clone(), rig.blocks).unwrap();
    assert!(!plain.is_coarse_step(1 << 20));
}

#[test]
fn a_level_20_node_needs_only_a_handful_of_coarse_tiles_and_no_land_cover() {
    let rig = rig_at(LAT, LON);
    prepared(&rig);
    let before = rig.land.fetch_count();
    // A node far out (5,000 km east, 3,000 km south) at level 20, and nodes at every coarse level.
    for level in 12..=22_u32 {
        let (nx, nz) = node_at(level, 5_000_000, 3_000_000);
        let (cols, ids) = asked(&rig, |g| g.node_columns(level, nx, nz));
        let zoom = rig.generator.zoom_for_step(1 << level);
        assert!(ids.iter().all(|id| id.z == zoom), "level {level}: {ids:?}");
        if level >= 20 {
            assert!(ids.len() <= 4, "level {level} asked {} tiles", ids.len());
        }
        assert!(ids.len() <= 16, "level {level} asked {} tiles", ids.len());
        assert!(
            cols.coarse_biome(0).is_some(),
            "level {level} took the coarse path"
        );
        assert!(
            rig.generator
                .biomes_ready(nx << (level + 4), nz << (level + 4), 1 << level)
                .is_ok()
        );
    }
    assert_eq!(
        rig.land.fetch_count(),
        before,
        "the coarse levels read no land cover"
    );
    assert!(rig.generator.take_land_requests().is_empty());
}

#[test]
fn a_coarse_node_without_its_data_is_later_and_never_waits() {
    let rig = rig_at(LAT, LON);
    let (nx, nz) = node_at(16, 2_000_000, 0);
    // The elevation first, then the sea mask's tiles: each time "later", naming what to fetch, at once.
    let started = Instant::now();
    let first = rig.generator.node_columns(16, nx, nz).unwrap_err();
    assert!(!first.tiles.is_empty());
    for &id in &first.tiles {
        rig.store.load(id).unwrap();
    }
    let second = rig.generator.node_columns(16, nx, nz).unwrap_err();
    assert!(
        second.tiles.len() > 100,
        "the mask's tiles: {}",
        second.tiles.len()
    );
    assert!(
        second
            .tiles
            .iter()
            .all(|id| id.z <= horizon_earth::COARSE_PREFETCH_ZOOM)
    );
    assert!(started.elapsed() < Duration::from_secs(2));
    assert!(!rig.generator.coarse_ready());
}

/// [`world`] with a climate everywhere of `t` degrees and `p` millimetres.
fn climate_rig(t: f32, p: f32) -> (LandRig, Arc<MemoryClimate>, EarthGenerator, TempDir) {
    climate_rig_by_level(move |_| t, p, 1)
}

/// The raw value of a temperature in degrees.
fn raw_temperature(t: f32) -> u16 {
    ((t + 273.15) * 10.0).round() as u16
}

/// [`climate_rig`] whose temperature is `t(level)` on each of the file's levels (0 the finest, 111 km a pixel
/// in the miniature grid, then `overviews` each twice as coarse).
fn climate_rig_by_level(
    t: impl Fn(usize) -> f32 + 'static,
    p: f32,
    overviews: usize,
) -> (LandRig, Arc<MemoryClimate>, EarthGenerator, TempDir) {
    let mut rig = rig_at(LAT, LON);
    rig.settings.climate = true;
    let raw_p = p.round() as u16;
    let climate = Arc::new(
        MemoryClimate::new()
            .with_raw(
                ClimateVar::Temperature,
                64,
                overviews,
                move |level, _, _| raw_temperature(t(level)),
            )
            .with_raw(ClimateVar::Precipitation, 64, overviews, move |_, _, _| {
                raw_p
            }),
    );
    let dir = TempDir::new();
    let store = Arc::new(ClimateStore::with_grid(dir.path(), 8, SMALL_CLIMATE_GRID));
    let fetcher: Arc<dyn ClimateFetcher> = climate.clone();
    let source = rig.settings.climate_source(store, fetcher).unwrap();
    let generator = EarthGenerator::new(&rig.settings, rig.store.clone(), rig.blocks)
        .unwrap()
        .with_land_cover(rig.source.clone())
        .with_climate(source);
    generator.set_coarse_from_m(COARSE_FROM_M);
    (rig, climate, generator, dir)
}

#[test]
fn a_coarse_node_lacking_climate_is_later_asks_for_it_and_never_fetches() {
    let (rig, climate, g, _dir) = climate_rig(5.0, 900.0);
    prepared(&rig);
    g.prepare_coarse().unwrap();
    let (nx, nz) = node_at(14, 1_000_000, 0);
    let mut answered = None;
    for _ in 0..50 {
        let fetched = climate.fetch_count();
        let read = g.node_columns(14, nx, nz);
        assert_eq!(climate.fetch_count(), fetched, "a far read never fetches");
        match read {
            Ok(cols) => {
                answered = Some(cols);
                break;
            }
            Err(missing) => {
                for &id in &missing.tiles {
                    rig.store.load(id).unwrap();
                }
                let wanted = g.take_climate_requests();
                if missing.tiles.is_empty() {
                    assert!(!wanted.is_empty(), "a node waiting for climate names it");
                }
                let source = g.climate_source().unwrap();
                for fetch in wanted {
                    source.satisfy(&fetch).unwrap();
                }
            }
        }
    }
    let cols = answered.expect("ready once the climate came");
    // 5 C and 900 mm on land is humid temperate: trees.
    let land: Vec<usize> = (0..256)
        .filter(|&i| cols.classes.as_ref().unwrap()[i] != LandClass::Water)
        .collect();
    assert!(!land.is_empty());
    assert!(
        land.iter()
            .all(|&i| cols.classes.as_ref().unwrap()[i] == LandClass::Tree)
    );
    // The whole-world climate set the prefetcher asks for at world load.
    assert!(!g.coarse_climate_needs().is_empty() || climate.fetch_count() > 0);
}

#[test]
fn the_sea_at_coarse_levels_is_water_topped_at_the_sea_level() {
    let rig = rig_at(LAT, LON);
    prepared(&rig);
    let sea = rig.generator.sea_level();
    // Nodes in the ocean around longitude 180 (about 14,000 km west at 45 N) and on the coast at +-90.
    let lap = (std::f64::consts::PI * EARTH_RADIUS_M * LAT.to_radians().cos()) as i64;
    for (level, x) in [
        (14_u32, -lap / 2),
        (16, -lap + 100_000),
        (18, lap / 2),
        (12, -lap + 1_000_000),
    ] {
        let (nx, nz) = node_at(level, x, 0);
        let (cols, _) = asked(&rig, |g| g.node_columns(level, nx, nz));
        let mut water = 0;
        for i in 0..cols.surfaces.len() {
            let (bx, bz) = cols.block_of(i);
            let p = rig
                .generator
                .field()
                .projection()
                .to_lat_lon(f64::from(bx) + 0.5, f64::from(bz) + 0.5);
            if world(p.lat, p.lon) < -300.0 {
                water += 1;
                assert!(
                    matches!(cols.kind(i), SurfaceKind::Water { .. }),
                    "level {level} column {i} ({:.1}, {:.1}) is {:?}",
                    p.lat,
                    p.lon,
                    cols.kind(i)
                );
                assert_eq!(cols.surfaces[i], sea - 1, "level {level} column {i}");
                assert_eq!(cols.classes.as_ref().unwrap()[i], LandClass::Water);
            }
        }
        assert!(water > 0, "level {level} at {x} has sea");
    }
}

#[test]
fn coarse_and_fine_heights_agree_on_average_at_a_mid_level() {
    let rig = rig_at(LAT, LON);
    prepared(&rig);
    // A level-12 node (65 km, 4 km voxels) on the continent's slope, against the fine field read at 256 m.
    let (nx, nz) = node_at(12, 600_000, 200_000);
    let (cols, _) = asked(&rig, |g| g.node_columns(12, nx, nz));
    let coarse: f64 = cols.surfaces.iter().map(|&s| f64::from(s)).sum::<f64>() / 256.0;
    let field = rig.generator.field();
    let zoom = field.zoom_for(256.0);
    let (x0, z0) = (nx << 16, nz << 16);
    let mut sum = 0.0;
    let mut n = 0.0;
    for j in 0..64 {
        for i in 0..64 {
            let (x, z) = (x0 + i * 1024 + 512, z0 + j * 1024 + 512);
            sum += f64::from(field.surface_y_blocking(x, z, zoom).unwrap().unwrap());
            n += 1.0;
        }
    }
    let fine = sum / n;
    let relief = cols.surfaces.iter().max().unwrap() - cols.surfaces.iter().min().unwrap();
    assert!(
        (coarse - fine).abs() <= 10.0 + 0.05 * f64::from(relief),
        "coarse {coarse:.1} fine {fine:.1} relief {relief}"
    );
}

#[test]
fn coarse_columns_over_the_poles_and_the_antimeridian_are_finite_and_continuous() {
    for (lat0, lon0) in [(45.0, 170.0), (80.0, 0.0), (-80.0, 179.0)] {
        let rig = rig_at(lat0, lon0);
        prepared(&rig);
        let r = EARTH_RADIUS_M;
        // North pole, south pole, the antimeridian, and a node a full lap east.
        let to_pole = ((90.0 - lat0).to_radians() * r) as i64;
        let to_south = ((90.0 + lat0).to_radians() * r) as i64;
        let to_180 = ((180.0 - lon0).to_radians() * r * lat0.to_radians().cos()) as i64;
        let lap = (2.0 * std::f64::consts::PI * r * lat0.to_radians().cos()) as i64;
        for (level, x, z) in [
            (14_u32, 0, -to_pole),
            (16, 0, -to_pole - 500_000),
            (14, 0, to_south),
            (14, to_180, 0),
            (18, to_180, 0),
            (15, lap + to_180, 0),
            (21, 0, 0),
            (22, 30_000_000, -20_000_000),
        ] {
            let (nx, nz) = node_at(level, x, z);
            let (cols, _) = asked(&rig, |g| g.node_columns(level, nx, nz));
            let sea = rig.generator.sea_level();
            for (i, &s) in cols.surfaces.iter().enumerate() {
                assert!(
                    (s - sea).abs() < 20_000,
                    "({lat0}, {lon0}) level {level}: column {i} at {s}"
                );
            }
            // Neighbouring columns differ by no more than the synthetic world's own relief between them.
            let step = f64::from(cols.step);
            let most = (4000.0_f64).min(1.0 + step * 3000.0 / (r * 0.3)) + 2.0 * 200.0 + 50.0;
            for i in 0..256 {
                for j in [i + 1, i + 16] {
                    if j < 256 && (j != i + 1 || i % 16 != 15) {
                        let d = f64::from((cols.surfaces[i] - cols.surfaces[j]).abs());
                        let water = matches!(cols.kind(i), SurfaceKind::Water { .. })
                            != matches!(cols.kind(j), SurfaceKind::Water { .. });
                        assert!(
                            water || d <= most.max(4500.0),
                            "({lat0}, {lon0}) level {level}: columns {i}, {j} differ by {d}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn a_coarse_node_costs_well_under_a_millisecond_once_its_data_is_local() {
    let rig = rig_at(LAT, LON);
    prepared(&rig);
    let mut nodes = Vec::new();
    for level in [12_u32, 14, 16, 18, 20] {
        for k in 0..8_i64 {
            let (nx, nz) = node_at(level, 1_000_000 + k * (16 << level), -500_000);
            asked(&rig, |g| g.node_columns(level, nx, nz));
            nodes.push((level, nx, nz));
        }
    }
    let started = Instant::now();
    for &(level, nx, nz) in &nodes {
        rig.generator.node_columns(level, nx, nz).unwrap();
    }
    let per = started.elapsed().as_secs_f64() * 1000.0 / nodes.len() as f64;
    eprintln!("coarse node: {per:.3} ms (debug build)");
    // A debug build is ten or more times slower than the game's; the release figure is in the notes.
    assert!(per < 20.0, "{per} ms a node");
}

/// The world map (earth/worldmap): the coarse path repeats every lap east-west, bit for bit, and ends at the
/// pole lines as the fine path does (nothing past them).
#[test]
fn coarse_columns_on_the_world_map_repeat_every_lap_and_end_at_the_poles() {
    let rig = LandRig::new(EarthSettings::at(45.0, 170.0), world, |_, _| 10);
    rig.generator.set_coarse_from_m(COARSE_FROM_M);
    prepared(&rig);
    let period = rig.generator.field().projection().period().expect("a world map");
    for level in [12_u32, 14] {
        let size = 16_i64 << level;
        let (nx, nz) = node_at(level, 3 * size, -2 * size);
        let laps = (period / size) as i32;
        let (a, _) = asked(&rig, |g| g.node_columns(level, nx, nz));
        let (b, _) = asked(&rig, |g| g.node_columns(level, nx + laps, nz));
        let (c, _) = asked(&rig, |g| g.node_columns(level, nx - 2 * laps, nz));
        assert_eq!(a.surfaces, b.surfaces, "level {level}: a lap east");
        assert_eq!(a.surfaces, c.surfaces, "level {level}: two laps west");
        assert_eq!(a.classes, b.classes, "level {level}");
    }
    let pole = period / 4;
    let size = 16_i64 << 12;
    let (nx, nz) = node_at(12, 0, -pole - 3 * size);
    let (past, _) = asked(&rig, |g| g.node_columns(12, nx, nz));
    assert!(
        past.surfaces
            .iter()
            .all(|&s| s == super::polar::VOID_SURFACE_Y),
        "nothing past the north pole line"
    );
}
/// The open sea at the coarse levels, voxel by voxel: the voxel holding the sea level is water, air is over it,
/// and from voxels taller than the sea is deep the voxel under it is already the bed. (That shape, a water
/// layer over its bed, is what a parent node merges from its children: `lod::cube::downsample` keeps it water.)
#[test]
fn a_coarse_voxel_over_the_open_sea_is_water_at_the_sea_level_over_its_bed() {
    let rig = rig_at(LAT, LON);
    prepared(&rig);
    let g = &rig.generator;
    let b = rig.blocks;
    let sea = g.sea_level();
    let lap = (std::f64::consts::PI * EARTH_RADIUS_M * LAT.to_radians().cos()) as i64;
    for level in [12_u32, 14, 16, 18] {
        // Around longitude 180: the ocean, about 4 km deep.
        let (nx, nz) = node_at(level, -lap + 100_000, 0);
        let (cols, _) = asked(&rig, |g| g.node_columns(level, nx, nz));
        let step = 1_i32 << level;
        let top_lo = EarthGenerator::voxel_floor(sea - 1, step);
        let mut seen = 0;
        for i in 0..256 {
            if !cols.kind(i).is_water() {
                continue;
            }
            seen += 1;
            assert_eq!(cols.surfaces[i], sea - 1, "level {level} column {i}");
            assert_eq!(
                g.far_voxel(&cols, i, top_lo),
                b.water,
                "level {level} column {i}"
            );
            assert_eq!(g.far_voxel(&cols, i, top_lo + step), b.air);
            if step >= 16384 {
                assert_eq!(g.far_voxel(&cols, i, top_lo - step), b.stone);
            }
        }
        assert!(
            seen >= 200,
            "level {level}: {seen} sea columns in the open ocean"
        );
    }
}

/// Neighbouring coarse levels agree on the coast: where the four level-13 columns under a level-14 column are
/// all sea, or all land, the level-14 column is the same (but for a handful right on the line, where the two
/// levels read different zooms).
#[test]
fn neighbouring_coarse_levels_agree_on_the_coast() {
    // The synthetic continent's east coast runs near longitude 73.4 at this latitude (3000 cos(lon) is 1000
    // less the ripple): a world centred 1.6 degrees west of it has the coast through the middle of the
    // level-14 node at the origin (262 km, 3.3 degrees wide).
    let rig = rig_at(LAT, 71.83);
    prepared(&rig);
    let (px, pz) = (0, 0);
    let (parent, _) = asked(&rig, |g| g.node_columns(14, px, pz));
    let children: Vec<far::NodeColumns> = (0..4)
        .map(|c| {
            asked(&rig, |g| {
                g.node_columns(13, px * 2 + (c & 1), pz * 2 + (c >> 1))
            })
            .0
        })
        .collect();
    let wet = |cols: &far::NodeColumns, i: usize| cols.kind(i).is_water();
    let sea = (0..256).filter(|&i| wet(&parent, i)).count();
    assert!(
        sea > 20 && sea < 236,
        "the node holds the coast: {sea} sea columns"
    );
    let (mut unanimous, mut differ) = (0, 0);
    for j in 0..16 {
        for i in 0..16 {
            let child = &children[(i >> 3) | ((j >> 3) << 1)];
            let (cx, cz) = ((i & 7) * 2, (j & 7) * 2);
            let under = [(0, 0), (1, 0), (0, 1), (1, 1)]
                .iter()
                .filter(|(a, b)| wet(child, (cz + b) << 4 | (cx + a)))
                .count();
            if under == 0 || under == 4 {
                unanimous += 1;
                if wet(&parent, j << 4 | i) != (under == 4) {
                    differ += 1;
                }
            }
        }
    }
    assert!(unanimous > 200, "{unanimous}");
    assert!(
        differ <= 4,
        "{differ} of {unanimous} columns differ between the levels"
    );
}

/// The columns of a coarse node read by `g` (a generator with a climate), once the tiles and the climate it
/// asks for are in, as the downloader brings them.
fn with_climate(
    rig: &LandRig,
    g: &EarthGenerator,
    level: u32,
    nx: i32,
    nz: i32,
) -> far::NodeColumns {
    for _ in 0..50 {
        match g.node_columns(level, nx, nz) {
            Ok(cols) => return cols,
            Err(missing) => {
                for &id in &missing.tiles {
                    rig.store.load(id).unwrap();
                }
                let source = g.climate_source().unwrap();
                for fetch in g.take_climate_requests() {
                    source.satisfy(&fetch).unwrap();
                }
            }
        }
    }
    panic!("a coarse read with climate never became ready");
}

/// Coarse levels agree on the climate: voxels wider than [`COARSE_CLIMATE_MAX_M`] read it at that size, not at
/// the overview of their own, so a biome boundary is in the same place at every top level (it moved between
/// levels, and the sea's colour and the land's cover changed in node-size squares). Here the finest climate
/// level is frozen and every overview warm: a level-18 node (262 km voxels, which would read an overview) is
/// as frozen as a level-14 one.
#[test]
fn the_top_coarse_levels_read_the_same_climate() {
    use super::coarse::COARSE_CLIMATE_MAX_M;
    assert!(
        COARSE_CLIMATE_MAX_M < 111_000.0,
        "the miniature grid's finest level is 111 km"
    );
    let (rig, _climate, g, _dir) =
        climate_rig_by_level(|level| if level == 0 { -5.0 } else { 15.0 }, 900.0, 3);
    prepared(&rig);
    g.prepare_coarse().unwrap();
    for level in [14_u32, 16, 18] {
        let (nx, nz) = node_at(level, 4_300_000, 0);
        let cols = with_climate(&rig, &g, level, nx, nz);
        let land: Vec<usize> = (0..256)
            .filter(|&i| cols.class(i) != Some(LandClass::Water))
            .collect();
        assert!(
            land.len() > 10,
            "level {level}: {} land columns",
            land.len()
        );
        for i in land {
            let biome = cols.coarse_biome(i).unwrap();
            assert!(biome.snows(), "level {level} column {i} is {biome:?}");
        }
    }
}

/// A coarse voxel is the biome most of its footprint has: never the variant a third of the 2 km cells take
/// (sparse jungle among jungle, pine among spruce), which drew single voxels of it all over.
#[test]
fn a_coarse_column_never_takes_its_cells_variant_biome() {
    use super::biome::{Biome, variant_cell};
    use horizon_earth::{Climate, ClimateLookup, coarse_class};
    // A climate whose land has a variant, found from the rules themselves.
    let mut found = None;
    'search: for t in [25.0_f32, 20.0, 12.0, 4.0, -5.0] {
        for p in [2500.0_f32, 1800.0, 1200.0, 800.0, 400.0] {
            let class = coarse_class(300.0, f64::from(t), Some(f64::from(p)), false);
            let climate = Some(Climate {
                temperature_c: t,
                precipitation_mm: p,
            });
            if Biome::with_relief(class, 300.0, LAT, climate, true, 0.0)
                != Biome::with_relief(class, 300.0, LAT, climate, false, 0.0)
            {
                found = Some((t, p));
                break 'search;
            }
        }
    }
    let (t, p) = found.expect("some climate has a variant biome");
    let (rig, _climate, g, _dir) = climate_rig(t, p);
    prepared(&rig);
    g.prepare_coarse().unwrap();
    let level = 13_u32;
    // 55 degrees east on the synthetic continent: land under 1,500 m (a plateau has no variants).
    let (nx, nz) = node_at(level, 4_300_000, 0);
    let cols = with_climate(&rig, &g, level, nx, nz);
    let store = g.climate_source().unwrap().field().store().clone();
    let (mut checked, mut would_vary) = (0, 0);
    for i in 0..256 {
        let class = cols.class(i).unwrap();
        if class == LandClass::Water {
            continue;
        }
        let (bx, bz) = cols.block_of(i);
        let at = g
            .field()
            .projection()
            .to_lat_lon(f64::from(bx) + 0.5, f64::from(bz) + 0.5);
        let e = g
            .field()
            .vertical()
            .elevation_for_y(f64::from(cols.surfaces[i]));
        let ClimateLookup::Climate(c) = store.lookup(at.lat, at.lon, f64::from(1_i32 << level))
        else {
            panic!("the climate is local");
        };
        let middle = Biome::with_relief(class, e, at.lat, Some(c), false, 0.0);
        assert_eq!(cols.coarse_biome(i), Some(middle), "column {i}");
        checked += 1;
        if variant_cell(at.lat, at.lon)
            && Biome::with_relief(class, e, at.lat, Some(c), true, 0.0) != middle
        {
            would_vary += 1;
        }
    }
    assert!(checked > 100, "{checked} land columns");
    assert!(
        would_vary > 10,
        "{would_vary} columns' cells take a variant"
    );
}

/// Moss and lichen ground from afar is its mix's main block from 16-block voxels, not the column's pick
/// (tundra drew as green, grey and brown noise); finer voxels and the near world keep the pick.
#[test]
fn far_moss_ground_is_its_main_block_from_wide_voxels() {
    use super::cover::{MOSS_FAR, MOSS_FAR_FROM_STEP, MossTop};
    let rig = rig_at(LAT, LON);
    let g = &rig.generator;
    let b = rig.blocks;
    assert_eq!(MOSS_FAR, MossTop::Moss);
    let s = 1000;
    for pick in [
        MossTop::Gravel,
        MossTop::Stone,
        MossTop::Grass,
        MossTop::CoarseDirt,
    ] {
        let kind = SurfaceKind::Moss(pick);
        for step in [MOSS_FAR_FROM_STEP, 4096, 65536] {
            let top = EarthGenerator::far_surface(s, step, kind);
            let lo = EarthGenerator::voxel_floor(top, step);
            assert_eq!(
                g.voxel_block(lo, step, s, kind),
                b.moss_block,
                "{pick:?} at {step}"
            );
            assert_eq!(g.voxel_block(lo + step, step, s, kind), b.air);
        }
        // Finer: the column's own top.
        let step = MOSS_FAR_FROM_STEP / 2;
        let top = EarthGenerator::far_surface(s, step, kind);
        let lo = EarthGenerator::voxel_floor(top, step);
        assert_eq!(
            g.voxel_block(lo, step, s, kind),
            g.block_for(s, s, kind),
            "{pick:?} under the step"
        );
        assert_ne!(g.block_for(s, s, kind), b.moss_block);
    }
}
