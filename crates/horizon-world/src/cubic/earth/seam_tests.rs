//! The near/far seam of an Earth world over synthetic terrain (no network): the ground the far view draws beside
//! the near cubes stands at the near cubes' own heights. Beside the loaded cubes the plan draws single cubes
//! (level 0): the generator's cubes when made whole, and in the coarse pass first the columns' surfaces
//! ([`EarthGenerator::surfaces_at`] at one block, [`EarthGenerator::far_surface`] at step 1). Both must be the
//! near tops exactly; level 1 and 2 voxels round the same ground to their step, with no bias.

use std::sync::Arc;
use std::time::Duration;

use horizon_core::position::SectionPos;
use horizon_earth::TileStore;
use horizon_earth::testing::{MemoryFetcher, TempDir};

use super::tests::{LAT0, LON0, terrain};
use super::*;
use crate::cubic::custom::testing::default_registry;

struct Rig {
    store: Arc<TileStore>,
    generator: EarthGenerator,
    blocks: EarthBlocks,
    _dir: TempDir,
}

fn rig() -> Rig {
    let dir = TempDir::new();
    let fetcher = Arc::new(MemoryFetcher::new(terrain));
    let store = Arc::new(TileStore::new(dir.path(), fetcher, 256));
    let blocks = EarthBlocks::from_registry(default_registry()).unwrap();
    let generator = EarthGenerator::new(&EarthSettings::local_at(LAT0, LON0), store.clone(), blocks)
        .unwrap()
        .with_retry(Duration::from_millis(5), Duration::from_millis(20));
    Rig {
        store,
        generator,
        blocks,
        _dir: dir,
    }
}

impl Rig {
    /// `surfaces_at`, its tiles loaded first when missing.
    fn surfaces(&self, x0: i32, z0: i32, stride: i32, zoom_step: i32) -> Vec<i32> {
        loop {
            match self.generator.surfaces_at(x0, z0, stride, zoom_step) {
                Ok(s) => return s,
                Err(missing) => {
                    for t in missing.tiles {
                        self.store.load(t).unwrap();
                    }
                }
            }
        }
    }
    /// The top ground block (not air, not water) of each column of chunk (`cx`, `cz`) in the generator's cubes.
    fn near_tops(&self, cx: i32, cz: i32) -> Vec<i32> {
        let s = self.generator.surface_y_blocking(cx * 16 + 8, cz * 16 + 8).unwrap();
        let top_cube = (s >> 4) + 3;
        let cubes: Vec<(i32, Box<[u32; 4096]>)> = (top_cube - 7..=top_cube)
            .rev()
            .map(|cy| {
                let mut out = Box::new([0u32; 4096]);
                self.generator.generate_blocking(SectionPos::new(cx, cy, cz), &mut out);
                (cy, out)
            })
            .collect();
        (0..256)
            .map(|i| {
                let (x, z) = (i & 15, i >> 4);
                for (cy, cube) in &cubes {
                    for y in (0..16).rev() {
                        let b = cube[y << 8 | z << 4 | x];
                        if b != self.blocks.air && b != self.blocks.water {
                            return cy * 16 + y as i32;
                        }
                    }
                }
                panic!("no ground in the cubes searched at chunk ({cx}, {cz})")
            })
            .collect()
    }
}

#[test]
fn the_far_ground_at_the_seam_stands_at_the_near_cubes_heights() {
    let rig = rig();
    let sea = rig.generator.sea_level();
    let (mut columns, mut level0_off) = (0, 0);
    let (mut level1, mut level1_off) = (0, 0);
    // Level 2 on the gentle slope (not the spire's flanks): drawn top minus near top.
    let (mut level2, mut sum2, mut worst2) = (0, 0i64, 0);
    // The coast, the slope, and the spire's flank and summit (2.5 km east).
    for cx in [-2, 1, 8, 40, 64, 100, 150, 154, 156] {
        for cz in [0, 1] {
            let near = rig.near_tops(cx, cz);
            let (x0, z0) = (cx * 16, cz * 16);
            // Level 0, the coarse pass: one column a block, at the base zoom.
            let s0 = rig.surfaces(x0, z0, 1, 1);
            for i in 0..256 {
                if s0[i] < sea {
                    // The sea: its bed is drawn under the water (the water's top is checked elsewhere).
                    continue;
                }
                columns += 1;
                let far = EarthGenerator::far_surface(s0[i], 1, SurfaceKind::Grass);
                if far != near[i] {
                    level0_off += 1;
                    eprintln!("level 0 ({}, {}): far {far} near {}", x0 + (i & 15) as i32, z0 + (i >> 4) as i32, near[i]);
                }
            }
            // Level 1: voxels of 2, the column at each voxel's (1, 1) block; the voxel holding the surface is
            // ground, so its top is the surface's or one over it.
            let s1 = rig.surfaces(x0, z0, 2, 1);
            for vz in 0..8usize {
                for vx in 0..8usize {
                    let s = s1[vz * 16 + vx];
                    if s < sea {
                        continue;
                    }
                    let n = near[(vz * 2 + 1) * 16 + vx * 2 + 1];
                    let drawn = EarthGenerator::voxel_floor(EarthGenerator::far_surface(s, 2, SurfaceKind::Grass), 2) + 2;
                    level1 += 1;
                    if !(0..=1).contains(&(drawn - (n + 1))) {
                        level1_off += 1;
                    }
                }
            }
            // Level 2: voxels of 4 at the step's zoom, the column at each voxel's (2, 2) block.
            if cx < 150 {
                let s2 = rig.surfaces(x0, z0, 4, 4);
                for vz in 0..4usize {
                    for vx in 0..4usize {
                        let s = s2[vz * 16 + vx];
                        if s < sea {
                            continue;
                        }
                        let n = near[(vz * 4 + 2) * 16 + vx * 4 + 2];
                        let drawn =
                            EarthGenerator::voxel_floor(EarthGenerator::far_surface(s, 4, SurfaceKind::Grass), 4) + 4;
                        let err = drawn - (n + 1);
                        level2 += 1;
                        sum2 += i64::from(err);
                        worst2 = worst2.max(err.abs());
                    }
                }
            }
        }
    }
    let mean2 = sum2 as f64 / f64::from(level2.max(1));
    eprintln!(
        "earth seam: level 0 {columns} columns, {level0_off} off; level 1 {level1} voxels, {level1_off} off; level 2 {level2} voxels, mean {mean2:+.2}, worst {worst2}"
    );
    assert!(columns > 3000, "{columns} land columns");
    assert_eq!(level0_off, 0, "level 0 far tops off the near cubes' tops");
    assert_eq!(level1_off, 0, "level 1 voxels off their surface's voxel");
    assert!(mean2.abs() <= 1.0, "level 2 bias {mean2:+.2}");
    assert!(worst2 <= 4, "level 2 worst {worst2}");
}
