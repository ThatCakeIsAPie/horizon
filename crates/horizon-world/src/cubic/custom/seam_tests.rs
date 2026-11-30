//! The near/far seam of a Custom Cubic world: the ground the far view draws beside the near cubes stands at the
//! near cubes' own heights. The far view's single cubes (level 0, what the plan draws beside and over the
//! loaded cubes) are the generator's own cubes (`generate`, `cubic_lod::generated_cube`), level 1 their
//! downsample: exact by construction. Its sampled levels (2 and up) read [`CustomCubicGenerator::block_at`] at
//! each voxel's middle: checked here against the near cubes, at one block (the density's own surface, what
//! the far sampler starts from) and at level 2 (voxels of 4).

use super::testing::*;
use super::*;

fn generator(seed: i64) -> (CustomCubicGenerator, &'static BlockRegistry) {
    let reg = default_registry();
    let g = CustomCubicGenerator::new(
        seed,
        &CustomGeneratorSettings::defaults(),
        reg,
        Arc::new(FixedBiome::new("plains")),
    )
    .unwrap();
    (g, reg)
}

/// The top ground block (not air, not water) of each column of chunk (`cx`, `cz`) as the near cubes have it
/// (`generate`: carvers too), searched down from two cubes over `hint`; `None` where those cubes hold no ground.
fn near_tops(g: &CustomCubicGenerator, air: u32, water: u32, cx: i32, cz: i32, hint: i32) -> Vec<Option<i32>> {
    let top_cube = (hint >> 4) + 2;
    let cubes: Vec<(i32, Box<[u32; 4096]>)> = (top_cube - 5..=top_cube)
        .rev()
        .map(|cy| {
            let mut out = Box::new([0u32; 4096]);
            g.generate(SectionPos::new(cx, cy, cz), &mut out);
            (cy, out)
        })
        .collect();
    (0..256)
        .map(|i| {
            let (x, z) = (i & 15, i >> 4);
            for (cy, cube) in &cubes {
                for y in (0..16).rev() {
                    let b = cube[y << 8 | z << 4 | x];
                    if b != air && b != water {
                        return Some(cy * 16 + y as i32);
                    }
                }
            }
            None
        })
        .collect()
}

#[test]
fn the_far_ground_at_the_seam_stands_at_the_near_cubes_heights() {
    let (g, reg) = generator(1);
    let air = reg.default_state("minecraft:air").unwrap().0;
    let water = reg.default_state("minecraft:water").unwrap().0;
    let ground = |b: u32| b != air && b != water;
    let (mut columns, mut exact, mut carved) = (0, 0, 0);
    let mut diffs = std::collections::BTreeMap::<i32, u32>::new();
    // Level 2 (voxels 4 blocks): the drawn top minus the near top, per voxel column.
    let (mut voxels, mut sum, mut worst, mut within) = (0, 0i64, 0, 0);
    for cz in -4..4 {
        for cx in -4..4 {
            let Some(hint) = g.surface_y(cx * 16 + 8, cz * 16 + 8, 320) else {
                continue;
            };
            let near = near_tops(&g, air, water, cx, cz, hint);
            for i in 0..256 {
                let Some(n) = near[i] else { continue };
                let (x, z) = (cx * 16 + (i & 15) as i32, cz * 16 + (i >> 4) as i32);
                // The density's own top against the near top: over it where a carver took ground away, under it
                // where something but the density put ground there.
                columns += 1;
                let top = if ground(g.block_at(x, n, z, 1)) {
                    let mut top = n;
                    while top < n + 48 && ground(g.block_at(x, top + 1, z, 1)) {
                        top += 1;
                    }
                    top
                } else {
                    let mut top = n;
                    while top > n - 48 && !ground(g.block_at(x, top, z, 1)) {
                        top -= 1;
                    }
                    top
                };
                let d = (top - n).clamp(-20, 20);
                *diffs.entry(d).or_insert(0) += 1;
                if top == n {
                    exact += 1;
                } else {
                    carved += 1;
                }
            }
            // Level 2: 16 voxel columns of 4 x 4 blocks, sampled at their middles as the far sampler does.
            for vz in 0..4 {
                for vx in 0..4 {
                    let (x, z) = (cx * 16 + vx * 4 + 2, cz * 16 + vz * 4 + 2);
                    let Some(n) = near[((vz * 4 + 2) * 16 + vx * 4 + 2) as usize] else {
                        continue;
                    };
                    let base = n.div_euclid(4) * 4;
                    let drawn = (0..=8)
                        .rev()
                        .map(|k| base - 16 + 4 * k)
                        .find(|&lo| ground(g.block_at(x, lo + 2, z, 4)))
                        .map(|lo| lo + 4);
                    let Some(drawn) = drawn else { continue };
                    let err = drawn - (n + 1);
                    voxels += 1;
                    sum += i64::from(err);
                    worst = worst.max(err.abs());
                    if err.abs() <= 3 {
                        within += 1;
                    }
                }
            }
        }
    }
    let mean = sum as f64 / f64::from(voxels.max(1));
    eprintln!(
        "custom seam: {columns} columns, {exact} density top = near top, {carved} carved at the top; level 2: {voxels} voxel columns, mean {mean:+.2}, worst {worst}, {within} within 3"
    );
    eprintln!("custom seam: density top - near top: {diffs:?}");
    assert!(columns > 10_000, "{columns} columns");
    // The far sampler's ground (density, one block) is the near cubes' ground but where a carver opened it:
    // never under it (the near cubes have no ground the far view lacks), over it only by the caves.
    assert!(diffs.keys().all(|&d| d >= 0), "near ground over the density's: {diffs:?}");
    assert!(exact * 100 >= columns * 88, "{exact} of {columns}");
    // Level 2: a voxel's top is the 4-block step at the ground, no bias.
    assert!(mean.abs() <= 1.5, "level 2 bias {mean:+.2}");
    assert!(within * 100 >= voxels * 85, "level 2: {within} of {voxels} within 3 blocks");
}
