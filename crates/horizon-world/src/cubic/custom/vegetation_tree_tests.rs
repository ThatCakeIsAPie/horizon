//! Trees and the population's region (`vegetation.rs` REGION): a tree is placed whole or not at all, and
//! the tallest trees grow on every surface of a cube's area, not only on its lower half. They populate the
//! synthetic flat worlds of `vegetation_snow_tests` with the real 26.3 features (skipped without the bundle).

use super::vegetation_snow_tests::{Rig, name, populated, rig, state};

/// The columns the populations decorate (the areas of cubes 1 to 3 on each axis).
const AREA: (i32, i32) = (24, 72);

/// One upright trunk: its top log and how many logs tall it is.
struct Trunk {
    top: [i32; 3],
    height: i32,
    /// Whether leaves are around its top (the crown).
    crowned: bool,
}

fn is_upright_log(rig: &Rig, id: u32) -> bool {
    let (n, props) = state(rig, id);
    (n.ends_with("_log") || n.ends_with("_wood") || n.ends_with("_stem"))
        && props.iter().all(|(k, v)| k != "axis" || v == "y")
}

/// A crown: leaves, or a huge mushroom's cap (its stem is a `_stem`).
fn is_leaves(rig: &Rig, id: u32) -> bool {
    let n = name(rig, id);
    n.ends_with("_leaves") || n.ends_with("_mushroom_block")
}

/// Every upright trunk of at least 3 logs (a fallen tree's stump is 1) standing on the ground.
fn trunks(rig: &Rig, world: &super::vegetation_snow_tests::Ground, ground: i32) -> Vec<Trunk> {
    let mut out = Vec::new();
    for x in AREA.0..AREA.1 {
        for z in AREA.0..AREA.1 {
            let base = ground + 1;
            if !is_upright_log(rig, world.at(x, base, z)) {
                continue;
            }
            let mut y = base;
            while is_upright_log(rig, world.at(x, y + 1, z)) {
                y += 1;
            }
            let height = y - base + 1;
            if height < 3 {
                continue;
            }
            let mut crowned = false;
            'look: for dy in -2..=3 {
                for dx in -3..=3 {
                    for dz in -3..=3 {
                        if is_leaves(rig, world.at(x + dx, y + dy, z + dz)) {
                            crowned = true;
                            break 'look;
                        }
                    }
                }
            }
            out.push(Trunk {
                top: [x, y, z],
                height,
                crowned,
            });
        }
    }
    out
}

/// The ground heights tried: 16 blocks, so every offset of a population's band of surfaces is there (its
/// bottom, its top and between).
const GROUNDS: [i32; 9] = [48, 50, 52, 54, 56, 58, 60, 62, 63];

const FORESTS: [&str; 4] = [
    "minecraft:birch_forest",
    "minecraft:old_growth_birch_forest",
    "minecraft:forest",
    "minecraft:dark_forest",
];

#[test]
fn every_tree_is_whole_on_every_surface_of_the_area_band() {
    let Some(rig) = rig() else {
        return;
    };
    let mut total = 0;
    for biome in FORESTS {
        for ground in GROUNDS {
            let world = populated(rig, biome, false, ground, false);
            let all = trunks(rig, &world, ground);
            let bare: Vec<_> = all.iter().filter(|t| !t.crowned).collect();
            eprintln!(
                "{biome} ground {ground}: {} trunks, {} bare, tallest {}",
                all.len(),
                bare.len(),
                all.iter().map(|t| t.height).max().unwrap_or(0)
            );
            assert!(
                bare.is_empty(),
                "{biome} at ground {ground}: bare trunks at {:?}",
                bare.iter().map(|t| (t.top, t.height)).collect::<Vec<_>>()
            );
            total += all.len();
        }
    }
    assert!(total > 100, "the forests grew trees ({total})");
}

/// The tall birches (old growth birch forest, trunks of 10 and more) grow wherever the ground is in the
/// band, the top of it too: the region leaves room for the tallest tree above every surface it decorates.
#[test]
fn tall_birches_grow_on_the_top_of_the_area_band_as_on_its_bottom() {
    let Some(rig) = rig() else {
        return;
    };
    let tall = |ground: i32| {
        let world = populated(rig, "minecraft:old_growth_birch_forest", false, ground, false);
        let all = trunks(rig, &world, ground);
        let n = all.iter().filter(|t| t.height >= 10).count();
        eprintln!("ground {ground}: {} trunks, {n} of 10 or more", all.len());
        n
    };
    // The bottom and the top of cube 3's band of surfaces.
    let band = super::vegetation::BAND;
    let (low, high) = (tall(48 + band.0), tall(48 + band.1 - 1));
    assert!(low > 5, "tall birches at the band's bottom ({low})");
    assert!(
        high * 2 > low,
        "tall birches at the band's top ({high}) as many as at its bottom ({low}), give or take"
    );
}
