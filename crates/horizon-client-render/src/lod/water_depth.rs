//! What far water lets through: the light under it falls with its depth, as near water's.
//!
//! Near water looks deep and dark because Minecraft's light engine takes one sky light level
//! off for every block of water the light goes down through: a sea floor 15 blocks down is at
//! sky light 0, and the water's texture (about two thirds opaque) over a black floor reads as
//! deep blue. Far terrain has no light engine: every far build path lit the floor under the sea
//! as open sky (15), so through the same water the whole sea floor, its seagrass and its
//! monuments showed bright and sharp, glass-clear water with a hard edge where near water
//! began (Lyle, backlog item 17).
//!
//! Far pieces now give a face under water the sky light near water would: the depth of water
//! over it (known when the piece is built, so nothing is paid per frame) dims it,
//! [`WATER_LIGHT_PER_BLOCK`] levels a block. Shallow water stays clear, deep water goes dark,
//! and fog takes the far sea into the haze as before. Every far path uses this one curve: the
//! CPU and GPU cube meshers (`lod::mesh::voxel_faces`, `gfx/cube_mesh.wgsl`), the uniform
//! nodes' quads (`gfx::cube_mesh::uniform_quads`), the surface tiles (`gfx/surface_draw.wgsl`)
//! and the column tiles' generated surfaces (`lod::Column::from_surface`).

/// Sky light levels a block of water takes off what lies under it: 1, as Minecraft's light
/// engine (water dims light one level a block). Smaller is clearer water. For Lyle to tune;
/// `gfx/cube_mesh.wgsl` and `gfx/cube_far.wgsl` hold the same value (a test checks).
pub const WATER_LIGHT_PER_BLOCK: f32 = 1.0;

/// Blocks of water taken to lie over a node's top where its water goes on above the node and
/// no surface over it is known (a lake above the sea, whose surface is in a node above).
/// For Lyle to tune; `gfx/cube_mesh.wgsl` holds the same value (a test checks).
pub const WATER_ABOVE_UNKNOWN: f32 = 8.0;

/// The sky light level (0 to 14) of what lies `depth` blocks under the water's surface: one
/// level less for every block of water over it ([`WATER_LIGHT_PER_BLOCK`]), a part block
/// counting whole, as Minecraft lights a block in water by the water blocks over it.
pub fn underwater_sky(depth: f32) -> u8 {
    let lost = (depth.max(0.0) * WATER_LIGHT_PER_BLOCK).ceil().max(1.0);
    (15.0 - lost).clamp(0.0, 14.0) as u8
}

/// The sea's surface `top` (a block y) in blocks over a node's bottom `oy`, as the meshers
/// measure it (`MeshJob::water`).
pub fn node_local(top: i32, oy: i32) -> f32 {
    (i64::from(top) - i64::from(oy)) as f32
}

/// The surface of the water over a water voxel `y` of a column (voxels of `scale` blocks, all
/// in the node's blocks), `wet(y)` whether its voxel `y` is water: the column's own fluid top
/// where known (`CubeNode::fluid_top`); else the top of the water over `y` in the node, the
/// sea's surface `sea` if it lies in that top voxel; water going on over the node goes up to
/// the sea's surface when that is over the node, else [`WATER_ABOVE_UNKNOWN`] blocks more.
/// `gfx/cube_mesh.wgsl` `wet_code_of` is the same.
pub fn surface_over(
    y: usize,
    scale: f32,
    wet: impl Fn(usize) -> bool,
    fluid_top: Option<f32>,
    sea: Option<f32>,
) -> f32 {
    if let Some(top) = fluid_top {
        return top;
    }
    let mut top = y;
    while top + 1 < 16 && wet(top + 1) {
        top += 1;
    }
    let cell_top = (top + 1) as f32 * scale;
    if top + 1 < 16 {
        match sea {
            Some(s) if s > top as f32 * scale && s < cell_top => s,
            _ => cell_top,
        }
    } else {
        match sea {
            Some(s) if s >= cell_top => s,
            _ => cell_top + WATER_ABOVE_UNKNOWN,
        }
    }
}

/// A face's depth under the water whose surface is `surface`, the cell in front of it (the
/// water it looks into) starting at `front_bottom` (both in the node's blocks) in voxels of
/// `scale` blocks: a top face lies on the cell's bottom; any other face is taken at the middle
/// of the water in its cell (at one block a voxel, the block's own depth, as a wall's light is
/// its water block's).
pub fn face_depth(surface: f32, front_bottom: f32, scale: f32, up: bool) -> f32 {
    let below = surface - front_bottom;
    if up {
        below
    } else {
        below - 0.5 * below.min(scale)
    }
}

/// The wet code ([`wet_code`]) of a face looking into a water cell whose bottom is
/// `front_bottom`, under the surface `surface` (both in the node's blocks; voxels of `scale`
/// blocks). A wall whose cell is not at least half under the water stands out of it, lit by
/// the sky: 0 (a coarse voxel of land from under the sea to over it showed a black wall over
/// the far sea). A top is always under its water.
pub fn face_code(surface: f32, front_bottom: f32, scale: f32, up: bool) -> u8 {
    let below = surface - front_bottom;
    if below <= 0.0 || (!up && below < 0.5 * scale) {
        return 0;
    }
    wet_code(underwater_sky(face_depth(surface, front_bottom, scale, up)))
}

/// The wet code ([`wet_code`]) of a face on a node's edge looking out into the cell whose
/// bottom is `front_bottom` (blocks over the node's bottom): past the node only the sea
/// `sea` is known, and a face under it looks into it (open ground under the sea level is
/// sea floor). 0 over the sea or with none.
pub fn open_code(sea: Option<f32>, front_bottom: f32, scale: f32, up: bool) -> u8 {
    sea.map_or(0, |sea| face_code(sea, front_bottom, scale, up))
}

/// The 4-bit code a far quad carries for a face under water (`gfx::cube_mesh::Quad::wet`):
/// 0 for a face not under water, else its sky light + 1.
pub fn wet_code(sky: u8) -> u8 {
    sky.min(14) + 1
}

/// The sky light a face of `code` ([`wet_code`]) has under water, `None` when not under water.
pub fn wet_sky(code: u8) -> Option<u8> {
    (code & 15 != 0).then(|| (code & 15) - 1)
}

/// The packed light (`Span::light`: sky level << 4) of a face lit `lit` in the open, under
/// water of sky `wet` ([`wet_sky`]): the darker of the two, as light under a roof under water.
pub fn under_water(lit: u16, wet: Option<u8>) -> u16 {
    match wet {
        Some(sky) => (lit & 0xf0).min(u16::from(sky) << 4) | (lit & !0xf0),
        None => lit,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn underwater_light_falls_one_level_a_block_and_never_rises() {
        // As near water: one block down 14, fifteen blocks down black.
        assert_eq!(underwater_sky(1.0), 14);
        assert_eq!(underwater_sky(5.0), 10);
        assert_eq!(underwater_sky(15.0), 0);
        assert_eq!(underwater_sky(400.0), 0);
        // A part block counts whole; a face right at the surface is still in water.
        assert_eq!(underwater_sky(0.25), 14);
        assert_eq!(underwater_sky(0.0), 14);
        assert_eq!(underwater_sky(4.5), 10);
        let mut last = 15;
        for step in 0..200 {
            let sky = underwater_sky(step as f32 * 0.1);
            assert!(sky <= last, "darker the deeper");
            last = sky;
        }
    }

    #[test]
    fn a_face_takes_the_depth_near_water_lights_it_by() {
        // Sea surface at 64, one-block voxels. A floor at 59 under five blocks: 10, as near.
        assert_eq!(underwater_sky(face_depth(64.0, 59.0, 1.0, true)), 10);
        // A wall facing the water block at 60: its light is that block's, under the water
        // blocks 60 to 63, 15 - 4 = 11, as near.
        assert_eq!(underwater_sky(face_depth(64.0, 60.0, 1.0, false)), 11);
        // A coarse voxel holding the surface: the middle of its water, not of the voxel.
        assert_eq!(face_depth(64.0, 60.0, 16.0, false), 2.0);
        assert_eq!(face_depth(64.0, 32.0, 16.0, false), 24.0);
    }

    #[test]
    fn a_wall_standing_out_of_the_water_is_in_the_sun() {
        // A coarse land voxel 0..128 by the sea at 63: mostly over the water, dry.
        assert_eq!(face_code(63.0, 0.0, 128.0, false), 0);
        assert_eq!(open_code(Some(63.0), 0.0, 128.0, false), 0);
        // At least half under: under water.
        assert_ne!(face_code(64.0, 0.0, 128.0, false), 0);
        // A block wall by the top water block (vanilla's 8/9 high) is under it.
        assert_eq!(wet_sky(face_code(63.0 - 1.0 / 9.0, 62.0, 1.0, false)), Some(14));
        // A top is always under its water; nothing over the water is.
        assert_eq!(wet_sky(face_code(63.0, 0.0, 128.0, true)), Some(0));
        assert_eq!(face_code(63.0, 63.0, 1.0, true), 0);
        assert_eq!(open_code(None, 0.0, 1.0, true), 0);
    }

    #[test]
    fn the_surface_over_a_voxel_is_the_waters_own_else_the_seas() {
        let wet_to = |top: usize| move |y: usize| y <= top;
        // The column's own top wins.
        assert_eq!(surface_over(2, 4.0, wet_to(15), Some(37.5), Some(100.0)), 37.5);
        // Water ending inside the node: its top voxel's top, or the sea in that voxel.
        assert_eq!(surface_over(2, 4.0, wet_to(9), None, None), 40.0);
        assert_eq!(surface_over(2, 4.0, wet_to(9), None, Some(38.0)), 38.0);
        assert_eq!(surface_over(2, 4.0, wet_to(9), None, Some(60.0)), 40.0);
        // Water going on over the node: the sea's surface over it, else some more.
        assert_eq!(surface_over(2, 4.0, wet_to(15), None, Some(100.0)), 100.0);
        assert_eq!(surface_over(2, 4.0, wet_to(15), None, Some(64.0)), 64.0);
        assert_eq!(
            surface_over(2, 4.0, wet_to(15), None, None),
            64.0 + WATER_ABOVE_UNKNOWN
        );
        assert_eq!(node_local(64, 48), 16.0);
        assert_eq!(node_local(64, -1 << 30), 64.0 + (1u32 << 30) as f32);
    }

    #[test]
    fn the_wet_code_round_trips_every_light() {
        assert_eq!(wet_sky(0), None);
        for sky in 0..=14 {
            let code = wet_code(sky);
            assert!((1..=15).contains(&code));
            assert_eq!(wet_sky(code), Some(sky));
        }
        assert_eq!(wet_sky(wet_code(15)), Some(14), "under water is never full sky");
    }

    #[test]
    fn under_water_takes_the_darker_light_and_keeps_block_light() {
        assert_eq!(under_water(240, None), 240);
        assert_eq!(under_water(240, Some(10)), 10 << 4);
        assert_eq!(under_water(4 << 4, Some(10)), 4 << 4, "a roof over the water stays dark");
        assert_eq!(under_water(240 | 7 << 12, Some(0)), 7 << 12);
    }

    #[test]
    fn a_sampled_columns_ground_under_water_takes_its_light() {
        use crate::lod::{Column, Surface};
        use horizon_world::registry::BlockStateId;
        let column = |water| {
            Column::from_surface(Some(Surface {
                height: 50,
                state: BlockStateId(1),
                water,
                biome: 0,
            }))
        };
        let dry = column(None);
        assert_eq!(dry.spans.iter().next().unwrap().light, 240);
        let wet = column(Some((55, BlockStateId(2))));
        let lights: Vec<u16> = wet.spans.iter().map(|s| s.light).collect();
        assert_eq!(lights, vec![10 << 4, 240], "the floor under five blocks; the water open");
    }

    #[test]
    fn the_shaders_hold_the_same_knobs() {
        let mesh = include_str!("../gfx/cube_mesh.wgsl");
        let far = include_str!("../gfx/cube_far.wgsl");
        let per_block = format!("const WATER_LIGHT_PER_BLOCK: f32 = {WATER_LIGHT_PER_BLOCK:?};");
        let unknown = format!("const WATER_ABOVE_UNKNOWN: f32 = {WATER_ABOVE_UNKNOWN:?};");
        assert!(mesh.contains(&per_block), "cube_mesh.wgsl: {per_block}");
        assert!(mesh.contains(&unknown), "cube_mesh.wgsl: {unknown}");
        assert!(far.contains(&per_block), "cube_far.wgsl: {per_block}");
        // Far water's surface comes down to near still water's (the near mesher's height).
        assert!(far.contains("const WATER_TOP_DROP: f32 = 1.0 / 9.0;"));
        assert!((1.0 - crate::mesher::fluid::MAX_HEIGHT - 1.0 / 9.0).abs() < 1e-6);
        let surface = include_str!("../gfx/surface_draw.wgsl");
        assert!(surface.contains("st_y(st_frame.world.x + 1) - WATER_TOP_DROP"));
    }
}
