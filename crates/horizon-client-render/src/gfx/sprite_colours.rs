//! Each block sprite layer's average colour, for far terrain under a shader pack's far programs
//! (`dh_terrain`, `dh_water`; spec 2.7). Far programs read a white texture (far terrain has none
//! in the public contract), so the far vertex colour has to carry the block's colour itself: the
//! layer's average times the biome tint the far vertex already has. Worked out once per resource
//! load, from the sprites' first level, never per frame.

/// Texels a layer's average reads at most along each side: larger sprites are read with a
/// stride (a 512 px sprite costs what a 16 px one does).
pub(crate) const AVERAGE_SAMPLES: usize = 16;

/// The average colour of every layer, `0xAABBGGRR` (alpha 255), from the sprite arrays' mip
/// chains (`PreparedTextures::sprites`: per array, layer major, each layer's chain starting with
/// its `size` x `size` first level). `layers` is the real layer count: padding layers are cut.
pub(super) fn layer_colours(arrays: &[(Vec<u8>, u32)], size: u32, layers: u32) -> Vec<u32> {
    let side = size as usize;
    let first_level = side * side * 4;
    let mut out = Vec::with_capacity(layers as usize);
    for (bytes, levels) in arrays {
        let chain: usize = (0..*levels).map(|l| first_level >> (2 * l)).sum();
        if chain == 0 {
            continue;
        }
        for layer in bytes.chunks_exact(chain) {
            if out.len() == layers as usize {
                return out;
            }
            out.push(average_colour(&layer[..first_level], side));
        }
    }
    out
}

/// One `side` x `side` RGBA8 sprite's average colour, `0xAABBGGRR` with alpha 255: each texel
/// weighted by its alpha (cutout holes don't count), the mean taken in linear light and turned
/// back to sRGB, as a mip level of the sprite far away looks. White when nothing is opaque.
pub(crate) fn average_colour(pixels: &[u8], side: usize) -> u32 {
    let step = side.div_ceil(AVERAGE_SAMPLES).max(1);
    let mut sum = [0.0f32; 3];
    let mut weight = 0.0f32;
    for y in (0..side).step_by(step) {
        for x in (0..side).step_by(step) {
            let at = (y * side + x) * 4;
            let Some(t) = pixels.get(at..at + 4) else {
                continue;
            };
            let a = f32::from(t[3]) / 255.0;
            if a <= 0.0 {
                continue;
            }
            for (s, &c) in sum.iter_mut().zip(&t[..3]) {
                *s += to_linear(c) * a;
            }
            weight += a;
        }
    }
    if weight <= 0.0 {
        return 0xffff_ffff;
    }
    let [r, g, b] = sum.map(|s| to_srgb(s / weight));
    u32::from(r) | (u32::from(g) << 8) | (u32::from(b) << 16) | 0xff00_0000
}

fn to_linear(c: u8) -> f32 {
    let c = f32::from(c) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn to_srgb(l: f32) -> u8 {
    let l = l.clamp(0.0, 1.0);
    let c = if l <= 0.003_130_8 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    };
    (c * 255.0).round() as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sprite(side: usize, texel: impl Fn(usize, usize) -> [u8; 4]) -> Vec<u8> {
        (0..side * side)
            .flat_map(|i| texel(i % side, i / side))
            .collect()
    }

    /// A one-colour sprite averages to that colour; red rock stays red, not grey.
    #[test]
    fn a_plain_sprite_averages_to_its_colour() {
        let red_rock = sprite(16, |_, _| [168, 84, 44, 255]);
        assert_eq!(average_colour(&red_rock, 16), 0xff2c_54a8);
    }

    /// Half black, half white averages in linear light: sRGB 188, not 128 (a mip level of a
    /// checkerboard seen from afar).
    #[test]
    fn the_mean_is_taken_in_linear_light() {
        let checker = sprite(16, |x, _| if x % 2 == 0 { [0; 4] } else { [255; 4] });
        // Black texels have alpha 0 here: they don't count. Opaque black instead:
        let checker_opaque = sprite(
            16,
            |x, _| {
                if x % 2 == 0 { [0, 0, 0, 255] } else { [255; 4] }
            },
        );
        assert_eq!(average_colour(&checker, 16), 0xffff_ffff);
        let c = average_colour(&checker_opaque, 16);
        assert_eq!(c & 0xff, 188, "{c:08x}");
    }

    /// Cutout holes (alpha 0) don't darken a leaf; a sprite with no opaque texel is white.
    #[test]
    fn holes_do_not_count_and_an_empty_sprite_is_white() {
        let leaf = sprite(16, |x, y| {
            if (x + y) % 3 == 0 {
                [0, 0, 0, 0]
            } else {
                [40, 120, 30, 255]
            }
        });
        assert_eq!(average_colour(&leaf, 16), 0xff1e_7828);
        assert_eq!(
            average_colour(&sprite(16, |_, _| [9, 9, 9, 0]), 16),
            0xffff_ffff
        );
    }

    /// Layers are read from each array's layer-major mip chains, padding layers cut.
    #[test]
    fn layers_are_read_from_each_arrays_chains() {
        let side = 4usize;
        // A 4 px layer's chain: 4x4, 2x2, 1x1 = 21 texels.
        let chain = |rgba: [u8; 4]| -> Vec<u8> { (0..21).flat_map(|_| rgba).collect() };
        let a: Vec<u8> = [chain([255, 0, 0, 255]), chain([0, 255, 0, 255])].concat();
        let b: Vec<u8> = [chain([0, 0, 255, 255]), chain([9, 9, 9, 255])].concat();
        let colours = layer_colours(&[(a, 3), (b, 3)], side as u32, 3);
        assert_eq!(colours, vec![0xff00_00ff, 0xff00_ff00, 0xffff_0000]);
    }

    /// The far programs find layer `n`'s colour at `2 + header[0] + 2 * header[1] + n` of the
    /// terrain tables (`pack_atlas::FAR_COLOUR`), past the rects and both ids of every state.
    #[test]
    fn the_tables_hold_each_layers_colour_past_the_ids() {
        let colours = [0xff11_2233, 0xff44_5566, 0xff77_8899];
        for (ids, rects) in [
            (&[5, -1, 7, 8][..], &[1, 16, 17, 16][..]),
            (&[][..], &[][..]),
        ] {
            let t = super::super::pack_post::terrain_tables(ids, rects, &colours);
            for (n, &c) in colours.iter().enumerate() {
                let at = 2 + t[0] as usize + 2 * t[1] as usize + n;
                assert_eq!(t[at] as u32, c, "layer {n} in {t:?}");
            }
        }
    }
}
