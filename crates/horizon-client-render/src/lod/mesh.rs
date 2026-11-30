//! Exposed voxel-column faces, merged without changing their block-scale UVs.
#[cfg(test)]
use super::Column;
use super::{
    Span, Spans, TileKey,
    cube::{CubeNode, SIDE as CUBE_SIDE, VOLUME, Voxel},
    water_depth,
};
use crate::{
    fast_hash::{FxHashMap, FxHashSet},
    mesher::{OPAQUE_LAYER, SectionMesh, TerrainVertex, as_fluid},
    streaming::WorkerContext,
};
use horizon_assets::model::Direction;
use horizon_core::position::BlockPos;
use horizon_world::registry::BlockStateId;
use std::collections::BTreeMap;

const CELLS: usize = 16;

pub(super) struct EdgeColumn<'a> {
    pub start: i32,
    pub end: i32,
    pub spans: &'a [Span],
    /// The neighbour is planned but not drawn yet: its terrain is not known
    /// to be empty, so the sides facing it are left out, not drawn as walls.
    pub unknown: bool,
}

/// How a far face is tinted: the biome colour it takes, or a constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tint {
    None,
    Grass,
    Foliage,
    Dry,
    Water,
    Constant(u32),
}
/// One textured face of a far voxel: a block face may draw two (grass's side
/// is its dirt, then the tinted overlay).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Style {
    /// Sprite layer, `OPAQUE_LAYER` set for opaque leaves and faces over opaque texels.
    pub layer: u16,
    pub tint: Tint,
    pub translucent: bool,
}
/// How a block state looks from one direction, and how it hides what lies
/// behind it. The one lookup the CPU mesher (`Mesher::material`) and the GPU
/// material table (`gfx::cube_mesh`) share.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Styles {
    pub faces: [Option<Style>; 2],
    /// 0 none, 1 water, 2 lava.
    pub fluid: u8,
    pub opaque: bool,
}
/// The directional shade of a face.
pub(crate) fn direction_shade(direction: Direction) -> f32 {
    match direction {
        Direction::Up => 1.0,
        Direction::Down => 0.5,
        Direction::North | Direction::South => 0.8,
        Direction::West | Direction::East => 0.6,
    }
}
/// The 0xRRGGBB a tint gives at block column `at` in `biome`.
pub(crate) fn tint_rgb(context: &WorkerContext, tint: Tint, biome: u16, at: [i32; 2]) -> u32 {
    let info = context.biomes.get(biome);
    match tint {
        Tint::None => 0xffffff,
        Tint::Grass => context
            .biomes
            .grass(biome, f64::from(at[0]), f64::from(at[1])),
        Tint::Foliage => info.foliage,
        Tint::Dry => info.dry_foliage,
        Tint::Water => info.water,
        Tint::Constant(color) => color,
    }
}
/// The style of `state`'s `direction` faces, from the registry and the block models.
pub(crate) fn far_style(
    context: &WorkerContext,
    state: BlockStateId,
    direction: Direction,
) -> Styles {
    let assets = &context.assets;
    let name = assets.registry.state(state).map_or("", |s| s.name.as_str());
    let fluid = match name {
        "minecraft:water" | "minecraft:bubble_column" => 1,
        "minecraft:lava" => 2,
        _ => 0,
    };
    if fluid != 0 {
        let sprite = if fluid == 1 {
            "block/water_still"
        } else {
            "block/lava_still"
        };
        let render = &context.render;
        let layer = render
            .sprite_layers
            .get(sprite)
            .or_else(|| render.sprite_layers.get(&format!("minecraft:{sprite}")))
            .copied()
            .unwrap_or(0) as u16;
        return Styles {
            faces: [
                Some(Style {
                    layer,
                    tint: if fluid == 1 { Tint::Water } else { Tint::None },
                    translucent: fluid == 1,
                }),
                None,
            ],
            fluid,
            opaque: fluid == 2,
        };
    }
    let leaves = name.ends_with("_leaves");
    let tint = match name.strip_prefix("minecraft:").unwrap_or(name) {
        "spruce_leaves" => Tint::Constant(0x61_9961),
        "birch_leaves" => Tint::Constant(0x80_A755),
        // Cherry (and other pre-coloured) leaves: the texture is
        // already pink; biome foliage tint turns a grove yellow (#4688).
        "cherry_leaves" | "azalea_leaves" | "flowering_azalea_leaves" | "pale_oak_leaves" => {
            Tint::None
        }
        "leaf_litter" => Tint::Dry,
        _ if leaves => Tint::Foliage,
        _ => Tint::Grass,
    };
    let models = context
        .render
        .model_catalog
        .collect(state, BlockPos::new(0, 0, 0))
        .ok();
    let opaque = leaves
        || models
            .iter()
            .flatten()
            .flat_map(|(_, model)| &model.faces)
            .any(|face| !face.translucent);
    let mut matching = models
        .iter()
        .flatten()
        .flat_map(|(_, model)| &model.faces)
        .filter(|face| face.quad.facing == direction);
    let mut faces = [None; 2];
    for slot in &mut faces {
        let Some(face) = matching.next() else { break };
        *slot = Some(Style {
            // As the mesher marks them: opaque leaves and faces over opaque texels skip
            // the cutout and draw in the opaque pass.
            layer: face.layer as u16
                | if leaves || face.opaque {
                    OPAQUE_LAYER
                } else {
                    0
                },
            tint: if face.quad.tint_index >= 0 {
                tint
            } else {
                Tint::None
            },
            translucent: face.translucent && !leaves,
        });
        // Grass's tinted side overlay must follow its untinted base.
        if name != "minecraft:grass_block" || matches!(direction, Direction::Up | Direction::Down) {
            break;
        }
    }
    if grass_side_as_top(name, direction, &faces) {
        return far_style(context, state, Direction::Up);
    }
    Styles {
        opaque,
        faces,
        fluid,
    }
}
/// Whether a far grass block's `direction` faces draw as its top: the side of a far voxel on a terraced slope
/// stands for slope covered in grass, and its dirt with a thin green strip turns forested and grassy hills
/// brown from afar. Only the plain grass side (dirt then a tinted overlay, `faces`); a snowy grass block's side
/// stays snowy. The near (section) mesher draws grass as it is.
fn grass_side_as_top(name: &str, direction: Direction, faces: &[Option<Style>; 2]) -> bool {
    name == "minecraft:grass_block"
        && !matches!(direction, Direction::Up | Direction::Down)
        && faces[1].is_some_and(|overlay| overlay.tint == Tint::Grass)
}
#[derive(Clone, Copy)]
struct Paint<L> {
    layer: u16,
    light: u16,
    color: u32,
    translucent: bool,
    /// The quad's look (`Look`): its `QuadLook`'s words while the pack reads them
    /// (`Mesher::looks`), else nothing.
    look: L,
}
#[derive(Clone, Copy)]
struct Material<L> {
    faces: [Option<Paint<L>>; 2],
    fluid: u8,
    opaque: bool,
}
/// What a far face carries of its quad's look, chosen once per tile: nothing (`()`) where tiles
/// carry no looks, so the paints, materials and segments a tile keeps and the key its faces
/// merge by have their sizes before looks; the `QuadLook`'s words (`[u32; 2]`) where they do.
trait Look: Copy + Ord {
    fn make(look: impl FnOnce() -> [u32; 2]) -> Self;
    fn words(self) -> [u32; 2];
}
impl Look for () {
    fn make(_: impl FnOnce() -> [u32; 2]) -> Self {}
    fn words(self) -> [u32; 2] {
        [0; 2]
    }
}
impl Look for [u32; 2] {
    fn make(look: impl FnOnce() -> [u32; 2]) -> Self {
        look()
    }
    fn words(self) -> [u32; 2] {
        self
    }
}
#[derive(Default)]
pub(super) struct Mesher {
    styles: FxHashMap<(BlockStateId, u8), Styles>,
    /// Whether quads get their looks (`crate::mesher::QuadLook`), as the section mesher's
    /// `looks`: 0 not, 1 with the Overworld's face shades, 2 with the Nether's.
    pub(super) looks: u8,
    /// A `shaders/` pack draws the terrain: the vertex alpha as the section mesher's
    /// `shader_pack` gives it (`crate::mesher::for_shaders_format`).
    pub(super) shader_pack: bool,
}
impl Mesher {
    pub(super) fn mesh(
        &mut self,
        key: TileKey,
        columns: &[&[Span]],
        covered: &FxHashSet<(i32, i32)>,
        covered_bounds: Option<[i32; 4]>,
        context: &WorkerContext,
        neighbors: &[Vec<EdgeColumn<'_>>; 4],
        finer: &[TileKey],
    ) -> SectionMesh {
        let (c, b) = (covered, covered_bounds);
        match self.looks != 0 {
            false => {
                let material = |s: &Span, d, at| self.material(s, d, at, context);
                mesh_columns_with_edges::<()>(key, columns, c, b, neighbors, finer, material)
            }
            true => {
                let material = |s: &Span, d, at| self.material(s, d, at, context);
                mesh_columns_with_edges::<[u32; 2]>(key, columns, c, b, neighbors, finer, material)
            }
        }
    }
    /// `at`: the block column the face covers, for the grass colours that
    /// change across a biome (swamps).
    fn material<L: Look>(
        &mut self,
        span: &Span,
        direction: Direction,
        at: [i32; 2],
        context: &WorkerContext,
    ) -> Material<L> {
        let styles = *self
            .styles
            .entry((span.state, direction as u8))
            .or_insert_with(|| far_style(context, span.state, direction));
        let looks = self.looks;
        let fluid = styles.fluid != 0;
        let shade = direction_shade(direction);
        Material {
            faces: styles.faces.map(|face| {
                face.map(|face| {
                    let rgb = tint_rgb(context, face.tint, span.biome, at);
                    let level = context.tables.facts(span.state).map_or(0, |f| f.emission);
                    let color = far_color(
                        rgb,
                        shade,
                        (context.tables.hdr_tier(span.state), level),
                        fluid.then_some(direction),
                        self.shader_pack,
                    );
                    Paint {
                        look: L::make(|| far_look(looks, rgb, direction, fluid)),
                        layer: face.layer,
                        light: span.light,
                        color,
                        translucent: face.translucent,
                    }
                })
            }),
            fluid: styles.fluid,
            opaque: styles.opaque,
        }
    }
}

/// A far face's vertex colour: tint 0xRRGGBB times `shade`, with its block's HDR tier and light
/// level (`light`, from `MeshTables::hdr_tier` and the block's emission) as the section mesher
/// writes them, so a light source keeps shining across the LOD boundary; and the same fluid flag
/// on a `fluid` face, so the material stage's water reaches the distant tiles too. A
/// `shader_pack` takes the `shaders/` format (`crate::mesher::for_shaders_format`).
fn far_color(
    rgb: u32,
    shade: f32,
    light: (u8, u8),
    fluid: Option<Direction>,
    shader_pack: bool,
) -> u32 {
    // The colour keeps the Overworld's shades in every dimension; a shader pack's `shade` is the
    // dimension's.
    let channel = |shift: u32| (((rgb >> shift) & 255u32) as f32 * shade) as u32;
    let color = crate::mesher::giving_off(
        crate::mesher::emitting(
            channel(16) | channel(8) << 8 | channel(0) << 16 | 0xff000000,
            light.0,
        ),
        light.1,
    );
    if shader_pack {
        crate::mesher::for_shaders_format(color, fluid.map(|d| d as usize))
    } else if fluid.is_some() {
        as_fluid(color)
    } else {
        color
    }
}

/// The top vertex of a far tile of one block whose HDR tier and light level are `light`, on
/// sprite `layer`, as the LOD mesher emits it for a pack that isn't `shaders/`.
#[cfg(test)]
pub(crate) fn far_top_vertex(light: (u8, u8), layer: u16) -> TerrainVertex {
    let span = Span {
        min: 0,
        max: 4,
        state: BlockStateId(1),
        biome: 0,
        light: 240,
    };
    let columns: Vec<[Span; 1]> = vec![[span]; CELLS * CELLS];
    let refs: Vec<&[Span]> = columns.iter().map(|s| s.as_slice()).collect();
    let key = TileKey {
        x: 0,
        z: 0,
        level: 0,
    };
    let paint = |s: &Span, _, _| Material::<()> {
        faces: [
            Some(Paint {
                layer,
                light: s.light,
                color: far_color(0xffffff, 1.0, light, None, false),
                translucent: false,
                look: (),
            }),
            None,
        ],
        fluid: 0,
        opaque: true,
    };
    let (no_edges, covered) = (Default::default(), FxHashSet::default());
    let mesh = mesh_columns_with_edges(key, &refs, &covered, None, &no_edges, &[], paint);
    let top = mesh.solid.iter().map(|v| v.pos[1]).fold(f32::MIN, f32::max);
    let quads = mesh.solid.as_chunks::<4>().0;
    quads
        .iter()
        .find(|q| q.iter().all(|v| v.pos[1] == top))
        .unwrap()[0]
}

/// A far face's `QuadLook` words (`Mesher::looks`: 0 none, 1 the Overworld's shades, 2 the
/// Nether's) for its tint 0xRRGGBB: no ambient occlusion. A `fluid`'s side has the top's shade
/// times the side's, as the section mesher gives it.
pub(crate) fn far_look(looks: u8, rgb: u32, direction: Direction, fluid: bool) -> [u32; 2] {
    if looks == 0 {
        return [0; 2];
    }
    let nether = looks == 2;
    let mut shade = crate::mesher::cardinal_shade(nether, direction);
    if fluid && !matches!(direction, Direction::Up | Direction::Down) {
        shade *= crate::mesher::cardinal_shade(nether, Direction::Up);
    }
    crate::mesher::QuadLook::new(rgb, shade, direction as u32, [1.0; 4]).0
}

struct Segment<'a, L> {
    span: &'a Span,
    min: f32,
    max: f32,
    material: Material<L>,
    top: bool,
    bottom: bool,
}
fn hides<L>(
    neighbor: &Span,
    material: Material<L>,
    current: &Span,
    current_material: Material<L>,
) -> bool {
    material.opaque
        || neighbor.state == current.state
        || (material.fluid != 0 && material.fluid == current_material.fluid)
}

/// What faces merge by. The colour's alpha holds the HDR class and the block's light level
/// (`mesher::giving_off`), which a pack's `emission` reads, so faces of other levels stay apart.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct FaceKey {
    direction: Direction,
    plane: u32,
    overlay: u8,
    layer: u16,
    light: u16,
    color: u32,
    translucent: bool,
}
#[derive(Clone, Copy, Debug, PartialEq)]
struct Rect {
    u0: f32,
    v0: f32,
    u1: f32,
    v1: f32,
}
/// Faces by what they merge by: their key and their look (`Look`).
type Faces<L> = BTreeMap<(FaceKey, L), Vec<Rect>>;
fn add_face<L: Look>(
    faces: &mut Faces<L>,
    direction: Direction,
    plane: f32,
    rect: Rect,
    material: Material<L>,
) {
    for (overlay, paint) in material.faces.into_iter().enumerate() {
        let Some(paint) = paint else { continue };
        let key = FaceKey {
            direction,
            plane: plane.to_bits(),
            overlay: overlay as u8,
            layer: paint.layer,
            light: paint.light,
            color: paint.color,
            translucent: paint.translucent,
        };
        faces.entry((key, paint.look)).or_default().push(rect);
    }
}

#[cfg(test)]
fn mesh_columns(
    key: TileKey,
    columns: &[Column],
    covered: &FxHashSet<(i32, i32)>,
    covered_bounds: Option<[i32; 4]>,
    material: impl FnMut(&Span, Direction, [i32; 2]) -> Material<()>,
) -> SectionMesh {
    mesh_columns_with_neighbors(key, columns, covered, covered_bounds, &[], material)
}
#[cfg(test)]
fn mesh_columns_with_neighbors(
    key: TileKey,
    columns: &[Column],
    covered: &FxHashSet<(i32, i32)>,
    covered_bounds: Option<[i32; 4]>,
    neighbors: &[Column],
    material: impl FnMut(&Span, Direction, [i32; 2]) -> Material<()>,
) -> SectionMesh {
    assert!(neighbors.is_empty() || neighbors.len() == 4 * CELLS);
    let stride = key.size() / CELLS as i32;
    let columns: Vec<&[Span]> = columns.iter().map(|c| c.spans.as_slice()).collect();
    let edges = std::array::from_fn(|side| {
        neighbors
            .get(side * CELLS..(side + 1) * CELLS)
            .unwrap_or(&[])
            .iter()
            .enumerate()
            .map(|(row, column)| EdgeColumn {
                start: row as i32 * stride,
                end: (row as i32 + 1) * stride,
                spans: column.spans.as_slice(),
                unknown: false,
            })
            .collect()
    });
    mesh_columns_with_edges::<()>(
        key,
        &columns,
        covered,
        covered_bounds,
        &edges,
        &[],
        material,
    )
}
/// From this tile level up a cell is 64 blocks wide or more: the strata
/// inside the ground cannot be told apart, so a column is its surface.
const HEIGHTMAP_LEVEL: u8 = 6;
/// `column` as a heightmap: its top solid span reaching down to the bottom of
/// the world (so the walls toward lower neighbours are one face of the
/// surface's material, merged along the cliff), and the fluid over it.
fn heightmap(column: &[Span], mut fluid: impl FnMut(&Span) -> bool) -> Spans {
    let Some((top, below)) = column.split_last() else {
        return Spans::new();
    };
    let ground = |span: &Span| Span {
        min: crate::chunk::MIN_Y as i16,
        ..*span
    };
    let mut spans = Spans::with_capacity(2);
    if !fluid(top) {
        spans.push(ground(top));
    } else if let Some(under) = below.iter().rev().find(|&span| !fluid(span)) {
        // The bed is under all of the water, however many spans the water
        // takes: a chunk's own columns shade it a span a light level, a
        // previewed far column one span for the run.
        spans.push(ground(under));
        spans.push(Span {
            min: under.max,
            ..*top
        });
    } else {
        spans.push(*top);
    }
    spans
}
fn mesh_columns_with_edges<L: Look>(
    key: TileKey,
    columns: &[&[Span]],
    covered: &FxHashSet<(i32, i32)>,
    covered_bounds: Option<[i32; 4]>,
    neighbors: &[Vec<EdgeColumn<'_>>; 4],
    finer: &[TileKey],
    mut material: impl FnMut(&Span, Direction, [i32; 2]) -> Material<L>,
) -> SectionMesh {
    assert_eq!(columns.len(), CELLS * CELLS);
    // The heightmap columns are built here and borrowed like the tile's own.
    let heightmap_columns: Vec<Spans>;
    let heightmap_refs: Vec<&[Span]>;
    let heightmap_edges: [Vec<Spans>; 4];
    let heightmap_neighbors: [Vec<EdgeColumn<'_>>; 4];
    let (columns, neighbors) = if key.level >= HEIGHTMAP_LEVEL {
        let [ox, _, oz] = key.origin();
        let mut fluid = |span: &Span| material(span, Direction::Up, [ox, oz]).fluid != 0;
        heightmap_columns = columns
            .iter()
            .map(|column| heightmap(column, &mut fluid))
            .collect();
        heightmap_edges = neighbors.each_ref().map(|side| {
            side.iter()
                .map(|edge| heightmap(edge.spans, &mut fluid))
                .collect()
        });
        heightmap_refs = heightmap_columns.iter().map(Spans::as_slice).collect();
        heightmap_neighbors = std::array::from_fn(|side| {
            neighbors[side]
                .iter()
                .zip(&heightmap_edges[side])
                .map(|(edge, spans)| EdgeColumn {
                    start: edge.start,
                    end: edge.end,
                    spans: spans.as_slice(),
                    unknown: edge.unknown,
                })
                .collect()
        });
        (&heightmap_refs[..], &heightmap_neighbors)
    } else {
        (columns, neighbors)
    };
    let mut count = CELLS * CELLS;
    let edge_offsets = std::array::from_fn::<_, 4, _>(|side| {
        let start = count;
        count += neighbors[side].len();
        start
    });
    let stride = key.size() / CELLS as i32;
    let [ox, _, oz] = key.origin();
    // A cell meets full-detail or finer terrain: it is meshed in smaller steps.
    let cell_step = |x: usize, z: usize| {
        let (wx, wz) = (ox + x as i32 * stride, oz + z as i32 * stride);
        let overlaps = covered_bounds.is_some_and(|[x0, z0, x1, z1]| {
            wx < x1 && wx + stride > x0 && wz < z1 && wz + stride > z0
        });
        let mut step = if overlaps { stride.min(16) } else { stride };
        for other in finer {
            let [x, _, z] = other.origin();
            if wx < x + other.size() && x < wx + stride && wz < z + other.size() && z < wz + stride
            {
                step = step.min(other.size());
            }
        }
        // The cells of the coarsest tiles are thousands of blocks wide: a
        // few steps each keep the work bounded, the cut around finer terrain
        // coarse for as long as such a tile stands in for its children.
        step.max(stride / MAX_STEPS)
    };
    let filled = fill_buried_gaps(
        columns,
        neighbors,
        stride,
        |x, z| cell_step(x, z) == stride,
        |span| material(span, Direction::Up, [ox, oz]).fluid != 0,
    );
    // A cell's faces take the colours at its centre. The tile's neighbours'
    // columns only hide faces, so their colours never show.
    let centre = |i: usize| {
        if i < CELLS * CELLS {
            [
                ox + (i % CELLS) as i32 * stride + stride / 2,
                oz + (i / CELLS) as i32 * stride + stride / 2,
            ]
        } else {
            [ox, oz]
        }
    };
    let mut materials = Vec::new();
    let prepared: Vec<Vec<Segment<'_, L>>> = filled
        .iter()
        .map(FilledSpans::as_slice)
        .chain(neighbors.iter().flatten().map(|edge| edge.spans))
        .enumerate()
        .map(|(index, column)| {
            let at = centre(index);
            materials.clear();
            materials.extend(column.iter().map(|s| material(s, Direction::Up, at)));
            column
                .iter()
                .enumerate()
                .filter(|(_, span)| span.min < span.max)
                .map(|(i, span)| {
                    let current = materials[i];
                    let top = !column.get(i + 1).is_some_and(|next| {
                        next.min == span.max && hides(next, materials[i + 1], span, current)
                    });
                    let bottom = i == 0
                        || !(column[i - 1].max == span.min
                            && hides(&column[i - 1], materials[i - 1], span, current));
                    Segment {
                        span,
                        min: f32::from(span.min),
                        max: f32::from(span.max)
                            - if current.fluid != 0 && top {
                                1.0 / 9.0
                            } else {
                                0.0
                            },
                        material: current,
                        top,
                        bottom,
                    }
                })
                .collect()
        })
        .collect();
    let mut faces = Faces::<L>::new();
    let finer_keys: FxHashSet<_> = finer.iter().copied().collect();
    let mut finer_levels: Vec<_> = finer.iter().map(|key| key.level).collect();
    finer_levels.sort_unstable();
    finer_levels.dedup();
    let is_covered = |x: i32, z: i32| {
        covered.contains(&(x.div_euclid(16), z.div_euclid(16)))
            || finer_levels.iter().any(|&level| {
                let size = 16 << level;
                finer_keys.contains(&TileKey {
                    x: x.div_euclid(size),
                    z: z.div_euclid(size),
                    level,
                })
            })
    };
    for z in 0..CELLS {
        for x in 0..CELLS {
            let (wx, wz) = (ox + x as i32 * stride, oz + z as i32 * stride);
            let step = cell_step(x, z);
            let column = &prepared[z * CELLS + x];
            let own_sky = column.last().map_or(0, |top| top.span.light & 0xff);
            for dz in (0..stride).step_by(step as usize) {
                for dx in (0..stride).step_by(step as usize) {
                    if is_covered(wx + dx, wz + dz) {
                        continue;
                    }
                    let (x0, z0) = (
                        (x as i32 * stride + dx) as f32,
                        (z as i32 * stride + dz) as f32,
                    );
                    let (x1, z1) = (x0 + step as f32, z0 + step as f32);
                    for segment in column {
                        if segment.top {
                            add_face(
                                &mut faces,
                                Direction::Up,
                                segment.max,
                                Rect {
                                    u0: x0,
                                    v0: z0,
                                    u1: x1,
                                    v1: z1,
                                },
                                segment.material,
                            );
                        }
                        if segment.bottom {
                            add_face(
                                &mut faces,
                                Direction::Down,
                                segment.min,
                                Rect {
                                    u0: x0,
                                    v0: z0,
                                    u1: x1,
                                    v1: z1,
                                },
                                material(segment.span, Direction::Down, centre(z * CELLS + x)),
                            );
                        }
                        for (direction, nx, nz, edge, nw, plane, u0, u1) in [
                            (
                                Direction::West,
                                x as i32 - 1,
                                z as i32,
                                dx == 0,
                                [wx + dx - 1, wz + dz],
                                x0,
                                z0,
                                z1,
                            ),
                            (
                                Direction::East,
                                x as i32 + 1,
                                z as i32,
                                dx + step == stride,
                                [wx + dx + step, wz + dz],
                                x1,
                                z0,
                                z1,
                            ),
                            (
                                Direction::North,
                                x as i32,
                                z as i32 - 1,
                                dz == 0,
                                [wx + dx, wz + dz - 1],
                                z0,
                                x0,
                                x1,
                            ),
                            (
                                Direction::South,
                                x as i32,
                                z as i32 + 1,
                                dz + step == stride,
                                [wx + dx, wz + dz + step],
                                z1,
                                x0,
                                x1,
                            ),
                        ] {
                            // Near meshes may have culled against the real neighbor.
                            // Keep a finite seal where their full-detail area begins:
                            // opaque only, as the near water carries on into the far
                            // water and a seal shows through it as a wall.
                            if is_covered(nw[0], nw[1]) {
                                if segment.material.opaque {
                                    add_side(
                                        &mut faces,
                                        direction,
                                        plane,
                                        u0,
                                        u1,
                                        segment,
                                        &[],
                                        || material(segment.span, direction, centre(z * CELLS + x)),
                                        own_sky,
                                    );
                                }
                            } else if !edge {
                                add_side(
                                    &mut faces,
                                    direction,
                                    plane,
                                    u0,
                                    u1,
                                    segment,
                                    column,
                                    || material(segment.span, direction, centre(z * CELLS + x)),
                                    own_sky,
                                );
                            } else if (0..CELLS as i32).contains(&nx)
                                && (0..CELLS as i32).contains(&nz)
                            {
                                add_side(
                                    &mut faces,
                                    direction,
                                    plane,
                                    u0,
                                    u1,
                                    segment,
                                    &prepared[nz as usize * CELLS + nx as usize],
                                    || material(segment.span, direction, centre(z * CELLS + x)),
                                    own_sky,
                                );
                            } else {
                                let edge_side = match direction {
                                    Direction::West => 0,
                                    Direction::East => 1,
                                    Direction::North => 2,
                                    Direction::South => 3,
                                    _ => unreachable!(),
                                };
                                if neighbors[edge_side].is_empty() {
                                    add_side(
                                        &mut faces,
                                        direction,
                                        plane,
                                        u0,
                                        u1,
                                        segment,
                                        &[],
                                        || material(segment.span, direction, centre(z * CELLS + x)),
                                        own_sky,
                                    );
                                }
                                // A coarse face can meet several finer columns.
                                // Clip each interval independently to avoid missing walls.
                                for (i, edge) in neighbors[edge_side].iter().enumerate() {
                                    if edge.unknown {
                                        continue;
                                    }
                                    let start = u0.max(edge.start as f32);
                                    let end = u1.min(edge.end as f32);
                                    if start < end {
                                        add_side(
                                            &mut faces,
                                            direction,
                                            plane,
                                            start,
                                            end,
                                            segment,
                                            &prepared[edge_offsets[edge_side] + i],
                                            || {
                                                material(
                                                    segment.span,
                                                    direction,
                                                    centre(z * CELLS + x),
                                                )
                                            },
                                            own_sky,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let mut mesh = SectionMesh::default();
    for (key, mut rects) in faces {
        merge(&mut rects);
        for rect in rects {
            emit(&mut mesh, key, rect)
        }
    }
    mesh.finish_sprite_layers();
    mesh
}

/// A cube node as a closed shell: a face wherever a drawn voxel meets air, a
/// voxel that does not hide it, or the edge of the node (which has no
/// neighbours here, so no crack opens between levels). Faces are `1 << level`
/// blocks per voxel, in node-local blocks, merged like the far columns' and
/// appended to `out` (the caller sorts the solid quads: `SectionMesh::sort_solid`).
/// A fluid voxel holding `sea_surface` (the sea level + 1, from
/// `CubeSampler::sea_surface`) is drawn up to it, not to its top.
/// `water`: the sea's surface for the light under water (`CubeSampler::water_surface`).
pub(super) fn mesh_cube(
    mesher: &mut Mesher,
    node: &CubeNode,
    air: BlockStateId,
    sea_surface: Option<i32>,
    water: Option<i32>,
    context: &WorkerContext,
    out: &mut SectionMesh,
) {
    let through = |state| lets_sky_through(context, state);
    let seas = Seas {
        surface: sea_surface,
        water,
    };
    match mesher.looks != 0 {
        false => {
            let material = |s: &Span, d, at| mesher.material(s, d, at, context);
            mesh_voxels::<()>(node, air, seas, material, through, out);
        }
        true => {
            let material = |s: &Span, d, at| mesher.material(s, d, at, context);
            mesh_voxels::<[u32; 2]>(node, air, seas, material, through, out);
        }
    }
}

/// The seas a cube node is meshed with.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Seas {
    /// The sea's surface the sampler's water voxels stop at (`CubeSampler::sea_surface`).
    pub surface: Option<i32>,
    /// The sea's surface the light under water is measured from
    /// (`CubeSampler::water_surface`, `lod::water_depth`).
    pub water: Option<i32>,
}

/// The sea's surface alone (no light under water): as before `Seas`.
impl From<Option<i32>> for Seas {
    fn from(surface: Option<i32>) -> Self {
        Self {
            surface,
            water: None,
        }
    }
}

/// Whether an opaque far voxel of `state` lets the sky through to what lies under it, dimmed:
/// a block light passes (`light_permeable`: not a solid render, or no dampening), as leaves and
/// snow layers. Far terrain has no light propagation, so without this a far tree's canopy was
/// a roof and the ground under it was drawn at sky light 4, near black (Lyle, 2026-11-24).
pub(crate) fn lets_sky_through(context: &WorkerContext, state: BlockStateId) -> bool {
    context
        .tables
        .facts(state)
        .is_some_and(|f| f.light_permeable)
}

/// A voxel in the sun: sky light 15.
const SUNLIT: u16 = 240;
/// A voxel whose sky comes through foliage (leaves, snow layers): sky light 13, about what the
/// ground under near trees gets once light spreads in from the sides.
const UNDER_FOLIAGE: u16 = 13 << 4;
/// A voxel with a roof over it, in the node or above it: sky light 4. Far
/// terrain has no light propagation, so this stands for the dark under an
/// overhang (an island over the sea, a cliff) without lighting its inside.
const SHADED: u16 = 4 << 4;

/// What a voxel does to the sky over what lies under it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Roof {
    None,
    /// Opaque, but light passes (leaves, snow layers): dims the sky.
    Foliage,
    Solid,
}

/// Each voxel's sky light: [`SUNLIT`] with nothing over it in the node and the node's column
/// not covered above it (`CubeNode::column_covered`), [`UNDER_FOLIAGE`] with only foliage over
/// it, else [`SHADED`].
fn sky_lit(node: &CubeNode, mut roof: impl FnMut(Voxel) -> Roof) -> Box<[u16; VOLUME]> {
    let mut lit = Box::new([SUNLIT; VOLUME]);
    if node.covered_mask().is_none() && node.as_uniform().is_some() {
        return lit;
    }
    for z in 0..CUBE_SIDE {
        for x in 0..CUBE_SIDE {
            let mut sky = if node.column_covered(x, z) {
                SHADED
            } else {
                SUNLIT
            };
            for y in (0..CUBE_SIDE).rev() {
                lit[CubeNode::index(x, y, z)] = sky;
                if sky != SHADED {
                    match roof(node.get(x, y, z)) {
                        Roof::None => {}
                        Roof::Foliage => sky = UNDER_FOLIAGE,
                        Roof::Solid => sky = SHADED,
                    }
                }
            }
        }
    }
    lit
}

fn mesh_voxels<L: Look>(
    node: &CubeNode,
    air: BlockStateId,
    seas: impl Into<Seas>,
    material: impl FnMut(&Span, Direction, [i32; 2]) -> Material<L>,
    lets_sky_through: impl Fn(BlockStateId) -> bool,
    out: &mut SectionMesh,
) {
    let faces = voxel_faces(node, air, seas.into(), material, lets_sky_through);
    let unit = (1_i32 << node.key.level) as f32;
    let stats = crate::geometry_stats::on();
    let quads_before = (out.solid.len() + out.translucent.len()) / 4;
    let (mut unmerged, mut merged, mut plain, mut shell) = (0, 0, 0, 0);
    for (key, mut rects) in faces {
        if stats {
            unmerged += rects.len();
            plain += plain_greedy_len(&rects, unit);
        }
        if !merge_cells(&mut rects, unit) {
            merge(&mut rects);
        }
        let quads = (out.solid.len() + out.translucent.len()) / 4;
        merged += rects.len();
        for rect in rects {
            emit(out, key, rect);
        }
        let plane = f32::from_bits(key.0.plane);
        if stats && (plane == 0.0 || plane == unit * CELLS as f32) {
            shell += (out.solid.len() + out.translucent.len()) / 4 - quads;
        }
    }
    if stats {
        use crate::geometry_stats as g;
        g::FAR_NODES.add(1);
        g::FAR_FACES.add(unmerged as u64);
        g::FAR_MERGED_RECTS.add(merged as u64);
        g::FAR_GREEDY_RECTS.add(plain as u64);
        g::FAR_SHELL_QUADS.add(shell as u64);
        g::FAR_QUADS.add(((out.solid.len() + out.translucent.len()) / 4 - quads_before) as u64);
    }
    out.finish_sprite_layers();
}

/// The unmerged faces of a node: one rect per exposed voxel side, by what they merge by.
fn voxel_faces<L: Look>(
    node: &CubeNode,
    air: BlockStateId,
    seas: impl Into<Seas>,
    mut material: impl FnMut(&Span, Direction, [i32; 2]) -> Material<L>,
    lets_sky_through: impl Fn(BlockStateId) -> bool,
) -> Faces<L> {
    let seas: Seas = seas.into();
    if node.as_uniform().is_some_and(|v| v.state == air) {
        return Faces::new();
    }
    let sea_surface = seas.surface;
    let scale = (1_i32 << node.key.level) as f32;
    let [ox, oy, oz] = node.key.origin();
    // The sea's surface in node-local blocks: a fluid voxel holding it (one of
    // 128 blocks or more, the generator's `water_at_sea`) stops there.
    let surface = sea_surface.map(|top| (i64::from(top) - i64::from(oy)) as f32);
    let sea_top =
        sea_surface.is_some_and(|top| i64::from(oy) + i64::from(node.key.size()) == i64::from(top));
    let span = |voxel: Voxel, light: u16| Span {
        min: 0,
        max: 1,
        state: voxel.state,
        biome: voxel.biome,
        light,
    };
    // (opaque, fluid) by state: whether a voxel hides a face behind it.
    let mut hiding: FxHashMap<u32, (bool, u8)> = FxHashMap::default();
    let lit = sky_lit(node, |voxel| {
        // Air never roofs anything, whatever the material lookup says of it.
        if voxel.state == air {
            return Roof::None;
        }
        let opaque = hiding
            .entry(voxel.state.0)
            .or_insert_with(|| {
                let m = material(&span(voxel, SUNLIT), Direction::Up, [0, 0]);
                (m.opaque, m.fluid)
            })
            .0;
        match (opaque, lets_sky_through(voxel.state)) {
            (false, _) => Roof::None,
            (true, true) => Roof::Foliage,
            (true, false) => Roof::Solid,
        }
    });
    // Which voxels are water, and the sea's surface over the node's bottom: the light of a
    // face under water (`water_depth`, as `gfx/cube_mesh.wgsl`'s `wet_code_of`).
    let water = seas.water.map(|top| water_depth::node_local(top, oy));
    let mut wet = vec![false; VOLUME];
    let mut last: Option<(BlockStateId, bool)> = None;
    for (i, wet) in wet.iter_mut().enumerate() {
        let state = node.at(i).state;
        *wet = match last {
            Some((s, w)) if s == state => w,
            _ => {
                let w = state != air
                    && hiding
                        .entry(state.0)
                        .or_insert_with(|| {
                            let m = material(&span(node.at(i), SUNLIT), Direction::Up, [0, 0]);
                            (m.opaque, m.fluid)
                        })
                        .1
                        == 1;
                last = Some((state, w));
                w
            }
        };
    }
    let wet_code = |direction: Direction, inside: bool, [x, y, z]: [i32; 3]| -> u8 {
        let up = matches!(direction, Direction::Up);
        if inside {
            let (x, y, z) = (x as usize, y as usize, z as usize);
            if !wet[CubeNode::index(x, y, z)] {
                return 0;
            }
            let surface = water_depth::surface_over(
                y,
                scale,
                |y| wet[CubeNode::index(x, y, z)],
                node.fluid_top(x, z),
                water,
            );
            water_depth::face_code(surface, y as f32 * scale, scale, up)
        } else if matches!(direction, Direction::Down) {
            0
        } else {
            // Past the node's edge nothing is known of the water but the sea's: a face
            // under it looks into it (open ground below the sea is under water).
            let front_bottom = if up {
                CUBE_SIDE as f32 * scale
            } else {
                y as f32 * scale
            };
            water_depth::open_code(water, front_bottom, scale, up)
        }
    };
    let mut faces = Faces::new();
    const SIDES: [(Direction, [i32; 3]); 6] = [
        (Direction::Up, [0, 1, 0]),
        (Direction::Down, [0, -1, 0]),
        (Direction::North, [0, 0, -1]),
        (Direction::South, [0, 0, 1]),
        (Direction::West, [-1, 0, 0]),
        (Direction::East, [1, 0, 0]),
    ];
    for y in 0..CUBE_SIDE {
        for z in 0..CUBE_SIDE {
            for x in 0..CUBE_SIDE {
                let voxel = node.get(x, y, z);
                if voxel.state == air {
                    continue;
                }
                let own = span(voxel, lit[CubeNode::index(x, y, z)]);
                let at = [ox + x as i32 * scale as i32, oz + z as i32 * scale as i32];
                for (direction, [dx, dy, dz]) in SIDES {
                    let (nx, ny, nz) = (x as i32 + dx, y as i32 + dy, z as i32 + dz);
                    let inside = [nx, ny, nz]
                        .iter()
                        .all(|&c| (0..CUBE_SIDE as i32).contains(&c));
                    if inside {
                        let next = node.get(nx as usize, ny as usize, nz as usize);
                        if next.state == voxel.state {
                            continue;
                        }
                        if next.state != air {
                            let (opaque, fluid) =
                                *hiding.entry(next.state.0).or_insert_with(|| {
                                    let m = material(&span(next, SUNLIT), Direction::Up, at);
                                    (m.opaque, m.fluid)
                                });
                            let (_, own_fluid) =
                                *hiding.entry(voxel.state.0).or_insert_with(|| {
                                    let m = material(&own, Direction::Up, at);
                                    (m.opaque, m.fluid)
                                });
                            if opaque || (fluid != 0 && fluid == own_fluid) {
                                continue;
                            }
                        }
                    } else {
                        // A fluid's faces on the node's edge are inside the
                        // water the next node goes on with: drawn, they show
                        // through it as a grid. Except its top on a node whose
                        // top is the sea's surface: there the sea ends.
                        // Nor on a column whose fluid ends in this node
                        // (`CubeNode::fluid_top`): a lake, river or sea whose
                        // top lies on the node's top, which no node above
                        // draws.
                        let (_, own_fluid) = *hiding.entry(voxel.state.0).or_insert_with(|| {
                            let m = material(&own, Direction::Up, at);
                            (m.opaque, m.fluid)
                        });
                        let ends = sea_top || node.fluid_top(x, z).is_some();
                        if own_fluid != 0 && !(matches!(direction, Direction::Up) && ends) {
                            continue;
                        }
                    }
                    let (a, b, plane) = match direction {
                        Direction::Up => (x, z, y + 1),
                        Direction::Down => (x, z, y),
                        Direction::North => (x, y, z),
                        Direction::South => (x, y, z + 1),
                        Direction::West => (z, y, x),
                        Direction::East => (z, y, x + 1),
                    };
                    let mut rect = Rect {
                        u0: a as f32 * scale,
                        v0: b as f32 * scale,
                        u1: (a + 1) as f32 * scale,
                        v1: (b + 1) as f32 * scale,
                    };
                    let mut plane = plane as f32 * scale;
                    // The column's own fluid surface first, else the sea's.
                    if let Some(surface) = node.fluid_top(x, z).or(surface)
                        && (y as f32 * scale) < surface
                        && ((y + 1) as f32 * scale) > surface
                    {
                        let (_, own_fluid) = *hiding.entry(voxel.state.0).or_insert_with(|| {
                            let m = material(&own, Direction::Up, at);
                            (m.opaque, m.fluid)
                        });
                        if own_fluid != 0 {
                            match direction {
                                Direction::Up => plane = surface,
                                Direction::Down => {}
                                _ => rect.v1 = surface,
                            }
                        }
                    }
                    // A face takes the light of the cell in front of it, as in
                    // Minecraft: a cliff's wall is in the sun when the air
                    // beside it sees the sky, not only its top voxel. Past the
                    // node's edge a top takes its own column's light at the
                    // node's top and an underside is shaded, as under an
                    // overhang. A wall there faces air this node does not hold
                    // (its own column says nothing of it: a cliff rising past
                    // the node has rock over it): in the sun, as a cliff's.
                    let front = if inside {
                        lit[CubeNode::index(nx as usize, ny as usize, nz as usize)]
                    } else {
                        match direction {
                            Direction::Down => SHADED,
                            Direction::Up if node.column_covered(x, z) => SHADED,
                            _ => SUNLIT,
                        }
                    };
                    let wet = wet_code(direction, inside, [nx, ny, nz]);
                    let front = water_depth::under_water(front, water_depth::wet_sky(wet));
                    let face = span(voxel, front);
                    add_face(
                        &mut faces,
                        direction,
                        plane,
                        rect,
                        material(&face, direction, at),
                    );
                }
            }
        }
    }
    faces
}

/// A face of [`voxel_faces`] (one exposed voxel side and overlay, unmerged),
/// for the GPU mesher's compare test (`gfx::cube_mesh`).
#[cfg(test)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TestFace {
    pub direction: Direction,
    /// The face's plane, node-local blocks.
    pub plane: f32,
    /// `[u0, v0, u1, v1]`, node-local blocks (axes as `voxel_faces`).
    pub rect: [f32; 4],
    pub overlay: u8,
    pub layer: u16,
    pub light: u16,
    pub color: u32,
    pub translucent: bool,
}

/// A test material's paint: `(layer, color, translucent)`.
#[cfg(test)]
pub(crate) type TestPaint = (u16, u32, bool);

/// [`voxel_faces`] of `node`, with materials from `style(state, biome,
/// direction) -> (paints, fluid, opaque)` (each paint takes its span's light).
#[cfg(test)]
pub(crate) fn voxel_faces_for_test(
    node: &CubeNode,
    air: BlockStateId,
    seas: impl Into<Seas>,
    style: impl Fn(BlockStateId, u16, Direction) -> ([Option<TestPaint>; 2], u8, bool),
    lets_sky_through: impl Fn(BlockStateId) -> bool,
) -> Vec<TestFace> {
    let material = |span: &Span, direction: Direction, _: [i32; 2]| {
        let (paints, fluid, opaque) = style(span.state, span.biome, direction);
        Material::<()> {
            faces: paints.map(|p| {
                p.map(|(layer, color, translucent)| Paint {
                    layer,
                    light: span.light,
                    color,
                    translucent,
                    look: (),
                })
            }),
            fluid,
            opaque,
        }
    };
    voxel_faces(node, air, seas.into(), material, lets_sky_through)
        .into_iter()
        .flat_map(|((key, ()), rects)| {
            rects.into_iter().map(move |r| TestFace {
                direction: key.direction,
                plane: f32::from_bits(key.plane),
                rect: [r.u0, r.v0, r.u1, r.v1],
                overlay: key.overlay,
                layer: key.layer,
                light: key.light,
                color: key.color,
                translucent: key.translucent,
            })
        })
        .collect()
}

#[cfg(test)]
mod refinement_tests {
    use super::*;
    #[test]
    fn fallback_mesh_leaves_exactly_the_fine_tiles_footprints_empty() {
        let parent = TileKey {
            x: -1,
            z: -1,
            level: 5,
        };
        // Smaller than one coarse cell, away from the parent's outer edges.
        let fine = TileKey {
            x: -17,
            z: -17,
            level: 0,
        };
        let columns = vec![
            Column {
                surface: None,
                spans: vec![Span {
                    min: 0,
                    max: 8,
                    state: BlockStateId(1),
                    biome: 0,
                    light: 240,
                }]
                .into()
            };
            256
        ];
        let columns: Vec<&[Span]> = columns.iter().map(|c| c.spans.as_slice()).collect();
        let mesh = mesh_columns_with_edges::<()>(
            parent,
            &columns,
            &FxHashSet::default(),
            None,
            &[Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            &[fine],
            |_, _, _| Material {
                faces: [
                    Some(Paint {
                        layer: 1,
                        light: 240,
                        color: u32::MAX,
                        translucent: false,
                        look: (),
                    }),
                    None,
                ],
                fluid: 0,
                opaque: true,
            },
        );
        let [ox, _, oz] = parent.origin();
        let [fx, _, fz] = fine.origin();
        let mut area = 0.0;
        for quad in mesh.solid.as_chunks::<4>().0 {
            if !quad.iter().all(|v| v.pos[1] == 8.0) {
                continue;
            }
            let a = glam::Vec3::from(quad[0].pos);
            let b = glam::Vec3::from(quad[1].pos);
            let c = glam::Vec3::from(quad[2].pos);
            let normal = (b - a).cross(c - a);
            area += normal.y;
            let min_x = quad.iter().map(|v| v.pos[0]).fold(f32::INFINITY, f32::min) + ox as f32;
            let max_x = quad
                .iter()
                .map(|v| v.pos[0])
                .fold(f32::NEG_INFINITY, f32::max)
                + ox as f32;
            let min_z = quad.iter().map(|v| v.pos[2]).fold(f32::INFINITY, f32::min) + oz as f32;
            let max_z = quad
                .iter()
                .map(|v| v.pos[2])
                .fold(f32::NEG_INFINITY, f32::max)
                + oz as f32;
            assert!(
                !(min_x < (fx + 16) as f32
                    && max_x > fx as f32
                    && min_z < (fz + 16) as f32
                    && max_z > fz as f32)
            );
        }
        assert_eq!(area, (parent.size() * parent.size() - 256) as f32);
    }
    /// A neighbour that is still to come draws no wall against it; an empty
    /// one (out of range) does.
    #[test]
    fn unknown_neighbor_leaves_its_side_out() {
        let key = TileKey {
            x: 0,
            z: 0,
            level: 0,
        };
        let columns = vec![
            Column {
                surface: None,
                spans: vec![Span {
                    min: 0,
                    max: 8,
                    state: BlockStateId(1),
                    biome: 0,
                    light: 240,
                }]
                .into()
            };
            256
        ];
        let columns: Vec<&[Span]> = columns.iter().map(|c| c.spans.as_slice()).collect();
        let empty = Column::default();
        let east_quads = |unknown: bool| {
            let edge = EdgeColumn {
                start: 0,
                end: 16,
                spans: empty.spans.as_slice(),
                unknown,
            };
            let neighbors = [Vec::new(), vec![edge], Vec::new(), Vec::new()];
            let mesh = mesh_columns_with_edges::<()>(
                key,
                &columns,
                &FxHashSet::default(),
                None,
                &neighbors,
                &[],
                |_, _, _| Material {
                    faces: [
                        Some(Paint {
                            layer: 1,
                            light: 240,
                            color: u32::MAX,
                            translucent: false,
                            look: (),
                        }),
                        None,
                    ],
                    fluid: 0,
                    opaque: true,
                },
            );
            mesh.solid
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|quad| quad.iter().all(|v| v.pos[0] == 16.0))
                .count()
        };
        assert!(east_quads(false) > 0, "a wall faces the empty neighbour");
        assert_eq!(east_quads(true), 0, "none faces the unknown one");
    }
}

/// Result of [`fill_buried_gaps`]: borrows unchanged columns directly and
/// keeps changed short columns in inline [`Spans`] without per-column `Vec`
/// allocations.
enum FilledSpans<'a> {
    Borrowed(&'a [Span]),
    Owned(Spans),
}
impl FilledSpans<'_> {
    #[inline]
    fn as_slice(&self) -> &[Span] {
        match self {
            Self::Borrowed(spans) => spans,
            Self::Owned(spans) => spans.as_slice(),
        }
    }
}
/// The tile's columns with the gaps no open air reaches filled with the
/// material below them, or the fluid above them (kelp and seagrass leave gaps
/// in water): a cave seen from nowhere adds no faces. A gap is open when a
/// neighbouring column's top lies below the gap's top, so that column's open
/// air looks into it, when a gap of the tile's neighbour meets it, or when it
/// meets an open gap of a neighbouring column: the air under a canopy reaches
/// the sky through any clearing, where filling it raised pillars of the floor
/// block. Unknown neighbours, and cells that `whole` rejects (they meet
/// full-detail or finer terrain), count as open; those cells keep their gaps.
fn fill_buried_gaps<'a>(
    columns: &'a [&'a [Span]],
    neighbors: &'a [Vec<EdgeColumn<'a>>; 4],
    stride: i32,
    whole: impl Fn(usize, usize) -> bool,
    mut fluid: impl FnMut(&Span) -> bool,
) -> Vec<FilledSpans<'a>> {
    let top = |spans: &[Span]| {
        spans
            .iter()
            .rev()
            .find(|span| span.min < span.max)
            .map_or(i16::MIN, |span| span.max)
    };
    // Each column's gaps: the index of the span above, the gap's bottom and top.
    let gaps_of = |spans: &[Span]| -> Vec<(usize, i16, i16)> {
        spans
            .windows(2)
            .enumerate()
            .filter(|(_, pair)| pair[0].max < pair[1].min)
            .map(|(k, pair)| (k + 1, pair[0].max, pair[1].min))
            .collect()
    };
    let meets =
        |(lo, hi): (i16, i16), (other_lo, other_hi): (i16, i16)| lo < other_hi && other_lo < hi;
    let tops: [i16; CELLS * CELLS] = std::array::from_fn(|i| {
        if whole(i % CELLS, i / CELLS) {
            top(columns[i])
        } else {
            i16::MIN
        }
    });
    let gaps: Vec<Vec<(usize, i16, i16)>> = (0..CELLS * CELLS)
        .map(|i| {
            if whole(i % CELLS, i / CELLS) {
                gaps_of(columns[i])
            } else {
                Vec::new()
            }
        })
        .collect();
    let touching = |side: usize, cell: usize| {
        let (start, end) = (cell as i32 * stride, (cell as i32 + 1) * stride);
        neighbors[side]
            .iter()
            .filter(move |edge| edge.start < end && start < edge.end)
    };
    let edge = |side: usize, cell: usize| {
        touching(side, cell)
            .map(|edge| top(edge.spans))
            .min()
            .unwrap_or(i16::MIN)
    };
    // A gap of the tile's neighbour may be open through tiles this one can't
    // see: it counts as open.
    let edge_gap = |side: usize, cell: usize, gap: (i16, i16)| {
        touching(side, cell).any(|edge| {
            gaps_of(edge.spans)
                .iter()
                .any(|&(_, lo, hi)| meets((lo, hi), gap))
        })
    };
    let around = |i: usize| {
        let (x, z) = (i % CELLS, i / CELLS);
        [
            (x > 0).then(|| i - 1),
            (x + 1 < CELLS).then(|| i + 1),
            (z > 0).then(|| i - CELLS),
            (z + 1 < CELLS).then(|| i + CELLS),
        ]
        .into_iter()
        .flatten()
    };
    let mut open: Vec<Vec<bool>> = gaps.iter().map(|g| vec![false; g.len()]).collect();
    let mut reached = Vec::new();
    for i in 0..CELLS * CELLS {
        let (x, z) = (i % CELLS, i / CELLS);
        let lowest = [
            if x > 0 { tops[i - 1] } else { edge(0, z) },
            if x + 1 < CELLS {
                tops[i + 1]
            } else {
                edge(1, z)
            },
            if z > 0 { tops[i - CELLS] } else { edge(2, x) },
            if z + 1 < CELLS {
                tops[i + CELLS]
            } else {
                edge(3, x)
            },
        ]
        .into_iter()
        .min()
        .unwrap_or(i16::MIN);
        for (g, &(_, lo, hi)) in gaps[i].iter().enumerate() {
            let gap = (lo, hi);
            if hi > lowest
                || (x == 0 && edge_gap(0, z, gap))
                || (x + 1 == CELLS && edge_gap(1, z, gap))
                || (z == 0 && edge_gap(2, x, gap))
                || (z + 1 == CELLS && edge_gap(3, x, gap))
            {
                open[i][g] = true;
                reached.push((i, g));
            }
        }
    }
    while let Some((i, g)) = reached.pop() {
        let (_, lo, hi) = gaps[i][g];
        for j in around(i) {
            for (h, &(_, other_lo, other_hi)) in gaps[j].iter().enumerate() {
                if !open[j][h] && meets((lo, hi), (other_lo, other_hi)) {
                    open[j][h] = true;
                    reached.push((j, h));
                }
            }
        }
    }
    columns
        .iter()
        .enumerate()
        .map(|(i, &spans)| {
            if open[i].iter().all(|&open| open) {
                return FilledSpans::Borrowed(spans);
            }
            let mut filled = Spans::with_capacity(spans.len());
            for (k, &span) in spans.iter().enumerate() {
                let mut span = span;
                let buried = gaps[i]
                    .iter()
                    .zip(&open[i])
                    .any(|(&(above, _, _), &open)| above == k && !open);
                if buried && let Some(below) = filled.last_mut() {
                    if fluid(&span) {
                        span.min = below.max;
                    } else {
                        below.max = span.min;
                    }
                }
                if let Some(last) = filled.last_mut()
                    && last.max == span.min
                    && last.state == span.state
                    && last.biome == span.biome
                    && last.light == span.light
                {
                    last.max = span.max;
                } else {
                    filled.push(span);
                }
            }
            FilledSpans::Owned(filled)
        })
        .collect()
}

/// Adds the parts of `segment`'s side not hidden by `neighbor`, the column
/// it faces. Parts above the neighbour's top face open air: reduced columns
/// and the seals at full-detail edges expose sides that were buried (their
/// recorded light is a cave's or none), so those take at least the sky light
/// over the top of the neighbour (or of this column, with no neighbour).
fn add_side<L: Look>(
    faces: &mut Faces<L>,
    direction: Direction,
    plane: f32,
    u0: f32,
    u1: f32,
    segment: &Segment<'_, L>,
    neighbor: &[Segment<'_, L>],
    mut side: impl FnMut() -> Material<L>,
    own_sky: u16,
) {
    let (open, sky) = neighbor.last().map_or((f32::NEG_INFINITY, own_sky), |top| {
        (f32::from(top.span.max), top.span.light & 0xff)
    });
    let mut cached = None;
    let mut add = |v0: f32, v1: f32| {
        let side = match cached {
            Some(side) => side,
            None => {
                let side = side();
                cached = Some(side);
                side
            }
        };
        let mut lit = side;
        for paint in lit.faces.iter_mut().flatten() {
            paint.light = (paint.light & 0xff00) | (paint.light & 0xff).max(sky);
        }
        let split = open.clamp(v0, v1);
        for (v0, v1, material) in [(v0, split, side), (split, v1, lit)] {
            if v0 < v1 {
                add_face(faces, direction, plane, Rect { u0, v0, u1, v1 }, material);
            }
        }
    };
    let mut floor = segment.min;
    for next in neighbor {
        if next.max <= floor
            || next.min >= segment.max
            || !hides(next.span, next.material, segment.span, segment.material)
        {
            continue;
        }
        if floor < next.min {
            add(floor, next.min.min(segment.max));
        }
        floor = floor.max(next.max);
        if floor >= segment.max {
            break;
        }
    }
    if floor < segment.max {
        add(floor, segment.max);
    }
}

fn merge(rects: &mut Vec<Rect>) {
    rects.sort_unstable_by(|a, b| {
        a.v0.total_cmp(&b.v0)
            .then(a.v1.total_cmp(&b.v1))
            .then(a.u0.total_cmp(&b.u0))
            .then(a.u1.total_cmp(&b.u1))
    });
    let mut end = 0;
    for i in 0..rects.len() {
        let rect = rects[i];
        if end > 0
            && rects[end - 1].v0 == rect.v0
            && rects[end - 1].v1 == rect.v1
            && rects[end - 1].u1 == rect.u0
        {
            rects[end - 1].u1 = rect.u1;
        } else {
            rects[end] = rect;
            end += 1
        }
    }
    rects.truncate(end);
    rects.sort_unstable_by(|a, b| {
        a.u0.total_cmp(&b.u0)
            .then(a.u1.total_cmp(&b.u1))
            .then(a.v0.total_cmp(&b.v0))
            .then(a.v1.total_cmp(&b.v1))
    });
    end = 0;
    for i in 0..rects.len() {
        let rect = rects[i];
        if end > 0
            && rects[end - 1].u0 == rect.u0
            && rects[end - 1].u1 == rect.u1
            && rects[end - 1].v1 == rect.v0
        {
            rects[end - 1].v1 = rect.v1;
        } else {
            rects[end] = rect;
            end += 1
        }
    }
    rects.truncate(end);
}
/// The rects a single rows-first greedy pass (`greedy`) leaves of one plane's faces, or what
/// `merge` leaves where they are not whole cells: `geometry_stats`' comparison with
/// `merge_cells`' best of four.
fn plain_greedy_len(rects: &[Rect], unit: f32) -> usize {
    let cell = |c: f32| {
        let n = c / unit;
        (n.fract() == 0.0 && (0.0..=CELLS as f32).contains(&n)).then_some(n as u8)
    };
    let mut grid: Grid = [0; CELLS];
    for r in rects {
        match (cell(r.u0), cell(r.v0), cell(r.u1), cell(r.v1)) {
            (Some(u0), Some(v0), Some(u1), Some(v1))
                if u1 == u0 + 1 && v1 == v0 + 1 && u0 < CELLS as u8 && v0 < CELLS as u8 =>
            {
                grid[v0 as usize] |= 1 << u0;
            }
            _ => {
                let mut copy = rects.to_vec();
                merge(&mut copy);
                return copy.len();
            }
        }
    }
    greedy(grid, false).len
}
/// A cell rect of a plane: `[u0, v0, u1, v1]` in cells.
type Cells = [u8; 4];
/// Bit `u` of row `v`: the cell is drawn.
type Grid = [u16; CELLS];

/// The rects of one plane's unit cells (`unit` blocks a side, 16 x 16 at most) as the fewest
/// rectangles of a few partitions: greedy rows then columns, greedy columns then rows, and the
/// runs of each row (or column) joined to the next one's where they match, which is what `merge`
/// does. Returns false, leaving `rects` as it was, when they are not whole cells (a fluid cut at
/// its surface): `merge` takes those.
fn merge_cells(rects: &mut Vec<Rect>, unit: f32) -> bool {
    let cell = |c: f32| {
        let n = c / unit;
        (n.fract() == 0.0 && (0.0..=CELLS as f32).contains(&n)).then_some(n as u8)
    };
    let mut grid: Grid = [0; CELLS];
    for r in rects.iter() {
        let (Some(u0), Some(v0), Some(u1), Some(v1)) =
            (cell(r.u0), cell(r.v0), cell(r.u1), cell(r.v1))
        else {
            return false;
        };
        if u1 != u0 + 1 || v1 != v0 + 1 || u0 >= CELLS as u8 || v0 >= CELLS as u8 {
            return false;
        }
        grid[v0 as usize] |= 1 << u0;
    }
    if rects.len() == 1 {
        return true;
    }
    let mut flipped: Grid = [0; CELLS];
    for (v, row) in grid.iter().enumerate() {
        for (u, column) in flipped.iter_mut().enumerate() {
            *column |= ((row >> u) & 1) << v;
        }
    }
    let mut best = greedy(grid, false);
    let found = joined(grid, false);
    if found.len < best.len {
        best = found;
    }
    // The columns' variants only where those left more than a pair.
    if best.len > 2 {
        for found in [greedy(flipped, true), joined(flipped, true)] {
            if found.len < best.len {
                best = found;
            }
        }
    }
    rects.clear();
    rects.extend(best.cells[..best.len].iter().map(|c| Rect {
        u0: f32::from(c[0]) * unit,
        v0: f32::from(c[1]) * unit,
        u1: f32::from(c[2]) * unit,
        v1: f32::from(c[3]) * unit,
    }));
    true
}
/// The rects of a partition: at most one a cell.
#[derive(Clone, Copy)]
struct Parts {
    len: usize,
    cells: [Cells; CELLS * CELLS],
}
impl Parts {
    /// `flipped`: the grid was the plane's columns, so its rects' axes go back.
    fn push(&mut self, rect: Cells, flipped: bool) {
        self.cells[self.len] = match flipped {
            false => rect,
            true => [rect[1], rect[0], rect[3], rect[2]],
        };
        self.len += 1;
    }
}
const NO_PARTS: Parts = Parts {
    len: 0,
    cells: [[0; 4]; CELLS * CELLS],
};
/// Greedy: from the first cell left, as far along its row as it goes, then as many rows down as
/// have all of that run.
fn greedy(mut grid: Grid, flipped: bool) -> Parts {
    let mut out = NO_PARTS;
    for v in 0..CELLS {
        while grid[v] != 0 {
            let u = grid[v].trailing_zeros();
            let width = (grid[v] >> u).trailing_ones();
            let run = (((1u32 << width) - 1) as u16) << u;
            let mut end = v + 1;
            while end < CELLS && grid[end] & run == run {
                end += 1;
            }
            for row in &mut grid[v..end] {
                *row &= !run;
            }
            out.push([u as u8, v as u8, (u + width) as u8, end as u8], flipped);
        }
    }
    out
}
/// Each row's runs, joined with the run of the same cells in the row after.
fn joined(grid: Grid, flipped: bool) -> Parts {
    // The rects as they grow (unflipped), by the column their run starts at in the row before
    // (`open`: the index + 1 of the rect, or 0) and in this one.
    let mut rects = [[0u8; 4]; CELLS * CELLS];
    let mut len = 0;
    let mut open = [0u8; CELLS];
    for v in 0..CELLS {
        let mut row = grid[v];
        let mut next = [0u8; CELLS];
        while row != 0 {
            let u = row.trailing_zeros();
            let width = (row >> u).trailing_ones();
            row &= !((((1u32 << width) - 1) as u16) << u);
            let u1 = (u + width) as u8;
            let above = usize::from(open[u as usize]);
            if above != 0 && rects[above - 1][2] == u1 {
                rects[above - 1][3] = v as u8 + 1;
                next[u as usize] = above as u8;
            } else {
                rects[len] = [u as u8, v as u8, u1, v as u8 + 1];
                len += 1;
                next[u as usize] = len as u8;
            }
        }
        open = next;
    }
    let mut out = NO_PARTS;
    for &rect in &rects[..len] {
        out.push(rect, flipped);
    }
    out
}
/// The widest face `emit` writes, in blocks: its UVs, counted from the face's
/// corner, must stay within `TerrainVertex::tiled`'s range.
const MAX_FACE: f32 = 1024.0;
/// A face that would be more than this many `MAX_FACE` pieces is one quad
/// whose UVs are scaled to fit: a cell of the coarsest tiles is thousands to
/// millions of blocks wide, and the texture repeats within it are far below a
/// pixel.
const MAX_PIECES: f32 = 4.0;
/// Steps along a cell of a tile cut around finer terrain, at most.
const MAX_STEPS: i32 = 32;
fn emit(mesh: &mut SectionMesh, key: (FaceKey, impl Look), rect: Rect) {
    let pieces = ((rect.u1 - rect.u0) / MAX_FACE).ceil() * ((rect.v1 - rect.v0) / MAX_FACE).ceil();
    if pieces > MAX_PIECES {
        let extent = (rect.u1 - rect.u0).max(rect.v1 - rect.v0);
        emit_quad(mesh, key, rect, (MAX_FACE / extent).min(1.0));
        return;
    }
    let mut u0 = rect.u0;
    while u0 < rect.u1 {
        let u1 = rect.u1.min(u0 + MAX_FACE);
        let mut v0 = rect.v0;
        while v0 < rect.v1 {
            let v1 = rect.v1.min(v0 + MAX_FACE);
            emit_quad(mesh, key, Rect { u0, v0, u1, v1 }, 1.0);
            v0 = v1;
        }
        u0 = u1;
    }
}
/// `uv_scale` shrinks the UVs, in blocks from the face's corner, of a face
/// too wide for them.
fn emit_quad(mesh: &mut SectionMesh, grouped: (FaceKey, impl Look), rect: Rect, uv_scale: f32) {
    let (key, look) = (grouped.0, grouped.1.words());
    mesh.note_sprite_layer(key.layer);
    let Rect { u0, v0, u1, v1 } = rect;
    let p = f32::from_bits(key.plane);
    let mut points = match key.direction {
        Direction::Up | Direction::Down => [[u0, p, v1], [u1, p, v1], [u1, p, v0], [u0, p, v0]],
        Direction::North | Direction::South => [[u0, v1, p], [u1, v1, p], [u1, v0, p], [u0, v0, p]],
        Direction::West | Direction::East => [[p, v1, u1], [p, v1, u0], [p, v0, u0], [p, v0, u1]],
    };
    if matches!(
        key.direction,
        Direction::Down | Direction::South | Direction::East
    ) {
        points.reverse()
    }
    if look != [0; 2] {
        let (looks, quads) = match key.translucent {
            true => (&mut mesh.translucent_looks, mesh.translucent.len() / 4),
            false => (&mut mesh.solid_looks, mesh.solid.len() / 4),
        };
        looks.resize(quads, crate::mesher::QuadLook::default());
        looks.push(crate::mesher::QuadLook(look));
    }
    let out = if key.translucent {
        &mut mesh.translucent
    } else {
        &mut mesh.solid
    };
    // Tile origins are integer multiples of a block, so local coordinates
    // retain the world texture phase without distant-coordinate precision loss;
    // a whole number of blocks off each UV keeps it (terrain.wgsl's `tile_uv`
    // repeats the sprite per block) and counts it from the face's corner.
    let uvs = points.map(|pos| match key.direction {
        Direction::Up | Direction::Down => [pos[0], -pos[2]],
        Direction::North | Direction::South => [pos[0], -pos[1]],
        Direction::West | Direction::East => [pos[2], -pos[1]],
    });
    let corner = [0, 1].map(|i| {
        uvs.iter()
            .map(|uv| uv[i])
            .fold(f32::INFINITY, f32::min)
            .floor()
    });
    out.extend(points.into_iter().zip(uvs).map(|(pos, uv)| {
        TerrainVertex::tiled(
            pos,
            [
                (uv[0] - corner[0]) * uv_scale,
                (uv[1] - corner[1]) * uv_scale,
            ],
            key.layer,
            key.color,
            key.light,
        )
    }));
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn far_grass_sides_with_a_tinted_overlay_draw_as_the_top() {
        let face = |tint| {
            Some(Style {
                layer: 1,
                tint,
                translucent: false,
            })
        };
        let plain = [face(Tint::None), face(Tint::Grass)];
        let snowy = [face(Tint::None), None];
        for d in [
            Direction::North,
            Direction::South,
            Direction::East,
            Direction::West,
        ] {
            assert!(grass_side_as_top("minecraft:grass_block", d, &plain));
            assert!(!grass_side_as_top("minecraft:grass_block", d, &snowy));
            assert!(!grass_side_as_top("minecraft:podzol", d, &plain));
        }
        assert!(!grass_side_as_top(
            "minecraft:grass_block",
            Direction::Up,
            &plain
        ));
        assert!(!grass_side_as_top(
            "minecraft:grass_block",
            Direction::Down,
            &plain
        ));
    }
    fn span(min: i16, max: i16, state: u32) -> Span {
        Span {
            min,
            max,
            state: BlockStateId(state),
            biome: 0,
            light: 240,
        }
    }
    fn columns() -> Vec<Column> {
        (0..CELLS * CELLS)
            .map(|_| Column {
                surface: None,
                spans: Spans::new(),
            })
            .collect()
    }
    fn material(span: &Span, _: Direction, _: [i32; 2]) -> Material<()> {
        let water = span.state.0 == 2;
        Material {
            faces: [
                Some(Paint {
                    layer: span.state.0 as u16,
                    light: span.light,
                    color: u32::MAX,
                    translucent: water,
                    look: (),
                }),
                None,
            ],
            fluid: u8::from(water),
            opaque: !water,
        }
    }
    fn mesh(columns: &[Column]) -> SectionMesh {
        mesh_columns(
            TileKey {
                x: 0,
                z: 0,
                level: 0,
            },
            columns,
            &FxHashSet::default(),
            None,
            material,
        )
    }
    fn tiled_uv(v: &TerrainVertex) -> [f32; 2] {
        v.uv.map(|u| f32::from(u) / crate::mesher::TILED_UV_STEPS)
    }
    #[test]
    fn wide_faces_split_and_keep_their_texture_phase() {
        let mut mesh = SectionMesh::default();
        let key = FaceKey {
            direction: Direction::Up,
            plane: 64.0f32.to_bits(),
            overlay: 0,
            layer: 1,
            light: 0,
            color: 0,
            translucent: false,
        };
        emit(
            &mut mesh,
            (key, ()),
            Rect {
                u0: 0.0,
                v0: 0.5,
                u1: 2500.0,
                v1: 16.0,
            },
        );
        // 2500 blocks: 1024 + 1024 + 452.
        assert_eq!(mesh.solid.len(), 3 * 4);
        let mut area = 0.0;
        for q in mesh.solid.as_chunks::<4>().0 {
            let x =
                |f: fn(f32, f32) -> f32, i: usize| q.iter().map(|v| v.pos[i]).reduce(f).unwrap();
            area += (x(f32::max, 0) - x(f32::min, 0)) * (x(f32::max, 2) - x(f32::min, 2));
            for v in q {
                // UVs follow the world position modulo a block.
                let uv = tiled_uv(v);
                assert_eq!((uv[0] - v.pos[0]).rem_euclid(1.0), 0.0);
                assert_eq!((uv[1] + v.pos[2]).rem_euclid(1.0), 0.0);
                assert!(uv[0] <= MAX_FACE + 1.0 && uv[1] <= MAX_FACE + 1.0);
            }
        }
        assert_eq!(area, 2500.0 * 15.5);
    }
    #[test]
    fn far_columns_are_heightmaps_of_their_surface_and_water() {
        let fluid = |s: &Span| s.state.0 == 2;
        let strata = Column {
            surface: None,
            spans: vec![span(0, 60, 1), span(60, 63, 3), span(63, 64, 4)].into(),
        };
        let flat = heightmap(&strata.spans, fluid);
        assert_eq!(flat, [span(-64, 64, 4)]);
        let sea = Column {
            surface: None,
            spans: vec![span(0, 50, 1), span(50, 62, 2)].into(),
        };
        let flat = heightmap(&sea.spans, fluid);
        assert_eq!(flat, [span(-64, 50, 1), span(50, 62, 2)]);
        assert!(heightmap(&columns()[0].spans, fluid).is_empty());
        // A rolling landscape of strata: far tiles need a fraction of the quads.
        let rolling: Vec<Column> = (0..CELLS * CELLS)
            .map(|i| {
                let top = 64 + (i * 7 % 5) as i16;
                Column {
                    surface: None,
                    spans: vec![
                        span(0, top - 4, 1),
                        span(top - 4, top - 1, 3),
                        span(top - 1, top, 4),
                    ]
                    .into(),
                }
            })
            .collect();
        let quads = |level| {
            let key = TileKey { x: 0, z: 0, level };
            let mesh = mesh_columns(key, &rolling, &FxHashSet::default(), None, material);
            mesh.solid.len() / 4
        };
        let (voxel, height) = (quads(HEIGHTMAP_LEVEL - 1), quads(HEIGHTMAP_LEVEL));
        assert!(height * 3 < voxel * 2, "{height} quads against {voxel}");
    }
    #[test]
    fn world_sized_faces_are_one_quad_with_uvs_that_fit() {
        let mut mesh = SectionMesh::default();
        let key = FaceKey {
            direction: Direction::Up,
            plane: 64.0f32.to_bits(),
            overlay: 0,
            layer: 1,
            light: 0,
            color: 0,
            translucent: false,
        };
        let size = 4_194_304.0;
        emit(
            &mut mesh,
            (key, ()),
            Rect {
                u0: 0.0,
                v0: 0.0,
                u1: size,
                v1: size / 2.0,
            },
        );
        assert_eq!(mesh.solid.len(), 4);
        let corners: Vec<[f32; 3]> = mesh.solid.iter().map(|v| v.pos).collect();
        assert!(
            corners.iter().any(|p| p[0] == size && p[2] == size / 2.0),
            "{corners:?}"
        );
        let top = mesh
            .solid
            .iter()
            .map(tiled_uv)
            .fold(0.0f32, |m, uv| m.max(uv[0]).max(uv[1]));
        assert!(top <= MAX_FACE + 1.0, "UV reaches {top}");
        assert!(
            top > MAX_FACE / 4.0,
            "the texture still repeats across the face"
        );
    }
    fn normal(q: &[TerrainVertex; 4]) -> glam::Vec3 {
        let p = |i: usize| glam::Vec3::from(q[i].pos);
        (p(1) - p(0)).cross(p(2) - p(0))
    }
    /// Far faces that differ only in their block's light level stay apart, each keeping its own:
    /// the level is in the vertex colour, where a pack reads `emission` with no looks.
    #[test]
    fn far_faces_of_other_light_levels_stay_apart() {
        // A checkerboard of states 1 and 3: the same face, giving off `levels` by state.
        fn painted(span: &Span, levels: [u8; 2]) -> Material<()> {
            let level = levels[usize::from(span.state.0 == 3)];
            let paint = Paint {
                layer: 1,
                light: span.light,
                color: crate::mesher::giving_off(u32::MAX, level),
                translucent: false,
                look: (),
            };
            Material {
                faces: [Some(paint), None],
                fluid: 0,
                opaque: true,
            }
        }
        let mut columns = columns();
        for (i, column) in columns.iter_mut().enumerate() {
            let state = if (i % CELLS + i / CELLS).is_multiple_of(2) {
                3
            } else {
                1
            };
            column.spans = vec![span(0, 4, state)].into();
        }
        let refs: Vec<&[Span]> = columns.iter().map(|c| c.spans.as_slice()).collect();
        let key = TileKey {
            x: 0,
            z: 0,
            level: 0,
        };
        let (no_edges, set) = (Default::default(), FxHashSet::default());
        let mesh = |levels: [u8; 2]| {
            mesh_columns_with_edges::<()>(key, &refs, &set, None, &no_edges, &[], |s, _, _| {
                painted(s, levels)
            })
        };
        // The top faces: each one's cell (from its centre) and level.
        let tops = |mesh: &SectionMesh| {
            let top = mesh.solid.iter().map(|v| v.pos[1]).fold(f32::MIN, f32::max);
            let (lo, hi) = mesh.solid.iter().fold((f32::MAX, f32::MIN), |(lo, hi), v| {
                (
                    lo.min(v.pos[0]).min(v.pos[2]),
                    hi.max(v.pos[0]).max(v.pos[2]),
                )
            });
            let cell = (hi - lo) / CELLS as f32;
            let quads = mesh.solid.as_chunks::<4>().0;
            quads
                .iter()
                .filter(|q| q.iter().all(|v| v.pos[1] == top))
                .map(|q| {
                    let centre = |k: usize| q.iter().map(|v| v.pos[k]).sum::<f32>() / 4.0;
                    let at = |k: usize| ((centre(k) - lo) / cell) as i32;
                    ((at(0), at(2)), 15 - (q[0].color >> 28))
                })
                .collect::<FxHashMap<(i32, i32), u32>>()
        };
        // Both states at one level, unlit or lit, the top merges and keeps that level; at two,
        // every cell is its own face with its own state's: state 3's (x + z even) 12, state 1's 0.
        for level in [0, 5] {
            let alike = tops(&mesh([level, level]));
            assert!(alike.len() < CELLS * CELLS, "{level}: {alike:?}");
            assert!(
                alike.values().all(|&l| l == u32::from(level)),
                "{level}: {alike:?}"
            );
        }
        let lit = tops(&mesh([0, 12]));
        assert_eq!(lit.len(), CELLS * CELLS, "{lit:?}");
        for (&(x, z), &level) in &lit {
            let want = if (x + z) % 2 == 0 { 12 } else { 0 };
            assert_eq!(level, want, "cell {:?}", (x, z));
        }
    }
    /// A far tile's looks: each face's look gives back its vertex colour (the Overworld's
    /// shades, no ambient occlusion; the Nether's shades differ only in its look), and the
    /// looks stay with their quads through the merge, the solid sort and the compact layout.
    #[test]
    fn far_looks_follow_their_quads_and_give_back_their_colour() {
        let shade = |d: Direction| match d {
            Direction::Up => 1.0,
            Direction::Down => 0.5,
            Direction::North | Direction::South => 0.8,
            Direction::West | Direction::East => 0.6,
        };
        for rgb in [0xffffff, 0x91bd59, 0x3f76e4, 0x010203] {
            for d in Direction::ALL {
                let [a, ao] = far_look(1, rgb, d, false);
                assert_eq!((ao, a >> 27 & 7), (u32::MAX, d as u32));
                let s = crate::mesher::SHADES[(a >> 24 & 7) as usize - 1];
                let nether = far_look(2, rgb, d, false)[0];
                let n = crate::mesher::SHADES[(nether >> 24 & 7) as usize - 1];
                assert_eq!(n, crate::mesher::cardinal_shade(true, d));
                for shift in [0, 8, 16] {
                    let vertex = (((rgb >> (16 - shift)) & 255) as f32 * shade(d)) as u32;
                    let look = ((255.0 * s) as u32) * (a >> shift & 255) / 255;
                    assert!(
                        vertex.abs_diff(look) <= 1,
                        "{rgb:06x} {d:?}: {vertex} {look}"
                    );
                }
            }
            assert_eq!(far_look(0, rgb, Direction::Up, false), [0; 2]);
        }
        // Each paint's look names its layer and face.
        let looked = |span: &Span, direction: Direction, _: [i32; 2]| {
            let water = span.state.0 == 2;
            let paint = Paint {
                layer: span.state.0 as u16,
                light: span.light,
                color: u32::MAX,
                translucent: water,
                look: [span.state.0, direction as u32],
            };
            Material {
                faces: [Some(paint), None],
                fluid: u8::from(water),
                opaque: !water,
            }
        };
        let mut columns = columns();
        for (i, column) in columns.iter_mut().enumerate() {
            let (x, z) = (i % CELLS, i / CELLS);
            let top = 4 + (x as i16 % 5) * 2 + (z as i16 % 3);
            let state = if (x + z) % 7 == 0 { 3 } else { 1 };
            let light = if x % 4 == 0 { 16 } else { 240 };
            column.spans = vec![
                Span {
                    light,
                    ..span(0, top, state)
                },
                span(top, 12.max(top + 1), 2),
            ]
            .into();
        }
        let key = TileKey {
            x: 0,
            z: 0,
            level: 0,
        };
        let refs: Vec<&[Span]> = columns.iter().map(|c| c.spans.as_slice()).collect();
        let no_edges = Default::default();
        let mut mesh = mesh_columns_with_edges::<[u32; 2]>(
            key,
            &refs,
            &FxHashSet::default(),
            None,
            &no_edges,
            &[],
            looked,
        );
        mesh.sort_solid();
        // As `lod::packed::lay_out` lays a tile out, whatever the switches here.
        let packed = crate::lod::packed::layout(&mesh.solid);
        let face = |q: &[TerrainVertex; 4]| {
            let n = normal(q);
            let d = [
                (n.y < 0.0, Direction::Down),
                (n.y > 0.0, Direction::Up),
                (n.z < 0.0, Direction::North),
                (n.z > 0.0, Direction::South),
                (n.x < 0.0, Direction::West),
                (n.x > 0.0, Direction::East),
            ];
            d.into_iter().find(|(on, _)| *on).unwrap().1 as u32
        };
        for (vertices, looks) in [
            (&mesh.solid, &mesh.solid_looks),
            (&mesh.translucent, &mesh.translucent_looks),
        ] {
            let quads = vertices.as_chunks::<4>().0;
            assert!(quads.len() > 20 && looks.len() == quads.len());
            for (q, look) in quads.iter().zip(looks) {
                let [layer, direction] = look.0;
                assert_eq!(layer, u32::from(q[0].layer));
                // A quad's winding gives its normal against the face it shows.
                let n = face(q);
                assert!(n == direction || n == direction ^ 1, "{n} {direction}");
            }
        }
        // Record r of the compact layout is quad r, which puts quad r's look at slot r.
        assert!(!packed.is_empty());
        for (r, words) in packed.iter().take(mesh.solid_looks.len()).enumerate() {
            if let Some(corners) = crate::lod::packed::corners(*words) {
                let quad = mesh.solid.as_chunks::<4>().0[r];
                assert_eq!(
                    bytemuck::cast::<_, [[u32; 6]; 4]>(corners),
                    bytemuck::cast::<_, [[u32; 6]; 4]>(quad)
                );
            }
        }
    }
    /// Tiles without looks keep their paints, materials, segments and face keys at their sizes
    /// before looks (6904ad3cd5: 12, 28, 48 and 16 bytes), and mesh as they did: the same quads
    /// as grouped with a look that is none, and no looks.
    #[test]
    fn tiles_without_looks_keep_their_sizes_and_their_mesh() {
        use std::mem::size_of;
        let sizes = [
            size_of::<Paint<()>>(),
            size_of::<Material<()>>(),
            size_of::<Segment<'_, ()>>(),
            size_of::<(FaceKey, ())>(),
        ];
        assert_eq!(sizes, [12, 28, 48, 16]);
        fn plain<L: Look>(span: &Span, _: Direction, _: [i32; 2]) -> Material<L> {
            let water = span.state.0 == 2;
            let paint = Paint {
                layer: span.state.0 as u16,
                light: span.light,
                color: u32::MAX,
                translucent: water,
                look: L::make(|| [0; 2]),
            };
            Material {
                faces: [Some(paint), None],
                fluid: u8::from(water),
                opaque: !water,
            }
        }
        let mut columns = columns();
        for (i, column) in columns.iter_mut().enumerate() {
            let top = 4 + (i as i16 % 5) * 2 + (i as i16 / 16 % 3);
            column.spans = vec![
                span(0, top, 1 + (i % 7 == 0) as u32),
                span(top, 12.max(top + 1), 2),
            ]
            .into();
        }
        let key = TileKey {
            x: 0,
            z: 0,
            level: 0,
        };
        let refs: Vec<&[Span]> = columns.iter().map(|c| c.spans.as_slice()).collect();
        let no_edges = Default::default();
        let set = FxHashSet::default();
        let plain_mesh =
            mesh_columns_with_edges::<()>(key, &refs, &set, None, &no_edges, &[], plain);
        let looked =
            mesh_columns_with_edges::<[u32; 2]>(key, &refs, &set, None, &no_edges, &[], plain);
        assert!(plain_mesh.solid.len() > 80 && !plain_mesh.translucent.is_empty());
        for (a, b) in [
            (&plain_mesh.solid, &looked.solid),
            (&plain_mesh.translucent, &looked.translucent),
        ] {
            assert_eq!(
                bytemuck::cast_slice::<_, u8>(a),
                bytemuck::cast_slice::<_, u8>(b)
            );
        }
        assert!(plain_mesh.solid_looks.is_empty() && plain_mesh.translucent_looks.is_empty());
    }
    /// Every solid quad the mesher emits packs into a far record, and the
    /// record gives the quad back bit for bit (`lod::packed`).
    ///
    /// `lod::packed`'s own tests check its records against its own copy of what
    /// `emit_quad` does, which would pass just as well if the two had drifted
    /// apart. This checks them against the real mesher, over terrain that makes
    /// faces of every axis and winding: a hill of varied heights, a material
    /// boundary, a light boundary and water.
    #[test]
    fn every_quad_the_mesher_emits_packs_and_comes_back() {
        let mut columns = columns();
        for (i, column) in columns.iter_mut().enumerate() {
            let (x, z) = (i % CELLS, i / CELLS);
            let top = 4 + (x as i16 % 5) * 2 + (z as i16 % 3);
            let state = if (x + z) % 7 == 0 { 3 } else { 1 };
            let light = if x % 4 == 0 { 16 } else { 240 };
            column.spans = vec![
                Span {
                    light,
                    ..span(0, top, state)
                },
                // Water over the lower ground, for the fluid faces too.
                span(top, 12.max(top + 1), 2),
            ]
            .into();
        }
        let mesh = mesh(&columns);
        let quads = mesh.solid.as_chunks::<4>().0;
        assert!(
            quads.len() > 50,
            "{} quads is too few to say much",
            quads.len()
        );
        for (i, quad) in quads.iter().enumerate() {
            let words = crate::lod::packed::pack(quad)
                .unwrap_or_else(|| panic!("quad {i} of {} did not pack", quads.len()));
            let back = crate::lod::packed::corners(words)
                .unwrap_or_else(|| panic!("quad {i}'s record names no face"));
            assert_eq!(
                bytemuck::cast::<_, [[u32; 6]; 4]>(back),
                bytemuck::cast::<_, [[u32; 6]; 4]>(*quad),
                "quad {i} came back changed"
            );
        }
    }

    #[test]
    fn flat_solid_cube_merges_to_six_faces_with_block_scaled_uvs() {
        let mut columns = columns();
        for column in &mut columns {
            column.spans = vec![span(0, 16, 1)].into()
        }
        let mesh = mesh(&columns);
        assert_eq!(mesh.solid.len(), 6 * 4);
        assert!(mesh.translucent.is_empty());
        for q in mesh.solid.as_chunks::<4>().0.iter() {
            let center = q
                .iter()
                .map(|v| glam::Vec3::from(v.pos))
                .sum::<glam::Vec3>()
                / 4.0;
            assert!(normal(q).dot(center - glam::Vec3::splat(8.0)) > 0.0);
            assert_eq!(
                q.iter()
                    .map(|v| tiled_uv(v)[0])
                    .fold(f32::NEG_INFINITY, f32::max)
                    - q.iter()
                        .map(|v| tiled_uv(v)[0])
                        .fold(f32::INFINITY, f32::min),
                16.0
            );
            assert_eq!(
                q.iter()
                    .map(|v| tiled_uv(v)[1])
                    .fold(f32::NEG_INFINITY, f32::max)
                    - q.iter()
                        .map(|v| tiled_uv(v)[1])
                        .fold(f32::INFINITY, f32::min),
                16.0
            );
        }
    }
    #[test]
    fn gaps_and_real_bottoms_remain_open_without_floor_curtains() {
        let mut columns = columns();
        columns[0].spans = vec![span(3, 5, 1), span(8, 9, 1)].into();
        let mesh = mesh(&columns);
        assert_eq!(mesh.solid.len(), 12 * 4);
        assert!(
            mesh.solid
                .iter()
                .all(|v| (3.0..=5.0).contains(&v.pos[1]) || (8.0..=9.0).contains(&v.pos[1]))
        );
        assert!(
            mesh.solid
                .as_chunks::<4>()
                .0
                .iter()
                .any(|q| q.iter().all(|v| v.pos[1] == 8.0) && normal(q).y < 0.0)
        );
    }
    #[test]
    fn neighbor_hides_only_its_occupied_side_intervals() {
        let mut columns = columns();
        columns[0].spans = vec![span(0, 10, 1)].into();
        columns[1].spans = vec![span(0, 3, 1), span(7, 10, 1)].into();
        let mesh = mesh(&columns);
        let opening: Vec<_> = mesh
            .solid
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|q| q.iter().all(|v| v.pos[0] == 1.0) && normal(q).x > 0.0)
            .collect();
        assert_eq!(opening.len(), 1);
        assert_eq!(
            opening[0]
                .iter()
                .map(|v| v.pos[1])
                .fold(f32::INFINITY, f32::min),
            3.0
        );
        assert_eq!(
            opening[0]
                .iter()
                .map(|v| v.pos[1])
                .fold(f32::NEG_INFINITY, f32::max),
            7.0
        );
    }
    #[test]
    fn exposed_buried_sides_take_the_sky_light_over_their_neighbor() {
        let mut columns = columns();
        let dark = |min, max| Span {
            light: 0,
            ..span(min, max, 1)
        };
        // A reduced column whose lower blocks were buried (no light), next to
        // a lower column, and to one with a cave below its top.
        columns[0].spans = vec![dark(0, 9), span(9, 10, 1)].into();
        columns[1].spans = vec![span(0, 4, 1)].into();
        columns[CELLS].spans = vec![span(0, 2, 1), span(6, 12, 1)].into();
        let mesh = mesh(&columns);
        let quads = mesh.solid.as_chunks::<4>().0;
        let bounds = |q: &[TerrainVertex; 4]| {
            let ys = q.iter().map(|v| v.pos[1]);
            (
                ys.clone().fold(f32::INFINITY, f32::min),
                ys.fold(0.0, f32::max),
            )
        };
        // Over the lower neighbour: open air, lit like its top.
        let open: Vec<_> = quads
            .iter()
            .filter(|q| q.iter().all(|v| v.pos[0] == 1.0 && v.pos[2] <= 1.0) && normal(q).x > 0.0)
            .collect();
        assert_eq!(open.len(), 1);
        assert_eq!(bounds(open[0]), (4.0, 10.0));
        assert!(open[0].iter().all(|v| v.light == 240));
        // Into the cave: its recorded light.
        let cave: Vec<_> = quads
            .iter()
            .filter(|q| q.iter().all(|v| v.pos[2] == 1.0 && v.pos[0] <= 1.0) && normal(q).z > 0.0)
            .collect();
        assert_eq!(cave.len(), 1);
        assert_eq!(bounds(cave[0]), (2.0, 6.0));
        assert!(cave[0].iter().all(|v| v.light == 0));
    }
    #[test]
    fn air_under_a_canopy_stays_open_through_a_clearing() {
        let column = |spans: Vec<Span>| Column {
            surface: None,
            spans: spans.into(),
        };
        // The tile's neighbours are solid hills: no open air from the sides.
        let hill_column = column(vec![span(0, 20, 1)]);
        let hill = || EdgeColumn {
            start: 0,
            end: CELLS as i32,
            spans: hill_column.spans.as_slice(),
            unknown: false,
        };
        let neighbors = [vec![hill()], vec![hill()], vec![hill()], vec![hill()]];
        let fill = |columns: &[Column]| -> Vec<Vec<Span>> {
            let columns: Vec<&[Span]> = columns.iter().map(|c| c.spans.as_slice()).collect();
            fill_buried_gaps(&columns, &neighbors, 1, |_, _| true, |_| false)
                .iter()
                .map(|filled| filled.as_slice().to_vec())
                .collect()
        };
        let mut forest = vec![column(vec![span(0, 5, 1), span(10, 14, 3)]); CELLS * CELLS];
        // A closed canopy hides the floor: filling it under there shows nowhere.
        assert!(fill(&forest).iter().all(|spans| spans[0].max == 10));
        // One clearing lets the sky in: the air under every tree stays air,
        // not a pillar of the floor block up to the leaves.
        forest[5 * CELLS + 5] = column(vec![span(0, 5, 1)]);
        let filled = fill(&forest);
        for (filled, column) in filled.iter().zip(&forest) {
            assert_eq!(filled.as_slice(), column.spans.as_slice());
        }
        // A cave two columns wide sealed in rock is still filled.
        let mut rock = vec![column(vec![span(0, 20, 1)]); CELLS * CELLS];
        for cave in [5 * CELLS + 5, 5 * CELLS + 6] {
            rock[cave] = column(vec![span(0, 8, 1), span(12, 20, 1)]);
        }
        assert!(
            fill(&rock)
                .iter()
                .all(|spans| spans.as_slice() == [span(0, 20, 1)])
        );
    }
    #[test]
    fn caves_no_neighbor_sees_into_add_no_faces() {
        let mut columns = columns();
        for column in &mut columns {
            column.spans = vec![span(0, 20, 1)].into();
        }
        let cave = 5 * CELLS + 5;
        columns[cave].spans = vec![span(0, 8, 1), span(12, 20, 1)].into();
        let at = |mesh: &SectionMesh, y: f32| {
            mesh.solid
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|q| q.iter().all(|v| v.pos[1] == y))
                .count()
        };
        // Closed on every side: filled, no floor or ceiling.
        let closed = mesh(&columns);
        assert_eq!((at(&closed, 8.0), at(&closed, 12.0)), (0, 0));
        assert!(
            closed
                .solid
                .iter()
                .all(|v| v.pos[1] == 0.0 || v.pos[1] == 20.0)
        );
        // A lower neighbour's open air looks in: the cave stays.
        columns[cave + 1].spans = vec![span(0, 10, 1)].into();
        let open = mesh(&columns);
        assert_eq!((at(&open, 8.0), at(&open, 12.0)), (1, 1));
        // Kelp leaves a gap in water: water fills it, without inner faces.
        for column in &mut columns {
            column.spans = vec![span(0, 5, 1), span(5, 10, 2)].into();
        }
        columns[cave].spans = vec![span(0, 5, 1), span(5, 7, 2), span(8, 10, 2)].into();
        let water = mesh(&columns);
        assert!(
            water
                .translucent
                .iter()
                .all(|v| v.pos[1] != 7.0 && v.pos[1] != 8.0)
        );
        let uniform = mesh(&vec![columns[0].clone(); CELLS * CELLS]);
        assert_eq!(water.translucent.len(), uniform.translucent.len());
    }
    #[test]
    fn greedy_faces_preserve_material_and_light_boundaries() {
        let mut columns = columns();
        columns[0].spans = vec![span(0, 1, 1)].into();
        columns[1].spans = vec![span(0, 1, 3)].into();
        columns[2].spans = vec![Span {
            light: 16,
            ..span(0, 1, 3)
        }]
        .into();
        let mesh = mesh(&columns);
        let tops: Vec<_> = mesh
            .solid
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|q| normal(q).y > 0.0)
            .collect();
        assert_eq!(tops.len(), 3);
        assert_eq!(tops.iter().filter(|q| q[0].layer == 3).count(), 2);
        assert_eq!(tops.iter().filter(|q| q[0].light == 16).count(), 1);
        assert!(!mesh.solid.as_chunks::<4>().0.iter().any(|q| {
            normal(q).x != 0.0 && q.iter().all(|v| v.pos[0] == 1.0 || v.pos[0] == 2.0)
        }));
    }
    #[test]
    fn water_keeps_ground_surface_and_culls_shared_fluid_faces() {
        let mut columns = columns();
        columns[0].spans = vec![span(0, 3, 1), span(3, 6, 2)].into();
        columns[1].spans = columns[0].spans.clone();
        let mesh = mesh(&columns);
        assert!(
            mesh.solid
                .as_chunks::<4>()
                .0
                .iter()
                .any(|q| q.iter().all(|v| v.pos[1] == 3.0) && normal(q).y > 0.0)
        );
        assert!(
            mesh.translucent
                .as_chunks::<4>()
                .0
                .iter()
                .all(|q| !(q.iter().all(|v| v.pos[0] == 1.0) && normal(q).x != 0.0))
        );
        assert!(mesh.translucent.as_chunks::<4>().0.iter().any(|q| {
            q.iter()
                .all(|v| (v.pos[1] - (6.0 - 1.0 / 9.0)).abs() < 0.001)
                && normal(q).y > 0.0
        }));
    }
    #[test]
    fn coarse_edge_clips_separate_fine_neighbor_heights() {
        let mut columns = columns();
        for column in &mut columns {
            column.spans = vec![span(0, 16, 1)].into();
        }
        let key = TileKey {
            x: -1,
            z: -1,
            level: 1,
        };
        let mut neighbors: [Vec<EdgeColumn<'_>>; 4] = std::array::from_fn(|_| {
            vec![EdgeColumn {
                start: 0,
                end: 32,
                spans: columns[0].spans.as_slice(),
                unknown: false,
            }]
        });
        // One fine column is lower than both the coarse cell and its sibling.
        // Sampling only the first neighbor would incorrectly hide this wall.
        let low = Column {
            surface: None,
            spans: vec![span(0, 8, 1)].into(),
        };
        neighbors[0] = vec![
            EdgeColumn {
                start: 0,
                end: 1,
                spans: columns[0].spans.as_slice(),
                unknown: false,
            },
            EdgeColumn {
                start: 1,
                end: 2,
                spans: low.spans.as_slice(),
                unknown: false,
            },
            EdgeColumn {
                start: 2,
                end: 32,
                spans: columns[0].spans.as_slice(),
                unknown: false,
            },
        ];
        let columns: Vec<&[Span]> = columns.iter().map(|c| c.spans.as_slice()).collect();
        let mesh = mesh_columns_with_edges::<()>(
            key,
            &columns,
            &FxHashSet::default(),
            None,
            &neighbors,
            &[],
            material,
        );
        let walls: Vec<_> = mesh
            .solid
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|quad| normal(quad).x < 0.0)
            .collect();
        assert_eq!(walls.len(), 1);
        let wall = walls[0];
        assert!(wall.iter().all(|v| v.pos[0] == 0.0
            && (1.0..=2.0).contains(&v.pos[2])
            && (8.0..=16.0).contains(&v.pos[1])));
        assert_eq!(normal(wall).length(), 8.0);
    }
    #[test]
    fn tile_halo_culls_shared_walls_but_keeps_steps_and_gaps() {
        let mut columns = columns();
        for column in &mut columns {
            column.spans = vec![span(0, 16, 1)].into();
        }
        let mut neighbors = columns[..4 * CELLS].to_vec();
        let key = TileKey {
            x: 0,
            z: 0,
            level: 0,
        };
        let covered = FxHashSet::default();
        let mesh = mesh_columns_with_neighbors(key, &columns, &covered, None, &neighbors, material);
        assert_eq!(
            mesh.solid.len(),
            2 * 4,
            "only the top and real bottom remain"
        );
        assert!(
            mesh.solid
                .as_chunks::<4>()
                .0
                .iter()
                .all(|q| normal(q).y != 0.0)
        );

        for column in &mut neighbors[CELLS..2 * CELLS] {
            column.spans = vec![span(0, 8, 1)].into();
        }
        for column in &mut neighbors[..CELLS] {
            column.spans = vec![span(0, 3, 1), span(7, 16, 1)].into();
        }
        let mesh = mesh_columns_with_neighbors(key, &columns, &covered, None, &neighbors, material);
        assert_eq!(mesh.solid.len(), 4 * 4);
        let sides: Vec<_> = mesh
            .solid
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|q| normal(q).y == 0.0)
            .collect();
        assert_eq!(sides.len(), 2);
        for q in sides {
            let min = q.iter().map(|v| v.pos[1]).fold(f32::INFINITY, f32::min);
            let max = q.iter().map(|v| v.pos[1]).fold(f32::NEG_INFINITY, f32::max);
            if normal(q).x > 0.0 {
                assert_eq!((min, max), (8.0, 16.0));
            } else {
                assert!(normal(q).x < 0.0);
                assert_eq!((min, max), (3.0, 7.0));
            }
        }
    }
    #[test]
    fn negative_parent_clips_chunks_without_internal_piece_walls() {
        let mut columns = columns();
        for column in &mut columns {
            column.spans = vec![span(10, 12, 1)].into()
        }
        let key = TileKey {
            x: -1,
            z: -1,
            level: 5,
        };
        let [ox, _, oz] = key.origin();
        let mut covered = FxHashSet::default();
        covered.insert((ox.div_euclid(16), oz.div_euclid(16)));
        let mesh = mesh_columns(
            key,
            &columns,
            &covered,
            Some([ox, oz, ox + 16, oz + 16]),
            material,
        );
        assert!(mesh.solid.as_chunks::<4>().0.iter().all(|q| {
            if normal(q).y == 0.0 {
                return true;
            }
            let center = q
                .iter()
                .map(|v| glam::Vec3::from(v.pos))
                .sum::<glam::Vec3>()
                / 4.0;
            !(center.x < 16.0 && center.z < 16.0)
        }));
        let cuts: Vec<_> = mesh
            .solid
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|q| {
                (q.iter().all(|v| v.pos[0] == 16.0) && normal(q).x < 0.0)
                    || (q.iter().all(|v| v.pos[2] == 16.0) && normal(q).z < 0.0)
            })
            .collect();
        assert_eq!(cuts.len(), 2);
        assert!(
            cuts.iter()
                .all(|q| q.iter().all(|v| (10.0..=12.0).contains(&v.pos[1]))),
            "cut faces keep finite voxel bounds"
        );
    }
}

#[cfg(test)]
mod cube_tests {
    use super::*;
    use crate::lod::cube::CubeKey;

    const AIR: BlockStateId = BlockStateId(0);
    const STONE: BlockStateId = BlockStateId(1);
    const GRASS: BlockStateId = BlockStateId(2);
    const WATER: BlockStateId = BlockStateId(3);

    fn material(span: &Span, _: Direction, _: [i32; 2]) -> Material<()> {
        let water = span.state == WATER;
        Material {
            faces: [
                Some(Paint {
                    layer: span.state.0 as u16,
                    light: span.light,
                    color: u32::MAX,
                    translucent: water,
                    look: (),
                }),
                None,
            ],
            fluid: u8::from(water),
            opaque: !water,
        }
    }
    fn voxel(state: BlockStateId) -> Voxel {
        Voxel { state, biome: 0 }
    }
    fn no_foliage(_: BlockStateId) -> bool {
        false
    }
    /// A node of `level` with the voxels `put` lists, the rest air.
    fn node(level: u8, put: &[([usize; 3], BlockStateId)]) -> CubeNode {
        CubeNode::from_fn(CubeKey::new(level, 0, 0, 0), |x, y, z| {
            let state = put
                .iter()
                .find(|(at, _)| *at == [x, y, z])
                .map_or(AIR, |&(_, s)| s);
            voxel(state)
        })
    }
    fn mesh(node: &CubeNode) -> SectionMesh {
        let mut mesh = SectionMesh::default();
        mesh_voxels(node, AIR, None, material, no_foliage, &mut mesh);
        mesh
    }
    fn quads(vertices: &[TerrainVertex]) -> Vec<[TerrainVertex; 4]> {
        vertices.as_chunks::<4>().0.to_vec()
    }
    #[test]
    fn geometry_stats_count_far_faces() {
        use crate::geometry_stats as g;
        g::force(true);
        // A 2x1x1 slab of stone in the middle and one block in the corner at the node's
        // edge: 10 + 6 voxel faces; the slab's long sides merge (4 pairs), leaving 12.
        let at = [([3, 3, 3], STONE), ([4, 3, 3], STONE), ([0, 0, 0], STONE)];
        let (nodes, faces, merged, quads, shell) = (
            g::FAR_NODES.get(),
            g::FAR_FACES.get(),
            g::FAR_MERGED_RECTS.get(),
            g::FAR_QUADS.get(),
            g::FAR_SHELL_QUADS.get(),
        );
        let m = mesh(&node(0, &at));
        g::force(false);
        // Other tests mesh at the same time: at least these.
        assert!(g::FAR_NODES.get() > nodes);
        assert!(g::FAR_FACES.get() - faces >= 16);
        assert!(g::FAR_MERGED_RECTS.get() - merged >= 12);
        assert!(g::FAR_QUADS.get() - quads >= (m.solid.len() / 4) as u64);
        assert!(g::FAR_SHELL_QUADS.get() - shell >= 3);
        assert_eq!(m.solid.len() / 4, 12);
    }
    fn centre(q: &[TerrainVertex; 4]) -> glam::Vec3 {
        q.iter()
            .map(|v| glam::Vec3::from(v.pos))
            .sum::<glam::Vec3>()
            / 4.0
    }
    fn normal(q: &[TerrainVertex; 4]) -> glam::Vec3 {
        let p = |i: usize| glam::Vec3::from(q[i].pos);
        (p(1) - p(0)).cross(p(2) - p(0))
    }
    fn extent(q: &[TerrainVertex; 4]) -> ([f32; 3], [f32; 3]) {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for v in q {
            for i in 0..3 {
                lo[i] = lo[i].min(v.pos[i]);
                hi[i] = hi[i].max(v.pos[i]);
            }
        }
        (lo, hi)
    }
    fn flat_at(q: &[TerrainVertex; 4], axis: usize, at: f32) -> bool {
        let (lo, hi) = extent(q);
        lo[axis] == at && hi[axis] == at
    }

    #[test]
    fn a_lone_voxel_is_six_faces_scaled_by_its_level() {
        for level in [0_u8, 3, 12] {
            let scale = (1 << level) as f32;
            let mesh = mesh(&node(level, &[([5, 6, 7], STONE)]));
            let quads = quads(&mesh.solid);
            assert_eq!(quads.len(), 6, "level {level}");
            assert!(mesh.translucent.is_empty());
            let middle = glam::Vec3::new(5.5, 6.5, 7.5) * scale;
            let mut dirs = Vec::new();
            for q in &quads {
                let (lo, hi) = extent(q);
                let wide: Vec<f32> = (0..3).map(|i| hi[i] - lo[i]).collect();
                assert_eq!(wide.iter().filter(|&&w| w == scale).count(), 2, "{wide:?}");
                assert_eq!(wide.iter().filter(|&&w| w == 0.0).count(), 1);
                for c in lo {
                    assert_eq!(c % scale, 0.0, "on the voxel grid");
                }
                assert!(normal(q).dot(centre(q) - middle) > 0.0, "faces outward");
                dirs.push(normal(q).normalize().to_array().map(f32::round));
            }
            dirs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            dirs.dedup();
            assert_eq!(dirs.len(), 6, "one face per direction");
        }
    }

    #[test]
    fn a_full_node_is_six_merged_faces_of_its_whole_size() {
        assert!(mesh(&node(2, &[])).solid.is_empty(), "air draws nothing");
        let full = CubeNode::uniform(CubeKey::new(2, 0, 0, 0), voxel(STONE));
        let mesh = mesh(&full);
        let quads = quads(&mesh.solid);
        assert_eq!(quads.len(), 6);
        for q in &quads {
            let (lo, hi) = extent(q);
            let wide: Vec<f32> = (0..3).map(|i| hi[i] - lo[i]).collect();
            assert_eq!(wide.iter().filter(|&&w| w == 64.0).count(), 2, "{wide:?}");
            assert!(normal(q).dot(centre(q) - glam::Vec3::splat(32.0)) > 0.0);
        }
    }

    #[test]
    fn touching_voxels_share_no_inner_face() {
        // Two stones side by side: one merged face on every side, none between.
        let pair = node(1, &[([3, 3, 3], STONE), ([4, 3, 3], STONE)]);
        let q = quads(&mesh(&pair).solid);
        assert_eq!(q.len(), 6);
        assert!(q.iter().all(|q| !flat_at(q, 0, 8.0)), "a face between them");
        assert_eq!(q.iter().filter(|q| flat_at(q, 0, 6.0)).count(), 1);
        assert_eq!(q.iter().filter(|q| flat_at(q, 0, 10.0)).count(), 1);
        // Different opaque blocks: still no inner face, but the tops differ.
        let pair = node(0, &[([3, 3, 3], STONE), ([4, 3, 3], GRASS)]);
        let q = quads(&mesh(&pair).solid);
        assert_eq!(q.len(), 10);
        assert!(q.iter().all(|q| !flat_at(q, 0, 4.0)));
        // Stone beside water: its face toward the water stays, the water's
        // toward the stone goes; water sits in the translucent buffer.
        let shore = node(0, &[([3, 3, 3], STONE), ([4, 3, 3], WATER)]);
        let m = mesh(&shore);
        assert_eq!(quads(&m.solid).len(), 6);
        assert_eq!(quads(&m.translucent).len(), 5);
        // Water beside water shares nothing either.
        let pool = node(0, &[([3, 3, 3], WATER), ([4, 3, 3], WATER)]);
        assert_eq!(quads(&mesh(&pool).translucent).len(), 6);
    }

    /// The light of the quads in `plane` of axis `axis`, with their extent.
    fn lights_at(mesh: &SectionMesh, axis: usize, plane: f32) -> Vec<(u16, [f32; 3], [f32; 3])> {
        quads(&mesh.solid)
            .iter()
            .filter(|q| flat_at(q, axis, plane))
            .map(|q| {
                let (lo, hi) = extent(q);
                (q[0].light, lo, hi)
            })
            .collect()
    }

    #[test]
    fn a_cliff_wall_beside_open_air_is_in_the_sun() {
        // A pillar two voxels wide and twelve high on a floor: its east wall
        // faces open air, so the whole wall is lit, not only its top voxel.
        let node = CubeNode::from_fn(CubeKey::new(0, 0, 0, 0), |x, y, z| {
            voxel(if y == 0 || (y < 12 && x < 2 && z < 2) {
                STONE
            } else {
                AIR
            })
        });
        let wall = lights_at(&mesh(&node), 0, 2.0);
        assert!(!wall.is_empty());
        assert!(wall.iter().all(|w| w.0 == 240), "{wall:?}");
        // Under an overhang the wall's light is the air's: a wall under a roof
        // is shaded.
        let roofed = CubeNode::from_fn(CubeKey::new(0, 0, 0, 0), |x, y, z| {
            voxel(
                if y == 0 || (y < 12 && x < 2 && z < 2) || (y == 12 && x < 6) {
                    STONE
                } else {
                    AIR
                },
            )
        });
        let wall = lights_at(&mesh(&roofed), 0, 2.0);
        assert!(
            !wall.is_empty() && wall.iter().all(|w| w.0 == 0x40),
            "{wall:?}"
        );
    }

    #[test]
    fn sea_water_in_a_coarse_voxel_stops_at_the_surface() {
        // A node of 128-block voxels from y = 0: a sea floor row of stone at
        // y = -128..0 is the node below; here the bottom row is the sea, its
        // voxels reaching 64 blocks over the surface at 64 (sea level 63).
        let node = CubeNode::from_fn(CubeKey::new(7, 0, 0, 0), |x, y, _| {
            voxel(if y == 0 && x < 8 {
                WATER
            } else if y == 0 {
                STONE
            } else {
                AIR
            })
        });
        let mut mesh = SectionMesh::default();
        mesh_voxels(&node, AIR, Some(64), material, no_foliage, &mut mesh);
        let water = quads(&mesh.translucent);
        assert!(!water.is_empty());
        let top = water
            .iter()
            .flat_map(|q| q.iter().map(|v| v.pos[1]))
            .fold(f32::NEG_INFINITY, f32::max);
        assert_eq!(top, 64.0, "the sea's top is its surface, not the voxel's");
        // The stone beside it keeps its whole voxel.
        let stone_top = quads(&mesh.solid)
            .iter()
            .flat_map(|q| q.iter().map(|v| v.pos[1]))
            .fold(f32::NEG_INFINITY, f32::max);
        assert_eq!(stone_top, 128.0);
        // Water wholly above the surface (a lake in the hills) is left as it is.
        let lake = CubeNode::from_fn(CubeKey::new(7, 0, 1, 0), |x, y, _| {
            voxel(if y == 0 && x < 8 { WATER } else { AIR })
        });
        let mut mesh = SectionMesh::default();
        mesh_voxels(&lake, AIR, Some(64), material, no_foliage, &mut mesh);
        let top = quads(&mesh.translucent)
            .iter()
            .flat_map(|q| q.iter().map(|v| v.pos[1]))
            .fold(f32::NEG_INFINITY, f32::max);
        assert_eq!(top, 128.0);
    }

    #[test]
    fn the_sea_on_a_nodes_top_edge_shows_its_surface() {
        // Level 2 (64 blocks a node): the node at y 0..64 is all sea, its top
        // the sea's surface (sea level 63). Its top faces lie on the node's
        // edge, where a fluid's faces are left out, but these are the sea's.
        let sea = CubeNode::from_fn(CubeKey::new(2, 0, 0, 0), |_, _, _| voxel(WATER));
        let mut mesh = SectionMesh::default();
        mesh_voxels(&sea, AIR, Some(64), material, no_foliage, &mut mesh);
        let water = quads(&mesh.translucent);
        assert!(!water.is_empty(), "the surface is drawn");
        assert!(
            water.iter().all(|q| q.iter().all(|v| v.pos[1] == 64.0)),
            "only the surface: no walls or floor inside the sea"
        );
        // The node under it, or a sampler that knows no sea: nothing.
        for (key, sea_surface) in [
            (CubeKey::new(2, 0, -1, 0), Some(64)),
            (CubeKey::new(2, 0, 0, 0), None),
        ] {
            let deep = CubeNode::from_fn(key, |_, _, _| voxel(WATER));
            let mut mesh = SectionMesh::default();
            mesh_voxels(&deep, AIR, sea_surface, material, no_foliage, &mut mesh);
            assert!(mesh.translucent.is_empty(), "{key:?}");
        }
    }

    #[test]
    fn water_ending_in_its_node_draws_its_surface_with_the_water_material() {
        use crate::lod::cube::{FLUID_TOP_SCALE, NO_FLUID_TOP};
        // An Earth sea or tidal river: level 2 (4-block voxels), the node at
        // y -64..0 whose top is the water's (sea level 0, top block -1), a
        // sand bed in its lower half. The water's top lies on the node's edge,
        // where a fluid's faces are left out as going on in the node above:
        // unless the node says its water ends there, only the bed was drawn.
        let key = CubeKey::new(2, 0, -1, 0);
        let sea = CubeNode::from_fn(key, |_, y, _| voxel(if y < 8 { STONE } else { WATER }));
        let tops = |at: u16| {
            let mut tops = Box::new([NO_FLUID_TOP; 256]);
            tops.iter_mut().for_each(|h| *h = at);
            Some(tops)
        };
        let water_tops = |node: &CubeNode| -> Vec<[TerrainVertex; 4]> {
            quads(&mesh(node).translucent)
                .into_iter()
                .filter(|q| normal(q).y > 0.0)
                .collect()
        };
        assert!(water_tops(&sea).is_empty(), "a sea going on above: no top");
        let ends = sea.clone().with_fluid_tops(tops(FLUID_TOP_SCALE));
        let top = water_tops(&ends);
        assert!(!top.is_empty(), "the surface is drawn");
        for q in &top {
            assert!(q.iter().all(|v| v.pos[1] == 64.0), "on the node's top");
            assert!(
                q.iter().all(|v| v.layer == WATER.0 as u16),
                "with the water's material"
            );
        }
        // Covering the node, the bed under it is no longer what shows.
        let (lo, hi) = top.iter().fold(
            ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]),
            |(lo, hi), q| {
                let (a, b) = extent(q);
                (
                    [lo[0].min(a[0]), lo[1].min(a[2])],
                    [hi[0].max(b[0]), hi[1].max(b[2])],
                )
            },
        );
        assert_eq!((lo, hi), ([0.0, 0.0], [64.0, 64.0]));
        // A river whose surface lies inside a coarse voxel (2 of its 4 blocks
        // under water, 58 blocks over the bottom) is drawn at its own level,
        // its walls too.
        let river = CubeNode::from_fn(key, |x, y, _| {
            voxel(match (x, y) {
                (_, 0..=13) => STONE,
                (0..=7, 14) => WATER,
                (_, 14) => STONE,
                _ => AIR,
            })
        })
        .with_fluid_tops(tops(CubeNode::fluid_top_units(58.0, 64)));
        let water = quads(&mesh(&river).translucent);
        assert!(!water.is_empty());
        let highest = water
            .iter()
            .flat_map(|q| q.iter().map(|v| v.pos[1]))
            .fold(f32::NEG_INFINITY, f32::max);
        assert_eq!(highest, 58.0);
    }

    #[test]
    fn a_cliff_wall_on_the_nodes_side_is_in_the_sun() {
        // A cliff filling the node's east half and rising past its top: its
        // columns are covered above the node. Its wall on the node's east side
        // faces air the node does not hold, and stays lit as the wall facing
        // west into the node's own open air is.
        let mut mask = Box::new([0u64; 4]);
        for z in 0..16 {
            for x in 8..16 {
                let bit = z << 4 | x;
                mask[bit >> 6] |= 1 << (bit & 63);
            }
        }
        let node = CubeNode::from_fn(CubeKey::new(0, 0, 0, 0), |x, _, _| {
            voxel(if x >= 8 { STONE } else { AIR })
        })
        .with_covered(Some(mask));
        let mesh = mesh(&node);
        for plane in [8.0, 16.0] {
            let wall = lights_at(&mesh, 0, plane);
            assert!(!wall.is_empty(), "a wall at x = {plane}");
            assert!(wall.iter().all(|w| w.0 == 240), "x = {plane}: {wall:?}");
        }
    }

    #[test]
    fn voxels_under_an_overhang_are_darker() {
        // A floor, and a roof over its western half.
        let node = CubeNode::from_fn(CubeKey::new(0, 0, 0, 0), |x, y, _| {
            voxel(if y == 0 || (y == 8 && x < 8) {
                STONE
            } else {
                AIR
            })
        });
        let mesh = mesh(&node);
        let floor = lights_at(&mesh, 1, 1.0);
        assert_eq!(floor.len(), 2, "shaded and sunlit halves: {floor:?}");
        for (light, _, hi) in floor {
            let under_roof = hi[0] <= 8.0;
            assert_eq!(light, if under_roof { 0x40 } else { 240 }, "{hi:?}");
        }
        // The roof's own top is in the sun.
        let roof = lights_at(&mesh, 1, 9.0);
        assert!(!roof.is_empty() && roof.iter().all(|r| r.0 == 240));
    }

    #[test]
    fn ground_under_foliage_is_dimmed_not_dark() {
        // A floor, a canopy of leaves (opaque, but light passes) over its western half and a
        // stone roof over its eastern quarter: under the leaves the floor takes sky light 13,
        // as near ground under trees, not the overhang's 4 (the far trees' black shadows).
        const LEAVES: BlockStateId = BlockStateId(4);
        let node = CubeNode::from_fn(CubeKey::new(0, 0, 0, 0), |x, y, _| {
            voxel(if y == 0 {
                STONE
            } else if (y == 6 || y == 7) && x < 8 {
                LEAVES
            } else if y == 10 && x >= 12 {
                STONE
            } else {
                AIR
            })
        });
        let mut mesh = SectionMesh::default();
        mesh_voxels(&node, AIR, None, material, |s| s == LEAVES, &mut mesh);
        let floor = lights_at(&mesh, 1, 1.0);
        assert_eq!(floor.len(), 3, "{floor:?}");
        for (light, lo, hi) in floor {
            let expected = if hi[0] <= 8.0 {
                UNDER_FOLIAGE
            } else if lo[0] >= 12.0 {
                SHADED
            } else {
                SUNLIT
            };
            assert_eq!(light, expected, "{lo:?} {hi:?}");
        }
        // The canopy's own top is in the sun, its underside under it is dimmed.
        let top = lights_at(&mesh, 1, 8.0);
        assert!(
            !top.is_empty() && top.iter().all(|r| r.0 == SUNLIT),
            "{top:?}"
        );
        // With leaves a roof (the rule before), the floor under them is the overhang's dark.
        let mut mesh = SectionMesh::default();
        mesh_voxels(&node, AIR, None, material, no_foliage, &mut mesh);
        let floor = lights_at(&mesh, 1, 1.0);
        assert!(
            floor.iter().any(|f| f.0 == SHADED && f.2[0] <= 8.0),
            "{floor:?}"
        );
    }

    #[test]
    fn a_column_the_sky_is_blocked_over_is_dark_all_the_way_down() {
        // Solid rock whose column (3, 3) has an island over the node.
        let mut mask = Box::new([0u64; 4]);
        let bit = 3 << 4 | 3;
        mask[bit >> 6] |= 1 << (bit & 63);
        let node =
            CubeNode::uniform(CubeKey::new(0, 0, 0, 0), voxel(STONE)).with_covered(Some(mask));
        let top = lights_at(&mesh(&node), 1, 16.0);
        assert!(top.iter().any(|(light, lo, hi)| {
            *light == 0x40 && lo[0] == 3.0 && hi[0] == 4.0 && lo[2] == 3.0 && hi[2] == 4.0
        }));
        assert!(
            top.iter()
                .filter(|(_, lo, hi)| !(lo[0] <= 3.0
                    && hi[0] >= 4.0
                    && lo[2] <= 3.0
                    && hi[2] >= 4.0))
                .all(|r| r.0 == 240),
            "everything else is lit"
        );
        // Without the cover the node is one lit face a side.
        let open = CubeNode::uniform(CubeKey::new(0, 0, 0, 0), voxel(STONE));
        let top = lights_at(&mesh(&open), 1, 16.0);
        assert_eq!(top.len(), 1);
        assert_eq!(top[0].0, 240);
    }

    #[test]
    fn the_edge_of_a_node_is_a_wall() {
        // A voxel in every corner of the node: each shows all six faces.
        let mut put = Vec::new();
        for x in [0, 15] {
            for y in [0, 15] {
                for z in [0, 15] {
                    put.push(([x, y, z], STONE));
                }
            }
        }
        assert_eq!(quads(&mesh(&node(0, &put)).solid).len(), 8 * 6);
        // A sheet along the bottom is one merged floor, one ceiling and four edges.
        let sheet: Vec<_> = (0..16)
            .flat_map(|x| (0..16).map(move |z| ([x, 0, z], STONE)))
            .collect();
        assert_eq!(quads(&mesh(&node(0, &sheet)).solid).len(), 6);
        // Water is not walled in at the edge: the next node's water goes on.
        let corner = node(0, &[([0, 0, 0], WATER)]);
        assert_eq!(quads(&mesh(&corner).translucent).len(), 3);
    }
}

#[cfg(test)]
mod sample_tests;
