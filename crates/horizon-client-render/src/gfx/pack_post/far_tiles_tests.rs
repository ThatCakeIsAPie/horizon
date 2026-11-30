//! Far tiles under a pack with `dh_terrain` (spec 2.7 rule 1), on the GPU: the far tiles are
//! drawn by `dh_terrain` into the pack's colour buffers and `dhDepthTex0`, the near sections by
//! `gbuffers_terrain`, from the same draws. Original programs, no pack assets.
use super::depth_test::{Gpu, SIZE, VERTEX, fixture_frame};
use super::*;
use crate::hud::HudBatch;
use wgpu::{TextureFormat as T, util::DeviceExt};

const GREEN: [u8; 4] = [0, 255, 0, 255];
const MAGENTA_FAR: [u8; 4] = [255, 0, 255, 255];

fn files(dh: bool) -> Vec<(String, String)> {
    let program = |colour: &str| {
        (
            "#version 120\nvoid main(){gl_Position=vec4(gl_Vertex.xy,0.4,1.0);}".to_owned(),
            format!(
                "#version 120\n/* DRAWBUFFERS:0 */\nvoid main(){{gl_FragData[0]=vec4({colour});}}"
            ),
        )
    };
    let mut files = vec![
        ("final.vsh".to_owned(), VERTEX.to_owned()),
        (
            "final.fsh".to_owned(),
            "#version 120\nuniform sampler2D colortex0;uniform sampler2D dhDepthTex0;varying vec2 uv;\n\
             void main(){vec3 c=texture2D(colortex0,uv).rgb;\
             float far=texture2D(dhDepthTex0,uv).r<1.0?1.0:0.0;gl_FragColor=vec4(c.rg,far,1.0);}"
                .to_owned(),
        ),
        (
            "shaders.properties".to_owned(),
            "blend.gbuffers_terrain=off\nblend.dh_terrain=off\n".to_owned(),
        ),
    ];
    let mut add = |name: &str, colour: &str| {
        let (v, f) = program(colour);
        files.push((format!("{name}.vsh"), v));
        files.push((format!("{name}.fsh"), f));
    };
    add("gbuffers_terrain", "0.0,1.0,0.0,1.0");
    if dh {
        add("dh_terrain", "1.0,0.0,1.0,1.0");
    }
    files
}

/// The final picture's columns: the left half is a near section (`hz_uv_scale` 1/32768), the
/// right half a far tile (1/32, `pack_atlas::FAR_TILE`), drawn in one draw per terrain list.
fn columns(far_view: bool, dh: bool) -> Option<Vec<[u8; 4]>> {
    let gpu = Gpu::new()?;
    let color = gpu.texture(T::Rgba8Unorm);
    let depth = gpu.texture(T::Depth32Float);
    gpu.clear(&color, &depth, 0.0);
    let terrain = horizon_shaders::GbuffersInputs {
        declarations: "layout(location=0)in vec3 fixture_position;\n\
                       float hz_uv_scale; vec4 hz_v_color; vec2 hz_cell; vec2 hz_scale; vec2 hz_mid;\n"
            .into(),
        body: "hz_Vertex=vec4(fixture_position.xy,0.0,1.0);hz_uv_scale=fixture_position.z;\
               hz_v_color=vec4(1.0);hz_Color=vec4(1.0);hz_MultiTexCoord0=vec4(0.0);\
               hz_MultiTexCoord1=vec4(240.0);hz_MultiTexCoord2=vec4(240.0);hz_Normal=vec3(0.0,0.0,1.0);\n"
            .into(),
        ..Default::default()
    };
    let inputs = crate::gfx::pack_atlas::with_far(
        horizon_shaders::GameInputs {
            terrain: Some(terrain),
            ..Default::default()
        },
        far_view,
        &[],
        &[],
    );
    const ATTRS: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0=>Float32x3];
    let layouts = [Some(wgpu::VertexBufferLayout {
        array_stride: 12,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &ATTRS,
    })];
    let mut post = gpu.load(
        files(dh),
        World {
            atlas: None,
            material_maps: None,
            lightmap: color.clone(),
            terrain: Some(Geometry {
                buffers: &layouts,
                table: None,
                depth_write: true,
                atlas: None,
                material_maps: false,
                ids: None,
                cull: false,
            }),
            block_ids: &[],
            sprite_rects: &[],
            sprite_colours: &[],
            celestial: None,
            gui_size: SIZE,
            clouds: None,
            weather: false,
            hand: false,
        },
        inputs,
    );
    assert_eq!(
        post.far_terrain.is_some(),
        far_view && dh,
        "{:?}",
        post.notes
    );
    let (near, far) = (1.0 / 32768.0, 1.0 / 32.0);
    let half = |x0: f32, x1: f32, s: f32| {
        [
            [x0, -1.0, s],
            [x1, -1.0, s],
            [x1, 1.0, s],
            [x0, -1.0, s],
            [x1, 1.0, s],
            [x0, 1.0, s],
        ]
    };
    let positions: Vec<[f32; 3]> = half(-1.0, 0.0, near)
        .into_iter()
        .chain(half(0.0, 1.0, far))
        .collect();
    let vertices = gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Far tile fixture geometry"),
            contents: bytemuck::cast_slice(&positions),
            usage: wgpu::BufferUsages::VERTEX,
        });
    let hud = HudBatch::scratch(SIZE);
    let frame = fixture_frame(&hud);
    let pixels = gpu.render(&mut post, &color, &depth, &frame, &mut |rp, list, _, _| {
        // The game issues the camera's solid draws for both lists (`TerrainList::camera_list`).
        if matches!(list, TerrainList::Solid | TerrainList::FarSolid) {
            rp.set_vertex_buffer(0, vertices.slice(..));
            rp.draw(0..12, 0..1);
        }
    });
    // One row is enough: every row is the same.
    Some(pixels[..SIZE[0] as usize].to_vec())
}

fn near(c: [u8; 4], want: [u8; 4]) -> bool {
    c.iter().zip(want).all(|(a, b)| a.abs_diff(b) <= 1)
}

/// With the far view on, a pack's `dh_terrain` draws the far tiles (magenta, and into
/// `dhDepthTex0`: blue) and `gbuffers_terrain` only the near sections (green): neither draws
/// the other's.
#[test]
fn dh_terrain_draws_the_far_tiles_and_gbuffers_terrain_the_near_ones() {
    let _gpu = crate::gfx::test_gpu::lock();
    let Some(row) = columns(true, true) else {
        eprintln!("FAR_TILES_NO_ADAPTER");
        return;
    };
    let w = SIZE[0] as usize;
    for (x, c) in row.iter().enumerate() {
        let want = if x < w / 2 { GREEN } else { MAGENTA_FAR };
        assert!(
            near(*c, want),
            "column {x}: {c:?}, want {want:?}; row {row:?}"
        );
    }
}

/// Without the far view (or a pack without `dh_terrain`, which the game loads without it),
/// `gbuffers_terrain` draws the far tiles as near terrain, as before: no far depth.
#[test]
fn without_the_far_view_gbuffers_terrain_draws_every_tile() {
    let _gpu = crate::gfx::test_gpu::lock();
    let Some(row) = columns(false, true) else {
        eprintln!("FAR_TILES_NO_ADAPTER");
        return;
    };
    assert!(row.iter().all(|c| near(*c, GREEN)), "{row:?}");
}
