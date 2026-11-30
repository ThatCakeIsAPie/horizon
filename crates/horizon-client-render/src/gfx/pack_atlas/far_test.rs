//! The far view's split of terrain inputs (`with_far`, spec 2.7): near programs drop far tiles,
//! far programs drop near sections.
use super::{FAR_TILE, PackAtlas, game_terrain, with_far};
use horizon_shaders::{GameInputs, GbuffersInputs, GeometryInputs};

const DROP_FAR: &str = "    if ((hz_uv_scale > (1.0 / 1024.0)) && hz_ProjectionMatrix[3][3] == 0.0) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);\n";
const DROP_NEAR: &str =
    "    if (!(hz_uv_scale > (1.0 / 1024.0))) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);\n";
const WATER: u16 = 5;
const LAVA: u16 = 7;

/// The game's terrain inputs as `pack_inputs` builds them, with a recognisable `after`.
fn game() -> GameInputs {
    let terrain = GbuffersInputs {
        declarations: "vec4 hz_v_color; float hz_uv_scale; uint hz_v_layer; vec2 hz_cell; vec2 hz_scale; vec2 hz_mid;\n".into(),
        body: "    hz_uv_scale = 0.03125;\n".into(),
        after: "    // pack end\n".into(),
        attributes: vec![("mc_Entity".into(), "vec4(1.0)".into())],
        ..Default::default()
    };
    GameInputs {
        terrain_geometry: Some(GeometryInputs {
            inputs: terrain.clone(),
            pull: String::new(),
            index: "hz_indices[@]".into(),
        }),
        ..game_terrain(Some(terrain), &[LAVA], true)
    }
}

fn all_near(inputs: &GameInputs) -> Vec<(&'static str, &GbuffersInputs)> {
    let parts = inputs.terrain_parts.as_ref().unwrap();
    vec![
        ("terrain", inputs.terrain.as_ref().unwrap()),
        ("solid", &parts[0]),
        ("cutout", &parts[1]),
        ("one pass", inputs.terrain_one_pass.as_ref().unwrap()),
        (
            "geometry",
            &inputs.terrain_geometry.as_ref().unwrap().inputs,
        ),
    ]
}

#[test]
fn with_far_off_changes_nothing() {
    let before = game();
    let after = with_far(before.clone(), false, &[WATER], &[LAVA]);
    assert!(after.far.is_none());
    assert_eq!(format!("{before:?}"), format!("{after:?}"));
}

#[test]
fn with_far_on_cuts_far_tiles_from_every_near_terrain_input() {
    let before = game();
    let after = with_far(before.clone(), true, &[WATER], &[LAVA]);
    for ((name, near), (_, original)) in all_near(&after).into_iter().zip(all_near(&before)) {
        assert!(
            near.after.starts_with(&original.after) && near.after.ends_with(DROP_FAR),
            "{name}: {}",
            near.after
        );
        assert!(!near.after.contains("!("), "{name}");
        assert_eq!(near.body, original.body, "{name}");
    }
    // The parts keep their own part test before it.
    let solid = &after.terrain_parts.as_ref().unwrap()[0].after;
    assert_eq!(solid.matches("gl_Position").count(), 2, "{solid}");
}

#[test]
fn the_far_inputs_keep_only_far_tiles() {
    let before = game();
    let after = with_far(before.clone(), true, &[WATER], &[LAVA]);
    let far = after.far.as_ref().expect("far inputs");
    let terrain = before.terrain.as_ref().unwrap();
    for (name, inputs) in [("dh", &far.dh), ("fallback", &far.fallback)] {
        assert_eq!(
            inputs.after,
            format!("{}{DROP_NEAR}", terrain.after),
            "{name}"
        );
        assert!(!inputs.after.contains(DROP_FAR), "{name}");
    }
    assert_eq!(far.fallback.body, terrain.body);
    // The far programs read the sprite's centre, never the tile's repeat (spec 2.7: no texture
    // coordinate of their own).
    assert_eq!(
        far.dh.body,
        format!(
            "{}    hz_MultiTexCoord0 = vec4((hz_cell + hz_mid) * hz_scale, 0.0, 1.0);\n",
            terrain.body
        )
    );
    let material = |inputs: &GbuffersInputs| {
        inputs
            .attributes
            .iter()
            .filter(|(n, _)| n == "dhMaterialId")
            .map(|(_, v)| v.clone())
            .collect::<Vec<_>>()
    };
    assert!(material(&far.fallback).is_empty());
    let materials = material(&far.dh);
    let [expr] = &materials[..] else {
        panic!("one dhMaterialId: {:?}", far.dh.attributes)
    };
    // Water (12) and lava (6) by their layers, else grass (13) by a green upward face, else 0.
    assert!(
        expr.starts_with("((hz_v_layer & 32767u) == 5u) ? 12 : "),
        "{expr}"
    );
    assert!(
        expr.contains("((hz_v_layer & 32767u) == 7u) ? 6 : "),
        "{expr}"
    );
    assert!(expr.contains("hz_Normal.y > 0.5) ? 13 : 0"), "{expr}");
    // The terrain's own attributes stay.
    assert!(far.dh.attributes.iter().any(|(n, _)| n == "mc_Entity"));
    // No layers known: grass or unknown only.
    let plain = with_far(game(), true, &[], &[]);
    let plain = plain.far.unwrap();
    let expr = &plain.dh.attributes.last().unwrap().1;
    assert!(expr.starts_with("(hz_v_color.g > hz_v_color.r"), "{expr}");
}

#[test]
fn without_terrain_there_is_no_far_terrain() {
    let none = with_far(GameInputs::default(), true, &[WATER], &[LAVA]);
    assert!(none.far.is_none() && none.terrain.is_none());
}

#[test]
fn the_far_tile_test_is_the_one_solid_parts_use() {
    assert_eq!(FAR_TILE, "(hz_uv_scale > (1.0 / 1024.0))");
    // 1/1024 sits between a tile's 1/32 and a section's 1/32768.
    assert!(1.0 / 32.0 > 1.0 / 1024.0 && 1.0 / 32768.0 < 1.0 / 1024.0);
}

/// A pack with `dh_terrain` reading `dhMaterialId`, and the game's real terrain inputs (flat and
/// grid) split for the far view: the pack loads in `Dh` mode and its near terrain program too,
/// so the GLSL the split adds translates. Skips without a GPU adapter (the atlas needs one).
#[test]
fn the_split_inputs_translate_with_a_dh_pack() {
    let _gpu = crate::gfx::test_gpu::lock();
    let instance = crate::gfx::test_gpu::instance();
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        return;
    };
    let (device, _queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    let atlas = PackAtlas::new(&device, &mut encoder, &[texture], 1, 1, 1).unwrap();

    let dir = std::env::temp_dir().join(format!("hz-far-split-{}", std::process::id()));
    let shaders = dir.join("shaders");
    std::fs::create_dir_all(&shaders).unwrap();
    let fragment = "#version 120\n/* DRAWBUFFERS:0 */\nvarying vec4 tint;\nvoid main(){gl_FragData[0]=tint;}\n";
    for (name, text) in [
        (
            "dh_terrain.vsh",
            "#version 120\nvarying vec4 tint;\nvoid main(){\n    tint = vec4(float(dhMaterialId == DH_BLOCK_GRASS), gl_Color.g, 0.0, 1.0);\n    gl_Position = gl_ProjectionMatrix * gl_ModelViewMatrix * gl_Vertex;\n}\n",
        ),
        ("dh_terrain.fsh", fragment),
        (
            "gbuffers_terrain.vsh",
            "#version 120\nvarying vec4 tint;\nvoid main(){\n    tint = gl_Color;\n    gl_Position = gl_ProjectionMatrix * gl_ModelViewMatrix * gl_Vertex;\n}\n",
        ),
        ("gbuffers_terrain.fsh", fragment),
    ] {
        std::fs::write(shaders.join(name), text).unwrap();
    }
    let pack = horizon_shaders::Pack::open(&dir).unwrap();
    let mut macros = horizon_shaders::Macros::standard();
    macros.define_distant_horizons();
    let mut checked = Vec::new();
    for flat in [true, false] {
        let inputs = with_far(
            game_terrain(Some(atlas.terrain_inputs(flat)), &[LAVA], true),
            true,
            &[WATER],
            &[LAVA],
        );
        let post = horizon_shaders::load_post(
            &pack,
            "",
            &horizon_shaders::Properties::default(),
            &macros,
            &inputs,
        );
        checked.push((
            flat,
            post.far.mode,
            post.far.terrain.is_some(),
            post.terrain.is_some(),
            post.notes.clone(),
        ));
    }
    std::fs::remove_dir_all(&dir).unwrap();
    for (flat, mode, far, near, notes) in checked {
        assert_eq!(mode, horizon_shaders::FarMode::Dh, "flat {flat}: {notes:?}");
        assert!(far && near, "flat {flat}: {notes:?}");
    }
}

/// The drop-far line reads the program's own projection, which differs by pass: it is set from
/// `gbufferProjection` in the main pass, `dhProjection` for `dh_*`, `shadowProjection` in the
/// shadow pass (the shadow programs share the near terrain's inputs). Every program that gets
/// the line translates with `hz_ProjectionMatrix` in its vertex stage, shadow ones included.
/// The values the line tells passes by are in `pack_uniforms`' tests.
#[test]
fn the_shared_shadow_inputs_translate_with_the_projection_the_drop_reads() {
    let dir = std::env::temp_dir().join(format!("hz-far-shadow-{}", std::process::id()));
    let shaders = dir.join("shaders");
    std::fs::create_dir_all(&shaders).unwrap();
    let vertex = "#version 120\nvarying vec4 tint;\nvoid main(){\n    tint = gl_Color;\n    gl_Position = gl_ProjectionMatrix * gl_ModelViewMatrix * gl_Vertex;\n}\n";
    let lit = "#version 120\n/* DRAWBUFFERS:0 */\nuniform sampler2D shadowtex0;\nvarying vec4 tint;\nvoid main(){gl_FragData[0]=tint * texture2D(shadowtex0, tint.xy).x;}\n";
    let plain = "#version 120\n/* DRAWBUFFERS:0 */\nvarying vec4 tint;\nvoid main(){gl_FragData[0]=tint;}\n";
    for (name, text) in [
        ("gbuffers_terrain.vsh", vertex),
        ("gbuffers_terrain.fsh", lit),
        ("dh_terrain.vsh", vertex),
        ("dh_terrain.fsh", plain),
        ("shadow.vsh", vertex),
        ("shadow.fsh", plain),
    ] {
        std::fs::write(shaders.join(name), text).unwrap();
    }
    let pack = horizon_shaders::Pack::open(&dir).unwrap();
    let mut macros = horizon_shaders::Macros::standard();
    macros.define_distant_horizons();
    let inputs = with_far(game(), true, &[WATER], &[LAVA]);
    let post = horizon_shaders::load_post(
        &pack,
        "",
        &horizon_shaders::Properties::default(),
        &macros,
        &inputs,
    );
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(post.shadow_pass, "{:?}", post.notes);
    assert_eq!(post.far.mode, horizon_shaders::FarMode::Dh, "{:?}", post.notes);
    let programs = [
        ("terrain", &post.terrain),
        ("shadow", &post.shadow),
        ("shadow water", &post.shadow_water),
        ("far terrain", &post.far.terrain),
    ];
    for (name, program) in programs {
        let program = program
            .as_ref()
            .and_then(|p| p.program.as_ref())
            .unwrap_or_else(|| panic!("{name} loads: {:?}", post.notes));
        let reads = program
            .vertex
            .global_variables
            .iter()
            .any(|(_, v)| v.name.as_deref() == Some("hz_ProjectionMatrix"));
        assert!(reads, "{name} has the projection the line reads");
    }
}
