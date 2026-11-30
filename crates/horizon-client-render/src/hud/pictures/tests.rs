use super::*;
fn temp_root(label: &str) -> PathBuf {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("horizon-{label}-{}-{nonce}", std::process::id()))
}
fn png(root: &Path, name: &str, rgba: [u8; 4]) {
    let path = root.join(format!("assets/minecraft/textures/{name}.png"));
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let mut image = png::Encoder::new(fs::File::create(path).unwrap(), 1, 1);
    image.set_color(png::ColorType::Rgba);
    image.set_depth(png::BitDepth::Eight);
    image
        .write_header()
        .unwrap()
        .write_image_data(&rgba)
        .unwrap();
}
#[test]
fn pictures_are_lazy_shared_and_released_then_reloaded_from_the_pack() {
    let root = temp_root("pictures");
    let pack = root.join("pack");
    let defaults = root.join("defaults");
    let name = "gui/presets/isles";
    let mut cache = Cache::new(
        &crate::resource_source::ResourceSource::directory(pack.clone()),
        &crate::resource_source::ResourceSource::directory(defaults.clone()),
    );
    // Nothing has been read: creating a picture after the cache works.
    png(&defaults, name, [1, 2, 3, 255]);
    let first = cache.get(name).unwrap();
    assert_eq!(first.pixels, [1, 2, 3, 255]);
    assert!(Arc::ptr_eq(&first, &cache.get(name).unwrap()));
    let weak = Arc::downgrade(&first);
    drop(first);
    assert!(
        weak.upgrade().is_none(),
        "the atlas cache must not retain decoded pixels"
    );
    png(&pack, name, [4, 5, 6, 255]);
    fs::write(
        pack.join(format!("assets/minecraft/textures/{name}.png.mcmeta")),
        r#"{"texture":{"blur":true,"clamp":true}}"#,
    )
    .unwrap();
    let replacement = cache.get(name).unwrap();
    assert_eq!(replacement.pixels, [4, 5, 6, 255]);
    assert_eq!(
        replacement.flags,
        TextureFlags {
            blur: true,
            clamp: true
        }
    );
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn picture_part_draws_the_given_uv_once_registered_and_ids_differ() {
    let a = Picture::from_rgba(2, 2, vec![255; 16], true);
    let b = Picture::from_rgba(1, 1, vec![0; 4], false);
    assert_ne!(a.id, b.id);
    assert_eq!((a.width(), a.height()), (2, 2));
    assert_eq!(
        a.flags,
        TextureFlags {
            blur: true,
            clamp: true
        }
    );
    assert_eq!(
        b.flags,
        TextureFlags {
            blur: false,
            clamp: true
        }
    );
    // A wrong length is padded, a zero size is a transparent pixel.
    assert_eq!(
        Picture::from_rgba(2, 1, vec![9; 3], false).pixels,
        [9, 9, 9, 0, 0, 0, 0, 0]
    );
    let empty = Picture::from_rgba(0, 5, vec![1; 8], false);
    assert_eq!(
        (empty.width(), empty.height(), &empty.pixels[..]),
        (1, 1, &[0u8; 4][..])
    );

    let mut batch = HudBatch::scratch([320, 240]);
    batch.picture_part(
        &a,
        [10.0, 20.0, 30.0, 40.0],
        [0.25, 0.5, 0.75, 1.0],
        u32::MAX,
    );
    batch.picture_part(&a, [50.0, 20.0, 30.0, 40.0], [0.0, 0.0, 1.0, 1.0], u32::MAX);
    assert_eq!(
        batch.pictures.len(),
        1,
        "one registration however often it is drawn"
    );
    assert_eq!(batch.vertices.len(), 12);
    let first: Vec<([f32; 2], [f32; 2])> =
        batch.vertices[..6].iter().map(|v| (v.pos, v.uv)).collect();
    assert_eq!(
        first,
        [
            ([10.0, 20.0], [0.25, 0.5]),
            ([40.0, 20.0], [0.75, 0.5]),
            ([40.0, 60.0], [0.75, 1.0]),
            ([10.0, 20.0], [0.25, 0.5]),
            ([40.0, 60.0], [0.75, 1.0]),
            ([10.0, 60.0], [0.25, 1.0]),
        ]
    );
    assert_eq!(batch.blends, [(0..12, Blend::Picture(a.id))]);
}

#[test]
#[ignore = "daily"]
fn realms_pictures_do_not_enlarge_the_startup_atlas() {
    let root = temp_root("realms-atlas");
    let control = HudAtlas::build(&crate::resource_source::ResourceSource::directory(
        root.clone(),
    ))
    .unwrap();
    // The fork reserves static atlas slots for panorama 0/2/3 and the Isles icon.
    // Other pictures must remain lazy, including arbitrary preset icons.
    for name in [
        "gui/title/background/panorama_1",
        "gui/title/background/panorama_4",
        "gui/title/background/panorama_5",
        "gui/presets/custom",
    ] {
        let path = root.join(format!("assets/minecraft/textures/{name}.png"));
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut encoder = png::Encoder::new(fs::File::create(path).unwrap(), 1024, 1024);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder
            .write_header()
            .unwrap()
            .write_image_data(&vec![255; 1024 * 1024 * 4])
            .unwrap();
    }
    let atlas = HudAtlas::build(&crate::resource_source::ResourceSource::directory(
        root.clone(),
    ))
    .unwrap();
    assert_eq!(
        (atlas.width, atlas.height, atlas.pixels.len()),
        (control.width, control.height, control.pixels.len())
    );
    assert!(!atlas.sprites.contains_key("gui/presets/custom"));
    let image = atlas
        .pictures
        .lock()
        .unwrap()
        .get("gui/presets/custom")
        .unwrap();
    assert_eq!((image.width, image.height), (1024, 1024));
    eprintln!(
        "Realms startup atlas: {}x{}, {} bytes, unchanged with four 1024x1024 pictures",
        atlas.width,
        atlas.height,
        atlas.pixels.len()
    );
    fs::remove_dir_all(&root).unwrap();
}
