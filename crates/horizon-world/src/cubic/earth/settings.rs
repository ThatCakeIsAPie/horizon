//! The settings of an Earth world: where on the globe world block (0, 0) sits, the scale, and what to fetch.
//!
//! The JSON uses camelCase names like the Custom Cubic settings; unknown fields are ignored so a newer file
//! still loads. `originLatitude` and `originLongitude` have no default: a world has to say where it is.

use horizon_earth::projection::MAX_LATITUDE;
use serde::{Deserialize, Serialize};

use crate::cubic::{MAX_Y, MIN_Y};

/// The settings of an Earth world.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EarthSettings {
    /// Degrees north of the equator at world block (0, 0).
    pub origin_latitude: f64,
    /// Degrees east of Greenwich at world block (0, 0).
    pub origin_longitude: f64,
    /// Metres of ground that one block spans, in width and (before the exaggeration) in height.
    #[serde(default = "default_metres_per_block")]
    pub metres_per_block: f64,
    /// The block height of sea level: 0 m of elevation, and the surface of the water.
    #[serde(default)]
    pub sea_level_y: i32,
    /// A multiplier on every height, to make relief taller than life.
    #[serde(default = "default_exaggeration")]
    pub vertical_exaggeration: f64,
    /// The finest tile zoom to read, 0 to 15 (15 is about 4.8 m per pixel at the equator).
    #[serde(default = "default_max_zoom")]
    pub max_zoom: u8,
    /// Where the game client fetches tiles from, with `{z}`, `{x}` and `{y}` for the tile. This crate only
    /// stores it; it has no default, so the client has to be given one.
    #[serde(default)]
    pub tile_url: String,
    /// Whether the client may download tiles it does not have.
    #[serde(default)]
    pub allow_downloads: bool,
    /// Whether Cubic's vanilla structures (villages and the like) generate, standing on the real ground. On by
    /// default; the client needs 26.3's generator data to build them and turns this off in its copy without it.
    #[serde(default = "default_structures")]
    pub structures: bool,
    /// Whether the surface and the biomes follow land cover (ESA WorldCover classes) where the generator is
    /// given a source of it ([`crate::cubic::earth::EarthGenerator::with_land_cover`]). Off by default, and
    /// then, or with no source, the terrain is the elevation-only terrain exactly. The file leaves the name out
    /// while it is off, so a world made without land cover keeps the text (and the cache key) it always had.
    #[serde(default, skip_serializing_if = "is_false")]
    pub land_cover: bool,
    /// Whether the world grows vanilla vegetation (trees, grass, flowers, ...) with its density following land
    /// cover ([`super::vegetation`]). It does nothing without `landCover` (and a source of it), so the key only
    /// carries it then. Off by default, in `at` too (the client turns it on for new worlds), and left out of the
    /// file while off, so an older world keeps its text and its cache key.
    #[serde(default, skip_serializing_if = "is_false")]
    pub vegetation: bool,
    /// Whether the biomes follow the real climate (CHELSA mean annual temperature and precipitation) where the
    /// generator is given a source of it ([`crate::cubic::earth::EarthGenerator::with_climate`]). Like
    /// `vegetation` it needs `landCover`; off by default, in `at` too (the client turns it on for new worlds),
    /// and left out of the file while off, so an older world keeps its biomes, its text and its cache key.
    #[serde(default, skip_serializing_if = "is_false")]
    pub climate: bool,
    /// Cubic's ores, stone patches, deepslate and ore meteors
    /// ([`crate::cubic::ores`]). Left out of an older world's file, which then
    /// has none (its text and cache key unchanged); `at` leaves it out too
    /// (the client gives new worlds [`crate::cubic::ores::OreGenSettings::earth_defaults`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ore_gen: Option<crate::cubic::ores::OreGenSettings>,
    /// Whether snow lies on cold ground and on trees, and still water freezes, where the biome is cold enough
    /// (`docs/earth.md`, "Snow"), near and in the far view. It needs `vegetation` (it runs in the same
    /// population); off by default, in `at` too (the client turns it on for new worlds), and left out of the
    /// file while off, so an older world keeps its look and its cache key.
    #[serde(default, skip_serializing_if = "is_false")]
    pub snow: bool,
    /// Which map lays the globe onto blocks ([`EarthMap`]): `"world"`, the one fixed world map where the origin
    /// is only the spawn, or `"local"`, the map tangent at the origin. A file without it is local; new worlds
    /// on this branch are world maps ([`EarthSettings::at`]).
    #[serde(default)]
    pub map: EarthMap,
}

/// How an Earth world lays the globe onto blocks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum EarthMap {
    /// A flat map tangent at the origin: world block (0, 0) is the origin ([`horizon_earth::LocalTangent`]).
    #[default]
    Local,
    /// The fixed world map ([`horizon_earth::WorldMap`]): latitude and longitude straight onto blocks, periodic
    /// east-west, the poles its edges. The origin only sets the spawn.
    World,
}

fn is_false(value: &bool) -> bool {
    !*value
}

fn default_metres_per_block() -> f64 {
    1.0
}

fn default_exaggeration() -> f64 {
    1.0
}

fn default_structures() -> bool {
    true
}

fn default_max_zoom() -> u8 {
    15
}

impl EarthSettings {
    /// The settings of a world at `origin_latitude`, `origin_longitude`, with every other value its default.
    pub fn at(origin_latitude: f64, origin_longitude: f64) -> Self {
        Self {
            origin_latitude,
            origin_longitude,
            metres_per_block: default_metres_per_block(),
            sea_level_y: 0,
            vertical_exaggeration: default_exaggeration(),
            max_zoom: default_max_zoom(),
            tile_url: String::new(),
            allow_downloads: false,
            structures: default_structures(),
            land_cover: false,
            vegetation: false,
            climate: false,
            ore_gen: None,
            snow: false,
            map: EarthMap::World,
        }
    }

    /// [`EarthSettings::at`] on a local map tangent at the origin (world block (0, 0) is the origin): what the
    /// tests written for local maps build on.
    pub fn local_at(origin_latitude: f64, origin_longitude: f64) -> Self {
        Self {
            map: EarthMap::Local,
            ..Self::at(origin_latitude, origin_longitude)
        }
    }

    /// The projection from world blocks to the globe these settings describe: the world map or the map
    /// tangent at the origin ([`EarthMap`]). Elevation, land cover and climate all read through it.
    pub fn projection(&self) -> Result<horizon_earth::Projection, String> {
        match self.map {
            EarthMap::Local => horizon_earth::Projection::local(
                self.origin_latitude,
                self.origin_longitude,
                self.metres_per_block,
            ),
            EarthMap::World => horizon_earth::Projection::world_map(self.metres_per_block),
        }
        .map_err(|e| e.to_string())
    }

    /// The settings the terrain depends on: on the world map the origin is only the spawn, so it is dropped
    /// (every world map's terrain is the same map); a local map keeps it.
    pub fn terrain_part(&self) -> Self {
        let mut t = self.clone();
        if self.is_world_map() {
            t.origin_latitude = 0.0;
            t.origin_longitude = 0.0;
        }
        t
    }

    /// Whether this world is the fixed world map (wrapping east-west, poles as edges).
    pub fn is_world_map(&self) -> bool {
        self.map == EarthMap::World
    }

    /// The world block the origin place is at: (0, 0) on a local map, its lat/lon's blocks on the world map,
    /// where it is the spawn. Rounded down to the block.
    pub fn origin_block(&self) -> Result<(i32, i32), String> {
        let (x, z) = self
            .projection()?
            .from_lat_lon(self.origin_latitude, self.origin_longitude);
        Ok((x.floor() as i32, z.floor() as i32))
    }

    /// Checks the numbers a generator cannot work with, naming the setting that is wrong.
    pub fn validate(&self) -> Result<(), String> {
        let lat = self.origin_latitude;
        if !(lat.is_finite() && lat.abs() <= MAX_LATITUDE) {
            return Err(format!(
                "originLatitude must be from -{MAX_LATITUDE:.4} to {MAX_LATITUDE:.4} degrees (the limit of web maps), not {lat}"
            ));
        }
        let lon = self.origin_longitude;
        if !(lon.is_finite() && (-180.0..=180.0).contains(&lon)) {
            return Err(format!(
                "originLongitude must be from -180 to 180 degrees, not {lon}"
            ));
        }
        let scale = self.metres_per_block;
        if !(scale.is_finite() && scale > 0.0) {
            return Err(format!(
                "metresPerBlock must be a number above 0, not {scale}"
            ));
        }
        if !(MIN_Y..=MAX_Y).contains(&self.sea_level_y) {
            return Err(format!(
                "seaLevelY must be from {MIN_Y} to {MAX_Y}, not {}",
                self.sea_level_y
            ));
        }
        let exaggeration = self.vertical_exaggeration;
        if !(exaggeration.is_finite() && exaggeration > 0.0) {
            return Err(format!(
                "verticalExaggeration must be a number above 0, not {exaggeration}"
            ));
        }
        if self.max_zoom > horizon_earth::tile::MAX_ZOOM {
            return Err(format!(
                "maxZoom must be from 0 to {}, not {}",
                horizon_earth::tile::MAX_ZOOM,
                self.max_zoom
            ));
        }
        if let Some(o) = &self.ore_gen {
            o.validate()?;
        }
        Ok(())
    }

    /// The elevation field these settings describe over `store`: the projection from world blocks to the
    /// globe, the height map and the finest zoom. The generator reads its terrain through it, and so does
    /// whoever needs a surface height before a generator exists.
    pub fn elevation_field(
        &self,
        store: std::sync::Arc<horizon_earth::TileStore>,
    ) -> Result<horizon_earth::ElevationField, String> {
        self.validate()?;
        let projection = self.projection()?;
        let vertical = horizon_earth::VerticalMap::new(self.sea_level_y, self.metres_per_block)
            .with_exaggeration(self.vertical_exaggeration);
        Ok(
            horizon_earth::ElevationField::new(store, projection, vertical)
                .with_max_zoom(self.max_zoom),
        )
    }

    /// The land cover these settings describe over `store`, filled by `fetcher`: the same projection as
    /// [`EarthSettings::elevation_field`], so a block has the class of the ground its height is read from.
    pub fn land_cover_source(
        &self,
        store: std::sync::Arc<horizon_earth::LandCoverStore>,
        fetcher: std::sync::Arc<dyn horizon_earth::LandCoverFetcher>,
    ) -> Result<std::sync::Arc<horizon_earth::LandCoverSource>, String> {
        self.validate()?;
        let projection = self.projection()?;
        Ok(std::sync::Arc::new(horizon_earth::LandCoverSource::new(
            horizon_earth::LandCoverField::new(store, projection),
            fetcher,
        )))
    }

    /// The climate these settings describe over `store`, filled by `fetcher`: the same projection as the
    /// elevation and the land cover.
    pub fn climate_source(
        &self,
        store: std::sync::Arc<horizon_earth::ClimateStore>,
        fetcher: std::sync::Arc<dyn horizon_earth::ClimateFetcher>,
    ) -> Result<std::sync::Arc<horizon_earth::ClimateSource>, String> {
        self.validate()?;
        let projection = self.projection()?;
        Ok(std::sync::Arc::new(horizon_earth::ClimateSource::new(
            horizon_earth::ClimateField::new(store, projection),
            fetcher,
        )))
    }

    /// Parses and validates the JSON of a world's Earth settings. Unknown fields are ignored; a missing origin
    /// is an error.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let settings: Self =
            serde_json::from_str(text).map_err(|e| format!("invalid Earth settings: {e}"))?;
        settings.validate()?;
        Ok(settings)
    }

    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_default()
    }

    pub fn to_json_compact(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }

    /// A text that changes with whatever decides what the terrain is made of: these settings and the version of
    /// the surface rule ([`super::surface::RULES`]) and the elevation cleaning rule
    /// ([`horizon_earth::clean::CLEAN_RULES`]). Far-view caches are keyed by it, so nodes built under an
    /// older rule are not shown. With land cover on it also carries the version of the land-cover data rules
    /// ([`horizon_earth::LAND_COVER_RULES`]) and of the land-cover surface and biome rules
    /// ([`super::surface::LAND_RULES`]), so a world made with land cover never shares a cache with one made
    /// without; with it off the text is what it was before land cover existed. With land cover and vegetation
    /// both on it continues with the version of the vegetation rules ([`super::vegetation::VEGETATION_RULES`])
    /// and of the far-view tree rules ([`super::far_trees::FAR_TREE_RULES`]), and with `snow` also on, the
    /// version of the snow rules ([`super::vegetation::SNOW_RULES`]); vegetation without land cover does
    /// nothing and is not in the key, nor is snow without vegetation. With land cover and climate both on it
    /// ends with the climate data rules ([`horizon_earth::CLIMATE_RULES`]) and the climate biome rules
    /// ([`super::biome::CLIMATE_BIOME_RULES`]).
    pub fn terrain_key(&self) -> String {
        let terrain = self.terrain_part();
        let mut key = format!(
            "{}#surface{}#clean{}",
            terrain.to_json_compact(),
            super::surface::RULES,
            horizon_earth::clean::CLEAN_RULES
        );
        if self.land_cover {
            key.push_str(&format!(
                "#landcover{}.{}",
                horizon_earth::LAND_COVER_RULES,
                super::surface::LAND_RULES
            ));
            // The water rules run whenever land cover does; the atlas they read is part of the build.
            key.push_str(&format!(
                "#water{}.{}{}",
                horizon_earth::WATER_RULES,
                super::water::WATER_GEN_RULES,
                if horizon_earth::WaterAtlas::embedded().is_none() {
                    ".noatlas"
                } else {
                    ""
                }
            ));
            if self.vegetation {
                key.push_str(&format!(
                    "#vegetation{}#fartrees{}",
                    super::vegetation::VEGETATION_RULES,
                    super::far_trees::FAR_TREE_RULES
                ));
                if self.snow {
                    key.push_str(&format!("#snow{}", super::vegetation::SNOW_RULES));
                }
            }
            if self.climate {
                key.push_str(&format!(
                    "#climate{}.{}",
                    horizon_earth::CLIMATE_RULES,
                    super::biome::CLIMATE_BIOME_RULES
                ));
            }
        }
        key
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_terrain_key_carries_the_elevation_cleaning_version() {
        let key = EarthSettings::at(46.0, 7.5).terrain_key();
        assert!(
            key.ends_with(&format!("#clean{}", horizon_earth::clean::CLEAN_RULES)),
            "{key}"
        );
    }

    #[test]
    fn a_file_with_only_an_origin_gets_every_default() {
        let s = EarthSettings::from_json(r#"{"originLatitude": 46.0, "originLongitude": 7.5}"#)
            .unwrap();
        assert_eq!(s.origin_latitude, 46.0);
        assert_eq!(s.origin_longitude, 7.5);
        assert_eq!(s.metres_per_block, 1.0);
        assert_eq!(s.sea_level_y, 0);
        assert_eq!(s.vertical_exaggeration, 1.0);
        assert_eq!(s.max_zoom, 15);
        assert_eq!(s.tile_url, "");
        assert!(!s.allow_downloads && s.structures && !s.land_cover);
        // A file without `map` is a local map; `at` makes world maps on this branch.
        assert_eq!(s.map, EarthMap::Local);
        assert_eq!(
            s,
            EarthSettings {
                map: EarthMap::Local,
                ..EarthSettings::at(46.0, 7.5)
            }
        );
    }

    #[test]
    fn settings_survive_a_json_round_trip_in_camel_case() {
        let s = EarthSettings {
            origin_latitude: -33.8688,
            origin_longitude: 151.2093,
            metres_per_block: 2.5,
            sea_level_y: 63,
            vertical_exaggeration: 1.75,
            max_zoom: 12,
            tile_url: "tiles/{z}/{x}/{y}.png".into(),
            allow_downloads: true,
            structures: true,
            land_cover: true,
            vegetation: true,
            climate: true,
            ore_gen: None,
            snow: true,
            map: EarthMap::World,
        };
        for text in [s.to_json_pretty(), s.to_json_compact()] {
            assert_eq!(EarthSettings::from_json(&text).unwrap(), s);
        }
        let value: serde_json::Value = serde_json::from_str(&s.to_json_compact()).unwrap();
        for key in [
            "originLatitude",
            "originLongitude",
            "metresPerBlock",
            "seaLevelY",
            "verticalExaggeration",
            "maxZoom",
            "tileUrl",
            "allowDownloads",
            "structures",
            "landCover",
            "vegetation",
        ] {
            assert!(value.get(key).is_some(), "missing {key}");
        }
    }

    #[test]
    fn land_cover_is_off_by_default_and_left_out_of_the_file_while_off() {
        let off = EarthSettings::at(46.0, 7.5);
        assert!(!off.land_cover);
        assert!(!off.to_json_compact().contains("landCover"));
        let on = EarthSettings::from_json(
            r#"{"originLatitude": 46.0, "originLongitude": 7.5, "landCover": true}"#,
        )
        .unwrap();
        assert!(on.land_cover);
        assert!(on.to_json_compact().contains("\"landCover\":true"));
        assert!(
            EarthSettings::from_json(
                r#"{"originLatitude": 46.0, "originLongitude": 7.5, "landCover": "yes"}"#
            )
            .is_err()
        );
    }

    #[test]
    fn the_terrain_key_changes_with_land_cover_and_carries_its_rules_only_then() {
        let off = EarthSettings::at(46.0, 7.5);
        let mut on = off.clone();
        on.land_cover = true;
        assert_ne!(off.terrain_key(), on.terrain_key());
        let rules = format!(
            "#landcover{}.{}",
            horizon_earth::LAND_COVER_RULES,
            super::super::surface::LAND_RULES
        );
        assert!(
            on.terrain_key()
                .ends_with(&format!("{rules}{}", water_part())),
            "{}",
            on.terrain_key()
        );
        assert!(!off.terrain_key().contains("landcover"));
        // The key of a world without land cover is what it was before the setting existed.
        assert_eq!(
            off.terrain_key(),
            format!(
                "{}#surface{}#clean{}",
                off.terrain_part().to_json_compact(),
                super::super::surface::RULES,
                horizon_earth::clean::CLEAN_RULES
            )
        );
    }

    #[test]
    fn vegetation_is_off_when_absent_and_left_out_of_the_file_while_off() {
        let old = EarthSettings::from_json(
            r#"{"originLatitude": 46.0, "originLongitude": 7.5, "landCover": true}"#,
        )
        .unwrap();
        assert!(!old.vegetation);
        assert!(!old.to_json_compact().contains("vegetation"));
        assert!(!EarthSettings::at(46.0, 7.5).vegetation);
        let on = EarthSettings::from_json(
            r#"{"originLatitude": 46.0, "originLongitude": 7.5, "vegetation": true}"#,
        )
        .unwrap();
        assert!(on.vegetation);
        assert!(on.to_json_compact().contains(r#""vegetation":true"#));
    }

    #[test]
    fn the_terrain_key_carries_vegetation_only_with_land_cover() {
        let base = EarthSettings::at(46.0, 7.5);
        let key = |land_cover, vegetation| {
            let mut s = base.clone();
            s.land_cover = land_cover;
            s.vegetation = vegetation;
            s.terrain_key()
        };
        let rules = format!(
            "#vegetation{}#fartrees{}",
            super::super::vegetation::VEGETATION_RULES,
            super::super::far_trees::FAR_TREE_RULES
        );
        // With land cover, vegetation adds its rules after the land-cover part.
        let with = key(true, true);
        assert!(with.ends_with(&rules), "{with}");
        let land = format!(
            "#landcover{}.{}",
            horizon_earth::LAND_COVER_RULES,
            super::super::surface::LAND_RULES
        );
        let water = water_part();
        assert!(key(true, false).ends_with(&format!("{land}{water}")));
        assert!(with.ends_with(&format!("{land}{water}{rules}")), "{with}");
        assert!(!key(true, false).contains("#vegetation"));
        assert_ne!(with, key(true, false));
        // Without land cover vegetation does nothing, so only the file's own text differs.
        let plain = key(false, false);
        let veg_only = key(false, true);
        assert!(!veg_only.contains("#vegetation"), "{veg_only}");
        assert_eq!(
            plain,
            format!(
                "{}#surface{}#clean{}",
                base.terrain_part().to_json_compact(),
                super::super::surface::RULES,
                horizon_earth::clean::CLEAN_RULES
            )
        );
    }

    #[test]
    fn snow_is_off_when_absent_and_left_out_of_the_file_while_off() {
        let old = EarthSettings::from_json(
            r#"{"originLatitude": 46.0, "originLongitude": 7.5, "landCover": true}"#,
        )
        .unwrap();
        assert!(!old.snow);
        assert!(!old.to_json_compact().contains("snow"));
        assert!(!EarthSettings::at(46.0, 7.5).snow);
        let on = EarthSettings::from_json(
            r#"{"originLatitude": 46.0, "originLongitude": 7.5, "snow": true}"#,
        )
        .unwrap();
        assert!(on.snow);
        assert!(on.to_json_compact().contains(r#""snow":true"#));
    }

    #[test]
    fn the_terrain_key_carries_snow_only_with_land_cover_and_vegetation() {
        let base = EarthSettings::at(46.0, 7.5);
        let key = |land_cover, vegetation, snow| {
            let mut s = base.clone();
            s.land_cover = land_cover;
            s.vegetation = vegetation;
            s.snow = snow;
            s.terrain_key()
        };
        let snow = format!("#snow{}", super::super::vegetation::SNOW_RULES);
        let with = key(true, true, true);
        assert!(with.ends_with(&snow), "{with}");
        assert!(!key(true, true, false).contains("#snow"));
        // It follows the vegetation part, and a snowless world's key has nothing of it.
        let without = key(true, true, false);
        assert!(with.contains(&format!(
            "fartrees{}{snow}",
            super::super::far_trees::FAR_TREE_RULES
        )));
        assert_ne!(with, without);
        // Snow without vegetation or without land cover does nothing: only the file's own text differs.
        for (land_cover, vegetation) in [(true, false), (false, true), (false, false)] {
            let key = key(land_cover, vegetation, true);
            assert!(
                !key.contains("#snow") && !key.contains("#fartrees"),
                "{key}"
            );
        }
    }

    #[test]
    fn an_old_worlds_key_has_no_far_tree_or_snow_part_and_is_the_format_from_before() {
        // A world file from before vegetation and snow: land cover only. Its key is the format from before
        // with the water part, which every land-cover world now has (its terrain changed with the water rules).
        let old = EarthSettings::from_json(
            r#"{"originLatitude": 46, "originLongitude": 7.5, "landCover": true}"#,
        )
        .unwrap();
        let key = old.terrain_key();
        assert!(
            !key.contains("#vegetation") && !key.contains("#fartrees") && !key.contains("#snow")
        );
        assert_eq!(
            key,
            format!(
                "{}#surface{}#clean{}#landcover{}.{}{}",
                old.to_json_compact(),
                super::super::surface::RULES,
                horizon_earth::clean::CLEAN_RULES,
                horizon_earth::LAND_COVER_RULES,
                super::super::surface::LAND_RULES,
                water_part()
            )
        );
    }

    /// The water part of a land-cover world's key: the atlas's and the generator's rules, and whether the build
    /// has no atlas.
    fn water_part() -> String {
        format!(
            "#water{}.{}{}",
            horizon_earth::WATER_RULES,
            super::super::water::WATER_GEN_RULES,
            if horizon_earth::WaterAtlas::embedded().is_none() {
                ".noatlas"
            } else {
                ""
            }
        )
    }

    #[test]
    fn the_terrain_key_carries_the_water_rules_only_with_land_cover() {
        let mut s = EarthSettings::at(46.0, 7.5);
        assert!(!s.terrain_key().contains("#water"));
        s.land_cover = true;
        assert!(s.terrain_key().contains(&water_part()));
    }

    #[test]
    fn a_world_map_file_round_trips_and_its_terrain_key_does_not_depend_on_the_origin() {
        let mut a = EarthSettings::at(46.0, 7.5);
        a.land_cover = true;
        a.vegetation = true;
        assert_eq!(a.map, EarthMap::World);
        let text = a.to_json_pretty();
        let back = EarthSettings::from_json(&text).unwrap();
        assert_eq!(back, a);
        assert_eq!(back.map, EarthMap::World);
        assert_eq!(back.terrain_key(), a.terrain_key());
        // Another origin is another spawn on the same map: the same terrain, the same key.
        for (lat, lon) in [(-33.9, 151.2), (0.0, 0.0), (84.0, -179.99)] {
            let b = EarthSettings {
                origin_latitude: lat,
                origin_longitude: lon,
                ..a.clone()
            };
            assert_eq!(b.terrain_key(), a.terrain_key(), "{lat},{lon}");
            assert_ne!(b.to_json_compact(), a.to_json_compact());
        }
        // The scale still changes the map; and a local map's terrain is its origin's.
        let finer = EarthSettings {
            metres_per_block: 2.0,
            ..a.clone()
        };
        assert_ne!(finer.terrain_key(), a.terrain_key());
        let local = |lat, lon| EarthSettings {
            map: EarthMap::Local,
            ..EarthSettings::at(lat, lon)
        };
        assert_ne!(
            local(46.0, 7.5).terrain_key(),
            local(46.0, 7.6).terrain_key()
        );
        assert_ne!(
            local(0.0, 0.0).terrain_key(),
            EarthSettings::at(0.0, 0.0).terrain_key()
        );
    }

    #[test]
    fn unknown_fields_are_ignored() {
        let s = EarthSettings::from_json(
            r#"{"originLatitude": 1, "originLongitude": 2, "somethingNew": [1, 2], "structures": true}"#,
        )
        .unwrap();
        assert!(s.structures);
        assert_eq!(s.origin_longitude, 2.0);
    }

    #[test]
    fn bad_values_are_rejected_with_the_name_of_the_setting() {
        let with = |field: &str, value: &str| {
            let mut json = serde_json::json!({"originLatitude": 10, "originLongitude": 20});
            json[field] = serde_json::from_str(value).unwrap();
            EarthSettings::from_json(&json.to_string())
        };
        for (field, value) in [
            ("originLatitude", "90"),
            ("originLatitude", "-85.06"),
            ("originLongitude", "181"),
            ("originLongitude", "-200.5"),
            ("metresPerBlock", "0"),
            ("metresPerBlock", "-2"),
            ("verticalExaggeration", "0"),
            ("verticalExaggeration", "-1"),
            ("maxZoom", "16"),
            ("seaLevelY", "2000000000"),
        ] {
            let error = with(field, value).expect_err(&format!("{field}: {value}"));
            assert!(error.contains(field), "{field}: {value} gave {error}");
        }
        // The edge of what web maps show is fine.
        assert!(with("originLatitude", "85.0511").is_ok());
        assert!(with("metresPerBlock", "0.25").is_ok());
    }

    #[test]
    fn a_missing_origin_and_non_numbers_are_errors() {
        assert!(EarthSettings::from_json("{}").is_err());
        assert!(EarthSettings::from_json(r#"{"originLatitude": 1}"#).is_err());
        assert!(
            EarthSettings::from_json(r#"{"originLatitude": "north", "originLongitude": 0}"#)
                .is_err()
        );
        assert!(EarthSettings::from_json("not json").is_err());
        let mut s = EarthSettings::at(0.0, 0.0);
        s.origin_latitude = f64::NAN;
        assert!(s.validate().is_err());
        s = EarthSettings::at(0.0, 0.0);
        s.metres_per_block = f64::INFINITY;
        assert!(s.validate().is_err());
    }
}
