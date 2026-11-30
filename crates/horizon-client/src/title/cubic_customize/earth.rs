//! Earth's page of the Customize screen: the place (typed, or one of a few places): on the world map
//! (`EarthMap::World`, the default) where the world spawns, on a local map where world block (0, 0) is; which
//! map, how many metres a block spans and the tile server's address. A second view of the same page shows
//! the data's required credits.
//!
//! The other settings (sea level, vertical exaggeration, finest zoom, structures) keep the values they had,
//! and the Presets overlay edits them as JSON.
//!
//! **Consent.** Downloads and land cover are always on for a new Earth world; there is no switch. Download
//! consent is the player's, not the world's (`earth_consent`): before this page opens, and again when Done
//! finds a tile server the player has not approved, the title screen asks one question naming the hosts
//! ([`Draft::pending_hosts`]); Yes approves them, Cancel leaves Earth unused.
use super::earth_map::{self, SpawnMap};
use super::{Builder, Item, Kind, ROW, State, WIDTH, Widget, button, tr};
use crate::earth_consent::Approved;
use crate::{cubic_settings, earth_net, text::Text};
use horizon_earth::VerticalMap;
use horizon_world::cubic::earth::scale::{ScaleChoice, write_scale};
use horizon_world::cubic::earth::{EarthMap, EarthSettings};
use horizon_world::cubic::ores::OreGenSettings;
use horizon_world::cubic::{MAX_Y, MIN_Y};

/// The box ids the clipboard and the caret know the page's text boxes by.
const FIELD: &str = "cubic.earth";
/// Language keys of the boxes' labels: latitude, longitude, scale, tile address.
const LABELS: [&str; 4] = [
    "horizon.cubic.earth.latitude",
    "horizon.cubic.earth.longitude",
    "horizon.cubic.earth.scale",
    "horizon.cubic.earth.url",
];
/// The most characters each box takes.
const MAX: [usize; 4] = [24, 24, 24, 512];
/// Characters of a text line that fit the page's column.
const LINE: usize = 54;

/// Places the page fills the origin with: the language key of the name, degrees north and east (the
/// summit, the village or the landmark itself).
pub(super) const PLACES: [(&str, f64, f64); 8] = [
    ("horizon.cubic.earth.place.everest", 27.9881, 86.9250),
    ("horizon.cubic.earth.place.grand_canyon", 36.0544, -112.1401),
    ("horizon.cubic.earth.place.matterhorn", 45.9763, 7.6586),
    ("horizon.cubic.earth.place.fuji", 35.3606, 138.7274),
    ("horizon.cubic.earth.place.yosemite", 37.7456, -119.5936),
    ("horizon.cubic.earth.place.monaco", 43.7384, 7.4246),
    ("horizon.cubic.earth.place.uluru", -25.3444, 131.0369),
    ("horizon.cubic.earth.place.machu_picchu", -13.1631, -72.5450),
];

/// The terrain data's required attribution, as its publisher words it
/// (github.com/tilezen/joerd, docs/attribution.md, "Required attribution"): shown as it is, in English.
const ATTRIBUTION: &str = include_str!("earth/attribution.txt");

/// The land cover data's required attribution, as ESA words it (esa-worldcover.org/en/data-access): shown as it
/// is, in English.
const LAND_ATTRIBUTION: &str = include_str!("earth/land_attribution.txt");

/// The river network's origin, HydroSHEDS v1, in its publisher's words (HydroSHEDS Technical Documentation v1.4,
/// Exhibit B): shown as it is, in English. The rivers and lakes ship with the game (RiverATLAS and HydroLAKES).
const WATER_ATTRIBUTION: &str = include_str!("earth/water_attribution.txt");

/// What the page knows of the player and the game, apart from the world.
#[derive(Clone, Debug)]
pub(super) struct Context {
    /// The tile address the box starts with: the game's own offer (`Hooks::earth_tile_address`), if any.
    pub(super) default_url: Option<String>,
    /// The land cover folder the game offers (`earth_landnet::address`), if any.
    pub(super) land_address: Option<String>,
    /// The climate folder the game offers (`earth_climatenet::address`), if any.
    pub(super) climate_address: Option<String>,
    /// The hosts this player approved.
    pub(super) approved: Approved,
}

impl Context {
    /// This game and this player.
    fn game() -> Self {
        #[cfg(test)]
        if let Some((default_url, land_address)) = TEST_OFFER.with(|o| o.borrow().clone()) {
            return Self {
                default_url,
                land_address,
                climate_address: None,
                approved: Approved::for_player(),
            };
        }
        Self {
            default_url: horizon_hooks::engine::earth_tile_address().map(str::to_owned),
            land_address: crate::earth_landnet::address(),
            climate_address: crate::earth_climatenet::address(),
            approved: Approved::for_player(),
        }
    }
}

#[cfg(test)]
thread_local! {
    static TEST_OFFER: std::cell::RefCell<Option<(Option<String>, Option<String>)>> =
        const { std::cell::RefCell::new(None) };
}

/// Makes this test's games offer the tile address and the land cover address (for [`Context::game`]).
#[cfg(test)]
pub(in crate::title) fn offer_for_test(default_url: Option<&str>, land_address: Option<&str>) {
    TEST_OFFER.with(|o| {
        *o.borrow_mut() = Some((
            default_url.map(str::to_owned),
            land_address.map(str::to_owned),
        ));
    });
}

/// A box's value the settings refuse, as a translatable message.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Problem {
    pub(super) key: &'static str,
    args: Vec<String>,
}

impl Problem {
    fn new(key: &'static str, args: &[&str]) -> Self {
        Self {
            key,
            args: args.iter().map(|a| (*a).to_owned()).collect(),
        }
    }
    /// The message in the player's language.
    pub(super) fn text(&self) -> String {
        let args: Vec<Text> = self.args.iter().cloned().map(Text::literal).collect();
        Text::translate(self.key, &args).plain()
    }
}

/// Earth's settings as the page holds them: the text of each box.
#[derive(Clone, Debug)]
pub(super) struct Draft {
    latitude: String,
    longitude: String,
    scale: String,
    /// The Scale row shows Custom (and the number box) even when the number is a preset's.
    scale_custom: bool,
    url: String,
    /// The settings the page does not show, as they were read.
    rest: EarthSettings,
    ctx: Context,
    /// The box that has the keys.
    pub(super) focus: Option<usize>,
    /// The credits are shown instead of the settings.
    credits: bool,
    /// The spawn picker's map.
    pub(super) map: SpawnMap,
}

impl Default for Draft {
    fn default() -> Self {
        Self::start(Context::game())
    }
}

impl Draft {
    /// The starting page: the default place and the offered tile address.
    fn start(ctx: Context) -> Self {
        let mut draft = Self::of(&cubic_settings::default_earth(), ctx);
        if let Some(url) = draft.ctx.default_url.clone() {
            draft.url = url;
        }
        draft
    }

    fn of(settings: &EarthSettings, ctx: Context) -> Self {
        Self {
            latitude: settings.origin_latitude.to_string(),
            longitude: settings.origin_longitude.to_string(),
            scale: write_scale(settings.metres_per_block),
            scale_custom: ScaleChoice::of(settings.metres_per_block) == ScaleChoice::Custom,
            url: settings.tile_url.clone(),
            rest: settings.clone(),
            ctx,
            focus: None,
            credits: false,
            map: SpawnMap::new(settings.origin_latitude, settings.origin_longitude),
        }
    }

    /// The page for the settings text `text` (empty is the starting place), keeping this page's context;
    /// why it is not Earth's.
    pub(super) fn reload(&self, text: &str) -> Result<Self, String> {
        let ctx = self.ctx.clone();
        if text.trim().is_empty() {
            return Ok(Self::start(ctx));
        }
        EarthSettings::from_json(text).map(|settings| {
            let mut draft = Self::of(&settings, ctx);
            draft.map = self
                .map
                .recentred(settings.origin_latitude, settings.origin_longitude);
            draft
        })
    }

    /// The ore settings the Ores page reads: none = this Earth world has no ores.
    pub(super) fn ore_gen(&self) -> &Option<OreGenSettings> {
        &self.rest.ore_gen
    }

    /// The ore settings the Ores page edits.
    pub(super) fn ore_gen_mut(&mut self) -> &mut Option<OreGenSettings> {
        &mut self.rest.ore_gen
    }

    /// The tile server's host, when the address is one the game may use.
    fn host(&self) -> Option<String> {
        let url = self.url.trim();
        earth_net::check_address(url).ok()?;
        earth_net::host_of(url).ok()
    }

    /// The land cover server's host, when this game has an address for it that it may use.
    fn land_host(&self) -> Option<String> {
        let mut settings = self.rest.clone();
        settings.land_cover = true;
        settings.allow_downloads = true;
        crate::earth_landnet::host_for(&settings, self.ctx.land_address.as_deref())
    }

    /// The climate server's host, when this game has an address for it that it may use (and land cover).
    fn climate_host(&self) -> Option<String> {
        self.land_host()?;
        let mut settings = self.rest.clone();
        settings.land_cover = true;
        settings.climate = true;
        settings.allow_downloads = true;
        crate::earth_climatenet::host_for(&settings, self.ctx.climate_address.as_deref())
    }

    /// Whether the world uses land cover: always, when this game has a source for it.
    fn land_on(&self) -> bool {
        self.land_host().is_some()
    }

    /// The hosts a world made from this page downloads from, the tile server's then the land cover server's.
    pub(super) fn hosts(&self) -> Vec<String> {
        let mut hosts: Vec<String> = self.host().into_iter().collect();
        if let Some(land) = self.land_host()
            && !hosts.contains(&land)
        {
            hosts.push(land);
        }
        if let Some(climate) = self.climate_host()
            && !hosts.contains(&climate)
        {
            hosts.push(climate);
        }
        hosts
    }

    /// The hosts of [`Draft::hosts`] the player has not approved: what the consent question names.
    pub(super) fn pending_hosts(&self) -> Vec<String> {
        let mut hosts = self.hosts();
        hosts.retain(|h| !self.ctx.approved.contains(h));
        hosts
    }

    /// Switches between the world map and a local map ([`EarthMap`]).
    fn toggle_map(&mut self) {
        self.rest.map = match self.rest.map {
            EarthMap::World => EarthMap::Local,
            EarthMap::Local => EarthMap::World,
        };
    }

    /// What the Scale row shows.
    pub(super) fn scale_choice(&self) -> ScaleChoice {
        if self.scale_custom {
            ScaleChoice::Custom
        } else {
            ScaleChoice::of_text(&self.scale)
        }
    }

    /// The Scale row's click: the next choice. A preset sets its scale; Custom keeps the number and shows its box.
    pub(super) fn cycle_scale(&mut self) {
        let next = self.scale_choice().next();
        self.scale_custom = next == ScaleChoice::Custom;
        if let Some(n) = next.metres_per_block() {
            self.scale = write_scale(n);
            if self.focus == Some(2) {
                self.focus = None;
            }
        }
    }

    /// Fills the origin from place `n` of [`PLACES`].
    pub(super) fn pick(&mut self, n: usize) {
        if let Some(&(_, lat, lon)) = PLACES.get(n) {
            self.latitude = lat.to_string();
            self.longitude = lon.to_string();
            self.map.show(lat, lon, earth_map::PLACE_ZOOM);
        }
    }

    /// The place the lat/lon boxes hold, when they hold one: where the map's marker is.
    pub(super) fn marker(&self) -> Option<(f64, f64)> {
        earth_map::marker(&self.latitude, &self.longitude)
    }

    /// A click on the map: the boxes take the place clicked.
    pub(super) fn set_place(&mut self, lat: f64, lon: f64) {
        self.latitude = earth_map::write_degrees(lat);
        self.longitude = earth_map::write_degrees(lon);
        self.focus = None;
    }

    /// Draws the spawn picker's map at `rect`, clipped to the list's rows `clip`.
    pub(super) fn draw_map(
        &self,
        batch: &mut crate::hud::HudBatch,
        atlas: &crate::hud::HudAtlas,
        rect: [f32; 4],
        clip: (f32, f32),
    ) {
        earth_map::draw(
            &self.map,
            &self.rest,
            &self.url,
            &self.ctx.approved,
            self.marker(),
            batch,
            atlas,
            rect,
            clip,
        );
    }

    /// What the boxes say as settings, or what is wrong with them.
    fn check(&self) -> Result<EarthSettings, Problem> {
        let number = |text: &str, label: usize| {
            text.trim()
                .replace(',', ".")
                .parse::<f64>()
                .ok()
                .filter(|n| n.is_finite())
                .ok_or_else(|| {
                    Problem::new(
                        "horizon.cubic.earth.err.number",
                        &[&label_of(label), text.trim()],
                    )
                })
        };
        let mut settings = self.rest.clone();
        settings.origin_latitude = number(&self.latitude, 0)?;
        settings.origin_longitude = number(&self.longitude, 1)?;
        settings.metres_per_block = number(&self.scale, 2)?;
        settings.tile_url = self.url.trim().to_owned();
        settings.allow_downloads = self.host().is_some();
        settings.land_cover = self.land_on();
        // Plants and trees follow the land cover, so a new world grows them whenever it has it.
        settings.vegetation = settings.land_cover;
        // Snow lies on the cold biomes the vegetation's population reaches, so it goes with it.
        settings.snow = settings.land_cover;
        // The biomes follow the real climate whenever this game has a source for it.
        settings.climate = settings.land_cover && self.climate_host().is_some();
        let limit = horizon_earth::projection::MAX_LATITUDE;
        if settings.origin_latitude.abs() > limit {
            return Err(Problem::new(
                "horizon.cubic.earth.err.latitude",
                &[&format!("{limit:.4}")],
            ));
        }
        if settings.origin_longitude.abs() > 180.0 {
            return Err(Problem::new("horizon.cubic.earth.err.longitude", &[]));
        }
        if settings.metres_per_block <= 0.0 {
            return Err(Problem::new("horizon.cubic.earth.err.scale", &[]));
        }
        // Whatever else the settings refuse (only the Presets overlay can set it), in the generator's words.
        settings
            .validate()
            .map_err(|why| Problem::new("horizon.cubic.earth.err.other", &[&why]))?;
        if !settings.tile_url.is_empty() {
            earth_net::check_address(&settings.tile_url)
                .map_err(|why| Problem::new(why.key(), &[why.placeholder().unwrap_or_default()]))?;
        }
        Ok(settings)
    }

    /// What the boxes say as settings, or what is wrong with them, in the player's language.
    pub(super) fn settings(&self) -> Result<EarthSettings, String> {
        self.check().map_err(|problem| problem.text())
    }

    /// The settings as JSON, pretty or compact; empty while the boxes hold something refused.
    pub(super) fn json(&self, pretty: bool) -> String {
        self.settings()
            .map(|s| {
                if pretty {
                    s.to_json_pretty()
                } else {
                    s.to_json_compact()
                }
            })
            .unwrap_or_default()
    }

    /// Box `n` as the caret draws it.
    pub(super) fn field(&self, n: usize) -> (crate::clipboard::FieldId, &str, usize) {
        let text = match n {
            0 => &self.latitude,
            1 => &self.longitude,
            2 => &self.scale,
            _ => &self.url,
        };
        ((FIELD, n), text, MAX[n.min(3)])
    }

    /// The box that has the keys, for typing and the clipboard.
    pub(super) fn focused_text(
        &mut self,
    ) -> Option<(crate::clipboard::FieldId, &mut String, usize)> {
        let n = self.focus?;
        let text = match n {
            0 => &mut self.latitude,
            1 => &mut self.longitude,
            2 => &mut self.scale,
            _ => &mut self.url,
        };
        Some(((FIELD, n), text, MAX[n.min(3)]))
    }

    /// Escape: the box that has the keys lets go, else the credits close. Whether either was so.
    pub(super) fn escape(&mut self) -> bool {
        self.focus.take().is_some() || std::mem::take(&mut self.credits)
    }
}

impl State {
    /// Reads the player's approved hosts again (after the consent question's Yes wrote them).
    pub fn refresh_approved(&mut self) {
        self.earth.ctx.approved = Approved::for_player();
    }

    /// The settings text Done hands back.
    pub fn finish(&mut self) -> String {
        self.json()
    }

    /// The hosts an Earth world made from this page downloads from that the player has not approved yet: what
    /// the consent question names. Empty for another world type, and once they are approved.
    pub fn earth_pending_hosts(&self) -> Vec<String> {
        if self.kind == cubic_settings::CubicKind::Earth {
            self.earth.pending_hosts()
        } else {
            Vec::new()
        }
    }
}

/// The name of box `n`, for the narrator.
pub(super) fn label(n: usize) -> String {
    label_of(n)
}

fn label_of(n: usize) -> String {
    tr(LABELS[n.min(3)])
}

/// The page's title.
pub(super) fn title(draft: &Draft) -> String {
    tr(if draft.credits {
        "horizon.cubic.earth.credits.title"
    } else {
        "horizon.cubic.earth.title"
    })
}

fn field(b: &mut Builder, n: usize) {
    b.widgets.push(Widget {
        rect: [0.0, b.y, WIDTH, 20.0],
        item: Item {
            kind: Kind::Field(n),
            label: String::new(),
            enabled: true,
            set: None,
        },
    });
    b.y += ROW;
}

/// The spawn picker's map, the column's width.
fn map(b: &mut Builder) {
    b.y += 2.0;
    b.widgets.push(Widget {
        rect: [0.0, b.y, WIDTH, earth_map::HEIGHT],
        item: Item {
            kind: Kind::Map,
            label: tr("horizon.cubic.earth.spawn_map"),
            enabled: true,
            set: None,
        },
    });
    b.y += earth_map::HEIGHT + 6.0;
}

/// `text` in lines of at most `width` characters, broken between words.
fn wrap(text: &str, width: usize) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    for word in text.split_whitespace() {
        match lines.last_mut() {
            Some(line) if line.chars().count() + 1 + word.chars().count() <= width => {
                line.push(' ');
                line.push_str(word);
            }
            _ => lines.push(word.to_owned()),
        }
    }
    lines
}

fn sentence(key: &str, args: &[String]) -> String {
    let args: Vec<Text> = args.iter().cloned().map(Text::literal).collect();
    Text::translate(key, &args).plain()
}

pub(super) fn page(b: &mut Builder, state: &State) {
    let earth = &state.earth;
    if earth.credits {
        return credits_page(b);
    }
    // What is wrong goes at the top, where Done's being unavailable is explained without scrolling.
    if let Err(problem) = earth.check() {
        b.text(Kind::Warning, tr("horizon.cubic.earth.invalid"));
        for line in wrap(&problem.text(), LINE) {
            b.text(Kind::Warning, line);
        }
    }
    b.heading(tr("horizon.cubic.earth.place"));
    for n in 0..2 {
        b.note(label(n));
        field(b, n);
    }
    map(b);
    b.heading(tr("horizon.cubic.earth.places"));
    for pair in PLACES.chunks(2) {
        let items = pair
            .iter()
            .map(|&(key, ..)| {
                let n = PLACES.iter().position(|p| p.0 == key).unwrap_or_default();
                button(tr(key), move |s| s.earth.pick(n))
            })
            .collect();
        b.row(items);
    }
    // The world map (one Earth for every world, the place only its spawn) or a local map round the place.
    b.heading(tr("horizon.cubic.earth.map"));
    let map_key = if earth.rest.is_world_map() {
        "horizon.cubic.earth.map.world"
    } else {
        "horizon.cubic.earth.map.local"
    };
    b.row(vec![button(tr(map_key), |s| s.earth.toggle_map())]);
    b.space(4.0);
    let choice = earth.scale_choice();
    let shown = choice
        .ratio()
        .unwrap_or_else(|| tr("horizon.cubic.earth.scale.custom"));
    b.row(vec![button(
        super::labelled("horizon.cubic.earth.scale.heading", shown),
        |s| s.earth.cycle_scale(),
    )]);
    if choice == ScaleChoice::Custom {
        b.note(label(2));
        field(b, 2);
    }
    scale_warning(b, earth);
    b.heading(tr("horizon.cubic.earth.tiles"));
    b.note(label(3));
    field(b, 3);
    b.heading(tr("horizon.cubic.earth.credits.heading"));
    // One line a source: the whole sentence is wider than the page and ran off its edge. What is downloaded
    // first (the consent question names the same), then what ships with the game.
    for key in [
        "horizon.cubic.earth.credits.short",
        "horizon.cubic.earth.credits.built_in",
    ] {
        for line in credit_lines(&tr(key)) {
            b.note(line);
        }
    }
    b.row(vec![button(tr("horizon.cubic.earth.credits.open"), |s| {
        s.earth.credits = true;
        s.earth.focus = None;
        s.scroll = crate::ui::Scroll::default();
    })]);
}

/// The short credits split after each sentence (". "), so each source is its own line.
fn credit_lines(text: &str) -> Vec<String> {
    let mut lines: Vec<String> = text
        .split_inclusive(". ")
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    if lines.is_empty() {
        lines.push(text.to_string());
    }
    lines
}

/// A warning when the whole Earth does not fit this world's height range at this scale.
fn scale_warning(b: &mut Builder, earth: &Draft) {
    let Some(scale) = earth
        .scale
        .trim()
        .replace(',', ".")
        .parse::<f64>()
        .ok()
        .filter(|n| *n > 0.0 && n.is_finite())
    else {
        return;
    };
    let vertical = VerticalMap::new(earth.rest.sea_level_y, scale)
        .with_exaggeration(earth.rest.vertical_exaggeration);
    if !vertical.fits(MIN_Y, MAX_Y) {
        for line in wrap(
            &sentence(
                "horizon.cubic.earth.scale.too_tall",
                &[MIN_Y.to_string(), MAX_Y.to_string()],
            ),
            LINE,
        ) {
            b.text(Kind::Warning, line);
        }
    }
}

/// The credits view: the data source and the attribution it requires.
fn credits_page(b: &mut Builder) {
    b.row(vec![button(tr("horizon.cubic.earth.credits.back"), |s| {
        s.earth.credits = false;
        s.scroll = crate::ui::Scroll::default();
    })]);
    b.heading(tr("horizon.cubic.earth.credits.source"));
    for line in wrap(&tr("horizon.cubic.earth.credits.about"), LINE) {
        b.note(line);
    }
    b.heading(tr("horizon.cubic.earth.credits.required"));
    for entry in ATTRIBUTION.split("\n* ") {
        let entry = entry.trim_start_matches("* ");
        let lines = wrap(entry, LINE - 2);
        for (i, line) in lines.iter().enumerate() {
            b.note(format!("{}{line}", if i == 0 { "* " } else { "  " }));
        }
    }
    b.heading(tr("horizon.cubic.earth.credits.land_source"));
    for line in wrap(&tr("horizon.cubic.earth.credits.land_about"), LINE) {
        b.note(line);
    }
    b.heading(tr("horizon.cubic.earth.credits.land_required"));
    for line in wrap(LAND_ATTRIBUTION.trim(), LINE) {
        b.note(line);
    }
    for line in wrap(&tr("horizon.cubic.earth.credits.land_licence"), LINE) {
        b.note(line);
    }
    b.heading(tr("horizon.cubic.earth.credits.water_source"));
    for key in [
        "horizon.cubic.earth.credits.water_about",
        "horizon.cubic.earth.credits.water_cite",
    ] {
        for line in wrap(&tr(key), LINE) {
            b.note(line);
        }
    }
    for line in wrap(WATER_ATTRIBUTION.trim(), LINE) {
        b.note(line);
    }
    b.heading(tr("horizon.cubic.earth.credits.climate_source"));
    for key in [
        "horizon.cubic.earth.credits.climate_about",
        "horizon.cubic.earth.credits.climate_cite",
    ] {
        for line in wrap(&tr(key), LINE) {
            b.note(line);
        }
    }
    b.heading(tr("horizon.cubic.earth.credits.ore_source"));
    for key in [
        "horizon.cubic.earth.credits.ore_about",
        "horizon.cubic.earth.credits.ore_cite",
    ] {
        for line in wrap(&tr(key), LINE) {
            b.note(line);
        }
    }
    b.space(4.0);
    for line in wrap(&tr("horizon.cubic.earth.credits.idea"), LINE) {
        b.note(line);
    }
}

#[cfg(test)]
pub(super) fn attribution() -> &'static str {
    ATTRIBUTION
}

#[cfg(test)]
pub(super) fn land_attribution() -> &'static str {
    LAND_ATTRIBUTION
}

#[cfg(test)]
pub(super) fn water_attribution() -> &'static str {
    WATER_ATTRIBUTION
}

#[cfg(test)]
impl Draft {
    /// A page over `approved` and an offered address, for tests.
    pub(super) fn with(default_url: Option<&str>, approved: Approved) -> Self {
        Self::with_land(default_url, None, approved)
    }
    /// [`Draft::with`] for a game that offers land cover at `land_address`.
    pub(super) fn with_land(
        default_url: Option<&str>,
        land_address: Option<&str>,
        approved: Approved,
    ) -> Self {
        Self::start(Context {
            default_url: default_url.map(str::to_owned),
            land_address: land_address.map(str::to_owned),
            climate_address: None,
            approved,
        })
    }
    pub(super) fn url(&self) -> &str {
        &self.url
    }
    pub(super) fn credits_open(&self) -> bool {
        self.credits
    }
}

#[cfg(test)]
mod credit_line_tests {
    use super::credit_lines;

    #[test]
    fn the_short_credits_are_a_line_a_source() {
        let lines = credit_lines(
            "Elevation: Terrain Tiles (Mapzen). Land cover: ESA WorldCover. Climate: CHELSA.",
        );
        assert_eq!(
            lines,
            [
                "Elevation: Terrain Tiles (Mapzen).",
                "Land cover: ESA WorldCover.",
                "Climate: CHELSA."
            ]
        );
        assert_eq!(credit_lines("One line"), ["One line"]);
    }
}
