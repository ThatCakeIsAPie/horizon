//! Pregeneration of a cubic level (Custom Cubic, Earth, Flat): `/pregen` in
//! such a world, and "Pregenerate spawn" when a world is created.
//!
//! Vanilla's `/pregen` (`pregen`) sweeps chunk columns through the level's
//! streaming. A cubic level has no fixed columns: its terrain lies at every
//! height, so this sweeps cubes where the terrain is, in three phases:
//!
//! 1. Earth: the map tiles the area reads (elevation, land cover, climate),
//!    fetched up front ([`fetch_earth`]); this is often the real wait.
//! 2. Terrain: for each cube column of the area its band ([`band`]), from the
//!    generator's proven-air ceiling (the top of the ground plus the reach of
//!    trees, structures and meteors) down to [`DEFAULT_DEPTH`] blocks under
//!    the lowest ground. Each cube of the band is made by the level
//!    (`CubicLevel::make_cube`: generated, its eight populations run, saved),
//!    except those the generator proves air or rock with everything around
//!    them ([`skips`]): nothing a population places can reach them. The area
//!    goes strip by strip, each flushed to disk before the next, so memory
//!    stays bounded.
//! 3. Far view: the far terrain's nodes over the area at every level, built
//!    by the level's far sampler from the cubes just saved and stored in the
//!    far disk cache (`lod::cube_cache`), so the area opens sharp at once.
//!    For "Pregenerate spawn" the nodes are those the far view plans from the
//!    spawn with the player's LOD Distance and detail ([`Far::View`]).
//!
//! Progress ([`Progress`]) is shared: `/pregen status`, the pause menu row
//! and the loading screen's line read it. A background job runs its threads
//! at the idle priority so the player can play meanwhile.
use crate::cubic::CubicLevel;
use crate::cubic_gen::CubicKind;
use crate::cubic_lod::CubicLodSampler;
use crate::lod::cube::{
    CubeKey, CubeSampler, FarView, LoadedBox, NODE_BUDGET, NodeClass, plan_classified,
};
use crate::pregen::Shape;
use horizon_core::position::SectionPos;
use horizon_world::cubic::custom::{BoxClass, CustomCubicGenerator, NO_TOP};
use horizon_world::cubic::{MAX_CUBE_Y, MIN_CUBE_Y};
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// How far under the lowest ground of a column its band reaches, in blocks.
pub const DEFAULT_DEPTH: i32 = 64;
/// The tallest a populated feature (a tree, a structure's top, a meteor's
/// rim) reaches above the ground it stands on (`earth::far_trees::MAX_TREE_UP`).
/// A population only writes inside its 2 x 2 x 2 cubes, so it never
/// reaches more than 31 blocks above its cube either.
pub const FEATURE_UP: i32 = 32;
/// The most cubes the ceiling is looked for above [`FEATURE_UP`]'s.
const CEILING_WALK: i32 = 32;
/// Cube rows (along Z) of a strip: flushed to disk before the next.
const STRIP_ROWS: i32 = 4;
/// The longest the far build waits for the writer between two levels.
const SETTLE: Duration = Duration::from_secs(120);

/// Whether a level of world type `kind` (`None`: not cubic) is pregenerated
/// by this cube sweep. A Hybrid world's terrain is vanilla's band of
/// columns, so it and vanilla levels keep vanilla's `/pregen` (`pregen`).
pub fn applies(kind: Option<CubicKind>) -> bool {
    matches!(
        kind,
        Some(CubicKind::Custom | CubicKind::Earth | CubicKind::Flat)
    )
}

/// The square or circle a job covers, in blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Area {
    pub center: (i32, i32),
    pub radius: i32,
    pub shape: Shape,
}

impl Area {
    /// The cube columns of the area (those whose middle is inside), row by
    /// row along Z.
    pub fn columns(&self) -> Vec<(i32, i32)> {
        let r = self.radius.max(0);
        let (cx, cz) = self.center;
        let (x0, x1) = ((cx - r) >> 4, (cx + r) >> 4);
        let (z0, z1) = ((cz - r) >> 4, (cz + r) >> 4);
        let mut out = Vec::new();
        for z in z0..=z1 {
            for x in x0..=x1 {
                if self.shape == Shape::Circle {
                    let (dx, dz) = (
                        i64::from(x * 16 + 8 - cx),
                        i64::from(z * 16 + 8 - cz),
                    );
                    if dx * dx + dz * dz > i64::from(r) * i64::from(r) + 128 {
                        continue;
                    }
                }
                out.push((x, z));
            }
        }
        out
    }

    /// Blocks `[min, max]` (inclusive) in X and Z.
    fn bounds(&self) -> ([i32; 2], [i32; 2]) {
        let r = self.radius.max(0);
        let (cx, cz) = self.center;
        ([(cx - r) & !15, (cz - r) & !15], [((cx + r) | 15), ((cz + r) | 15)])
    }
}

/// The cubes `bottom..=top` (cube Ys) of a column to make, from the lowest
/// and highest ground of the column and its eight neighbours (`ground`,
/// block Ys, [`NO_TOP`] for none), `depth`, and `air(cy)`: whether the
/// generator proves the cubes `cy` and `cy + 1` air over the column and
/// around it (no ground there for a population to build on). `None` for a
/// column with no ground at all.
///
/// The top is the first cube at least [`FEATURE_UP`] blocks over the highest
/// ground (and the cube over the ground's own) under which nothing is
/// proven air: a population writes inside its own cube and the ones over it,
/// so every block a feature of the band's populations places is in the band.
pub fn band(
    ground: (i32, i32),
    depth: i32,
    air: impl Fn(i32) -> bool,
) -> Option<(i32, i32)> {
    let (low, high) = ground;
    if high <= NO_TOP / 2 || low <= NO_TOP / 2 {
        return None;
    }
    let ground_cube = high.div_euclid(16);
    let mut top = (high + FEATURE_UP).div_euclid(16).max(ground_cube + 1);
    let limit = top + CEILING_WALK;
    while top < limit && top < MAX_CUBE_Y && !air(top + 1) {
        top += 1;
    }
    let bottom = (low - depth.max(0)).div_euclid(16);
    let (bottom, top) = (bottom.clamp(MIN_CUBE_Y, MAX_CUBE_Y), top.clamp(MIN_CUBE_Y, MAX_CUBE_Y));
    (bottom <= top).then_some((bottom, top))
}

/// Whether cube `pos` needs no making: the generator proves it and every
/// cube around it (the eight populations that touch it read and write
/// those) all air or all rock, by `class` of a block box.
pub fn skips(pos: SectionPos, class: impl Fn([i32; 3], [i32; 3]) -> BoxClass) -> bool {
    let min = [pos.x * 16 - 16, pos.y * 16 - 16, pos.z * 16 - 16];
    let max = [pos.x * 16 + 31, pos.y * 16 + 31, pos.z * 16 + 31];
    matches!(class(min, max), BoxClass::Air | BoxClass::Solid)
}

/// The lowest and highest ground of cube column (`x`, `z`) and its eight
/// neighbours: `(own lowest, highest around)`.
fn ground_of(generator: &CustomCubicGenerator, x: i32, z: i32) -> (i32, i32) {
    let mut low = i32::MAX;
    let mut high = NO_TOP;
    for dz in -1..=1 {
        for dx in -1..=1 {
            let tops = generator.chunk_tops(x + dx, z + dz);
            for &t in tops.iter() {
                if t <= NO_TOP / 2 {
                    continue;
                }
                high = high.max(t);
                if dx == 0 && dz == 0 {
                    low = low.min(t);
                }
            }
        }
    }
    if low == i32::MAX {
        low = high;
    }
    (low, high)
}

/// A phase of a job.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Phase {
    Tiles = 0,
    Terrain = 1,
    Far = 2,
    Done = 3,
}

impl Phase {
    fn of(n: u8) -> Self {
        match n {
            0 => Phase::Tiles,
            1 => Phase::Terrain,
            2 => Phase::Far,
            _ => Phase::Done,
        }
    }
}

/// Each phase's share of the bar: tiles, terrain, far view.
const WEIGHTS: [f64; 3] = [0.15, 0.6, 0.25];

/// A job's progress, shared with whoever shows it.
#[derive(Debug)]
pub struct Progress {
    phase: AtomicU8,
    done: [AtomicU64; 3],
    total: [AtomicU64; 3],
    /// Whether the phase is part of the job (no tiles outside Earth).
    has: [AtomicBool; 3],
    /// Far phase: which of how many levels.
    far_level: AtomicU64,
    far_levels: AtomicU64,
    /// Terrain phase: cubes made and cubes skipped (proven).
    pub made: AtomicU64,
    pub skipped: AtomicU64,
    /// The highest fraction reported, in millionths: the bar never goes back.
    shown: AtomicU64,
    started: Instant,
    /// Time spent in each phase (set when it ends), in milliseconds.
    took: [AtomicU64; 3],
    /// Time spent paused.
    paused_ms: AtomicU64,
}

impl Progress {
    pub fn new(earth: bool) -> Self {
        let p = Self {
            phase: AtomicU8::new(if earth { 0 } else { 1 }),
            done: Default::default(),
            total: Default::default(),
            has: Default::default(),
            far_level: AtomicU64::new(0),
            far_levels: AtomicU64::new(0),
            made: AtomicU64::new(0),
            skipped: AtomicU64::new(0),
            shown: AtomicU64::new(0),
            started: Instant::now(),
            took: Default::default(),
            paused_ms: AtomicU64::new(0),
        };
        p.has[0].store(earth, Relaxed);
        p.has[1].store(true, Relaxed);
        p.has[2].store(true, Relaxed);
        p
    }

    pub fn phase(&self) -> Phase {
        Phase::of(self.phase.load(Relaxed))
    }

    fn enter(&self, phase: Phase) {
        let was = self.phase();
        if (was as u8) < 3 && phase > was {
            let ms = self.started.elapsed().as_millis() as u64;
            let before: u64 = (0..was as usize).map(|i| self.took[i].load(Relaxed)).sum();
            self.took[was as usize].store(ms.saturating_sub(before), Relaxed);
        }
        self.phase.fetch_max(phase as u8, Relaxed);
    }

    /// Sets phase `phase`'s total (once, before its work starts).
    fn plan(&self, phase: Phase, total: u64) {
        self.total[phase as usize].store(total, Relaxed);
    }

    /// Adds to phase `phase`'s total (work found along the way).
    fn add_total(&self, phase: Phase, more: u64) {
        self.total[phase as usize].fetch_add(more, Relaxed);
    }

    fn tick(&self, phase: Phase, n: u64) {
        self.done[phase as usize].fetch_add(n, Relaxed);
    }

    /// Done and total of `phase`.
    pub fn counts(&self, phase: Phase) -> (u64, u64) {
        let i = (phase as usize).min(2);
        let total = self.total[i].load(Relaxed);
        (self.done[i].load(Relaxed).min(total), total)
    }

    /// How far along the whole job is, 0 to 1; never less than before.
    pub fn fraction(&self) -> f64 {
        let phase = self.phase() as usize;
        let mut sum = 0.0;
        let mut got = 0.0;
        for i in 0..3 {
            if !self.has[i].load(Relaxed) {
                continue;
            }
            sum += WEIGHTS[i];
            let f = if i < phase {
                1.0
            } else if i == phase {
                let (d, t) = self.counts(Phase::of(i as u8));
                if t == 0 { 0.0 } else { d as f64 / t as f64 }
            } else {
                0.0
            };
            got += WEIGHTS[i] * f;
        }
        let now = if phase >= 3 {
            1.0
        } else if sum > 0.0 {
            (got / sum).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let millionths = (now * 1e6) as u64;
        let shown = self.shown.fetch_max(millionths, Relaxed).max(millionths);
        shown as f64 / 1e6
    }

    /// The one live line under a bar: "Building terrain 1,240 / 3,000".
    pub fn line(&self) -> String {
        match self.phase() {
            Phase::Tiles => {
                let (d, t) = self.counts(Phase::Tiles);
                format!("Fetching map tiles {} / {}", grouped(d), grouped(t))
            }
            Phase::Terrain => {
                let (d, t) = self.counts(Phase::Terrain);
                format!("Building terrain {} / {}", grouped(d), grouped(t))
            }
            // Its levels are known once the far view's plan is made.
            Phase::Far if self.far_levels.load(Relaxed) == 0 => "Planning far view".into(),
            Phase::Far => format!(
                "Far view level {} of {}",
                self.far_level.load(Relaxed),
                self.far_levels.load(Relaxed)
            ),
            Phase::Done => "Done".into(),
        }
    }

    /// Cubes per second over the terrain phase so far.
    pub fn cube_rate(&self) -> f64 {
        let (d, _) = self.counts(Phase::Terrain);
        let ms = match self.phase() {
            Phase::Tiles => 0,
            Phase::Terrain => {
                let before = self.took[0].load(Relaxed);
                (self.started.elapsed().as_millis() as u64)
                    .saturating_sub(before + self.paused_ms.load(Relaxed))
            }
            _ => self.took[1].load(Relaxed),
        };
        if ms == 0 { 0.0 } else { d as f64 * 1000.0 / ms as f64 }
    }

    /// Seconds the job has run, pauses left out.
    pub fn running(&self) -> f64 {
        let total = self.started.elapsed().as_millis() as u64;
        total.saturating_sub(self.paused_ms.load(Relaxed)) as f64 / 1000.0
    }

    /// A guess of the seconds left, from the rate so far (`None` before
    /// there is one).
    pub fn eta(&self) -> Option<f64> {
        let f = self.fraction();
        let t = self.running();
        (f > 0.01 && f < 1.0).then(|| t * (1.0 - f) / f)
    }

    /// Milliseconds each phase took (0 for one not run or not over).
    pub fn took_ms(&self) -> [u64; 3] {
        std::array::from_fn(|i| self.took[i].load(Relaxed))
    }
}

/// `1,234,567`.
pub fn grouped(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Which far nodes a job builds.
#[derive(Clone, Copy, Debug)]
pub enum Far {
    /// None.
    Off,
    /// Every level over the area, from the saved cubes up.
    Area,
    /// Those the far view plans from `camera` out to `distance` blocks with
    /// `view`'s detail (the player's LOD Distance and Far Detail), outside
    /// the near cubes `loaded` holds round the camera.
    View {
        camera: [f64; 3],
        distance: f64,
        view: FarView,
        loaded: LoadedBox,
        /// The player's far terrain runs on the GPU (`gpuFarTerrain`): a
        /// Custom world's GPU nodes are made in the frame and never stored,
        /// so only the nodes the CPU makes beside them are built.
        gpu: bool,
    },
}

/// What a job does.
#[derive(Clone, Copy, Debug)]
pub struct Request {
    pub area: Area,
    pub depth: i32,
    pub far: Far,
    /// Runs behind the game (the idle priority, a core left free) rather
    /// than while the player waits.
    pub background: bool,
}

#[derive(Debug, Default)]
struct Control {
    pause: AtomicBool,
    cancel: AtomicBool,
}

impl Control {
    /// Waits while paused; false once cancelled.
    fn go(&self, progress: &Progress) -> bool {
        while self.pause.load(Relaxed) && !self.cancel.load(Relaxed) {
            std::thread::sleep(Duration::from_millis(100));
            progress.paused_ms.fetch_add(100, Relaxed);
        }
        !self.cancel.load(Relaxed)
    }
}

/// The progress of the background job running in this process, for the
/// pause menu's row (the job runs on the integrated server's side).
static RUNNING: Mutex<Option<std::sync::Weak<Progress>>> = Mutex::new(None);

/// The running background job's progress, if one runs.
pub fn running() -> Option<Arc<Progress>> {
    let p = RUNNING.lock().ok()?.as_ref()?.upgrade()?;
    (p.phase() != Phase::Done).then_some(p)
}

/// What a finished job did.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub tiles: u64,
    pub tiles_failed: u64,
    pub columns: u64,
    pub made: u64,
    pub skipped: u64,
    pub far_nodes: u64,
    pub far_failed: u64,
    pub far_levels: Vec<u8>,
    pub cancelled: bool,
    pub seconds: f64,
    pub took_ms: [u64; 3],
}

/// A running job.
pub struct Job {
    pub progress: Arc<Progress>,
    pub request: Request,
    control: Arc<Control>,
    thread: Option<std::thread::JoinHandle<Report>>,
    report: Option<Report>,
}

impl Job {
    /// Starts `request` on `level` on its own thread; `sampler` is the
    /// level's far sampler (`CubicLevel::lod_sampler`).
    pub fn start(level: Arc<CubicLevel>, sampler: CubicLodSampler, request: Request) -> Self {
        let earth = level.kind() == CubicKind::Earth;
        let progress = Arc::new(Progress::new(earth));
        let control = Arc::new(Control::default());
        if request.background
            && let Ok(mut running) = RUNNING.lock()
        {
            *running = Some(Arc::downgrade(&progress));
        }
        let (p, c) = (progress.clone(), control.clone());
        let thread = std::thread::Builder::new()
            .name("Cubic pregen".into())
            .spawn(move || run(&level, sampler, request, &p, &c))
            .ok();
        Self {
            progress,
            request,
            control,
            thread,
            report: None,
        }
    }

    pub fn pause(&self, on: bool) {
        self.control.pause.store(on, Relaxed);
    }

    pub fn is_paused(&self) -> bool {
        self.control.pause.load(Relaxed)
    }

    /// Stops it soon; what is done stays saved.
    pub fn cancel(&self) {
        self.control.cancel.store(true, Relaxed);
        self.control.pause.store(false, Relaxed);
    }

    pub fn is_finished(&self) -> bool {
        self.report.is_some() || self.thread.as_ref().is_none_or(|t| t.is_finished())
    }

    /// Its report, waiting for it to end.
    pub fn join(&mut self) -> Report {
        if let Some(t) = self.thread.take() {
            self.report = Some(t.join().unwrap_or_default());
        }
        self.report.clone().unwrap_or_default()
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        self.cancel();
        self.join();
    }
}

fn threads(background: bool) -> usize {
    let n = horizon_threads::available_parallelism().map_or(4, |n| n.get());
    if background {
        (n / 2).max(1)
    } else {
        n.saturating_sub(1).max(1)
    }
}

fn run(
    level: &Arc<CubicLevel>,
    sampler: CubicLodSampler,
    request: Request,
    progress: &Progress,
    control: &Control,
) -> Report {
    if request.background {
        horizon_threads::idle_current();
    }
    let mut report = Report::default();
    let generator = level.generation().generator.clone();
    // 1. Earth's tiles.
    if let Some(earth) = generator.earth_generator() {
        let far_chunks = match request.far {
            Far::Off => 0,
            Far::Area => request.area.radius / 16,
            Far::View { distance, .. } => (distance / 16.0).min(f64::from(i32::MAX)) as i32,
        };
        let (got, failed) = fetch_earth(earth, request.area, far_chunks, progress, control);
        report.tiles = got;
        report.tiles_failed = failed;
    }
    progress.enter(Phase::Terrain);
    // 2. Terrain.
    if control.go(progress) {
        terrain(level, &generator, &request, progress, control, &mut report);
    }
    level.flush();
    progress.enter(Phase::Far);
    // 3. Far view.
    if control.go(progress) && !matches!(request.far, Far::Off) {
        far(level, &generator, sampler, &request, progress, control, &mut report);
    } else {
        drop(sampler);
    }
    report.cancelled = control.cancel.load(Relaxed);
    progress.enter(Phase::Done);
    report.made = progress.made.load(Relaxed);
    report.skipped = progress.skipped.load(Relaxed);
    report.seconds = progress.running();
    report.took_ms = progress.took_ms();
    report
}

/// Fetches the Earth tiles the job reads: the elevation tiles of the area
/// (and of the far view's levels out to `far_chunks`), the coarse set when
/// the far view reaches it, the land cover and climate pieces. Returns how
/// many were fetched and how many failed.
fn fetch_earth(
    earth: &horizon_world::cubic::earth::EarthGenerator,
    area: Area,
    far_chunks: i32,
    progress: &Progress,
    control: &Control,
) -> (u64, u64) {
    use crate::earth_prefetch::{Target, coarse_plan, land_plan, plan};
    let target = Target {
        centres: vec![(area.center.0 >> 4, area.center.1 >> 4)],
        near_chunks: area.radius / 16 + 1,
        far_chunks,
    };
    let (mut got, mut failed) = (0, 0);
    let mut tiles = coarse_plan(earth, &target);
    tiles.extend(plan(earth, &target));
    let land = land_plan(earth, &target);
    let climate = if crate::earth_prefetch::wants_coarse(earth, &target) {
        earth.coarse_climate_needs()
    } else {
        Vec::new()
    };
    progress.plan(Phase::Tiles, (tiles.len() + land.len() + climate.len()) as u64);
    for id in tiles {
        if !control.go(progress) || earth.is_cancelled() {
            return (got, failed);
        }
        let mut ok = false;
        for attempt in 0..3 {
            match earth.field().store().load(id) {
                Ok(_) => {
                    ok = true;
                    break;
                }
                Err(_) if attempt < 2 => std::thread::sleep(Duration::from_millis(200 << attempt)),
                Err(_) => {}
            }
        }
        if ok { got += 1 } else { failed += 1 }
        progress.tick(Phase::Tiles, 1);
    }
    if let Some(source) = earth.climate_source() {
        for fetch in climate {
            if !control.go(progress) {
                return (got, failed);
            }
            if source.satisfy(&fetch).is_ok() { got += 1 } else { failed += 1 }
            progress.tick(Phase::Tiles, 1);
        }
    }
    if let Some(source) = earth.land_source() {
        // An index first, then its tiles: rounds until one finds nothing.
        let mut todo = land;
        for _round in 0..6 {
            if todo.is_empty() {
                break;
            }
            for fetch in std::mem::take(&mut todo) {
                if !control.go(progress) {
                    return (got, failed);
                }
                if source.satisfy(&fetch).is_ok() { got += 1 } else { failed += 1 }
                progress.tick(Phase::Tiles, 1);
            }
            todo = land_plan(earth, &target);
            progress.add_total(Phase::Tiles, todo.len() as u64);
        }
    }
    // What the generator asked for meanwhile (the climate of the area).
    if let Some(source) = earth.climate_source() {
        let asked = earth.take_climate_requests();
        progress.add_total(Phase::Tiles, asked.len() as u64);
        for fetch in asked {
            if source.satisfy(&fetch).is_ok() { got += 1 } else { failed += 1 }
            progress.tick(Phase::Tiles, 1);
        }
    }
    (got, failed)
}

/// The bands of the area's columns: `(x, z, bottom, top)`.
fn plan_bands(
    generator: &CustomCubicGenerator,
    columns: &[(i32, i32)],
    depth: i32,
    workers: usize,
    control: &Control,
    progress: &Progress,
) -> Vec<(i32, i32, i32, i32)> {
    let next = AtomicUsize::new(0);
    let out = Mutex::new(Vec::with_capacity(columns.len()));
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                let mut mine = Vec::new();
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    if i >= columns.len() || !control.go(progress) {
                        break;
                    }
                    let (x, z) = columns[i];
                    let ground = ground_of(generator, x, z);
                    let air = |cy: i32| {
                        generator.classify_box(
                            [x * 16 - 16, cy * 16, z * 16 - 16],
                            [x * 16 + 31, cy * 16 + 31, z * 16 + 31],
                        ) == BoxClass::Air
                    };
                    if let Some((b, t)) = band(ground, depth, air) {
                        mine.push((x, z, b, t));
                    }
                }
                out.lock().unwrap().extend(mine);
            });
        }
    });
    let mut bands = out.into_inner().unwrap();
    bands.sort_by_key(|&(x, z, _, _)| (z, x));
    bands
}

fn terrain(
    level: &Arc<CubicLevel>,
    generator: &Arc<CustomCubicGenerator>,
    request: &Request,
    progress: &Progress,
    control: &Control,
    report: &mut Report,
) {
    let workers = threads(request.background);
    let columns = request.area.columns();
    let bands = plan_bands(generator, &columns, request.depth, workers, control, progress);
    report.columns = bands.len() as u64;
    let total: u64 = bands.iter().map(|&(_, _, b, t)| (t - b + 1) as u64).sum();
    progress.plan(Phase::Terrain, total);
    let Some(&(_, z_first, _, _)) = bands.first() else {
        return;
    };
    let mut start = 0;
    let mut strip_z = z_first;
    while start < bands.len() {
        if !control.go(progress) {
            return;
        }
        let end = bands[start..]
            .iter()
            .position(|&(_, z, _, _)| z >= strip_z + STRIP_ROWS)
            .map_or(bands.len(), |i| start + i);
        let strip = &bands[start..end];
        // Every cube of the strip, lowest first in each column.
        let cubes: Vec<SectionPos> = strip
            .iter()
            .flat_map(|&(x, z, b, t)| (b..=t).map(move |y| SectionPos::new(x, y, z)))
            .collect();
        let next = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..workers {
                s.spawn(|| {
                    if request.background {
                        horizon_threads::idle_current();
                    }
                    loop {
                        let i = next.fetch_add(1, Relaxed);
                        if i >= cubes.len() || !control.go(progress) {
                            break;
                        }
                        let pos = cubes[i];
                        if skips(pos, |min, max| generator.classify_box(min, max)) {
                            progress.skipped.fetch_add(1, Relaxed);
                        } else {
                            drop(level.make_cube(pos));
                            progress.made.fetch_add(1, Relaxed);
                        }
                        progress.tick(Phase::Terrain, 1);
                    }
                });
            }
        });
        level.flush();
        start = end;
        strip_z = bands.get(start).map_or(strip_z, |b| b.1);
    }
}

/// Whether node `key` meets the box of blocks `min..=max`.
fn meets(key: CubeKey, min: [i32; 3], max: [i32; 3]) -> bool {
    let size = i64::from(key.size());
    let o = [key.x, key.y, key.z].map(|c| i64::from(c) * size);
    (0..3).all(|i| o[i] <= i64::from(max[i]) && o[i] + size > i64::from(min[i]))
}

fn class_of(generator: &CustomCubicGenerator, key: CubeKey) -> NodeClass {
    let c = generator.classify_node(
        u32::from(key.level),
        key.x,
        key.y,
        key.z,
        f64::from(1u32 << key.level.min(24)),
    );
    match c.class {
        BoxClass::Air => NodeClass::Air,
        BoxClass::Solid => NodeClass::Rock,
        BoxClass::Mixed => NodeClass::Mixed,
    }
}

/// The far nodes to build, by level: `wanted` and, under each that meets
/// the saved box `min..=max` and may hold the surface, its children down to
/// level 1, so each such node is built from its stored children (the saved
/// cubes, trees and all) rather than sampled.
pub fn far_keys(
    wanted: impl IntoIterator<Item = CubeKey>,
    min: [i32; 3],
    max: [i32; 3],
    class: &dyn Fn(CubeKey) -> NodeClass,
) -> Vec<BTreeSet<CubeKey>> {
    let mut levels: Vec<BTreeSet<CubeKey>> =
        vec![BTreeSet::new(); usize::from(crate::lod::cube::MAX_CUBE_LEVEL) + 1];
    let mut stack: Vec<CubeKey> = wanted.into_iter().collect();
    while let Some(key) = stack.pop() {
        if levels[usize::from(key.level)].contains(&key) {
            continue;
        }
        let c = class(key);
        // Proven air: the far view draws nothing there.
        if c == NodeClass::Air {
            continue;
        }
        levels[usize::from(key.level)].insert(key);
        if key.level >= 2 && meets(key, min, max) && c == NodeClass::Mixed {
            stack.extend(key.children());
        }
    }
    levels
}

fn far(
    level: &Arc<CubicLevel>,
    generator: &Arc<CustomCubicGenerator>,
    sampler: CubicLodSampler,
    request: &Request,
    progress: &Progress,
    control: &Control,
    report: &mut Report,
) {
    let earth = level.kind() == CubicKind::Earth;
    let mut sampler = sampler.for_pregen();
    // The saved cubes' box: the area, the lowest band's bottom to the
    // highest band's top (worked out again from the ground: cheap).
    let (lo, hi) = request.area.bounds();
    let columns = request.area.columns();
    let (mut y0, mut y1) = (i32::MAX, i32::MIN);
    for &(x, z) in columns.iter().step_by((columns.len() / 256).max(1)) {
        let (low, high) = ground_of(generator, x, z);
        if high > NO_TOP / 2 {
            y0 = y0.min(low - request.depth);
            y1 = y1.max(high + FEATURE_UP + 16);
        }
    }
    if y0 > y1 {
        (y0, y1) = (0, 0);
    }
    let (min, max) = ([lo[0], y0, lo[1]], [hi[0], y1, hi[1]]);
    let class = |key: CubeKey| class_of(generator, key);
    let wanted: Vec<CubeKey> = match request.far {
        Far::Off => Vec::new(),
        Far::Area => {
            // The level whose nodes span the area, then each level up to the
            // cache's top over them (the parents built from their children,
            // the others sampled).
            let width = (max[0] - min[0]).max(max[2] - min[2]).max(16);
            let top = (1..=crate::lod::cube_cache::MAX_CACHED_LEVEL)
                .find(|&l| (16i64 << l) >= i64::from(width))
                .unwrap_or(crate::lod::cube_cache::MAX_CACHED_LEVEL);
            let mut keys = Vec::new();
            let at = |l: u8, v: i32| v.div_euclid(16 << l);
            for x in at(top, min[0])..=at(top, max[0]) {
                for y in at(top, min[1])..=at(top, max[1]) {
                    for z in at(top, min[2])..=at(top, max[2]) {
                        keys.push(CubeKey::new(top, x, y, z));
                    }
                }
            }
            // Up the tree: a parent needs all eight children stored.
            let mut up: Vec<CubeKey> = keys.clone();
            for _ in top..crate::lod::cube_cache::MAX_CACHED_LEVEL {
                let parents: BTreeSet<CubeKey> = up.iter().map(|k| k.parent()).collect();
                for p in &parents {
                    keys.extend(p.children());
                    keys.push(*p);
                }
                up = parents.into_iter().collect();
            }
            keys
        }
        Far::View {
            camera,
            distance,
            view,
            loaded,
            gpu,
        } => {
            let center = SectionPos::new(
                (camera[0] / 16.0).floor() as i32,
                (camera[1] / 16.0).floor() as i32,
                (camera[2] / 16.0).floor() as i32,
            );
            let is_loaded = |c: SectionPos| {
                (c.x - center.x).abs() <= loaded.horizontal
                    && (c.z - center.z).abs() <= loaded.horizontal
                    && (c.y - center.y).abs() <= loaded.vertical
            };
            let plan = plan_classified(
                camera,
                distance,
                &view.rule(NODE_BUDGET),
                loaded,
                &is_loaded,
                &[],
                &class,
            );
            // The plan's nodes all lie outside the near cubes. With the far
            // terrain on the GPU, a Custom world's levels 2 and up are the
            // GPU's (made in well under a millisecond, never stored): only
            // the nodes the CPU makes beside them (levels 0 and 1, those a
            // structure touches) are built. Earth's are all the CPU's.
            plan.leaves
                .into_iter()
                .filter(|&k| earth || !gpu || sampler.cpu_makes_beside_gpu(k))
                .collect()
        }
    };
    let levels = far_keys(wanted, min, max, &class);
    let used: Vec<u8> = (0..levels.len() as u8)
        .filter(|&l| !levels[usize::from(l)].is_empty())
        .collect();
    let total: u64 = levels.iter().map(|s| s.len() as u64).sum();
    progress.plan(Phase::Far, total);
    progress.far_levels.store(used.len() as u64, Relaxed);
    report.far_levels = used.clone();
    let workers = threads(request.background);
    let mut forks: Vec<CubicLodSampler> = (1..workers).filter_map(|_| sampler.fork_sampler()).collect();
    let built = AtomicU64::new(0);
    let failed = AtomicU64::new(0);
    for (i, &l) in used.iter().enumerate() {
        progress.far_level.store(i as u64 + 1, Relaxed);
        let keys: Vec<CubeKey> = levels[usize::from(l)].iter().copied().collect();
        let next = AtomicUsize::new(0);
        let work = |s: &mut CubicLodSampler| {
            if request.background {
                horizon_threads::idle_current();
            }
            loop {
                let i = next.fetch_add(1, Relaxed);
                if i >= keys.len() || !control.go(progress) {
                    break;
                }
                let key = keys[i];
                let mut got = s.node(key).is_some();
                if !got && earth {
                    // Its tiles were missing: fetched now (blocking), and again.
                    if let Some(e) = generator.earth_generator() {
                        let _ = e.classify_node_blocking(u32::from(key.level), key.x, key.y, key.z);
                    }
                    got = s.node(key).is_some();
                }
                if got {
                    built.fetch_add(1, Relaxed);
                } else if class(key) == NodeClass::Mixed {
                    // (A rock node may have nothing to draw.)
                    failed.fetch_add(1, Relaxed);
                }
                progress.tick(Phase::Far, 1);
            }
        };
        std::thread::scope(|scope| {
            for f in forks.iter_mut() {
                scope.spawn(|| work(f));
            }
            work(&mut sampler);
        });
        if !control.go(progress) {
            break;
        }
        // The next level is built of this one's nodes: wait for the writer
        // to have stored them (it queues them; nothing is dropped).
        if !sampler.settle_writes(SETTLE) {
            log::warn!("Horizon: pregeneration: the far writer is slow at level {l}");
        }
    }
    report.far_nodes = built.load(Relaxed);
    report.far_failed = failed.load(Relaxed);
    // The last samplers gone, their writer stores what is queued.
    drop(forks);
    drop(sampler);
}

#[cfg(test)]
mod tests;
