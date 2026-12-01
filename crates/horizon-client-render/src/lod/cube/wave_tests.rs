//! The far view refines in waves ([`plan_far`] with [`PlanInput::waves`]),
//! keeps a single cut while it does, and hands the ground over to the near
//! sections and back with never a place where neither is drawn.
use super::*;
use crate::lod::swap::Swap;

/// A small deterministic generator for out-of-order completion.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }
    fn chance(&mut self, percent: u64) -> bool {
        self.next() % 100 < percent
    }
}

const CAMERA: [f64; 3] = [8.0, 70.0, 8.0];
const NEAR: f64 = 250.0;
const REACH: f64 = 12_000.0;

/// Air above 256 blocks: pruned, as the 2D pass does.
fn sky(key: CubeKey) -> NodeClass {
    if key.origin()[1] >= 256 {
        NodeClass::Air
    } else {
        NodeClass::Mixed
    }
}

fn nowhere(_: SectionPos) -> bool {
    false
}

/// A stepping plan of `camera` from what is drawn, with or without waves
/// (for the screen `view`; `None`: every direction).
fn plan_of(
    camera: [f64; 3],
    rule: &Rule,
    drawn: &FxHashSet<CubeKey>,
    previous: &[CubeKey],
    wave: bool,
    view: Option<Cone>,
) -> Plan {
    let list: Vec<CubeKey> = drawn.iter().copied().collect();
    let refined = refined_set(&list);
    plan_far(&PlanInput {
        camera,
        max_distance: REACH,
        rule,
        loaded: LoadedBox {
            horizontal: 2,
            vertical: 2,
        },
        is_loaded: &nowhere,
        previous,
        class: &sky,
        surface: None,
        refined: Some(&refined),
        x_centre: 0,
        waves: wave.then_some(Waves { near: NEAR, view }),
    })
}

/// Whether the split that made `leaf` is under the wave rule: its parent
/// is outside the near ring and holds nothing drawn (the planner splits
/// those freely: the near ring leads, built pieces stay).
fn under_wave(leaf: CubeKey, camera: [f64; 3], refined: &FxHashSet<CubeKey>) -> bool {
    let parent = leaf.parent();
    parent.distance(camera) > NEAR && !parent.children().iter().any(|c| refined.contains(c))
}

/// The wave rule on one plan: the plan's wave is the coarsest level a leaf
/// on screen (`view`) outside the near ring not drawn yet has reached (once
/// the screen is done, any leaf's: the wave behind), and no split under the
/// wave rule started a level finer than the one below it.
fn check_wave(plan: &Plan, view: Option<Cone>, camera: [f64; 3], drawn: &FxHashSet<CubeKey>) {
    let list: Vec<CubeKey> = drawn.iter().copied().collect();
    let refined = refined_set(&list);
    let building: Vec<CubeKey> = (plan.leaves.iter().copied())
        .filter(|k| k.distance(camera) > NEAR && !refined.contains(k))
        .collect();
    let on_screen = (building.iter())
        .filter(|&&k| view.is_none_or(|c| c.meets(camera, k)))
        .map(|k| k.level + 1)
        .max();
    let anywhere = building.iter().map(|k| k.level + 1).max();
    let (reached, behind) = match on_screen {
        None if view.is_some() => (anywhere, anywhere.is_some()),
        w => (w, false),
    };
    assert_eq!(plan.wave, reached, "the wave is the coarsest level not reached");
    assert_eq!(plan.wave_behind, behind, "the wave behind comes once the screen is done");
    if let Some(wave) = plan.wave {
        for k in building.iter().filter(|&&k| under_wave(k, camera, &refined)) {
            assert!(
                k.level + 1 >= wave,
                "{k:?} is built at level {} while the view is still at {wave}",
                k.level
            );
        }
    }
}

/// Refines from nothing to the target, a random part of what is built
/// coming in each round: every round keeps the wave rule, the near ring
/// runs ahead of it, and the end is the plan without waves.
#[test]
fn the_far_view_sharpens_level_by_level() {
    let rule = Rule::distance(DETAIL);
    let mut rng = Lcg(0x5eed);
    let mut drawn = FxHashSet::default();
    let mut previous = Vec::new();
    let mut near_ahead = false;
    let mut waves = Vec::new();
    let mut rounds = 0;
    loop {
        let plan = plan_of(CAMERA, &rule, &drawn, &previous, true, None);
        check_wave(&plan, None, CAMERA, &drawn);
        if waves.last() != Some(&plan.wave) {
            waves.push(plan.wave);
        }
        near_ahead |= plan.wave.is_some_and(|w| {
            plan.leaves
                .iter()
                .any(|k| k.distance(CAMERA) <= NEAR && k.level + 1 < w)
        });
        let building: Vec<CubeKey> = (plan.leaves.iter().copied())
            .filter(|k| !drawn.contains(k))
            .collect();
        // Nothing planned last time is dropped before it is built (the camera
        // does not move): a piece in the works stays, or the plan goes past it.
        let now: FxHashSet<CubeKey> = refined_set(&plan.leaves);
        for k in previous.iter().filter(|k| !drawn.contains(*k)) {
            assert!(now.contains(k), "{k:?} was dropped before it was built (round {rounds})");
        }
        if building.is_empty() {
            break;
        }
        // Out of order: about a third of what is being built comes in.
        let mut any = false;
        for k in &building {
            if rng.chance(35) {
                drawn.insert(*k);
                any = true;
            }
        }
        if !any {
            drawn.insert(building[0]);
        }
        previous = plan.leaves;
        rounds += 1;
        assert!(rounds < 2000, "never settles");
    }
    // The waves go down a level at a time, coarsest first, and end.
    let levels: Vec<u8> = waves.iter().flatten().copied().collect();
    assert!(levels.len() >= 3, "{waves:?}");
    assert!(levels.windows(2).all(|w| w[1] < w[0]), "{waves:?}");
    assert_eq!(waves.last(), Some(&None));
    assert!(near_ahead, "the near ring does not wait for the wave");
    // The same plan as without waves, only in a different order.
    let free = plan_of(CAMERA, &rule, &drawn, &previous, false, None);
    let mut a = previous.clone();
    let mut b = free.leaves.clone();
    a.sort();
    b.sort();
    assert_eq!(a, b, "waves change the order, not the end");
}

/// The camera turns to a coarse part of the world: the finer nodes built
/// on the other side stay (none merges for the wave), and only the new
/// coarse area refines until it has caught up. Facing east, only what is
/// on screen (and the near ring) is built, as the queue does: the west
/// behind stays coarse.
#[test]
fn turning_keeps_the_finer_pieces_and_catches_the_coarse_ones_up() {
    let view = |forward: [f64; 3]| FarView {
        forward,
        fov_y: 70f64.to_radians(),
        base_fov_y: 70f64.to_radians(),
        aspect: 16.0 / 9.0,
        height_px: 1080.0,
        target_px: 16.0,
    };
    // Refines until the screen is at its target (`only` the screen built)
    // or, `only` None, until everything is.
    let settle = |rule: &Rule,
                  cone: Cone,
                  only: bool,
                  drawn: &mut FxHashSet<CubeKey>,
                  previous: &mut Vec<CubeKey>| {
        for _ in 0..400 {
            let plan = plan_of(CAMERA, rule, drawn, previous, true, Some(cone));
            check_wave(&plan, Some(cone), CAMERA, drawn);
            let building: Vec<CubeKey> = (plan.leaves.iter().copied())
                .filter(|k| !drawn.contains(k))
                .filter(|&k| !only || k.distance(CAMERA) <= NEAR || cone.meets(CAMERA, k))
                .collect();
            *previous = plan.leaves;
            if building.is_empty() {
                return;
            }
            drawn.extend(building);
        }
        panic!("never settles");
    };
    let (east, west) = (view([1.0, 0.0, 0.0]), view([-1.0, 0.0, 0.0]));
    let rule = east.rule(usize::MAX);
    assert_eq!(rule, west.rule(usize::MAX), "one target in every direction");
    let mut drawn = FxHashSet::default();
    let mut previous = Vec::new();
    settle(&rule, east.cone(), true, &mut drawn, &mut previous);
    let built: Vec<CubeKey> = previous.clone();
    // Turned: the first plan's wave is the coarse west.
    let plan = plan_of(CAMERA, &rule, &drawn, &previous, true, Some(west.cone()));
    check_wave(&plan, Some(west.cone()), CAMERA, &drawn);
    let free = plan_of(CAMERA, &rule, &drawn, &previous, false, None);
    let wave = plan.wave.expect("the west is coarse: a wave");
    assert!(!plan.wave_behind, "the west on screen is coarse");
    // The east got finer than the west is now.
    assert!(
        built.iter().any(|k| k.distance(CAMERA) > NEAR && k.level + 1 < wave),
        "the east is no finer than the west"
    );
    // What the plan without waves keeps of the east, this plan keeps too:
    // the wave never merges a built piece.
    let kept: FxHashSet<CubeKey> = plan.leaves.iter().copied().collect();
    for k in built.iter().filter(|k| free.leaves.contains(k)) {
        assert!(kept.contains(k), "{k:?} built and kept without waves, merged by one");
    }
    // Everything new is coarse: nothing finer than the wave starts.
    let list: Vec<CubeKey> = drawn.iter().copied().collect();
    let refined = refined_set(&list);
    for k in (plan.leaves.iter())
        .filter(|&&k| !drawn.contains(&k) && under_wave(k, CAMERA, &refined))
    {
        assert!(k.level + 1 >= wave, "{k:?} starts before the west caught up to {wave}");
    }
    let mut previous = plan.leaves;
    settle(&rule, west.cone(), false, &mut drawn, &mut previous);
    let end = plan_of(CAMERA, &rule, &drawn, &previous, false, None);
    let (mut a, mut b) = (previous.clone(), end.leaves.clone());
    a.sort();
    b.sort();
    assert_eq!(a, b, "the turned view ends where it would without waves");
}

/// The renderer's side of the swaps, enough to check them: installed nodes,
/// those drawn (shown or fading out), and the fades still running.
#[derive(Default)]
struct Scene {
    installed: FxHashSet<CubeKey>,
    drawn: FxHashSet<CubeKey>,
    /// Shown since this frame.
    shown_at: FxHashMap<CubeKey, usize>,
    fading: FxHashMap<CubeKey, usize>,
}

const FADE_FRAMES: usize = 3;

impl Scene {
    fn apply(&mut self, swap: &mut Swap, frame: usize) {
        let step = swap.step();
        for key in &step.drop {
            self.drawn.remove(key);
            self.fading.remove(key);
            self.installed.remove(key);
            self.shown_at.remove(key);
        }
        for key in &step.fade {
            if self.drawn.contains(key) {
                self.fading.insert(*key, frame);
            } else {
                self.installed.remove(key);
                swap.forget(*key);
            }
        }
        for key in &step.show {
            assert!(self.installed.contains(key));
            self.drawn.insert(*key);
            self.shown_at.insert(*key, 0);
        }
        for key in &step.fade_in {
            assert!(self.installed.contains(key));
            self.drawn.insert(*key);
            self.shown_at.insert(*key, frame);
        }
        let done: Vec<CubeKey> = (self.fading.iter())
            .filter(|&(_, &since)| frame >= since + FADE_FRAMES)
            .map(|(&k, _)| k)
            .collect();
        for key in done {
            self.fading.remove(&key);
            self.drawn.remove(&key);
            self.installed.remove(&key);
            self.shown_at.remove(&key);
            swap.forget(key);
        }
    }

    fn install(&mut self, swap: &mut Swap, key: CubeKey, mesh: bool) {
        let shown = self.drawn.contains(&key) && !self.fading.contains_key(&key);
        if self.fading.remove(&key).is_some() {
            self.drawn.remove(&key);
        }
        if mesh {
            self.installed.insert(key);
            swap.installed(key, shown);
        } else {
            self.installed.remove(&key);
            self.drawn.remove(&key);
            swap.unwait(key);
            swap.forget(key);
        }
    }

    /// Drawn whole: shown, faded in, not going (`Renderer::cube_node_whole`).
    fn whole(&self, key: CubeKey, frame: usize) -> bool {
        !self.fading.contains_key(&key)
            && self
                .shown_at
                .get(&key)
                .is_some_and(|&since| frame >= since + FADE_FRAMES)
    }

    /// The drawn nodes holding `pos`: never two, by the single cut.
    fn over(&self, pos: SectionPos) -> usize {
        (0..=MAX_CUBE_LEVEL)
            .filter(|&l| self.drawn.contains(&CubeKey::containing(l, pos)))
            .count()
    }
}

/// A plan's change fed to the swap, as `CubeLod` and the renderer do: new
/// nodes wait, dropped ones go once what replaces them is in.
fn feed(swap: &mut Swap, scene: &Scene, last: &FxHashSet<CubeKey>, next: &[CubeKey]) -> Vec<CubeKey> {
    let set: FxHashSet<CubeKey> = next.iter().copied().collect();
    let added: Vec<CubeKey> = next.iter().copied().filter(|k| !last.contains(k)).collect();
    for &k in &added {
        swap.queued(k);
    }
    for &k in last.iter().filter(|k| !set.contains(k)) {
        if !scene.installed.contains(&k) {
            swap.unwait(k);
        }
        swap.retire(k);
    }
    added
}

/// Refining from nothing, then the camera moving off so the near nodes
/// merge back, built pieces coming in out of order and some of them empty:
/// at every frame no two drawn far nodes overlap, and once the ground is
/// first covered, every probe on it is under exactly one drawn node.
#[test]
fn the_single_cut_holds_at_every_step_of_waves_and_merges() {
    let rule = Rule::distance(DETAIL);
    let mut rng = Lcg(42);
    let mut swap = Swap::default();
    let mut scene = Scene::default();
    let mut delivered = FxHashSet::default();
    let mut last: FxHashSet<CubeKey> = FxHashSet::default();
    let mut previous: Vec<CubeKey> = Vec::new();
    let mut building: Vec<CubeKey> = Vec::new();
    // Probes on the ground (y 64 to 79, section 4), out to 2000 blocks.
    let probes: Vec<SectionPos> = (-120..120)
        .step_by(3)
        .flat_map(|x| (-120..120).step_by(7).map(move |z| SectionPos::new(x, 4, z)))
        .collect();
    let mut covered_once = false;
    let mut camera = CAMERA;
    let mut frame = 0;
    for phase in 0..2 {
        if phase == 1 {
            // Away: the near nodes merge back.
            camera = [3008.0, 70.0, -1500.0];
        }
        let mut quiet = 0;
        while quiet < 3 {
            frame += 1;
            if frame % 4 == 0 {
                let plan = plan_of(camera, &rule, &delivered, &previous, true, None);
                building.extend(feed(&mut swap, &scene, &last, &plan.leaves));
                last = plan.leaves.iter().copied().collect();
                building.retain(|k| last.contains(k));
                previous = plan.leaves;
            }
            // Out of order, a few at a time; some empty (none on the ground).
            let mut i = 0;
            while i < building.len() {
                if rng.chance(20) {
                    let key = building.swap_remove(i);
                    let on_ground = key.origin()[1] <= 79 && key.origin()[1] + key.size() as i32 > 64;
                    let mesh = on_ground || rng.chance(50);
                    scene.install(&mut swap, key, mesh);
                    delivered.insert(key);
                } else {
                    i += 1;
                }
            }
            scene.apply(&mut swap, frame);
            for &p in &probes {
                let over = scene.over(p);
                assert!(over <= 1, "frame {frame}: {over} drawn nodes over {p:?}");
            }
            let all = probes.iter().all(|&p| scene.over(p) == 1);
            if covered_once {
                assert!(all, "frame {frame}: a probe went uncovered");
            }
            covered_once |= all;
            if frame % 4 == 3 {
                // Settled across plans: nothing building, no swap pending.
                let settled = building.is_empty() && swap.is_idle();
                quiet = if settled { quiet + 1 } else { 0 };
            }
            assert!(frame < 20_000, "never settles");
        }
    }
    assert!(covered_once);
}

/// A row of near columns along X the camera walks over, and the far nodes
/// over the same ground, as the game runs them: chunks load (lit) as the
/// camera comes, are meshed some frames later, and unload behind it; far
/// nodes are planned every few frames, built some frames later and swapped
/// in by `Swap`. `meshed_rule`: the far planner counts near ground as loaded
/// once its mesh is in, and unloaded columns stay drawn until the far node
/// over them is whole (`handover_ready`); else the old rule (loaded once lit,
/// released at once). Returns the frames with a probe drawn by neither, and
/// those with both.
fn walk(meshed_rule: bool) -> (usize, usize) {
    const RADIUS: i32 = 4;
    const MESH_FRAMES: usize = 6;
    const BUILD_FRAMES: usize = 5;
    let rule = Rule::distance(DETAIL);
    let mut lod = CubeLod::assemble(
        Arc::new(Shared::new()),
        mpsc::channel().1,
        Vec::new(),
        None,
        None,
        BlockStateId(0),
    );
    let mut swap = Swap::default();
    let mut scene = Scene::default();
    // Per column: lit at, held since (unloaded, still drawn).
    let mut lit: FxHashMap<i32, usize> = FxHashMap::default();
    let mut held: FxHashMap<i32, usize> = FxHashMap::default();
    let mut last: FxHashSet<CubeKey> = FxHashSet::default();
    let mut previous: Vec<CubeKey> = Vec::new();
    let mut queued: Vec<(usize, CubeKey)> = Vec::new();
    let (mut neither, mut both) = (0, 0);
    let path: Vec<f64> = (0..240)
        .map(|f| f as f64 * 2.0)
        .chain((0..240).map(|f| 480.0 - f as f64 * 2.0))
        .collect();
    let start = Instant::now();
    let at = |f: usize| start + Duration::from_millis(f as u64 * 16);
    for (frame, &x) in path.iter().enumerate() {
        let frame = frame + 1;
        let center = (x / 16.0).floor() as i32;
        // Chunks load and unload.
        for c in center - RADIUS..=center + RADIUS {
            lit.entry(c).or_insert(frame);
        }
        let gone: Vec<i32> = lit.keys().copied().filter(|c| (c - center).abs() > RADIUS).collect();
        for c in gone {
            let meshed = frame >= lit[&c] + MESH_FRAMES;
            lit.remove(&c);
            if meshed_rule && meshed {
                held.entry(c).or_insert(frame);
            }
        }
        let meshed = |c: i32| lit.get(&c).is_some_and(|&f| frame >= f + MESH_FRAMES);
        // Loaded again: a held column's sections stay drawn until the new mesh replaces them.
        held.retain(|&c, _| !meshed(c));
        let loaded = |p: SectionPos| {
            p.z == 0 && if meshed_rule { meshed(p.x) } else { lit.contains_key(&p.x) }
        };
        let camera = [x, 70.0, 8.0];
        if frame % 3 == 0 {
            let plan = plan_far(&PlanInput {
                camera,
                max_distance: 600.0,
                rule: &rule,
                loaded: LoadedBox {
                    horizontal: RADIUS + 1,
                    vertical: 8,
                },
                is_loaded: &loaded,
                previous: &previous,
                class: &sky,
                surface: None,
                refined: None,
                x_centre: 0,
                waves: None,
            });
            for k in feed(&mut swap, &scene, &last, &plan.leaves) {
                queued.push((frame + BUILD_FRAMES, k));
            }
            last = plan.leaves.iter().copied().collect();
            queued.retain(|(_, k)| last.contains(k));
            lod.wanted = last.clone();
            lod.plan_asked = Some(at(frame));
            previous = plan.leaves;
        }
        let ready: Vec<CubeKey> = (queued.iter())
            .filter(|(f, _)| *f <= frame)
            .map(|&(_, k)| k)
            .collect();
        queued.retain(|(f, _)| *f > frame);
        for key in ready {
            scene.install(&mut swap, key, true);
        }
        scene.apply(&mut swap, frame);
        // Held columns go once the far node over each is whole.
        let release: Vec<i32> = (held.iter())
            .filter(|&(&c, &since)| {
                lod.handover_ready(SectionPos::new(c, 4, 0), at(since), |k| scene.whole(k, frame))
            })
            .map(|(&c, _)| c)
            .collect();
        for c in release {
            held.remove(&c);
        }
        // The probes: the ground under the row, out past the loaded columns.
        for c in center - RADIUS - 3..=center + RADIUS + 3 {
            let near = meshed(c) || held.contains_key(&c);
            let far = scene.over(SectionPos::new(c, 4, 0)) > 0;
            if frame > 30 {
                neither += usize::from(!near && !far);
                both += usize::from(near && far);
            }
        }
    }
    (neither, both)
}

/// Walking in and out again: with the handover rule no probe is ever drawn
/// by neither near nor far terrain; with the old one (far ground gone once
/// chunks are lit, near ground gone once they unload) there are holes.
#[test]
fn the_handover_never_shows_neither_both_ways() {
    let (old_neither, _) = walk(false);
    assert!(old_neither > 0, "the old rule left no holes: the model misses them");
    let (neither, both) = walk(true);
    assert_eq!(neither, 0, "a probe was drawn by neither near nor far");
    eprintln!("handover walk: old rule {old_neither} holes; new rule 0 holes, {both} overlapping");
}
