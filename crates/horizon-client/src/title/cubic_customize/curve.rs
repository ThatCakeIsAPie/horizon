//! The drag curve: a box with a curve's points on it, in place of a row of
//! sliders a point.
//!
//! * press on a point and drag it: its X stops at its neighbours', its Y at
//!   the box's edges; the value shows in the label while it moves;
//! * press on the box away from a point: a new point there, already held;
//! * right-press a point, or drag it well off the box and let go: it is
//!   deleted (a curve keeps two points);
//! * Reset (beside the label): the curve the setting starts from.
//!
//! The settings are written on every move, as a slider writes them, so the
//! page (and the terrain preview) follow the drag.

use super::{Builder, Item, Kind, State, WIDTH, Widget, button, show, tr};
use crate::hud::{HudAtlas, HudBatch, rgba};
use crate::title::cubic_map::Mapping;
use std::rc::Rc;

/// The box's height, and its row with the label above it.
pub(super) const BOX: f32 = 84.0;
const LABEL_ROW: f32 = 22.0;
/// Pixels from the box's edge to the plot's.
const PAD: f32 = 4.0;
/// How near the cursor must be to take a point.
const GRAB: f32 = 6.0;
/// How far off the box a dragged point is deleted on release.
const OFF: f32 = 16.0;
const RESET_WIDTH: f32 = 60.0;

pub(super) type Points = Vec<(f64, f64)>;
type SetPoints = Rc<dyn Fn(&mut State, Points)>;

/// One curve as the page shows it.
pub(super) struct Curve {
    pub label: String,
    pub points: Points,
    pub x: Mapping,
    pub y: Mapping,
    /// What a value is rounded to (0 = not rounded).
    pub x_step: f64,
    pub y_step: f64,
    /// A point's `x, y` as the label shows it while it is dragged.
    pub show: fn(f64, f64) -> String,
    pub set: SetPoints,
    /// Past its first and last points the setting reads on along the end
    /// slopes (CWG's `UserFunction::get`), not flat.
    pub extends: bool,
}

/// The point being dragged.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Grab {
    pub widget: usize,
    pub point: usize,
    /// Far enough off the box that letting go deletes it.
    pub off: bool,
}

impl Curve {
    pub fn new(
        label: String,
        points: Points,
        x: Mapping,
        y: Mapping,
        set: impl Fn(&mut State, Points) + 'static,
    ) -> Self {
        Self {
            label,
            points,
            x,
            y,
            x_step: 0.0,
            y_step: 0.0,
            show: |x, y| format!("{}, {}", super::show(x), super::show(y)),
            set: Rc::new(set),
            extends: false,
        }
    }
    pub fn extended(mut self) -> Self {
        self.extends = true;
        self
    }
    pub fn steps(mut self, x: f64, y: f64) -> Self {
        self.x_step = x;
        self.y_step = y;
        self
    }
    pub fn shown(mut self, show: fn(f64, f64) -> String) -> Self {
        self.show = show;
        self
    }
}

fn snap(v: f64, step: f64) -> f64 {
    if step > 0.0 {
        (v / step).round() * step
    } else {
        v
    }
}

impl Builder {
    /// A curve: its label and Reset (when `reset` is given) on one line, the
    /// box under them.
    pub(super) fn curve(
        &mut self,
        curve: Curve,
        reset: Option<Box<dyn Fn(&mut State) + 'static>>,
        enabled: bool,
    ) {
        let y = self.y;
        if let Some(reset) = reset {
            let mut item = button(tr("horizon.cubic.curve.reset"), move |st| reset(st));
            item.enabled = enabled;
            self.widgets.push(Widget {
                rect: [WIDTH - RESET_WIDTH, y, RESET_WIDTH, 20.0],
                item,
            });
        }
        let index = self.curves.len();
        self.curves.push(Rc::new(curve));
        self.widgets.push(Widget {
            rect: [0.0, y + LABEL_ROW, WIDTH, BOX],
            item: Item {
                kind: Kind::Curve(index),
                label: self.curves[index].label.clone(),
                enabled,
                set: None,
            },
        });
        self.y += LABEL_ROW + BOX + 6.0;
    }
}

/// The plot inside the box at `(x, y, w, h)`: left, top, width, height.
fn plot((x, y, w, h): (f32, f32, f32, f32)) -> (f32, f32, f32, f32) {
    (x + PAD, y + PAD, w - 2.0 * PAD, h - 2.0 * PAD)
}

fn to_screen(c: &Curve, r: (f32, f32, f32, f32), p: (f64, f64)) -> (f32, f32) {
    let (px, py, pw, ph) = plot(r);
    (px + c.x.pos(p.0) * pw, py + ph - c.y.pos(p.1) * ph)
}

fn from_screen(c: &Curve, r: (f32, f32, f32, f32), (sx, sy): (f32, f32)) -> (f64, f64) {
    let (px, py, pw, ph) = plot(r);
    let fx = ((sx - px) / pw).clamp(0.0, 1.0);
    let fy = ((py + ph - sy) / ph).clamp(0.0, 1.0);
    (
        snap(c.x.value(fx), c.x_step),
        snap(c.y.value(fy), c.y_step),
    )
}

/// The point nearest `cursor` within [`GRAB`] pixels.
fn nearest(c: &Curve, r: (f32, f32, f32, f32), cursor: (f32, f32)) -> Option<usize> {
    c.points
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            let (sx, sy) = to_screen(c, r, p);
            (i, (sx - cursor.0).abs().max((sy - cursor.1).abs()))
        })
        .filter(|&(_, d)| d <= GRAB)
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(i, _)| i)
}

/// What a press at `cursor` makes of the points: the point under it, or a
/// new one there. The points and the one held.
fn pressed(c: &Curve, rect: (f32, f32, f32, f32), cursor: (f32, f32)) -> (Points, usize) {
    let mut pts = c.points.clone();
    if let Some(i) = nearest(c, rect, cursor) {
        return (pts, i);
    }
    let (x, y) = from_screen(c, rect, cursor);
    let at = pts.iter().position(|p| p.0 > x).unwrap_or(pts.len());
    pts.insert(at, (x, y));
    (pts, at)
}

/// The points with point `point` moved to `cursor` (its X between its
/// neighbours'), and whether the cursor is far enough off the box that
/// letting go deletes it.
fn moved(
    c: &Curve,
    rect: (f32, f32, f32, f32),
    point: usize,
    cursor: (f32, f32),
) -> Option<(Points, bool)> {
    let mut pts = c.points.clone();
    if point >= pts.len() {
        return None;
    }
    let (bx, by, bw, bh) = rect;
    let off = cursor.1 < by - OFF
        || cursor.1 > by + bh + OFF
        || cursor.0 < bx - OFF
        || cursor.0 > bx + bw + OFF;
    let (mut x, y) = from_screen(c, rect, cursor);
    if let Some(prev) = point.checked_sub(1).map(|i| pts[i].0) {
        x = x.max(prev);
    }
    if let Some(next) = pts.get(point + 1).map(|p| p.0) {
        x = x.min(next);
    }
    pts[point] = (x, y);
    Some((pts, off))
}

/// The points after letting go of `grab`: without the point when it was
/// dragged off the box (a curve keeps two). `None` = unchanged.
fn released(points: &Points, grab: Grab) -> Option<Points> {
    (grab.off && points.len() > 2 && grab.point < points.len()).then(|| {
        let mut pts = points.clone();
        pts.remove(grab.point);
        pts
    })
}

/// A press on the curve's box at `rect` (on the screen): takes the point
/// under the cursor, or adds one there.
pub(super) fn press(
    state: &mut State,
    widget: usize,
    c: &Curve,
    rect: (f32, f32, f32, f32),
    cursor: (f32, f32),
) {
    let (pts, point) = pressed(c, rect, cursor);
    if pts.len() != c.points.len() {
        (c.set)(state, pts);
    }
    state.dragging = Some(widget);
    state.curve_grab = Some(Grab {
        widget,
        point,
        off: false,
    });
}

/// The held point follows the cursor.
pub(super) fn drag(state: &mut State, c: &Curve, rect: (f32, f32, f32, f32), cursor: (f32, f32)) {
    let Some(mut grab) = state.curve_grab else {
        return;
    };
    let Some((pts, off)) = moved(c, rect, grab.point, cursor) else {
        return;
    };
    grab.off = off;
    state.curve_grab = Some(grab);
    (c.set)(state, pts);
}

/// Letting go: a point dragged off the box is deleted.
pub(super) fn release(state: &mut State, c: Option<&Curve>) {
    let Some(grab) = state.curve_grab.take() else {
        return;
    };
    if let Some(c) = c
        && let Some(pts) = released(&c.points, grab)
    {
        (c.set)(state, pts);
    }
}

/// A right press: deletes the point under the cursor (a curve keeps two).
pub(super) fn delete_at(
    state: &mut State,
    c: &Curve,
    rect: (f32, f32, f32, f32),
    cursor: (f32, f32),
) -> bool {
    match nearest(c, rect, cursor) {
        Some(i) if c.points.len() > 2 => {
            let mut pts = c.points.clone();
            pts.remove(i);
            (c.set)(state, pts);
            true
        }
        _ => false,
    }
}

/// Points sorted by X and kept inside the curve's ranges (what a curve
/// written from elsewhere, such as the Presets text, is shown as).
pub(super) fn tidy(mut pts: Points) -> Points {
    pts.retain(|p| p.0.is_finite() && p.1.is_finite());
    pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    pts
}

fn line(batch: &mut HudBatch, atlas: &HudAtlas, a: (f32, f32), b: (f32, f32), color: u32) {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let len = (dx * dx + dy * dy).sqrt();
    if len < 1e-3 {
        return;
    }
    // Half a pixel either side of the segment.
    let (nx, ny) = (-dy / len * 0.75, dx / len * 0.75);
    batch.fill_quad(
        atlas,
        [
            [a.0 + nx, a.1 + ny],
            [b.0 + nx, b.1 + ny],
            [b.0 - nx, b.1 - ny],
            [a.0 - nx, a.1 - ny],
        ],
        color,
    );
}

/// The curve in its box at `rect`, its label above. `grab` is the point held
/// (of this curve), `cursor` the mouse.
pub(super) fn draw(
    batch: &mut HudBatch,
    atlas: &HudAtlas,
    c: &Curve,
    rect: (f32, f32, f32, f32),
    grab: Option<Grab>,
    cursor: (f32, f32),
    enabled: bool,
) {
    let (x, y, w, h) = rect;
    // In the `ui` tree (and the controller's focus) as a row with bounds.
    if enabled {
        crate::widgets::target_as([x, y, w, h], crate::widgets::Kind::Row);
    }
    let text = if enabled { u32::MAX } else { 0xFFA0A0A0 };
    let label = match grab.and_then(|g| c.points.get(g.point).map(|p| (g, p))) {
        Some((g, _)) if g.off && c.points.len() > 2 => {
            format!("{}: {}", c.label, tr("selectServer.delete"))
        }
        Some((_, p)) => format!("{}: {}", c.label, (c.show)(p.0, p.1)),
        None => c.label.clone(),
    };
    batch.text(atlas, &label, x, y - LABEL_ROW + 6.0, text, true);
    // The box, its frame and a cross at the middle.
    batch.fill(atlas, x, y, w, h, rgba(0, 0, 0, 150));
    let frame = if enabled { 0xFFA0A0A0 } else { 0xFF505050 };
    batch.fill(atlas, x, y, w, 1.0, frame);
    batch.fill(atlas, x, y + h - 1.0, w, 1.0, frame);
    batch.fill(atlas, x, y, 1.0, h, frame);
    batch.fill(atlas, x + w - 1.0, y, 1.0, h, frame);
    let (px, py, pw, ph) = plot(rect);
    let grid = rgba(255, 255, 255, 28);
    for k in 1..4 {
        let t = k as f32 / 4.0;
        batch.fill(atlas, px + pw * t, py, 1.0, ph, grid);
        batch.fill(atlas, px, py + ph * t, pw, 1.0, grid);
    }
    // The axes' ends, small in the corners.
    let small = |batch: &mut HudBatch, s: String, sx: f32, sy: f32| {
        batch.text(atlas, &s, sx, sy, 0xFF808080, false);
    };
    let (x0, x1) = (c.x.value(0.0), c.x.value(1.0));
    let (y0, y1) = (c.y.value(0.0), c.y.value(1.0));
    small(batch, super::show(y1), x + 2.0, y + 2.0);
    small(batch, super::show(y0), x + 2.0, y + h - 10.0);
    let right = super::show(x1);
    let rw = HudBatch::text_width(atlas, &right);
    small(batch, super::show(x0), x + 2.0 + 30.0, y + h - 10.0);
    small(batch, right, x + w - rw - 2.0, y + h - 10.0);
    if c.points.is_empty() {
        return;
    }
    let screen: Vec<(f32, f32)> = c.points.iter().map(|&p| to_screen(c, rect, p)).collect();
    let curve = if enabled { 0xFF55FF55 } else { 0xFF407040 };
    let flat = if enabled { 0x8055FF55 } else { 0x80407040 };
    let first = screen[0];
    let last = screen[screen.len() - 1];
    // Past the ends: flat, or on along the end segments' slopes, inside the
    // plot.
    let edge = |from: (f32, f32), toward: (f32, f32), x_edge: f32| -> (f32, f32) {
        let dx = toward.0 - from.0;
        if !c.extends || screen.len() < 2 || dx.abs() < 1e-3 {
            return (x_edge, from.1);
        }
        let slope = (toward.1 - from.1) / dx;
        let mut x_end = x_edge;
        let mut y_end = from.1 + slope * (x_edge - from.0);
        let y_lim = y_end.clamp(py, py + ph);
        if y_lim != y_end && slope.abs() > 1e-6 {
            x_end = from.0 + (y_lim - from.1) / slope;
            y_end = y_lim;
        }
        (x_end, y_end)
    };
    let n = screen.len();
    let start = edge(first, if n > 1 { screen[1] } else { first }, px);
    let end = edge(last, if n > 1 { screen[n - 2] } else { last }, px + pw);
    line(batch, atlas, start, first, flat);
    line(batch, atlas, last, end, flat);
    for pair in screen.windows(2) {
        line(batch, atlas, pair[0], pair[1], curve);
    }
    let hover = enabled && grab.is_none() && nearest(c, rect, cursor).is_some();
    let near = if hover { nearest(c, rect, cursor) } else { None };
    for (i, &(sx, sy)) in screen.iter().enumerate() {
        let held = grab.is_some_and(|g| g.point == i);
        let color = match () {
            _ if held && grab.is_some_and(|g| g.off) => 0xFFFF5555,
            _ if held => u32::MAX,
            _ if near == Some(i) => 0xFFFFFF55,
            _ if enabled => 0xFFDDDDDD,
            _ => 0xFF707070,
        };
        let r = if held || near == Some(i) { 3.0 } else { 2.0 };
        batch.fill(atlas, sx - r, sy - r, r * 2.0, r * 2.0, color);
    }
}

// ---------------------------------------------------------------------------
// The terrain's shaping curves (Terrain page)
// ---------------------------------------------------------------------------

use horizon_world::cubic::custom::biome_curves::{
    self as terrain, BIOME_HEIGHT_RANGE, BIOME_VARIATION_RANGE, MAX_CURVE_POINTS,
};
use horizon_world::cubic::custom::{CustomGeneratorSettings, settings::UserFunction};

fn points_of(f: &UserFunction) -> Points {
    tidy(f.0.iter().map(|p| (p.y, p.v)).collect())
}

/// A curve's points written back (unchanged past the most points the
/// generator takes).
fn store(slot: &mut Option<UserFunction>, pts: &Points) {
    if pts.len() > MAX_CURVE_POINTS {
        return;
    }
    *slot = Some(UserFunction::new(pts));
}

/// The height, roughness and hills curves.
pub(super) fn terrain_curves(b: &mut Builder, state: &super::State) {
    let s: &CustomGeneratorSettings = &state.settings;
    b.heading(tr("horizon.cubic.terrain.curves"));
    let [h0, h1] = BIOME_HEIGHT_RANGE;
    let [v0, v1] = BIOME_VARIATION_RANGE;
    let biome_height = Mapping::Linear { min: h0, max: h1 };
    // Height, in blocks: from well under the expected base to well over it.
    let base = s.height_offset.round();
    let height = s
        .terrain_height_curve
        .as_ref()
        .map_or_else(|| terrain::default_height_curve(s), Clone::clone);
    let c = Curve::new(
        tr("horizon.cubic.terrain.curve.height"),
        points_of(&height),
        biome_height,
        Mapping::Linear {
            min: base - 128.0,
            max: base + 256.0,
        },
        |st, pts| st.edit(|c| store(&mut c.terrain_height_curve, &pts)),
    )
    .steps(0.005, 1.0)
    .shown(|x, y| format!("{x:.2}, Y {}", show(y)));
    let reset = |st: &mut State| st.edit(|c| c.terrain_height_curve = None);
    b.curve(c, Some(Box::new(reset)), s.height_factor != 0.0);
    // Roughness: a multiplier on the hills, by the same biome height.
    let rough = s
        .terrain_roughness_curve
        .as_ref()
        .map_or_else(terrain::default_roughness_curve, Clone::clone);
    let c = Curve::new(
        tr("horizon.cubic.terrain.curve.roughness"),
        points_of(&rough),
        biome_height,
        Mapping::Linear { min: 0.0, max: 4.0 },
        |st, pts| st.edit(|c| store(&mut c.terrain_roughness_curve, &pts)),
    )
    .steps(0.005, 0.05)
    .shown(|x, y| format!("{x:.2}, x{y:.2}"));
    let reset = |st: &mut State| st.edit(|c| c.terrain_roughness_curve = None);
    b.curve(c, Some(Box::new(reset)), true);
    // Hills: the height variation in blocks, by the biome's variation.
    let hills = s
        .terrain_hills_curve
        .as_ref()
        .map_or_else(|| terrain::default_hills_curve(s), Clone::clone);
    let top = hills
        .0
        .iter()
        .map(|p| p.v)
        .fold(0.0f64, f64::max)
        .max(64.0);
    let top = (top * 2.0 / 64.0).ceil() * 64.0;
    let c = Curve::new(
        tr("horizon.cubic.terrain.curve.hills"),
        points_of(&hills),
        Mapping::Linear { min: v0, max: v1 },
        Mapping::Linear { min: 0.0, max: top },
        |st, pts| st.edit(|c| store(&mut c.terrain_hills_curve, &pts)),
    )
    .steps(0.005, 1.0)
    .shown(|x, y| format!("{x:.2}, {} m", show(y)));
    let reset = |st: &mut State| st.edit(|c| c.terrain_hills_curve = None);
    b.curve(c, Some(Box::new(reset)), s.height_variation_factor != 0.0);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn curve(points: Points) -> Curve {
        Curve::new(
            "c".into(),
            points,
            Mapping::Linear {
                min: 0.0,
                max: 100.0,
            },
            Mapping::Linear { min: 0.0, max: 1.0 },
            |_, _| {},
        )
    }

    const RECT: (f32, f32, f32, f32) = (0.0, 0.0, 108.0, 108.0);

    #[test]
    fn screen_and_values_round_trip() {
        let c = curve(vec![(25.0, 0.5)]);
        let s = to_screen(&c, RECT, (25.0, 0.5));
        assert_eq!(s, (29.0, 54.0));
        let (x, y) = from_screen(&c, RECT, s);
        assert!((x - 25.0).abs() < 1e-6 && (y - 0.5).abs() < 1e-6);
        // Off the plot: clamped to its ranges.
        assert_eq!(from_screen(&c, RECT, (-50.0, 500.0)), (0.0, 0.0));
        let c = curve(vec![]).steps(10.0, 0.25);
        assert_eq!(from_screen(&c, RECT, (4.0 + 33.0, 4.0 + 40.0)), (30.0, 0.5));
    }

    #[test]
    fn nearest_takes_a_point_only_close_by() {
        let c = curve(vec![(0.0, 0.0), (50.0, 1.0), (100.0, 0.0)]);
        let (sx, sy) = to_screen(&c, RECT, (50.0, 1.0));
        assert_eq!(nearest(&c, RECT, (sx + 3.0, sy + 2.0)), Some(1));
        assert_eq!(nearest(&c, RECT, (sx + 20.0, sy + 20.0)), None);
    }

    #[test]
    fn a_press_away_from_the_points_adds_one_in_order() {
        let c = curve(vec![(0.0, 0.0), (100.0, 0.0)]);
        let at = to_screen(&c, RECT, (40.0, 0.75));
        let (pts, held) = pressed(&c, RECT, at);
        assert_eq!(held, 1);
        assert_eq!(pts.len(), 3);
        assert!((pts[1].0 - 40.0).abs() < 1e-4 && (pts[1].1 - 0.75).abs() < 1e-4);
        // On a point: that point, nothing added.
        let (pts, held) = pressed(&c, RECT, to_screen(&c, RECT, (100.0, 0.0)));
        assert_eq!((pts.len(), held), (2, 1));
    }

    #[test]
    fn a_dragged_point_stops_at_its_neighbours_and_the_box() {
        let c = curve(vec![(10.0, 0.0), (50.0, 0.5), (90.0, 1.0)]);
        // Far right and above: X stops at the next point, Y at the top.
        let (pts, off) = moved(&c, RECT, 1, (100.0, -10.0)).unwrap();
        assert!(!off);
        assert_eq!(pts[1], (90.0, 1.0));
        // Far left: at the previous point.
        let (pts, _) = moved(&c, RECT, 1, (-5.0, 54.0)).unwrap();
        assert_eq!(pts[1].0, 10.0);
        // The points stay sorted.
        assert!(pts.windows(2).all(|w| w[0].0 <= w[1].0));
        assert!(moved(&c, RECT, 7, (0.0, 0.0)).is_none());
    }

    #[test]
    fn dragging_off_the_box_deletes_on_release_but_keeps_two() {
        let c = curve(vec![(10.0, 0.0), (50.0, 0.5), (90.0, 1.0)]);
        let (_, off) = moved(&c, RECT, 1, (54.0, 108.0 + OFF + 5.0)).unwrap();
        assert!(off);
        let grab = Grab {
            widget: 0,
            point: 1,
            off,
        };
        assert_eq!(released(&c.points, grab), Some(vec![(10.0, 0.0), (90.0, 1.0)]));
        let two = vec![(10.0, 0.0), (90.0, 1.0)];
        assert_eq!(released(&two, grab), None);
        assert_eq!(released(&c.points, Grab { off: false, ..grab }), None);
    }

    #[test]
    fn tidy_sorts_and_drops_bad_points() {
        let pts = tidy(vec![(5.0, 1.0), (f64::NAN, 0.0), (1.0, 2.0), (3.0, f64::INFINITY)]);
        assert_eq!(pts, vec![(1.0, 2.0), (5.0, 1.0)]);
    }
}
