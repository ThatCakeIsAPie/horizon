// GPU mesher for far cube nodes (gfx/cube_mesh.rs documents the layouts).
//
// One workgroup per (job, direction): 256 threads walk the node's 16 slices
// perpendicular to the direction. Per slice every thread decides the exposed
// face of its cell (two overlays), the cells' keys sit in workgroup memory,
// and a thread that starts a maximal rectangle (a run along a, merged with
// the identical runs of the rows after it) counts it (count_main) or writes
// its quad (emit_main). The counts and the emit see the same keys, so the
// numbers agree. A key is two words: the face's, and its fluid top inside the
// voxel (0 none), so faces with different tops never merge.

const SLOT_WORDS: u32 = 4352u;
const BIOMES: u32 = 4096u;
const JOB_WORDS: u32 = 24u;
const NONE: u32 = 0xffffffffu;
const NO_TOP: u32 = 0xffffu;
// The light under water (lod/water_depth.rs, whose tests check these match).
const WATER_LIGHT_PER_BLOCK: f32 = 1.0;
const WATER_ABOVE_UNKNOWN: f32 = 8.0;

struct Params {
    air: u32,
    state_count: u32,
    jobs: u32,
    pad: u32,
}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> pool: array<u32>;
@group(0) @binding(2) var<storage, read> materials: array<u32>;
// Per job: slot, level, flags (bit 0: has cover, bit 1: the node's top is the sea's
// surface, bit 2: has fluid tops, bit 3: has the sea's surface for the light under
// water), the word of its fluid tops block (flag bit 2), six neighbour slots (Down,
// Up, North, South, West, East; NONE), the sea's surface in blocks over the node's
// bottom (f32 bits, flag bit 3), 1 spare, eight cover words (bit z << 4 | x), 4 spare. Fluid tops blocks follow the jobs: 128
// words, two u16 tops a word (column z << 4 | x, the even one low), 4096 units a
// node side (256 a voxel) over the node's bottom, 0xffff none.
@group(0) @binding(3) var<storage, read> jobs: array<u32>;
@group(0) @binding(4) var<storage, read_write> counts: array<u32>;
@group(0) @binding(5) var<storage, read> offsets: array<u32>;
@group(0) @binding(6) var<storage, read_write> quads: array<vec2<u32>>;

var<workgroup> keys: array<vec2<u32>, 512>;
var<workgroup> lit: array<u32, 256>;
// The job's fluid top per column (z << 4 | x), NO_TOP for none or no tops.
var<workgroup> tops: array<u32, 256>;
// Which cells of each column (z << 4 | x) are water: bit y.
var<workgroup> wets: array<u32, 256>;
var<workgroup> tally: array<atomic<u32>, 2>;

fn header(state: u32) -> u32 {
    if state >= params.state_count {
        return 0u;
    }
    return materials[state * 32u];
}
fn is_opaque(state: u32) -> bool {
    return state != params.air && (header(state) & 2u) != 0u;
}
// The sky over a cell: 2 open, 1 through foliage (an opaque voxel that lets light
// through, header bit 12: leaves, snow layers), 0 a roof. The next cell down's sky
// after `state` (one cell's own sky is what lies over it).
fn sky_below(sky: u32, state: u32) -> u32 {
    if !is_opaque(state) {
        return sky;
    }
    if (header(state) & 0x1000u) != 0u {
        return min(sky, 1u);
    }
    return 0u;
}
// The sky of cell y in column `col` from the walk's masks (bits 0..15 open, 16..31
// through foliage).
fn sky_at(col: u32, y: u32) -> u32 {
    let m = lit[col];
    if ((m >> y) & 1u) != 0u {
        return 2u;
    }
    return (m >> (16u + y)) & 1u;
}
fn fluid_of(state: u32) -> u32 {
    return (header(state) >> 2u) & 3u;
}
fn face_word(state: u32, dir: u32, overlay: u32) -> u32 {
    if state >= params.state_count {
        return 0u;
    }
    return materials[state * 32u + 1u + 2u * (dir * 2u + overlay)];
}
fn state_at(slot: u32, x: u32, y: u32, z: u32) -> u32 {
    return pool[slot * SLOT_WORDS + ((y << 8u) | (z << 4u) | x)];
}

fn cell_pos(dir: u32, slice: u32, a: u32, b: u32) -> vec3<u32> {
    let axis = dir >> 1u;
    if axis == 0u {
        return vec3<u32>(a, slice, b);
    }
    if axis == 1u {
        return vec3<u32>(a, b, slice);
    }
    return vec3<u32>(slice, b, a);
}

fn step_of(dir: u32) -> vec3<i32> {
    switch dir {
        case 0u: { return vec3<i32>(0, -1, 0); }
        case 1u: { return vec3<i32>(0, 1, 0); }
        case 2u: { return vec3<i32>(0, 0, -1); }
        case 3u: { return vec3<i32>(0, 0, 1); }
        case 4u: { return vec3<i32>(-1, 0, 0); }
        default: { return vec3<i32>(1, 0, 0); }
    }
}

// The key of the face the voxel at p shows in direction dir, overlay o; 0: none.
// x: bit 0 valid, bit 1 shaded, bits 2..18 state, bits 19..26 biome (tinted faces
// only), bit 27 dim (its sky comes through foliage), bits 28..31 the wet code (the
// light under water: 0 dry, else sky light + 1). y: the fluid's top inside the
// voxel in 1/256 of a voxel (1..255), 0 none.
fn cell_key(base: u32, slot: u32, dir: u32, o: u32, p: vec3<u32>) -> vec2<u32> {
    let own = state_at(slot, p.x, p.y, p.z);
    if own == params.air {
        return vec2<u32>(0u);
    }
    let fw = face_word(own, dir, o);
    if (fw & 0x100000u) == 0u {
        return vec2<u32>(0u);
    }
    let col = (p.z << 4u) | p.x;
    let q = vec3<i32>(p) + step_of(dir);
    let inside = all(q >= vec3<i32>(0)) && all(q < vec3<i32>(16));
    var next = params.air;
    var known = false;
    if inside {
        next = state_at(slot, u32(q.x), u32(q.y), u32(q.z));
        known = true;
    } else {
        // A fluid's faces on the node's edge lie inside the fluid the next node goes on
        // with, except its top on a node whose top is the sea's surface (job flags bit 1)
        // or in a column whose fluid ends in the node (a fluid top): there the fluid
        // ends, and without it the sea showed its floor wherever its surface fell on a
        // node's top (levels 0 to 2). As lod/mesh.rs `voxel_faces`' `ends`.
        let ends = (jobs[base + 2u] & 2u) != 0u || tops[col] != NO_TOP;
        if fluid_of(own) != 0u && !(dir == 1u && ends) {
            return vec2<u32>(0u);
        }
        let neighbour = jobs[base + 4u + dir];
        if neighbour != NONE {
            let w = vec3<u32>(q & vec3<i32>(15));
            next = state_at(neighbour, w.x, w.y, w.z);
            known = true;
        }
    }
    if known {
        if next == own {
            return vec2<u32>(0u);
        }
        if next != params.air {
            let f = fluid_of(next);
            if is_opaque(next) || (f != 0u && f == fluid_of(own)) {
                return vec2<u32>(0u);
            }
        }
    }
    // A face takes the light of the cell in front of it, as in Minecraft: a cliff's wall
    // is in the sun when the air beside it sees the sky, not only its top voxel. A top
    // on the node's top takes its own column's light there: open unless the column is
    // covered above the node.
    var front = sky_at(col, 15u);
    if inside {
        front = sky_at((u32(q.z) << 4u) | u32(q.x), u32(q.y));
    } else if dir == 0u {
        // The underside at the node's bottom: shaded, as under an overhang.
        front = 0u;
    } else if dir >= 2u {
        // A wall on the node's side: its own column says nothing of the air in front
        // (a cliff rising past the node has rock over it, and its walls went dark
        // node by node). Open from the neighbour's top down to the cell in front where
        // the neighbour is known (what covers it above that node is not), else open:
        // a wall on a node's side mostly faces out, as a cliff's does.
        front = 2u;
        let neighbour = jobs[base + 4u + dir];
        if neighbour != NONE {
            let w = vec3<u32>(q & vec3<i32>(15));
            for (var y = 15u; y > w.y && front != 0u; y--) {
                front = sky_below(front, state_at(neighbour, w.x, y, w.z));
            }
        }
    }
    var shaded = select(0u, 1u, front == 0u);
    var dim = select(0u, 1u, front == 1u);
    // Under water the darker light wins; one light, one key (faces of the same light
    // merge, as the CPU mesher's).
    var wet = wet_code_of(base, dir, inside, q);
    let open_sky = select(select(15u, 13u, dim == 1u), 4u, shaded == 1u);
    if wet != 0u {
        if wet - 1u < open_sky {
            shaded = 0u;
            dim = 0u;
        } else {
            wet = 0u;
        }
    }
    var biome = 0u;
    if ((fw >> 16u) & 7u) != 0u {
        biome = min(pool[slot * SLOT_WORDS + BIOMES + col] & 255u, 255u);
    }
    // A fluid voxel holding its column's top strictly inside (y < top < y + 1 in
    // voxels) stops there: its top on it, its sides' top edge lowered to it, its
    // underside as it is (lod/mesh.rs `voxel_faces`).
    var top = 0u;
    let t = tops[col];
    if t != NO_TOP && dir != 0u && (t & 255u) != 0u && (t >> 8u) == p.y
        && fluid_of(own) != 0u {
        top = t & 255u;
    }
    return vec2<u32>(1u | (shaded << 1u) | (own << 2u) | (biome << 19u) | (dim << 27u)
        | (wet << 28u), top);
}

// The sky light (0 to 14) `depth` blocks under the water (lod/water_depth.rs).
fn underwater_sky(depth: f32) -> u32 {
    let lost = max(ceil(max(depth, 0.0) * WATER_LIGHT_PER_BLOCK), 1.0);
    return u32(clamp(15.0 - lost, 0.0, 14.0));
}
fn face_depth(surface: f32, front_bottom: f32, scale: f32, up: bool) -> f32 {
    let below = surface - front_bottom;
    if up {
        return below;
    }
    return below - 0.5 * min(below, scale);
}
// lod/water_depth.rs `face_code`: a wall whose cell is less than half under the water
// stands out of it, dry.
fn face_code(surface: f32, front_bottom: f32, scale: f32, up: bool) -> u32 {
    let below = surface - front_bottom;
    if below <= 0.0 || (!up && below < 0.5 * scale) {
        return 0u;
    }
    return underwater_sky(face_depth(surface, front_bottom, scale, up)) + 1u;
}
// The wet code (0 dry, else sky light + 1) of a face looking in direction `dir` into
// the cell q (`inside` the node or not): the light the water over that cell leaves,
// as lod/mesh.rs `voxel_faces`' `wet_code` and lod/water_depth.rs.
fn wet_code_of(base: u32, dir: u32, inside: bool, q: vec3<i32>) -> u32 {
    let level = jobs[base + 1u];
    let scale = f32(1u << level);
    let has_sea = (jobs[base + 2u] & 8u) != 0u;
    let sea = bitcast<f32>(jobs[base + 10u]);
    let up = dir == 1u;
    if inside {
        let col = (u32(q.z) << 4u) | u32(q.x);
        let y = u32(q.y);
        let m = wets[col];
        if ((m >> y) & 1u) == 0u {
            return 0u;
        }
        var surface = 0.0;
        let t = tops[col];
        if t != NO_TOP {
            surface = f32(t) * f32(16u << level) / 4096.0;
        } else {
            var top = y;
            while top + 1u < 16u && ((m >> (top + 1u)) & 1u) != 0u {
                top += 1u;
            }
            let cell_top = f32(top + 1u) * scale;
            if top + 1u < 16u {
                surface = cell_top;
                if has_sea && sea > f32(top) * scale && sea < cell_top {
                    surface = sea;
                }
            } else if has_sea && sea >= cell_top {
                surface = sea;
            } else {
                surface = cell_top + WATER_ABOVE_UNKNOWN;
            }
        }
        return face_code(surface, f32(y) * scale, scale, up);
    }
    if dir == 0u {
        return 0u;
    }
    // Past the node's edge only the sea is known: a face under it looks into it.
    var front_bottom = f32(q.y) * scale;
    if up {
        front_bottom = 16.0 * scale;
    }
    if has_sea {
        return face_code(sea, front_bottom, scale, up);
    }
    return 0u;
}

fn key_at(o: u32, a: u32, b: u32) -> vec2<u32> {
    return keys[o * 256u + b * 16u + a];
}
fn same(k: vec2<u32>, l: vec2<u32>) -> bool {
    return all(k == l);
}
fn run_start(o: u32, a: u32, b: u32) -> bool {
    let k = key_at(o, a, b);
    return k.x != 0u && (a == 0u || !same(key_at(o, a - 1u, b), k));
}
fn run_len(o: u32, a: u32, b: u32) -> u32 {
    let k = key_at(o, a, b);
    var n = 1u;
    while a + n < 16u && same(key_at(o, a + n, b), k) {
        n += 1u;
    }
    return n;
}

fn mesh_group(group: u32, lid: u32, emit: bool) {
    let dir = group % 6u;
    let job = group / 6u;
    let base = job * JOB_WORDS;
    let slot = jobs[base];
    let has_cover = (jobs[base + 2u] & 1u) != 0u;
    let skipped = emit && offsets[job * 12u + dir * 2u] == NONE;

    // Sky light of this thread's column: open from the top unless covered; foliage
    // (leaves, snow layers) dims it, a roof ends it.
    var sky = 2u;
    if has_cover && ((jobs[base + 12u + (lid >> 5u)] >> (lid & 31u)) & 1u) != 0u {
        sky = 0u;
    }
    var mask = 0u;
    for (var y = 15; y >= 0; y--) {
        if sky == 0u {
            break;
        }
        mask |= 1u << (u32(y) + select(16u, 0u, sky == 2u));
        sky = sky_below(sky, state_at(slot, lid & 15u, u32(y), lid >> 4u));
    }
    lit[lid] = mask;
    // This thread's column's fluid top (lid is z << 4 | x).
    var top = NO_TOP;
    if (jobs[base + 2u] & 4u) != 0u {
        top = (jobs[jobs[base + 3u] + (lid >> 1u)] >> (16u * (lid & 1u))) & 0xffffu;
    }
    tops[lid] = top;
    var wet = 0u;
    for (var y = 0u; y < 16u; y++) {
        let s = state_at(slot, lid & 15u, y, lid >> 4u);
        if s != params.air && fluid_of(s) == 1u {
            wet |= 1u << y;
        }
    }
    wets[lid] = wet;
    if lid < 2u {
        atomicStore(&tally[lid], 0u);
    }
    workgroupBarrier();

    let a = lid & 15u;
    let b = lid >> 4u;
    for (var slice = 0u; slice < 16u; slice++) {
        let p = cell_pos(dir, slice, a, b);
        for (var o = 0u; o < 2u; o++) {
            keys[o * 256u + lid] = cell_key(base, slot, dir, o, p);
        }
        workgroupBarrier();
        for (var o = 0u; o < 2u; o++) {
            let key = key_at(o, a, b);
            let k = key.x;
            if k != 0u && run_start(o, a, b) {
                let len = run_len(o, a, b);
                var head = true;
                if b > 0u && same(key_at(o, a, b - 1u), key) && run_start(o, a, b - 1u)
                    && run_len(o, a, b - 1u) == len {
                    head = false;
                }
                if head {
                    var h = 1u;
                    while b + h < 16u && same(key_at(o, a, b + h), key) && run_start(o, a, b + h)
                        && run_len(o, a, b + h) == len {
                        h += 1u;
                    }
                    let state = (k >> 2u) & 0x1ffffu;
                    let translucent = (face_word(state, dir, o) >> 19u) & 1u;
                    let n = atomicAdd(&tally[translucent], 1u);
                    if emit && !skipped {
                        let w0 = p.x | (p.y << 4u) | (p.z << 8u) | ((len - 1u) << 12u)
                            | ((h - 1u) << 16u) | (dir << 20u) | (((k >> 1u) & 1u) << 23u)
                            | (o << 24u) | (((k >> 27u) & 1u) << 25u) | ((key.y & 63u) << 26u);
                        let w1 = state | (((k >> 19u) & 255u) << 17u) | ((key.y >> 6u) << 25u)
                            | ((k >> 28u) << 27u);
                        quads[offsets[job * 12u + dir * 2u + translucent] + n] = vec2<u32>(w0, w1);
                    }
                }
            }
        }
        workgroupBarrier();
    }
    if !emit && lid < 2u {
        counts[job * 12u + dir * 2u + lid] = atomicLoad(&tally[lid]);
    }
}

@compute @workgroup_size(256)
fn count_main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let group = wg.y * 32768u + wg.x;
    if group < params.jobs * 6u {
        mesh_group(group, lid, false);
    }
}

@compute @workgroup_size(256)
fn emit_main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let group = wg.y * 32768u + wg.x;
    if group < params.jobs * 6u {
        mesh_group(group, lid, true);
    }
}
