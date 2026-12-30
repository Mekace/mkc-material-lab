#version 330 core

in vec2 v_uv;
out vec4 frag_color;

uniform vec2 u_resolution;
uniform int u_seed;
uniform int u_pattern;          // 0: Brick/Running Bond, 1: Grid/Tile, 2: Herringbone, 3: Hex
uniform int u_rows;
uniform int u_cols;
uniform float u_mortar_width;
uniform float u_bevel;
uniform float u_row_offset;
uniform float u_height_variation;
uniform float u_edge_wear;

const float TWO_PI = 6.28318530717958647692;
const float INV_U32 = 1.0 / 4294967296.0;
const float SQRT3 = 1.7320508075688772;

uint hash_u32(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

uint hash2d(ivec2 cell, uint seed) {
    uint hx = hash_u32(uint(cell.x) ^ seed);
    uint hy = hash_u32(uint(cell.y) ^ hx);
    return hash_u32(hy ^ (seed * 0x9e3779b9u));
}

int wrap_int(int x, int period) {
    int r = x - period * int(floor(float(x) / float(period)));
    if (r < 0) r += period;
    if (r >= period) r -= period;
    return r;
}

ivec2 wrap_cell_2d(ivec2 c, ivec2 period) {
    return ivec2(wrap_int(c.x, period.x), wrap_int(c.y, period.y));
}

vec2 grad2d(ivec2 cell, uint seed) {
    float angle = float(hash2d(cell, seed)) * INV_U32 * TWO_PI;
    return vec2(cos(angle), sin(angle));
}

vec2 quintic_fade(vec2 t) {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

float perlin_periodic(vec2 uv, int period, uint seed) {
    vec2 p = uv * float(period);
    vec2 pi = floor(p);
    vec2 pf = p - pi;
    ivec2 i0 = ivec2(pi);
    ivec2 i1 = i0 + ivec2(1, 1);

    ivec2 per = ivec2(period, period);
    float n00 = dot(grad2d(wrap_cell_2d(ivec2(i0.x, i0.y), per), seed), pf - vec2(0.0, 0.0));
    float n10 = dot(grad2d(wrap_cell_2d(ivec2(i1.x, i0.y), per), seed), pf - vec2(1.0, 0.0));
    float n01 = dot(grad2d(wrap_cell_2d(ivec2(i0.x, i1.y), per), seed), pf - vec2(0.0, 1.0));
    float n11 = dot(grad2d(wrap_cell_2d(ivec2(i1.x, i1.y), per), seed), pf - vec2(1.0, 1.0));

    vec2 u = quintic_fade(pf);
    return mix(mix(n00, n10, u.x), mix(n01, n11, u.x), u.y) * 1.41421356237;
}

float wear_fbm(vec2 uv, int base_period, uint seed) {
    float sum = 0.0;
    float amp = 0.55;
    float amp_sum = 0.0;
    int period = base_period;
    for (int i = 0; i < 3; ++i) {
        sum += perlin_periodic(uv, period, seed + uint(i) * 1597u) * amp;
        amp_sum += amp;
        amp *= 0.5;
        period *= 2;
    }
    return sum / max(amp_sum, 1e-5);
}

void main() {
    int rows = clamp(u_rows, 1, 64);
    int cols = clamp(u_cols, 1, 64);
    uint base_seed = uint(u_seed);

    float edge_dist = 0.0;  // 0.0 at mortar seam, up to 1.0 at tile interior
    ivec2 cell_id = ivec2(0, 0);

    if (u_pattern == 0 || u_pattern == 1) {
        // 0: Brick / Running Bond, 1: Grid / Tile
        float py = v_uv.y * float(rows);
        int row_idx = wrap_int(int(floor(py)), rows);
        float fy = fract(py);

        float shift = (u_pattern == 0) ? (float(row_idx) * u_row_offset) : 0.0;
        float px = v_uv.x * float(cols) + shift;
        int col_idx = wrap_int(int(floor(px)), cols);
        float fx = fract(px);

        cell_id = ivec2(col_idx, row_idx);

        float dx = min(fx, 1.0 - fx) * 2.0;
        float dy = min(fy, 1.0 - fy) * 2.0;
        float max_rc = float(max(rows, cols));
        // Equalize mortar pixel width across vertical and horizontal joints
        float d_x = dx * (max_rc / float(cols));
        float d_y = dy * (max_rc / float(rows));
        edge_dist = clamp(min(d_x, d_y), 0.0, 1.0);
    } else if (u_pattern == 2) {
        // 2: Herringbone (exact 2:1 toroidal periodic interlocking lattice)
        int nx = cols * 4;
        int ny = rows * 4;
        float gx = v_uv.x * float(nx);
        float gy = v_uv.y * float(ny);
        int ix = wrap_int(int(floor(gx)), nx);
        int iy = wrap_int(int(floor(gy)), ny);
        float fx = fract(gx);
        float fy = fract(gy);

        int s = wrap_int(ix + iy, 4);
        float bx, by, bw, bh;
        if (s == 0) {
            bx = fx;
            by = fy;
            bw = 2.0;
            bh = 1.0;
            cell_id = ivec2(ix, iy);
        } else if (s == 1) {
            bx = 1.0 + fx;
            by = fy;
            bw = 2.0;
            bh = 1.0;
            cell_id = ivec2(wrap_int(ix - 1, nx), iy);
        } else if (s == 2) {
            bx = fx;
            by = fy;
            bw = 1.0;
            bh = 2.0;
            cell_id = ivec2(ix, iy);
        } else {
            bx = fx;
            by = 1.0 + fy;
            bw = 1.0;
            bh = 2.0;
            cell_id = ivec2(ix, wrap_int(iy - 1, ny));
        }

        float d_x = min(bx, bw - bx);
        float d_y = min(by, bh - by);
        edge_dist = clamp(min(d_x, d_y) * 2.0, 0.0, 1.0);
    } else {
        // 3: Hex (dual-lattice toroidal periodic hexagon SDF)
        vec2 r = vec2(1.0, SQRT3);
        vec2 h = r * 0.5;
        vec2 p = vec2(v_uv.x * float(cols), v_uv.y * float(rows) * SQRT3);
        vec2 a = p - r * floor(p / r) - h;
        vec2 b = (p - h) - r * floor((p - h) / r) - h;
        vec2 gv = (dot(a, a) < dot(b, b)) ? a : b;

        vec2 raw_id = floor((p - gv) / h + 0.5);
        cell_id = ivec2(wrap_int(int(raw_id.x), cols * 2), wrap_int(int(raw_id.y), rows * 2));

        vec2 ap = abs(gv);
        float hex_d = max(ap.x, dot(ap, vec2(0.5, 0.86602540378)));
        edge_dist = clamp((0.5 - hex_d) * 2.0, 0.0, 1.0);
    }

    float mortar = clamp(u_mortar_width, 0.0, 0.45);
    float bevel = max(clamp(u_bevel, 0.0, 0.45), 1e-4);

    float wear_amt = clamp(u_edge_wear, 0.0, 1.0);
    float wear_n = 0.0;
    if (wear_amt > 1e-4) {
        int wear_period = max(8, max(rows, cols) * 4);
        wear_n = wear_fbm(v_uv, wear_period, base_seed + 7919u);
    }

    float wear_zone = smoothstep(mortar * 0.25, mortar + bevel + 0.22, edge_dist);
    float chipped_dist = edge_dist - wear_amt * 0.22 * (0.5 + 0.5 * wear_n) * wear_zone;
    float mask = smoothstep(mortar, mortar + bevel, chipped_dist);

    float cell_rnd = float(hash2d(cell_id, base_seed + 3571u)) * INV_U32;
    float tile_height = 1.0 - clamp(u_height_variation, 0.0, 1.0) * cell_rnd;
    float micro_grain = 1.0 - wear_amt * 0.07 * (0.5 + 0.5 * wear_n);

    float height = clamp(mask * tile_height * micro_grain, 0.0, 1.0);
    frag_color = vec4(height, height, height, 1.0);
}
