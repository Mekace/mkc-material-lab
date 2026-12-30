#version 330 core

in vec2 v_uv;
out vec4 frag_color;

uniform vec2 u_resolution;
uniform int u_seed;
uniform float u_time;
uniform float u_anim_speed;
uniform float u_scale;
uniform float u_jitter;
uniform int u_mode;       // 0: F1, 1: F2, 2: F2-F1, 3: Edge Distance, 4: Cell ID
uniform int u_metric;     // 0: Euclidean, 1: Manhattan, 2: Chebyshev
uniform float u_offset_x;
uniform float u_offset_y;
uniform float u_contrast;
uniform float u_brightness;
uniform int u_invert;
uniform int u_seamless;

const float INV_U32 = 1.0 / 4294967295.0;
const float TWO_PI = 6.28318530717958647692;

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

vec2 hash2d_vec2(ivec2 cell, uint seed) {
    uint h1 = hash2d(cell, seed);
    uint h2 = hash2d(cell, seed ^ 0x68bc21ebu);
    return vec2(float(h1) * INV_U32, float(h2) * INV_U32);
}

int wrap_int(int x, int period) {
    int r = x - period * int(floor(float(x) / float(period)));
    if (r < 0) r += period;
    if (r >= period) r -= period;
    return r;
}

ivec2 wrap_cell(ivec2 c, int period) {
    return ivec2(wrap_int(c.x, period), wrap_int(c.y, period));
}

vec2 feature_point(ivec2 lookup, uint seed, float jitter) {
    vec2 rand_pt = hash2d_vec2(lookup, seed);
    vec2 base = mix(vec2(0.5), rand_pt, jitter);
    if (u_anim_speed > 0.001) {
        float cycles = max(1.0, floor(u_anim_speed + 0.5));
        float phase = float(hash2d(lookup, seed ^ 0x3c6ef372u)) * INV_U32 * TWO_PI;
        phase += u_time * TWO_PI * cycles;
        vec2 orbit = vec2(cos(phase), sin(phase)) * (0.20 * jitter);
        base = clamp(base + orbit, vec2(0.04), vec2(0.96));
    }
    return base;
}

float calc_distance(vec2 d, int metric) {
    if (metric == 1) {
        return abs(d.x) + abs(d.y);
    }
    if (metric == 2) {
        return max(abs(d.x), abs(d.y));
    }
    return length(d);
}

void main() {
    vec2 uv = v_uv + vec2(u_offset_x, u_offset_y);
    int period = max(1, int(floor(u_scale + 0.5)));
    float effective_scale = (u_seamless == 1) ? float(period) : max(u_scale, 0.001);

    vec2 p = uv * effective_scale;
    vec2 pi = floor(p);
    vec2 pf = p - pi;
    ivec2 base_cell = ivec2(pi);

    uint seed = uint(u_seed);
    float jitter = clamp(u_jitter, 0.0, 1.0);
    // Edge Distance requires Euclidean Voronoi bisectors
    int active_metric = (u_mode == 3) ? 0 : u_metric;

    float d1 = 1e9;
    float d2 = 1e9;
    vec2 best_diff = vec2(0.0);
    ivec2 best_offset = ivec2(0);
    ivec2 best_lookup = ivec2(0);

    // Pass 1: Locate closest (F1) and second-closest (F2) feature points
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            ivec2 offset = ivec2(dx, dy);
            ivec2 neighbor = base_cell + offset;
            ivec2 lookup = (u_seamless == 1) ? wrap_cell(neighbor, period) : neighbor;

            vec2 feature = feature_point(lookup, seed, jitter);
            vec2 diff = vec2(float(dx), float(dy)) + feature - pf;
            float dist = calc_distance(diff, active_metric);

            if (dist < d1) {
                d2 = d1;
                d1 = dist;
                best_diff = diff;
                best_offset = offset;
                best_lookup = lookup;
            } else if (dist < d2) {
                d2 = dist;
            }
        }
    }

    float v = d1;
    if (u_mode == 1) {
        v = d2 * 0.7;
    } else if (u_mode == 2) {
        v = d2 - d1;
    } else if (u_mode == 3) {
        // Pass 2: Exact perpendicular distance to nearest Voronoi cell border
        float min_edge = 1e9;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                ivec2 rel = best_offset + ivec2(dx, dy);
                ivec2 neighbor = base_cell + rel;
                ivec2 lookup = (u_seamless == 1) ? wrap_cell(neighbor, period) : neighbor;

                vec2 feature = feature_point(lookup, seed, jitter);
                vec2 r = vec2(float(rel.x), float(rel.y)) + feature - pf;
                vec2 delta = r - best_diff;
                float len_sq = dot(delta, delta);
                if (len_sq > 1e-6) {
                    float edge_d = dot(0.5 * (best_diff + r), normalize(delta));
                    min_edge = min(min_edge, max(0.0, edge_d));
                }
            }
        }
        v = min_edge * 1.8;
    } else if (u_mode == 4) {
        v = float(hash2d(best_lookup, seed + 7919u)) * INV_U32;
    }

    v = (v - 0.5) * u_contrast + 0.5 + u_brightness;
    if (u_invert == 1) {
        v = 1.0 - v;
    }
    v = clamp(v, 0.0, 1.0);

    frag_color = vec4(v, v, v, 1.0);
}
