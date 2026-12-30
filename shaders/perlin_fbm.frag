#version 330 core

in vec2 v_uv;
out vec4 frag_color;

uniform vec2 u_resolution;
uniform int u_seed;
uniform float u_time;
uniform float u_anim_speed;
uniform float u_scale;
uniform int u_octaves;
uniform float u_persistence;
uniform float u_lacunarity;
uniform int u_ridge;
uniform float u_offset_x;
uniform float u_offset_y;
uniform float u_contrast;
uniform float u_brightness;
uniform int u_invert;
uniform int u_seamless;

const float TWO_PI = 6.28318530717958647692;
const float INV_U32 = 1.0 / 4294967296.0;
const float PERLIN_NORM = 1.41421356237; // sqrt(2) maps 2D gradient noise to [-1, 1]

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

ivec2 wrap_cell(ivec2 c, int period) {
    return ivec2(wrap_int(c.x, period), wrap_int(c.y, period));
}

vec2 grad2d(ivec2 cell, uint seed) {
    uint h = hash2d(cell, seed);
    float angle = float(h) * INV_U32 * TWO_PI;
    if (u_anim_speed > 0.001) {
        // Integer cycles per u_time in [0, 1) guarantee an exact seamless loop
        float cycles = max(1.0, floor(u_anim_speed + 0.5));
        float dir = ((h & 1u) == 0u) ? 1.0 : -1.0;
        angle += dir * u_time * TWO_PI * cycles;
    }
    return vec2(cos(angle), sin(angle));
}

vec2 quintic_fade(vec2 t) {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

float perlin2d(vec2 p, int period, int seamless, uint seed) {
    vec2 pi = floor(p);
    vec2 pf = p - pi;
    ivec2 i0 = ivec2(pi);
    ivec2 i1 = i0 + ivec2(1, 1);

    ivec2 c00 = ivec2(i0.x, i0.y);
    ivec2 c10 = ivec2(i1.x, i0.y);
    ivec2 c01 = ivec2(i0.x, i1.y);
    ivec2 c11 = ivec2(i1.x, i1.y);

    if (seamless == 1) {
        c00 = wrap_cell(c00, period);
        c10 = wrap_cell(c10, period);
        c01 = wrap_cell(c01, period);
        c11 = wrap_cell(c11, period);
    }

    float n00 = dot(grad2d(c00, seed), pf - vec2(0.0, 0.0));
    float n10 = dot(grad2d(c10, seed), pf - vec2(1.0, 0.0));
    float n01 = dot(grad2d(c01, seed), pf - vec2(0.0, 1.0));
    float n11 = dot(grad2d(c11, seed), pf - vec2(1.0, 1.0));

    vec2 u = quintic_fade(pf);
    float nx0 = mix(n00, n10, u.x);
    float nx1 = mix(n01, n11, u.x);
    return mix(nx0, nx1, u.y) * PERLIN_NORM;
}

void main() {
    vec2 uv = v_uv + vec2(u_offset_x, u_offset_y);
    int octaves = clamp(u_octaves, 1, 12);
    float freq = max(u_scale, 0.001);
    float lacunarity = max(u_lacunarity, 1.0);
    float persistence = clamp(u_persistence, 0.0, 1.0);

    float sum = 0.0;
    float amp = 1.0;
    float amp_sum = 0.0;
    uint base_seed = uint(u_seed);

    for (int i = 0; i < octaves; ++i) {
        uint oct_seed = base_seed + uint(i) * 1013u;
        float sample_val;
        if (u_seamless == 1) {
            int period = max(1, int(floor(freq + 0.5)));
            sample_val = perlin2d(uv * float(period), period, 1, oct_seed);
        } else {
            sample_val = perlin2d(uv * freq, 1, 0, oct_seed);
        }

        if (u_ridge == 1) {
            float ridge = 1.0 - abs(sample_val);
            sum += (ridge * ridge) * amp;
        } else {
            sum += sample_val * amp;
        }

        amp_sum += amp;
        amp *= persistence;
        freq *= lacunarity;
    }

    float normalized = (amp_sum > 0.0) ? (sum / amp_sum) : 0.0;
    float v = (u_ridge == 1) ? normalized : (0.5 + 0.5 * normalized);

    v = (v - 0.5) * u_contrast + 0.5 + u_brightness;
    if (u_invert == 1) {
        v = 1.0 - v;
    }
    v = clamp(v, 0.0, 1.0);

    frag_color = vec4(v, v, v, 1.0);
}
