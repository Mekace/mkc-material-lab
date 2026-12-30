#version 330 core

in vec2 v_uv;
out vec4 frag_color;

uniform sampler2D u_input;
uniform vec2 u_resolution;
uniform int u_seed;
uniform float u_time;
uniform float u_intensity;
uniform float u_scale;
uniform int u_octaves;
uniform float u_angle;
uniform float u_anisotropy;
uniform float u_anim_speed;

const float TWO_PI = 6.28318530717958647692;
const float INV_U32 = 1.0 / 4294967296.0;
const float PERLIN_NORM = 1.41421356237;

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
    float ang = float(h) * INV_U32 * TWO_PI;
    if (u_anim_speed > 0.001) {
        float cycles = max(1.0, floor(u_anim_speed + 0.5));
        float dir = ((h & 1u) == 0u) ? 1.0 : -1.0;
        ang += dir * u_time * TWO_PI * cycles;
    }
    return vec2(cos(ang), sin(ang));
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

    float n00 = dot(grad2d(wrap_cell(ivec2(i0.x, i0.y), period), seed), pf - vec2(0.0, 0.0));
    float n10 = dot(grad2d(wrap_cell(ivec2(i1.x, i0.y), period), seed), pf - vec2(1.0, 0.0));
    float n01 = dot(grad2d(wrap_cell(ivec2(i0.x, i1.y), period), seed), pf - vec2(0.0, 1.0));
    float n11 = dot(grad2d(wrap_cell(ivec2(i1.x, i1.y), period), seed), pf - vec2(1.0, 1.0));

    vec2 u = quintic_fade(pf);
    return mix(mix(n00, n10, u.x), mix(n01, n11, u.x), u.y) * PERLIN_NORM;
}

float fbm_periodic(vec2 uv, int base_period, int octaves, uint seed) {
    float sum = 0.0;
    float amp = 1.0;
    float amp_sum = 0.0;
    int period = base_period;
    for (int i = 0; i < octaves; ++i) {
        sum += perlin_periodic(uv, period, seed + uint(i) * 1013u) * amp;
        amp_sum += amp;
        amp *= 0.5;
        period *= 2;
    }
    return (amp_sum > 0.0) ? (sum / amp_sum) : 0.0;
}

void main() {
    int octaves = clamp(u_octaves, 1, 8);
    int base_period = max(1, int(floor(max(u_scale, 1.0) + 0.5)));
    uint base_seed = uint(u_seed);

    float nx = fbm_periodic(v_uv, base_period, octaves, base_seed + 17u);
    float ny = fbm_periodic(v_uv, base_period, octaves, base_seed + 4099u);

    // Anisotropy compresses cross-flow distortion for directional wood/marble grain
    float aniso = clamp(u_anisotropy, 0.0, 1.0);
    vec2 local_disp = vec2(nx, ny * (1.0 - aniso));

    float rad = radians(u_angle);
    float c = cos(rad);
    float s = sin(rad);
    vec2 disp = vec2(
        c * local_disp.x - s * local_disp.y,
        s * local_disp.x + c * local_disp.y
    );

    vec2 warped_uv = fract(v_uv + disp * u_intensity);
    frag_color = texture(u_input, warped_uv);
}
