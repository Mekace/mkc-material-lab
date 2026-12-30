#version 330 core

in vec2 v_uv;
out vec4 frag_color;

uniform sampler2D u_input;
uniform vec2 u_resolution;
uniform int u_seed;
uniform float u_intensity;
uniform float u_grain_size;
uniform float u_color_grain;
uniform float u_midtone_weight;
uniform float u_contrast;

const float INV_U32 = 1.0 / 4294967295.0;

uint hash_u32(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

float hash_cell(ivec2 c, uint seed) {
    uint hx = hash_u32(uint(c.x) ^ seed);
    uint hy = hash_u32(uint(c.y) ^ hx);
    return float(hash_u32(hy ^ (seed * 0x9e3779b9u))) * INV_U32;
}

// Triangular zero-mean grain sample in [-1, 1] with smooth clump interpolation
float sample_grain(vec2 p, uint seed) {
    vec2 pi = floor(p);
    vec2 pf = p - pi;
    vec2 u = pf * pf * (3.0 - 2.0 * pf);
    ivec2 c0 = ivec2(pi);

    float n00 = hash_cell(c0, seed) + hash_cell(c0, seed + 17u) - 1.0;
    float n10 = hash_cell(c0 + ivec2(1, 0), seed) + hash_cell(c0 + ivec2(1, 0), seed + 17u) - 1.0;
    float n01 = hash_cell(c0 + ivec2(0, 1), seed) + hash_cell(c0 + ivec2(0, 1), seed + 17u) - 1.0;
    float n11 = hash_cell(c0 + ivec2(1, 1), seed) + hash_cell(c0 + ivec2(1, 1), seed + 17u) - 1.0;

    return mix(mix(n00, n10, u.x), mix(n01, n11, u.x), u.y);
}

void main() {
    vec4 src = texture(u_input, v_uv);
    vec3 col = clamp((src.rgb - 0.5) * u_contrast + 0.5, 0.0, 1.0);
    float luma = dot(col, vec3(0.299, 0.587, 0.114));

    float size = max(u_grain_size, 0.5);
    vec2 grain_coord = (v_uv * u_resolution) / size;
    uint base_seed = uint(u_seed);

    float mono = sample_grain(grain_coord, base_seed + 101u);
    vec3 chroma = vec3(
        sample_grain(grain_coord, base_seed + 313u),
        sample_grain(grain_coord, base_seed + 617u),
        sample_grain(grain_coord, base_seed + 919u)
    );
    vec3 grain = mix(vec3(mono), chroma, clamp(u_color_grain, 0.0, 1.0));

    // Photographic silver-halide midtone response curve
    float midtone_curve = clamp(4.0 * luma * (1.0 - luma) + 0.18, 0.0, 1.0);
    float response = mix(1.0, midtone_curve, clamp(u_midtone_weight, 0.0, 1.0));

    vec3 out_rgb = clamp(col + grain * clamp(u_intensity, 0.0, 1.0) * 0.45 * response, 0.0, 1.0);
    frag_color = vec4(out_rgb, src.a);
}
