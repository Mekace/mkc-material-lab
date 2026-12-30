#version 330 core

in vec2 v_uv;
out vec4 frag_color;

uniform sampler2D u_svg_tex;
uniform sampler2D u_svg_bevel;
uniform int u_has_svg;
uniform int u_seed;
uniform int u_output_mode;     // 0: Crisp Mask, 1: Embossed Badge (Height), 2: Worn Decal (Alpha)
uniform float u_scale;
uniform float u_rotation;      // degrees (-180..180)
uniform float u_offset_x;
uniform float u_offset_y;
uniform int u_tile_repeat;     // 0: Single centered, 1: Repeating pattern
uniform float u_bevel_curve;   // 0.25..3.0
uniform float u_emboss_height; // 0.1..1.0
uniform float u_wear_amount;   // 0.0..1.0
uniform float u_wear_scale;    // 2.0..48.0
uniform vec3 u_decal_color;
uniform int u_invert;

const float DEG2RAD = 0.017453292519943295;
const float INV_U32 = 1.0 / 4294967295.0;

uint hash_u32(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

float value_noise(vec2 p, uint seed) {
    vec2 pi = floor(p);
    vec2 pf = p - pi;
    vec2 u = pf * pf * (3.0 - 2.0 * pf);
    ivec2 i0 = ivec2(pi);

    float n00 = float(hash_u32(uint(i0.x) ^ hash_u32(uint(i0.y) ^ seed))) * INV_U32;
    float n10 = float(hash_u32(uint(i0.x + 1) ^ hash_u32(uint(i0.y) ^ seed))) * INV_U32;
    float n01 = float(hash_u32(uint(i0.x) ^ hash_u32(uint(i0.y + 1) ^ seed))) * INV_U32;
    float n11 = float(hash_u32(uint(i0.x + 1) ^ hash_u32(uint(i0.y + 1) ^ seed))) * INV_U32;

    return mix(mix(n00, n10, u.x), mix(n01, n11, u.x), u.y);
}

float wear_fbm(vec2 uv, float scale, uint seed) {
    float sum = 0.0;
    float amp = 0.5;
    float freq = max(scale, 1.0);
    for (int i = 0; i < 4; ++i) {
        sum += value_noise(uv * freq, seed + uint(i) * 733u) * amp;
        freq *= 2.05;
        amp *= 0.5;
    }
    return clamp(sum / 0.9375, 0.0, 1.0);
}

vec2 transform_uv(vec2 uv) {
    vec2 shifted = uv - vec2(0.5) - vec2(u_offset_x, u_offset_y);
    float rad = -u_rotation * DEG2RAD;
    float cs = cos(rad);
    float sn = sin(rad);
    vec2 rotated = mat2(cs, -sn, sn, cs) * shifted;
    vec2 scaled = rotated / max(u_scale, 0.05) + vec2(0.5);
    return scaled;
}

void main() {
    if (u_has_svg == 0) {
        // Architectural vector placeholder cross when no .svg file is loaded yet
        vec2 c = abs(v_uv - 0.5);
        float border = step(0.42, max(c.x, c.y)) - step(0.44, max(c.x, c.y));
        float cross_mark = step(min(c.x, c.y), 0.008) * step(max(c.x, c.y), 0.14);
        float v = clamp(0.10 + (border + cross_mark) * 0.25, 0.0, 1.0);
        frag_color = vec4(v, v, v, 1.0);
        return;
    }

    vec2 uv = transform_uv(v_uv);
    float in_bounds = 1.0;
    if (u_tile_repeat == 1) {
        uv = fract(uv);
    } else {
        in_bounds = step(0.0, uv.x) * step(uv.x, 1.0) * step(0.0, uv.y) * step(uv.y, 1.0);
    }

    vec4 svg_sample = texture(u_svg_tex, clamp(uv, 0.0, 1.0)) * in_bounds;
    vec4 bevel_sample = texture(u_svg_bevel, clamp(uv, 0.0, 1.0)) * in_bounds;

    float mask = clamp(svg_sample.a, 0.0, 1.0);
    float bevel_val = clamp(bevel_sample.a, 0.0, 1.0);

    if (u_invert == 1) {
        mask = 1.0 - mask;
        bevel_val = 1.0 - bevel_val;
    }

    // Procedural edge-biased wear & chipping noise
    float wear = clamp(u_wear_amount, 0.0, 1.0);
    float edge_zone = 1.0 - smoothstep(0.50, 0.94, bevel_val);
    float w_noise = wear_fbm(v_uv, u_wear_scale, uint(u_seed));
    float wear_thresh = clamp(0.90 - wear * (0.58 + 0.38 * edge_zone), 0.05, 0.96);
    float wear_cut = smoothstep(wear_thresh, min(wear_thresh + 0.08, 1.0), w_noise);
    float eroded_mask = mask * (1.0 - wear_cut * step(0.005, wear));

    if (u_output_mode == 1) {
        // Embossed Badge Height Map: crisp silhouette + smooth bevelled relief slope
        float slope = clamp((bevel_val - 0.44) / 0.56, 0.0, 1.0);
        float profile = pow(slope, clamp(u_bevel_curve, 0.25, 3.0));
        float h = clamp(eroded_mask * mix(0.28, 1.0, profile) * clamp(u_emboss_height, 0.05, 1.0), 0.0, 1.0);
        frag_color = vec4(h, h, h, 1.0);
        return;
    }

    if (u_output_mode == 2) {
        // Worn Decal with transparent alpha outside the worn vector shape
        frag_color = vec4(u_decal_color, clamp(eroded_mask, 0.0, 1.0));
        return;
    }

    // Mode 0: Crisp Vector Mask
    frag_color = vec4(eroded_mask, eroded_mask, eroded_mask, 1.0);
}
