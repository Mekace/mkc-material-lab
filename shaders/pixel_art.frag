#version 330 core

in vec2 v_uv;
out vec4 frag_color;

uniform sampler2D u_input;
uniform sampler2D u_custom_palette;
uniform int u_custom_palette_size;
uniform vec2 u_resolution;
uniform int u_pixel_resolution; // 0: Canvas Native, 1: 16x16, 2: 32x32, 3: 64x64, 4: 128x128
uniform int u_dither_mode;      // 0: None, 1: Bayer 2x2, 2: Bayer 4x4, 3: Bayer 8x8
uniform float u_dither_strength;
uniform int u_palette_mode;     // 0: Uniform RGB, 1: Grayscale, 2: Game Boy DMG (4), 3: PICO-8 (16), 4: Endesga (16), 5: MKC Ember (8), 6: Custom (.hex/.gpl/.pal)
uniform int u_color_levels;
uniform float u_contrast;
uniform float u_brightness;

const float BAYER2[4] = float[4](
    0.0, 2.0,
    3.0, 1.0
);

const float BAYER4[16] = float[16](
     0.0,  8.0,  2.0, 10.0,
    12.0,  4.0, 14.0,  6.0,
     3.0, 11.0,  1.0,  9.0,
    15.0,  7.0, 13.0,  5.0
);

const float BAYER8[64] = float[64](
     0.0, 32.0,  8.0, 40.0,  2.0, 34.0, 10.0, 42.0,
    48.0, 16.0, 56.0, 24.0, 50.0, 18.0, 58.0, 26.0,
    12.0, 44.0,  4.0, 36.0, 14.0, 46.0,  6.0, 38.0,
    60.0, 28.0, 52.0, 20.0, 62.0, 30.0, 54.0, 22.0,
     3.0, 35.0, 11.0, 43.0,  1.0, 33.0,  9.0, 41.0,
    51.0, 19.0, 59.0, 27.0, 49.0, 17.0, 57.0, 25.0,
    15.0, 47.0,  7.0, 39.0, 13.0, 45.0,  5.0, 37.0,
    63.0, 31.0, 55.0, 23.0, 61.0, 29.0, 53.0, 21.0
);

// Curated mathematical palettes (no external API/downloads)
const vec3 PAL_GB[4] = vec3[4](
    vec3(0.059, 0.220, 0.059), // #0F380F
    vec3(0.188, 0.384, 0.188), // #306230
    vec3(0.545, 0.675, 0.059), // #8BAC0F
    vec3(0.608, 0.737, 0.059)  // #9BBC0F
);

const vec3 PAL_PICO8[16] = vec3[16](
    vec3(0.000, 0.000, 0.000),
    vec3(0.114, 0.169, 0.325),
    vec3(0.494, 0.145, 0.325),
    vec3(0.000, 0.529, 0.318),
    vec3(0.671, 0.322, 0.212),
    vec3(0.373, 0.341, 0.310),
    vec3(0.761, 0.765, 0.780),
    vec3(1.000, 0.945, 0.910),
    vec3(1.000, 0.000, 0.302),
    vec3(1.000, 0.639, 0.000),
    vec3(1.000, 0.925, 0.153),
    vec3(0.000, 0.894, 0.212),
    vec3(0.161, 0.678, 1.000),
    vec3(0.514, 0.463, 0.612),
    vec3(1.000, 0.467, 0.659),
    vec3(1.000, 0.800, 0.667)
);

const vec3 PAL_ENDESGA16[16] = vec3[16](
    vec3(0.094, 0.078, 0.145),
    vec3(0.149, 0.169, 0.267),
    vec3(0.227, 0.267, 0.400),
    vec3(0.353, 0.412, 0.533),
    vec3(0.545, 0.608, 0.706),
    vec3(0.753, 0.796, 0.863),
    vec3(1.000, 1.000, 1.000),
    vec3(0.894, 0.231, 0.267),
    vec3(0.969, 0.463, 0.133),
    vec3(0.996, 0.682, 0.204),
    vec3(0.996, 0.906, 0.380),
    vec3(0.388, 0.780, 0.302),
    vec3(0.243, 0.537, 0.282),
    vec3(0.000, 0.600, 0.859),
    vec3(0.071, 0.306, 0.537),
    vec3(0.710, 0.314, 0.533)
);

// MKC signature palette: Space Black -> Warm Slate -> Burnt Orange -> Mellow White
const vec3 PAL_MKC_EMBER[8] = vec3[8](
    vec3(0.031, 0.035, 0.051), // #08090D Space Black
    vec3(0.102, 0.118, 0.169), // #1A1E2B Deep Slate
    vec3(0.227, 0.247, 0.322), // #3A3F52 Cool Slate
    vec3(0.451, 0.212, 0.114), // #73361D Dark Rust
    vec3(0.761, 0.255, 0.047), // #C2410C Deep Ember
    vec3(0.918, 0.345, 0.047), // #EA580C Burnt Orange
    vec3(0.984, 0.573, 0.235), // #FB923C Warm Glow
    vec3(0.945, 0.929, 0.902)  // #F1EDE6 Mellow White
);

float bayer_threshold(ivec2 cell, int mode) {
    if (mode == 1) {
        int x = cell.x & 1;
        int y = cell.y & 1;
        return (BAYER2[y * 2 + x] + 0.5) / 4.0;
    }
    if (mode == 2) {
        int x = cell.x & 3;
        int y = cell.y & 3;
        return (BAYER4[y * 4 + x] + 0.5) / 16.0;
    }
    if (mode == 3) {
        int x = cell.x & 7;
        int y = cell.y & 7;
        return (BAYER8[y * 8 + x] + 0.5) / 64.0;
    }
    return 0.5;
}

float color_dist_sq(vec3 a, vec3 b) {
    vec3 d = a - b;
    // Perceptual RGB weights (approximates human sensitivity)
    return dot(d * d, vec3(2.0, 4.0, 3.0));
}

vec3 match_gb(vec3 col) {
    float l = dot(col, vec3(0.299, 0.587, 0.114));
    int idx = clamp(int(floor(l * 4.0)), 0, 3);
    return PAL_GB[idx];
}

vec3 match_mkc(vec3 col) {
    float best_d = 1e9;
    vec3 best = PAL_MKC_EMBER[0];
    for (int i = 0; i < 8; ++i) {
        float d = color_dist_sq(col, PAL_MKC_EMBER[i]);
        if (d < best_d) {
            best_d = d;
            best = PAL_MKC_EMBER[i];
        }
    }
    return best;
}

vec3 match_pico8(vec3 col) {
    float best_d = 1e9;
    vec3 best = PAL_PICO8[0];
    for (int i = 0; i < 16; ++i) {
        float d = color_dist_sq(col, PAL_PICO8[i]);
        if (d < best_d) {
            best_d = d;
            best = PAL_PICO8[i];
        }
    }
    return best;
}

vec3 match_endesga(vec3 col) {
    float best_d = 1e9;
    vec3 best = PAL_ENDESGA16[0];
    for (int i = 0; i < 16; ++i) {
        float d = color_dist_sq(col, PAL_ENDESGA16[i]);
        if (d < best_d) {
            best_d = d;
            best = PAL_ENDESGA16[i];
        }
    }
    return best;
}

vec3 match_custom(vec3 col) {
    int count = clamp(u_custom_palette_size, 1, 256);
    float best_d = 1e9;
    vec3 best = texelFetch(u_custom_palette, ivec2(0, 0), 0).rgb;
    for (int i = 0; i < count; ++i) {
        vec3 candidate = texelFetch(u_custom_palette, ivec2(i, 0), 0).rgb;
        float d = color_dist_sq(col, candidate);
        if (d < best_d) {
            best_d = d;
            best = candidate;
        }
    }
    return best;
}

vec2 resolve_grid() {
    if (u_pixel_resolution == 1) return vec2(16.0, 16.0);
    if (u_pixel_resolution == 2) return vec2(32.0, 32.0);
    if (u_pixel_resolution == 3) return vec2(64.0, 64.0);
    if (u_pixel_resolution == 4) return vec2(128.0, 128.0);
    return max(u_resolution, vec2(1.0));
}

void main() {
    // 1. Nearest-Neighbor quantized pixel-grid sampling
    vec2 grid = resolve_grid();
    vec2 cell_f = floor(v_uv * grid);
    vec2 snapped_uv = (cell_f + 0.5) / grid;
    vec4 src = texture(u_input, snapped_uv);

    vec3 col = clamp((src.rgb - 0.5) * u_contrast + 0.5 + u_brightness, 0.0, 1.0);

    // 2. Bayer Ordered Dithering offset aligned to exact pixel-art cells
    ivec2 cell = ivec2(cell_f);
    float bayer = bayer_threshold(cell, u_dither_mode) - 0.5;
    float dither_amt = (u_dither_mode == 0) ? 0.0 : clamp(u_dither_strength, 0.0, 1.0);

    float levels = max(float(u_color_levels), 2.0);
    vec3 out_rgb;

    if (u_palette_mode == 0) {
        // Uniform RGB quantization
        float step_size = 1.0 / (levels - 1.0);
        vec3 dithered = clamp(col + vec3(bayer * dither_amt * step_size), 0.0, 1.0);
        out_rgb = floor(dithered * (levels - 1.0) + 0.5) / (levels - 1.0);
    } else if (u_palette_mode == 1) {
        // Grayscale stepped quantization
        float l = dot(col, vec3(0.299, 0.587, 0.114));
        float step_size = 1.0 / (levels - 1.0);
        float dl = clamp(l + bayer * dither_amt * step_size, 0.0, 1.0);
        float q = floor(dl * (levels - 1.0) + 0.5) / (levels - 1.0);
        out_rgb = vec3(q);
    } else if (u_palette_mode == 2) {
        // Game Boy DMG 4-tone
        float l = dot(col, vec3(0.299, 0.587, 0.114));
        float dl = clamp(l + bayer * dither_amt * 0.34, 0.0, 0.9999);
        out_rgb = match_gb(vec3(dl));
    } else if (u_palette_mode == 3) {
        vec3 dithered = clamp(col + vec3(bayer * dither_amt * 0.20), 0.0, 1.0);
        out_rgb = match_pico8(dithered);
    } else if (u_palette_mode == 4) {
        vec3 dithered = clamp(col + vec3(bayer * dither_amt * 0.20), 0.0, 1.0);
        out_rgb = match_endesga(dithered);
    } else if (u_palette_mode == 5) {
        vec3 dithered = clamp(col + vec3(bayer * dither_amt * 0.24), 0.0, 1.0);
        out_rgb = match_mkc(dithered);
    } else if (u_palette_mode == 6 && u_custom_palette_size > 0) {
        float spread = clamp(1.2 / sqrt(float(max(u_custom_palette_size, 2))), 0.08, 0.36);
        vec3 dithered = clamp(col + vec3(bayer * dither_amt * spread), 0.0, 1.0);
        out_rgb = match_custom(dithered);
    } else {
        vec3 dithered = clamp(col + vec3(bayer * dither_amt * 0.24), 0.0, 1.0);
        out_rgb = match_mkc(dithered);
    }

    frag_color = vec4(out_rgb, src.a);
}
