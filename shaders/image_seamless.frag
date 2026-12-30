#version 330 core

in vec2 v_uv;
out vec4 frag_color;

uniform sampler2D u_source;
uniform int u_has_image;
uniform float u_scale;
uniform float u_offset_x;
uniform float u_offset_y;
uniform int u_auto_seamless;
uniform float u_seam_blend;
uniform float u_blend_sharpness;
uniform float u_contrast;
uniform float u_brightness;
uniform int u_grayscale;

float luminance(vec3 c) {
    return dot(c, vec3(0.299, 0.587, 0.114));
}

// Luminance-aware seam transition with zero perturbation at mask==0 and mask==1,
// preserving exact mathematical C1 seamlessness at all tile boundaries.
vec4 smart_mix(vec4 a, vec4 b, float mask, float sharpness) {
    float env = mask * (1.0 - mask) * 4.0;
    float diff = (luminance(b.rgb) - luminance(a.rgb)) * sharpness * env;
    float t = clamp(mask + diff, 0.0, 1.0);
    return mix(a, b, t);
}

void main() {
    if (u_has_image == 0) {
        // Subtle technical placeholder checker when no image file is selected yet
        vec2 grid = floor(v_uv * 16.0);
        float chk = mod(grid.x + grid.y, 2.0);
        float v = mix(0.14, 0.22, chk);
        frag_color = vec4(v, v, v, 1.0);
        return;
    }

    float scale = max(u_scale, 0.05);
    vec2 uv = fract(v_uv * scale + vec2(u_offset_x, u_offset_y));

    vec4 col;
    if (u_auto_seamless == 0) {
        col = texture(u_source, uv);
    } else {
        // 4-quadrant offset + edge blending: guaranteed seamless across all edges and corners
        float feather = clamp(u_seam_blend, 0.02, 0.5) * 2.0;
        float sharp = clamp(u_blend_sharpness, 0.0, 1.0) * 0.65;

        float tx = abs(uv.x - 0.5) * 2.0;
        float ty = abs(uv.y - 0.5) * 2.0;
        float mx = smoothstep(1.0 - feather, 1.0, tx);
        float my = smoothstep(1.0 - feather, 1.0, ty);

        vec4 c00 = texture(u_source, uv);
        vec4 c10 = texture(u_source, fract(uv + vec2(0.5, 0.0)));
        vec4 c01 = texture(u_source, fract(uv + vec2(0.0, 0.5)));
        vec4 c11 = texture(u_source, fract(uv + vec2(0.5, 0.5)));

        vec4 row0 = smart_mix(c00, c10, mx, sharp);
        vec4 row1 = smart_mix(c01, c11, mx, sharp);
        col = smart_mix(row0, row1, my, sharp);
    }

    vec3 rgb = (col.rgb - 0.5) * u_contrast + 0.5 + u_brightness;
    if (u_grayscale == 1) {
        float g = luminance(rgb);
        rgb = vec3(g);
    }
    rgb = clamp(rgb, 0.0, 1.0);

    frag_color = vec4(rgb, col.a);
}
