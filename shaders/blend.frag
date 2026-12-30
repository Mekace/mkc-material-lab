#version 330 core

in vec2 v_uv;
out vec4 frag_color;

uniform sampler2D u_base;
uniform sampler2D u_top;
uniform int u_blend_mode;       // 0:Normal, 1:Multiply, 2:Add, 3:Screen, 4:Overlay, 5:Height Blend
uniform float u_opacity;
uniform float u_height_contrast;
uniform int u_has_base;
uniform int u_is_filter;

float luminance(vec3 c) {
    return dot(c, vec3(0.299, 0.587, 0.114));
}

vec3 overlay_blend(vec3 base, vec3 top) {
    vec3 low = 2.0 * base * top;
    vec3 high = 1.0 - 2.0 * (1.0 - base) * (1.0 - top);
    return mix(low, high, step(vec3(0.5), base));
}

vec3 height_blend(vec3 base, vec3 top, float contrast) {
    float h_base = luminance(base);
    float h_top = luminance(top);
    float depth = max(contrast, 0.001);
    float ma = max(h_base, h_top) - depth;
    float w_base = max(h_base - ma, 0.0);
    float w_top = max(h_top - ma, 0.0);
    float denom = max(w_base + w_top, 1e-6);
    return (base * w_base + top * w_top) / denom;
}

void main() {
    vec4 top = texture(u_top, v_uv);
    float opacity = clamp(u_opacity, 0.0, 1.0);

    if (u_has_base == 0) {
        float out_a = clamp(top.a * opacity, 0.0, 1.0);
        frag_color = vec4(top.rgb, out_a);
        return;
    }

    vec4 base = texture(u_base, v_uv);
    vec3 blended = top.rgb;

    if (u_blend_mode == 1) {
        // Multiply
        blended = base.rgb * top.rgb;
    } else if (u_blend_mode == 2) {
        // Add (preserves >1.0 float32 headroom in RGBA32F FBO)
        blended = base.rgb + top.rgb;
    } else if (u_blend_mode == 3) {
        // Screen
        blended = 1.0 - (1.0 - base.rgb) * (1.0 - top.rgb);
    } else if (u_blend_mode == 4) {
        // Overlay
        blended = overlay_blend(base.rgb, top.rgb);
    } else if (u_blend_mode == 5) {
        // Height Blend
        blended = height_blend(base.rgb, top.rgb, u_height_contrast);
    }

    if (u_is_filter == 1) {
        // Filter layers perform wet/dry RGBA interpolation so transparent outputs
        // (Alpha Grunge / Halftone Cutout) cleanly preserve alpha = 0.0.
        if (u_blend_mode == 0) {
            frag_color = mix(base, top, opacity);
        } else {
            vec3 out_rgb = mix(base.rgb, blended, opacity);
            float out_a = mix(base.a, top.a, opacity);
            frag_color = vec4(out_rgb, out_a);
        }
        return;
    }

    float eff_alpha = clamp(top.a * opacity, 0.0, 1.0);
    vec3 out_rgb = mix(base.rgb, blended, eff_alpha);
    float out_a = eff_alpha + base.a * (1.0 - eff_alpha);

    frag_color = vec4(out_rgb, out_a);
}
