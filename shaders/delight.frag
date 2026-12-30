#version 330 core

in vec2 v_uv;
out vec4 frag_color;

uniform sampler2D u_source;
uniform sampler2D u_lowpass;
uniform float u_mean_luma;
uniform float u_delight_strength;
uniform float u_highlight_suppress;
uniform float u_shadow_lift;

float luminance(vec3 c) {
    return dot(c, vec3(0.299, 0.587, 0.114));
}

void main() {
    vec4 src = texture(u_source, v_uv);
    vec4 low = texture(u_lowpass, v_uv);

    vec3 col = src.rgb;

    // 1. Frequency Separation / High-Pass De-Lighting
    // Removes low-frequency uneven shadows & illumination falloff while keeping
    // surface micro-detail and chromaticity intact.
    float strength = clamp(u_delight_strength, 0.0, 1.0);
    if (strength > 0.001) {
        float l_low = luminance(low.rgb);
        float target_luma = clamp(u_mean_luma, 0.08, 0.92);

        // Multiplicative illumination normalization for lit areas
        float ratio_gain = clamp(target_luma / max(l_low, 0.04), 0.30, 3.0);
        vec3 delit_ratio = col * ratio_gain;

        // Bounded additive high-pass fallback inside very deep shadows to prevent noise spikes
        vec3 delit_add = col - low.rgb + vec3(target_luma);
        float blend_to_ratio = smoothstep(0.02, 0.14, l_low);
        vec3 delit = mix(delit_add, delit_ratio, blend_to_ratio);

        col = mix(col, delit, strength);
    }

    // 2. Specular Highlight / Glare Suppression (soft-knee roll-off)
    float hl = clamp(u_highlight_suppress, 0.0, 1.0);
    if (hl > 0.001) {
        float l_cur = luminance(col);
        float shoulder = mix(0.86, 0.62, hl);
        if (l_cur > shoulder) {
            float excess = l_cur - shoulder;
            float compressed = shoulder + excess / (1.0 + excess * (2.5 + 6.0 * hl));
            float scale = compressed / max(l_cur, 1e-4);
            col *= mix(1.0, scale, hl);
        }
    }

    // 3. Deep Shadow Recovery (toe lift weighted toward dark crevices)
    float sh = clamp(u_shadow_lift, 0.0, 1.0);
    if (sh > 0.001) {
        float l_cur = clamp(luminance(col), 0.0, 1.0);
        float shadow_weight = pow(1.0 - l_cur, 2.2);
        vec3 lifted = col + vec3(shadow_weight * sh * 0.42);
        col = mix(col, lifted, 0.85);
    }

    frag_color = vec4(clamp(col, 0.0, 1.0), src.a);
}
