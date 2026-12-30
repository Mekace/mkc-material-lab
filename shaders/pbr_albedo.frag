#version 330 core

in vec2 v_uv;
out vec4 frag_color;

uniform sampler2D u_source;
uniform int u_output_mode;        // 0: Albedo, 1: Metallic
uniform float u_tint_strength;    // 0.0: direct source color, 1.0: full dark->light height ramp
uniform vec3 u_color_dark;
uniform vec3 u_color_light;
uniform float u_metallic_base;

float luminance(vec3 c) {
    return dot(c, vec3(0.299, 0.587, 0.114));
}

void main() {
    vec4 src = texture(u_source, v_uv);

    if (u_output_mode == 1) {
        float m = clamp(u_metallic_base, 0.0, 1.0);
        frag_color = vec4(m, m, m, 1.0);
        return;
    }

    float h = clamp(luminance(src.rgb), 0.0, 1.0);
    vec3 tinted = mix(u_color_dark, u_color_light, h);
    vec3 albedo = mix(clamp(src.rgb, 0.0, 1.0), tinted, clamp(u_tint_strength, 0.0, 1.0));
    frag_color = vec4(albedo, src.a);
}
