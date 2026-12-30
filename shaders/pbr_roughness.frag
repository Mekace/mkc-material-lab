#version 330 core

in vec2 v_uv;
out vec4 frag_color;

uniform sampler2D u_height;
uniform float u_base;
uniform float u_contrast;
uniform int u_invert;
uniform float u_min_roughness;
uniform float u_max_roughness;

float sample_height(vec2 uv) {
    vec3 c = texture(u_height, uv).rgb;
    return dot(c, vec3(0.299, 0.587, 0.114));
}

void main() {
    float h = sample_height(v_uv);
    if (u_invert == 1) {
        h = 1.0 - h;
    }

    // Center variation around 0.5, scale by contrast, then bias toward u_base
    float varied = (h - 0.5) * u_contrast + u_base;
    float lo = min(u_min_roughness, u_max_roughness);
    float hi = max(u_min_roughness, u_max_roughness);
    float r = clamp(varied, lo, hi);

    frag_color = vec4(r, r, r, 1.0);
}
