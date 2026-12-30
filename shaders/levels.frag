#version 330 core

in vec2 v_uv;
out vec4 frag_color;

uniform sampler2D u_input;
uniform float u_in_black;
uniform float u_in_white;
uniform float u_gamma;
uniform float u_out_black;
uniform float u_out_white;
uniform int u_invert;
uniform int u_clamp;

vec3 safe_pow3(vec3 v, float p) {
    return sign(v) * pow(abs(v), vec3(p));
}

void main() {
    vec4 src = texture(u_input, v_uv);
    vec3 col = src.rgb;

    float span = max(u_in_white - u_in_black, 1e-5);
    col = (col - vec3(u_in_black)) / span;

    if (u_clamp == 1) {
        col = clamp(col, 0.0, 1.0);
    }

    float inv_gamma = 1.0 / max(u_gamma, 0.05);
    col = safe_pow3(col, inv_gamma);

    if (u_invert == 1) {
        col = vec3(1.0) - col;
    }

    col = mix(vec3(u_out_black), vec3(u_out_white), col);

    if (u_clamp == 1) {
        col = clamp(col, 0.0, 1.0);
    }

    frag_color = vec4(col, src.a);
}
