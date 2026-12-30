#version 330 core

in vec2 v_uv;
out vec4 frag_color;

uniform sampler2D u_input;
uniform float u_threshold;
uniform float u_softness;
uniform int u_invert_mask;
uniform float u_alpha_strength;
uniform int u_use_source_color;
uniform vec3 u_tint_color;

void main() {
    vec4 src = texture(u_input, v_uv);
    float luma = dot(src.rgb, vec3(0.299, 0.587, 0.114));
    if (u_invert_mask == 1) {
        luma = 1.0 - luma;
    }

    float soft = max(u_softness, 0.002);
    float mask = smoothstep(u_threshold - soft, u_threshold + soft, luma);
    float out_alpha = clamp(mask * clamp(u_alpha_strength, 0.0, 1.0) * src.a, 0.0, 1.0);

    vec3 out_rgb = (u_use_source_color == 1) ? clamp(src.rgb, 0.0, 1.0) : u_tint_color;
    frag_color = vec4(out_rgb, out_alpha);
}
