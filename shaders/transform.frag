#version 330 core

in vec2 v_uv;
out vec4 frag_color;

uniform sampler2D u_input;
uniform float u_scale_x;
uniform float u_scale_y;
uniform float u_rotation;
uniform float u_offset_x;
uniform float u_offset_y;
uniform int u_tile_repeat;

void main() {
    vec2 p = v_uv - vec2(0.5);

    float rad = radians(-u_rotation);
    float c = cos(rad);
    float s = sin(rad);
    vec2 rot_p = vec2(c * p.x - s * p.y, s * p.x + c * p.y);

    float rep = float(max(1, u_tile_repeat));
    vec2 scale = vec2(max(u_scale_x, 0.05), max(u_scale_y, 0.05));
    vec2 uv_out = fract((rot_p * rep) / scale + vec2(0.5) - vec2(u_offset_x, u_offset_y));

    frag_color = texture(u_input, uv_out);
}
