#version 330 core

in vec2 v_uv;
out vec4 frag_color;

uniform vec2 u_resolution;

void main() {
    // MKC Space Black studio radial vignette + ultra-subtle architectural grid
    vec2 centered = (v_uv - 0.5) * vec2(u_resolution.x / max(u_resolution.y, 1.0), 1.0);
    float dist = length(centered);
    vec3 center_col = vec3(0.082, 0.094, 0.130);
    vec3 edge_col = vec3(0.031, 0.035, 0.051); // Space Black #08090D
    vec3 col = mix(center_col, edge_col, smoothstep(0.08, 0.85, dist));

    vec2 px = v_uv * u_resolution;
    vec2 minor_d = abs(fract(px / 28.0 + 0.5) - 0.5) * 28.0;
    vec2 major_d = abs(fract(px / 140.0 + 0.5) - 0.5) * 140.0;
    float minor_line = 1.0 - step(1.0, min(minor_d.x, minor_d.y));
    float major_line = 1.0 - step(1.0, min(major_d.x, major_d.y));
    col += vec3(0.022, 0.026, 0.038) * minor_line * 0.45;
    col += vec3(0.042, 0.050, 0.072) * major_line * 0.55;

    frag_color = vec4(col, 1.0);
}
