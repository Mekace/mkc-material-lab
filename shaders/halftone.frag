#version 330 core

in vec2 v_uv;
out vec4 frag_color;

uniform sampler2D u_input;
uniform vec2 u_resolution;
uniform float u_dot_density;
uniform float u_angle;       // Screen angle in degrees (0..90)
uniform int u_pattern;       // 0: Circle Dots, 1: Diamond, 2: Line Screen, 3: Crosshatch
uniform float u_softness;
uniform float u_contrast;
uniform int u_invert;
uniform int u_color_mode;    // 0: Ink on Paper, 1: Source Color Dots, 2: Alpha Cutout (Transparent BG)
uniform vec3 u_ink_color;
uniform vec3 u_paper_color;

const float DEG2RAD = 0.017453292519943295;

void main() {
    vec4 src = texture(u_input, v_uv);
    float luma = dot(src.rgb, vec3(0.299, 0.587, 0.114));
    float tone = clamp((luma - 0.5) * u_contrast + 0.5, 0.0, 1.0);
    if (u_invert == 1) {
        tone = 1.0 - tone;
    }

    // Print ink coverage: darker tones produce larger ink dots
    float coverage = clamp(1.0 - tone, 0.0, 1.0);

    float rad = u_angle * DEG2RAD;
    float cs = cos(rad);
    float sn = sin(rad);
    mat2 rot = mat2(cs, -sn, sn, cs);

    float aspect = u_resolution.x / max(u_resolution.y, 1.0);
    vec2 aspect_uv = vec2(v_uv.x * aspect, v_uv.y);
    float density = max(u_dot_density, 4.0);
    vec2 cell_uv = fract(rot * (aspect_uv * density)) - 0.5;

    float dist;
    float radius;
    if (u_pattern == 1) {
        // Diamond screen
        dist = abs(cell_uv.x) + abs(cell_uv.y);
        radius = coverage * 0.96;
    } else if (u_pattern == 2) {
        // Line screen
        dist = abs(cell_uv.y) * 2.0;
        radius = coverage;
    } else if (u_pattern == 3) {
        // Crosshatch screen
        dist = min(abs(cell_uv.x), abs(cell_uv.y)) * 2.0;
        radius = coverage * 0.92;
    } else {
        // Classic circular halftone dot (area-proportional radius)
        dist = length(cell_uv) * 1.41421356;
        radius = sqrt(coverage);
    }

    float soft = clamp(u_softness, 0.005, 0.5);
    float ink_mask = 1.0 - smoothstep(radius - soft, radius + soft, dist);

    if (u_color_mode == 1) {
        vec3 rgb = mix(u_paper_color, clamp(src.rgb, 0.0, 1.0), ink_mask);
        frag_color = vec4(rgb, src.a);
    } else if (u_color_mode == 2) {
        // Transparent-background Halftone Overlay for posters & graphic design
        frag_color = vec4(u_ink_color, clamp(ink_mask * src.a, 0.0, 1.0));
    } else {
        vec3 rgb = mix(u_paper_color, u_ink_color, ink_mask);
        frag_color = vec4(rgb, src.a);
    }
}
