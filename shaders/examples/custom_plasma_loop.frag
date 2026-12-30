#version 330 core

// MKC's Material Lab — Example Looping Custom GLSL Shader (.frag)
// Built-in engine uniforms: u_resolution, u_time (0..1 seamless loop), u_seed, u_input
// Any extra float / int / bool / vec3 uniforms below auto-generate live Inspector sliders!

in vec2 v_uv;
out vec4 frag_color;

uniform vec2 u_resolution;
uniform float u_time;
uniform int u_seed;

uniform float u_rings;        // min=1.0 max=24.0 default=6.0 step=0.5
uniform float u_twist;        // min=0.0 max=8.0 default=2.0 step=0.1
uniform float u_pulse;        // min=0.0 max=1.0 default=0.65 step=0.02
uniform vec3 u_accent_color;  // default=#EA580C
uniform vec3 u_base_color;    // default=#08090D
uniform bool u_invert;        // default=false

const float TWO_PI = 6.28318530717958647692;

void main() {
    vec2 p = (v_uv - 0.5) * 2.0;
    float r = length(p);
    float a = atan(p.y, p.x);

    float phase = u_time * TWO_PI;
    float wave = 0.5 + 0.5 * sin(r * u_rings * TWO_PI - phase + sin(a * 3.0 + phase) * u_twist);
    float core = smoothstep(1.25, 0.0, r);
    float v = mix(wave, wave * core, u_pulse);

    if (u_invert) {
        v = 1.0 - v;
    }

    vec3 col = mix(u_base_color, u_accent_color, clamp(v, 0.0, 1.0));
    frag_color = vec4(col, 1.0);
}
