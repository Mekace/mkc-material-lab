#version 330 core

in vec2 v_uv;
out vec4 frag_color;

uniform sampler2D u_input;
uniform sampler2D u_palette;    // 1D N x 1 RGBA32F palette LUT
uniform int u_palette_size;
uniform int u_interpolation;    // 0: Smooth Gradient, 1: Stepped Bands
uniform int u_reverse;          // 0: Normal, 1: Reverse palette order
uniform float u_range_min;
uniform float u_range_max;
uniform int u_preserve_alpha;

void main() {
    vec4 src = texture(u_input, v_uv);
    float luma = dot(src.rgb, vec3(0.299, 0.587, 0.114));

    float lo = min(u_range_min, u_range_max);
    float hi = max(u_range_min, u_range_max);
    float span = max(hi - lo, 1e-4);
    float t = clamp((luma - lo) / span, 0.0, 1.0);
    if (u_reverse == 1) {
        t = 1.0 - t;
    }

    int count = max(u_palette_size, 1);
    vec3 mapped;
    if (count == 1) {
        mapped = texelFetch(u_palette, ivec2(0, 0), 0).rgb;
    } else if (u_interpolation == 1) {
        // Hard stepped color bands
        int idx = clamp(int(floor(t * float(count))), 0, count - 1);
        mapped = texelFetch(u_palette, ivec2(idx, 0), 0).rgb;
    } else {
        // Exact piecewise-linear gradient between palette stops
        float scaled = t * float(count - 1);
        int i0 = clamp(int(floor(scaled)), 0, count - 1);
        int i1 = min(i0 + 1, count - 1);
        float f = fract(scaled);
        vec3 c0 = texelFetch(u_palette, ivec2(i0, 0), 0).rgb;
        vec3 c1 = texelFetch(u_palette, ivec2(i1, 0), 0).rgb;
        mapped = mix(c0, c1, f);
    }

    float out_a = (u_preserve_alpha == 1) ? src.a : 1.0;
    frag_color = vec4(mapped, out_a);
}
