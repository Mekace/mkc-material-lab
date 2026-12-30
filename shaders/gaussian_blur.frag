#version 330 core

in vec2 v_uv;
out vec4 frag_color;

uniform sampler2D u_source;
uniform vec2 u_direction;    // (1, 0) for horizontal pass, (0, 1) for vertical pass
uniform vec2 u_texel_size;   // (1.0 / width, 1.0 / height)
uniform int u_radius;        // Blur radius in pixels (1..64)

void main() {
    int radius = clamp(u_radius, 1, 64);
    int steps = min(radius, 24);
    float stride = float(radius) / float(steps);
    float sigma = max(1.0, float(radius) * 0.45);
    float inv_two_sigma_sq = 0.5 / (sigma * sigma);

    vec4 accum = texture(u_source, v_uv);
    float weight_sum = 1.0;

    for (int i = 1; i <= steps; ++i) {
        float dist = float(i) * stride;
        float w = exp(-(dist * dist) * inv_two_sigma_sq);
        vec2 offset = u_direction * u_texel_size * dist;
        accum += (texture(u_source, v_uv + offset) + texture(u_source, v_uv - offset)) * w;
        weight_sum += 2.0 * w;
    }

    frag_color = accum / weight_sum;
}
