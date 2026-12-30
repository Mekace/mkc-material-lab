#version 330 core

in vec2 v_uv;
out vec4 frag_color;

uniform sampler2D u_height;
uniform vec2 u_texel_size;
uniform float u_radius;     // Sampling radius in texels (1..48)
uniform float u_strength;   // Occlusion intensity (0..4)
uniform float u_bias;       // Height threshold to avoid flat-surface self-occlusion

const int NUM_DIRS = 16;
const int NUM_STEPS = 4;
const float TWO_PI = 6.28318530717958647692;

float sample_height(vec2 uv) {
    vec3 c = texture(u_height, uv).rgb;
    return dot(c, vec3(0.299, 0.587, 0.114));
}

void main() {
    float h_center = sample_height(v_uv);
    float radius = max(u_radius, 1.0);
    float strength = max(u_strength, 0.0);
    float bias = max(u_bias, 0.0);

    float total_occ = 0.0;
    float inv_steps = 1.0 / float(NUM_STEPS);

    // Horizon-based multi-direction heightfield AO (seamless via REPEAT wrap)
    for (int d = 0; d < NUM_DIRS; ++d) {
        float angle = (float(d) + 0.5) * (TWO_PI / float(NUM_DIRS));
        vec2 dir = vec2(cos(angle), sin(angle));
        float max_horizon = 0.0;

        for (int s = 1; s <= NUM_STEPS; ++s) {
            float frac = float(s) * inv_steps;
            float dist_px = frac * radius;
            vec2 sample_uv = v_uv + dir * u_texel_size * dist_px;
            float h_sample = sample_height(sample_uv);

            float dh = h_sample - h_center - bias;
            if (dh > 0.0) {
                // Convert texel distance into normalized heightfield scale
                float dist_norm = max(frac * 0.35, 1e-4);
                float sin_h = dh / sqrt(dh * dh + dist_norm * dist_norm);
                max_horizon = max(max_horizon, sin_h);
            }
        }
        total_occ += max_horizon;
    }

    float avg_occ = total_occ / float(NUM_DIRS);
    float ao = clamp(1.0 - avg_occ, 0.0, 1.0);
    ao = pow(ao, max(strength, 0.001));
    if (strength <= 0.001) {
        ao = 1.0;
    }

    frag_color = vec4(ao, ao, ao, 1.0);
}
