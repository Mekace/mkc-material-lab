#version 330 core

in vec2 v_uv;
out vec4 frag_color;

uniform sampler2D u_height;
uniform vec2 u_texel_size;   // (1.0 / width, 1.0 / height)
uniform float u_strength;    // Normal intensity multiplier (0.0 .. 15.0)
uniform int u_kernel;        // 0: Sobel, 1: Scharr
uniform int u_flip_y;        // 0: OpenGL (+Y up), 1: DirectX (-Y green inverted)

float sample_height(vec2 uv) {
    vec3 c = texture(u_height, uv).rgb;
    return dot(c, vec3(0.299, 0.587, 0.114));
}

void main() {
    vec2 tx = vec2(u_texel_size.x, 0.0);
    vec2 ty = vec2(0.0, u_texel_size.y);

    // 3x3 seamless neighborhood (GL texture wrap is REPEAT)
    float tl = sample_height(v_uv - tx + ty);
    float tc = sample_height(v_uv + ty);
    float tr = sample_height(v_uv + tx + ty);

    float ml = sample_height(v_uv - tx);
    float mr = sample_height(v_uv + tx);

    float bl = sample_height(v_uv - tx - ty);
    float bc = sample_height(v_uv - ty);
    float br = sample_height(v_uv + tx - ty);

    float dx;
    float dy;
    if (u_kernel == 1) {
        // Scharr operator (higher rotational isotropy)
        dx = ((3.0 * tr + 10.0 * mr + 3.0 * br) - (3.0 * tl + 10.0 * ml + 3.0 * bl)) / 16.0;
        dy = ((3.0 * tl + 10.0 * tc + 3.0 * tr) - (3.0 * bl + 10.0 * bc + 3.0 * br)) / 16.0;
    } else {
        // Sobel operator
        dx = ((tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl)) / 4.0;
        dy = ((tl + 2.0 * tc + tr) - (bl + 2.0 * bc + br)) / 4.0;
    }

    float nx = -dx * u_strength;
    float ny = (u_flip_y == 1) ? (dy * u_strength) : (-dy * u_strength);
    vec3 normal = normalize(vec3(nx, ny, 1.0));

    frag_color = vec4(normal * 0.5 + 0.5, 1.0);
}
