#version 330 core

layout (location = 0) in vec3 in_pos;
layout (location = 1) in vec3 in_normal;
layout (location = 2) in vec3 in_tangent;
layout (location = 3) in vec2 in_uv;

uniform mat4 u_mvp;
uniform mat4 u_model;

out vec3 v_world_pos;
out vec3 v_world_normal;
out vec3 v_world_tangent;
out vec2 v_uv;

void main() {
    vec4 world = u_model * vec4(in_pos, 1.0);
    v_world_pos = world.xyz;
    mat3 normal_mat = mat3(u_model);
    v_world_normal = normalize(normal_mat * in_normal);
    v_world_tangent = normalize(normal_mat * in_tangent);
    v_uv = in_uv;
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
