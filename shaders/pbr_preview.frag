#version 330 core

in vec3 v_world_pos;
in vec3 v_world_normal;
in vec3 v_world_tangent;
in vec2 v_uv;

out vec4 frag_color;

uniform sampler2D u_albedo;
uniform sampler2D u_normal;
uniform sampler2D u_roughness;
uniform sampler2D u_ao;
uniform sampler2D u_metallic;

uniform vec3 u_camera_pos;
uniform vec3 u_light_dir;        // Normalized direction FROM surface TOWARD key light
uniform float u_uv_repeat;
uniform int u_normal_flip_y;     // Unpack DirectX -Y maps back to OpenGL +Y for lighting
uniform float u_exposure;

const float PI = 3.14159265359;

float distribution_ggx(vec3 N, vec3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float NdotH2 = NdotH * NdotH;
    float denom = (NdotH2 * (a2 - 1.0) + 1.0);
    return a2 / max(PI * denom * denom, 1e-5);
}

float geometry_schlick_ggx(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 1e-5);
}

float geometry_smith(vec3 N, vec3 V, vec3 L, float roughness) {
    float NdotV = max(dot(N, V), 0.0);
    float NdotL = max(dot(N, L), 0.0);
    return geometry_schlick_ggx(NdotV, roughness) * geometry_schlick_ggx(NdotL, roughness);
}

vec3 fresnel_schlick(float cos_theta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

vec3 fresnel_schlick_roughness(float cos_theta, vec3 F0, float roughness) {
    return F0 + (max(vec3(1.0 - roughness), F0) - F0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

// Analytical studio environment (softboxes + horizon + warm/cool studio bounce)
vec3 sample_studio_env(vec3 R, float roughness) {
    float y = clamp(R.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 ground = vec3(0.05, 0.055, 0.07);
    vec3 horizon = vec3(0.18, 0.19, 0.22);
    vec3 zenith = vec3(0.32, 0.35, 0.42);
    vec3 base = mix(ground, mix(horizon, zenith, smoothstep(0.45, 1.0, y)), smoothstep(0.0, 0.55, y));

    // Main overhead softbox aligned loosely with key light + cool secondary strip
    vec3 box1_dir = normalize(u_light_dir + vec3(0.0, 0.35, 0.0));
    vec3 box2_dir = normalize(vec3(-u_light_dir.x, 0.45, -u_light_dir.z));
    float sharpness = mix(64.0, 2.5, roughness * roughness);
    float softbox1 = pow(max(dot(R, box1_dir), 0.0), sharpness);
    float softbox2 = pow(max(dot(R, box2_dir), 0.0), sharpness * 0.6);

    return base + vec3(1.35, 1.28, 1.20) * softbox1 + vec3(0.45, 0.58, 0.78) * softbox2;
}

vec3 eval_direct_light(
    vec3 N,
    vec3 V,
    vec3 L,
    vec3 radiance,
    vec3 albedo,
    float roughness,
    float metallic,
    vec3 F0
) {
    float NdotL = max(dot(N, L), 0.0);
    if (NdotL <= 0.0) {
        return vec3(0.0);
    }
    vec3 H = normalize(V + L);
    float D = distribution_ggx(N, H, roughness);
    float G = geometry_smith(N, V, L, roughness);
    vec3 F = fresnel_schlick(max(dot(H, V), 0.0), F0);

    vec3 numerator = D * G * F;
    float denom = max(4.0 * max(dot(N, V), 0.0) * NdotL, 1e-4);
    vec3 specular = numerator / denom;

    vec3 kS = F;
    vec3 kD = (vec3(1.0) - kS) * (1.0 - metallic);
    return (kD * albedo / PI + specular) * radiance * NdotL;
}

// ACES Filmic Tone Mapping
vec3 aces_tonemap(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
    vec2 uv = v_uv * max(u_uv_repeat, 0.25);

    // Sample PBR maps directly from RGBA32F GPU targets
    vec3 albedo_srgb = clamp(texture(u_albedo, uv).rgb, 0.0, 1.0);
    vec3 albedo = pow(albedo_srgb, vec3(2.2)); // Convert sRGB -> linear
    float roughness = clamp(texture(u_roughness, uv).r, 0.04, 1.0);
    float ao = clamp(texture(u_ao, uv).r, 0.0, 1.0);
    float metallic = clamp(texture(u_metallic, uv).r, 0.0, 1.0);

    // Construct orthonormal TBN frame (flip normal on backfaces for open custom meshes)
    vec3 N_geom = normalize(v_world_normal);
    if (!gl_FrontFacing) {
        N_geom = -N_geom;
    }
    vec3 T = normalize(v_world_tangent - dot(v_world_tangent, N_geom) * N_geom);
    vec3 B = normalize(cross(N_geom, T));
    mat3 TBN = mat3(T, B, N_geom);

    vec3 n_ts = texture(u_normal, uv).xyz * 2.0 - 1.0;
    if (u_normal_flip_y == 1) {
        n_ts.y = -n_ts.y;
    }
    vec3 N = normalize(TBN * normalize(n_ts));
    vec3 V = normalize(u_camera_pos - v_world_pos);
    vec3 R = reflect(-V, N);

    vec3 F0 = mix(vec3(0.04), albedo, metallic);

    // 1. Primary orbiting Key Light (warm studio white)
    vec3 L_key = normalize(u_light_dir);
    vec3 Lo = eval_direct_light(
        N, V, L_key, vec3(3.1, 2.98, 2.85), albedo, roughness, metallic, F0
    );

    // 2. Subtle opposing studio Rim/Fill light for silhouette readability
    vec3 L_rim = normalize(vec3(-L_key.x, 0.45, -L_key.z));
    Lo += eval_direct_light(
        N, V, L_rim, vec3(0.75, 0.85, 1.05), albedo, roughness, metallic, F0
    );

    // 3. Analytical Studio IBL (diffuse irradiance + roughness-aware specular reflection)
    vec3 F_ibl = fresnel_schlick_roughness(max(dot(N, V), 0.0), F0, roughness);
    vec3 kD_ibl = (vec3(1.0) - F_ibl) * (1.0 - metallic);
    vec3 irradiance = mix(vec3(0.10, 0.11, 0.13), vec3(0.36, 0.37, 0.40), N.y * 0.5 + 0.5);
    vec3 diffuse_ibl = irradiance * albedo;
    vec3 env_spec = sample_studio_env(R, roughness);
    vec3 spec_ibl = env_spec * (F_ibl * mix(1.0, 0.35, roughness));

    vec3 ambient = (kD_ibl * diffuse_ibl + spec_ibl) * ao;
    vec3 color = (ambient + Lo) * max(u_exposure, 0.1);

    color = aces_tonemap(color);
    color = pow(color, vec3(1.0 / 2.2)); // Linear -> sRGB

    frag_color = vec4(color, 1.0);
}
