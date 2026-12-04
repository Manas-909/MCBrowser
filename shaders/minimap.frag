#version 330 core

layout (location = 0) out vec4 fragColor;

uniform vec2 u_origin;
uniform float u_size;
uniform vec2 u_player;
uniform float u_yaw;
uniform float u_zoom;
uniform float u_world;
uniform float u_alpha;
uniform sampler2D u_map;

float sd_box(vec2 p, vec2 b) {
    vec2 d = abs(p) - b;
    return length(max(d, vec2(0.0))) + min(max(d.x, d.y), 0.0);
}

float fill(float d) {
    return clamp(0.5 - d, 0.0, 1.0);
}

float stroke(float d, float w) {
    return clamp(0.5 - (abs(d) - w), 0.0, 1.0);
}

float cross2(vec2 a, vec2 b) {
    return a.x * b.y - a.y * b.x;
}

float sd_triangle(vec2 p, vec2 p0, vec2 p1, vec2 p2) {
    vec2 e0 = p1 - p0, e1 = p2 - p1, e2 = p0 - p2;
    vec2 v0 = p - p0, v1 = p - p1, v2 = p - p2;

    vec2 pq0 = v0 - e0 * clamp(dot(v0, e0) / dot(e0, e0), 0.0, 1.0);
    vec2 pq1 = v1 - e1 * clamp(dot(v1, e1) / dot(e1, e1), 0.0, 1.0);
    vec2 pq2 = v2 - e2 * clamp(dot(v2, e2) / dot(e2, e2), 0.0, 1.0);

    float s = sign(cross2(e0, e2));
    vec2 d = min(min(vec2(dot(pq0, pq0), s * cross2(v0, e0)), vec2(dot(pq1, pq1), s * cross2(v1, e1))), vec2(dot(pq2, pq2), s * cross2(v2, e2)));

    return -sqrt(d.x) * sign(d.y);
}

void main() {
    vec2 p = gl_FragCoord.xy - u_origin;
    vec2 c = p - u_size * 0.5;

    float radius = u_size * 0.10;
    if (sd_box(c, vec2(u_size * 0.5)) - radius > 0.5) {
        fragColor = vec4(0.0);
        return;
    }

    float border = max(2.0, u_size * 0.035);
    float inner_size = u_size - 2.0 * border;
    float inner = sd_box(c, vec2(inner_size * 0.5)) - radius * 0.5;
    
    vec3 color;
    if (inner < 0.0) {
        vec2 offset = c * (u_zoom / inner_size) * vec2(1.0, -1.0);
        vec2 uv = (u_player + offset) / u_world;

        if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) {
            color = vec3(0.10, 0.11, 0.12);
        } else {
            color = texture(u_map, uv).rgb;
            color *= 0.72 + 0.28 * clamp(-inner / (u_size * 0.05), 0.0, 1.0);
        }

        vec2 dir = vec2(cos(u_yaw), -sin(u_yaw));
        vec2 side = vec2(-dir.y, dir.x);
        vec2 local = vec2(dot(c, side), dot(c, dir)) * (160.0 / u_size);
        float arrow = sd_triangle(local, vec2(0.0, 11.0), vec2(-4.5, -5.0), vec2(4.5, -5.0));

        color = mix(color, vec3(0.02, 0.02, 0.03), fill(arrow - 1.8) * 0.85);
        color = mix(color, vec3(1.0), fill(arrow));
    } else {
        color = vec3(0.075, 0.08, 0.09);
        color = mix(color, vec3(0.22, 0.23, 0.26), stroke(inner, 1.0));
    }

    fragColor = vec4(color, u_alpha);
}