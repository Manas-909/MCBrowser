#version 330 core

layout (location = 0) out vec4 fragColor;

uniform vec2 u_res;
uniform float u_slot;
uniform int u_selected;
uniform int u_slots;
uniform float u_alpha;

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

void main() {
    float s = u_slot;
    float slots = float(u_slots);
    float bar_w = s * slots;
    float bar_h = s;
    float frame = max(2.0, s * 0.07);
    float margin = s * 0.45;

    vec2 center = vec2(u_res.x * 0.5, margin + bar_h * 0.5);
    vec2 p = gl_FragCoord.xy - center;

    float d_plate = sd_box(p, vec2(bar_w * 0.5 + frame, bar_h * 0.5 + frame));
    float inside = fill(d_plate);
    if (inside <= 0.0) {
        fragColor = vec4(0.0);
        return;
    }

    vec3 color = vec3(0.155, 0.163, 0.180);

    color = mix(color, vec3(0.01, 0.01, 0.015), stroke(d_plate, 1.0));

    float i = clamp(floor((p.x + bar_w * 0.5) / s), 0.0, slots - 1.0);
    vec2 q = vec2(p.x + bar_w * 0.5 - (i + 0.5) * s, p.y);
    float d_slot = sd_box(q, vec2(s * 0.5 - 1.0, bar_h * 0.5 - 1.0));

    color = mix(color, vec3(0.028, 0.031, 0.038), fill(d_slot));

    float edge = fill(d_slot) * clamp(1.0 - abs(d_slot) / 1.3, 0.0, 1.0);
    color = mix(color, vec3(0.17, 0.18, 0.20), edge * 0.9);
    color = mix(color, vec3(0.42, 0.44, 0.46), edge * step(0.0, q.y));
    color = mix(color, vec3(0.02, 0.02, 0.03), edge * step(q.y, 0.0) * 0.8);

    if (int(i + 0.5) == u_selected) {
        color = mix(color, vec3(1.0), fill(d_slot) * 0.08);
        color = mix(color, vec3(0.98, 0.98, 0.95), stroke(d_slot, 2.0));
    }

    fragColor = vec4(color, inside * u_alpha);

}