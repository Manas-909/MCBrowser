#version 330 core

layout (location = 0) out vec4 fragColor;

uniform vec2 u_res;
uniform float u_bars;
uniform float u_letterbox;

void main() {
    vec2 p = gl_FragCoord.xy;

    float bar = u_bars * u_bars * u_letterbox * u_res.y;
    float top = smoothstep(u_res.y - bar - 0.5, u_res.y - bar + 0.5, p.y);
    float bottom = 1.0 - smoothstep(bar - 0.5, bar + 0.5, p.y);
    float alpha = max(top, bottom);

    vec2 q = (p / u_res - 0.5) * vec2(u_res.x / u_res.y, 1.0);
    float edge = smoothstep(0.40, 0.95, length(q));
    alpha = max(alpha, edge * 0.55 * u_bars);

    fragColor = vec4(0.0, 0.0, 0.0, alpha);
}