#version 330 core

layout (location = 0) out vec4 fragColor;

const vec3 gamma = vec3(2.2);
const vec3 inv_gamma = 1 / gamma;

in float alpha;
in float square;
in float tint;

uniform vec3 bg_color;
uniform vec3 u_light;
uniform vec3 u_dark;

void main() {
    vec3 col = mix(u_light, u_dark, 0.20 * square) * tint;
    col = pow(col, gamma);

    float fog_dist = gl_FragCoord.z / gl_FragCoord.w;
    col = mix(col, bg_color, (1.0 - exp2(-0.00001 * fog_dist * fog_dist)));

    fragColor = vec4(pow(col, inv_gamma), alpha);
}