#version 330 core

layout (location = 0) in vec3 in_shape;
layout (location = 1) in vec3 in_source;
layout (location = 2) in vec4 in_params;
layout (location = 3) in vec4 in_extra;

uniform mat4 m_proj;
uniform mat4 m_view;
uniform float u_time;

out float alpha;
out float square;
out float tint;

void main() {
    float fall = mod(u_time * in_params.y + in_params.x, in_params.z);
    vec3 pos = in_source;
    pos.y -= fall;

    float swing = u_time * 1.3 + in_extra.w;
    pos.x += sin(swing) * in_extra.x * (0.35 + 0.65 * fall / in_params.z);
    pos.z += cos(swing * 0.8 + 1.7) * in_extra.x * (0.35 + 0.65 * fall / in_params.z);

    float angle = in_extra.y * (u_time + in_extra.w);
    float s = sin(angle);
    float c = cos(angle);
    vec2 offset = vec2(c * in_shape.x - s * in_shape.y, s * in_shape.x + c * in_shape.y) * in_params.w;

    vec3 cam_right = vec3(m_view[0][0], m_view[1][0], m_view[2][0]);
    vec3 cam_up = vec3(m_view[0][1], m_view[1][1], m_view[2][1]);
    pos += cam_right * offset.x + cam_up * offset.y;

    alpha = smoothstep(0.0, 0.10 * in_params.z, fall) * (1.0 - smoothstep(0.82 * in_params.z, in_params.z, fall));

    square = in_shape.z;
    tint = in_extra.z;
    gl_Position = m_proj * m_view * vec4(pos, 1.0);
}