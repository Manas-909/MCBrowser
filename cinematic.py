from settings import *
import moderngl as mgl
import numpy as np
import pygame as pg
import glm
from camera import Camera
from player import highest_solid, box_hits, approach

WORLD_BLOCKS = WORLD_W * CHUNK_SIZE
EDGE = 3.0

def smoothstep(t):
    t = glm.clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)

@njit(cache=True)
def highest_near(world_voxels, x, z, radius):
    x0 = max(int(math.floor(x - radius)), 0)
    x1 = min(int(math.floor(x + radius)), WORLD_W * CHUNK_SIZE - 1)
    z0 = max(int(math.floor(z - radius)), 0)
    z1 = min(int(math.floor(z + radius)), WORLD_D * CHUNK_SIZE - 1)

    top = -1
    for wx in range(x0, x1 + 1):
        for wz in range(z0, z1 + 1):
            column = highest_solid(world_voxels, wx, wz)
            if column > top:
                top = column
    return top

@njit(cache=True)
def ray_reach(world_voxels, x, y, z, dx, dy, dz, limit, radius, step):
    reach = 0.0
    while reach < limit:
        px = x + dx * reach
        py = y + dy * reach
        pz = z + dz * reach
        if box_hits(world_voxels, px - radius, py - radius, pz - radius, px + radius, py + radius, pz + radius):
            low = max(reach - step, 0.0)
            high = reach
            for _ in range(4):
                middle = 0.5 * (low + high)
                px = x + dx * middle
                py = y + dy * middle
                pz = z + dz * middle
                if box_hits(world_voxels, px - radius, py - radius, pz - radius, px + radius, py + radius, pz + radius):
                    high = middle
                else:
                    low = middle
            return low
        reach += step
    return limit

@njit(cache=True)
def clear_reach(world_voxels, x, y, z, dx, dy, dz, limit, radius, step, spread):
    ax, ay, az = 1.0, 0.0, 0.0
    if abs(dx) > 0.9:
        ax, ay, az = 0.0, 1.0, 0.0

    ux = dy * az - dz * ay
    uy = dz * ax - dx * az
    uz = dx * ay - dy * ax
    length = math.sqrt(ux * ux + uy * uy + uz * uz)
    if length < 1e-6:
        return ray_reach(world_voxels, x, y, z, dx, dy, dz, limit, radius, step)
    ux, uy, uz = ux / length, uy / length, uz / length

    vx = dy * uz - dz * uy
    vy = dz * ux - dx * uz
    vz = dx * uy - dy * ux

    best = ray_reach(world_voxels, x, y, z, dx, dy, dz, limit, radius, step)
    for i in range(8):
        angle = i * math.pi / 4.0
        c = math.cos(angle) * spread
        f = math.sin(angle) * spread
        px = dx + c * ux + f * vx
        py = dy + c * uy + f * vy
        pz = dz + c * uz + f * vz

        length = math.sqrt(px * px + py * py + pz * pz)
        reach = ray_reach(world_voxels, x, y, z, px / length, py / length, pz / length, limit, radius, step)

        if reach < best:
            best = reach
    return best

class Cinematic:
    def __init__(self, app):
        self.app = app
        self.ctx = app.ctx
        self.active = False
        self.bars = 0.0
        self.saved = None
        self.elapsed = 0.0
        self.focus = glm.vec3(0.0)
        self.shots = []
        self.shot = -1
        self.arm = None
        self.history = [] 
        self.program = self.get_program()
        self.vao = self.get_vao()

    def get_program(self):
        with open('shaders/cinematic.vert') as file:
            vertex_shader = file.read()

        with open('shaders/cinematic.frag') as file:
            fragment_shader = file.read()

        return self.ctx.program(vertex_shader=vertex_shader, fragment_shader=fragment_shader)

    def get_vao(self):
        vertices = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype='f4')
        vbo = self.ctx.buffer(vertices)
        return self.ctx.vertex_array(self.program, [(vbo, '2f', 'in_position')])

    def render(self, size=None):
        if self.bars <= 0.001:
            return

        size = size if size is not None else self.ctx.screen.size

        self.ctx.disable(flags=mgl.DEPTH_TEST | mgl.CULL_FACE)
        self.program['u_res'].value = size
        self.program['u_bars'].value = self.bars
        self.program['u_letterbox'].value = CINEMATIC_LETTERBOX
        self.vao.render(mgl.TRIANGLE_STRIP)
        self.ctx.enable(flags=mgl.DEPTH_TEST | mgl.CULL_FACE)

    def covering(self):
        return self.active or self.bars > 0.02

    def handle_event(self, event):
        if event.type == pg.KEYDOWN and event.key == pg.K_c:
            self.toggle()

    def toggle(self):
        if self.active:
            self.exit()
        else:
            self.enter()
        return self.active

    def enter(self):
        if self.active:
            return

        player = self.app.player
        self.saved = {
            'position' : glm.vec3(player.position),
            'yaw' : player.yaw,
            'pitch' : player.pitch,
            'velocity' : glm.vec3(player.velocity),
            'on_ground' : player.on_ground,
            'flying' : player.flying,
            'swimming': player.swimming,
            'sprinting' : player.sprinting,
        }

        self.elapsed = 0.0
        self.plan()
        self.active = True

        self.app.scene.world.voxel_handler.voxel_id = 0

    def exit(self):
        if not self.active:
            return

        player = self.app.player
        state = self.saved

        player.position = glm.vec3(state['position'])
        player.yaw = state['yaw']
        player.pitch = state['pitch']
        player.velocity = glm.vec3(state['velocity'])
        player.on_ground = state['on_ground']
        player.flying = state['flying']
        player.swimming = state['swimming']
        player.sprinting = state['sprinting']
        Camera.update(player)

        self.saved = None
        self.active = False
        self.shot = -1
        self.arm = None
        self.history = []

    def plan(self):
        player = self.app.player
        self.voxels = self.app.scene.world.voxels

        px, pz = float(player.position.x), float(player.position.z)
        yaw = float(player.yaw)

        fx = float(glm.clamp(px + glm.cos(yaw) * 22.0, EDGE, WORLD_BLOCKS - EDGE))
        fz = float(glm.clamp(pz + glm.sin(yaw) * 22.0, EDGE, WORLD_BLOCKS - EDGE))
        ground = highest_near(self.voxels, fx, fz, CINEMATIC_FOCUS_CLEAR)
        self.focus = glm.vec3(fx, max(float(ground), WATER_LINE) + 5.0, fz)

        centre = self.focus
        radius = CINEMATIC_RADIUS
        start = yaw + glm.radians(130.0)

        def offset(angle, distance, height):
            return centre + glm.vec3(glm.cos(angle) * distance, height, glm.sin(angle) * distance)

        def orbit(t):
            angle = start + t * glm.radians(160.0)
            height = 13.0 + 4.0 * glm.sin(t * glm.pi())
            return offset(angle, radius, height), centre

        def dolly(t):
            ease = smoothstep(t)
            distance = radius * 1.9 + (radius * 0.55 - radius * 1.9) * ease
            height = 11.0 + (5.0 - 11.0) * ease
            return offset(start + glm.radians(70.0), distance, height), centre

        def crane(t):
            ease = smoothstep(t)
            angle = start + glm.radians(70.0) + ease * glm.radians(35.0)
            height = 2.0 + 26.0 * ease
            return offset(angle, radius * 0.45, height), centre

        self.shots = [(CINEMATIC_ORBIT_SECONDS, orbit), (CINEMATIC_DOLLY_SECONDS, dolly), (CINEMATIC_CRANE_SECONDS, crane)]

    def total_seconds(self):
        return sum(duration for duration, _ in self.shots)

    def shot_index(self, elapsed):
        cycle = elapsed % self.total_seconds()
        for index, (duration, _) in enumerate(self.shots):
            if cycle < duration:
                return index
            cycle -= duration
        return len(self.shots) - 1

    def pose(self, elapsed):
        cycle = elapsed % self.total_seconds()
        for duration, shot in self.shots:
            if cycle < duration:
                return shot(cycle / duration)
            cycle -= duration
        return self.shots[-1][1](1.0)

    def update(self, dt):
        self.bars = approach(self.bars, 1.0 if self.active else 0.0, dt * CINEMATIC_BAR_SPEED)

        if not self.active:
            return

        self.elapsed += dt
        index = self.shot_index(self.elapsed)

        if index != self.shot:
            self.shot = index
            self.arm = None
            self.history = []

        position, target = self.pose(self.elapsed)
        self.place(position, target, dt)

    def reach(self, target, direction, distance):
        free = float(clear_reach(self.voxels, float(target.x), float(target.y), float(target.z), float(direction.x), float(direction.y), float(direction.z), distance + CINEMATIC_ARM_RADIUS, CINEMATIC_ARM_RADIUS,CINEMATIC_ARM_STEP, CINEMATIC_ARM_SPREAD))

        hard = float(ray_reach(self.voxels, float(target.x), float(target.y), float(target.z), float(direction.x), float(direction.y), float(direction.z), distance + CINEMATIC_ARM_HARD, CINEMATIC_ARM_HARD, CINEMATIC_ARM_STEP))

        return min(distance, free), min(distance, hard)

    def spring_arm(self, position, target, dt):
        offset = position - target
        distance = glm.length(offset)
        if distance < 1e-4:
            return position

        direction = offset / distance
        wanted, hard = self.reach(target, direction, distance)

        self.history.append(wanted)
        if len(self.history) > CINEMATIC_ARM_MEDIAN:
            self.history.pop(0)
        settled = sorted(self.history)[len(self.history) // 2]

        if self.arm is None:
            self.arm = settled
        elif settled < self.arm:
            self.arm = max(settled, self.arm - CINEMATIC_PULL_IN * dt)
        else:
            self.arm = min(settled, self.arm + CINEMATIC_PUSH_OUT * dt)

        out = min(self.arm, hard)
        return glm.vec3(target) + direction * out

    def place(self, position, target, dt):
        player = self.app.player

        x = float(glm.clamp(position.x, EDGE, WORLD_BLOCKS - EDGE))
        z = float(glm.clamp(position.z, EDGE, WORLD_BLOCKS - EDGE))
        y = float(position.y)

        player.position = self.spring_arm(glm.vec3(x, y, z), target, dt)

        direction = glm.vec3(target) - player.position
        length = glm.length(direction)
        if length > 1e-6:
            direction /= length
            player.yaw = glm.atan2(direction.z, direction.x)
            player.pitch = glm.asin(glm.clamp(direction.y, -1.0, 1.0))

        Camera.update(player)

        