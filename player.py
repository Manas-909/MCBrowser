import pygame as pg
from camera import Camera
from settings import *

@njit(inline='always')
def is_solid(world_voxel, wx, wy, wz):
    if wy < 0:
        return True
    if wy >= WORLD_H * CHUNK_SIZE:
        return False
    if wx < 0 or wz < 0 or wx >= WORLD_W * CHUNK_SIZE or wz >= WORLD_D * CHUNK_SIZE:
        return True

    cx = wx // CHUNK_SIZE
    cy = wy // CHUNK_SIZE
    cz = wz // CHUNK_SIZE

    chunk_index = cx + WORLD_W * cz + WORLD_AREA * cy
    lx = wx % CHUNK_SIZE
    ly = wy % CHUNK_SIZE
    lz = wz % CHUNK_SIZE
    voxel_index = lx + CHUNK_SIZE * lz + CHUNK_AREA * ly

    return world_voxel[chunk_index, voxel_index] != 0

@njit(inline='always')
def box_hits(world_voxels, x0, y0, z0, x1, y1, z1):
    eps = 1e-4
    ix0 = int(math.floor(x0 + eps))
    iy0 = int(math.floor(y0 + eps))
    iz0 = int(math.floor(z0 + eps))
    ix1 = int(math.floor(x1 - eps))
    iy1 = int(math.floor(y1 - eps))
    iz1 = int(math.floor(z1 - eps))

    for wy in range(iy0, iy1 + 1):
        for wz in range(iz0, iz1 + 1):
            for wx in range(ix0, ix1 + 1):
                if is_solid(world_voxels, wx, wy, wz):
                    return True
    return False

@njit
def highest_solid(world_voxels, wx, wz):
    for wy in range(WORLD_H * CHUNK_SIZE - 1, -1, -1):
        if is_solid(world_voxels, wx, wy, wz):
            return wy
    return -1

@njit
def footprint_top(world_voxels, x, z, half):
    x0 = int(math.floor(x - half + 1e-4))
    x1 = int(math.floor(x + half - 1e-4))
    z0 = int(math.floor(z - half + 1e-4))
    z1 = int(math.floor(z + half - 1e-4))
    top = -1
    for wx in range(x0, x1 + 1):
        for wz in range(z0, z1 + 1):
            t = highest_solid(world_voxels, wx, wz)
            if t > top:
                top = t
    return top

def approach(current, target, step):
    if current < target:
        return min(current + step, target)
    return max(current - step, target)

class Player(Camera):
    def __init__(self, app, position=PLAYER_POS, yaw=-90, pitch=0):
        self.app = app
        super().__init__(position, yaw, pitch)

        self.velocity = glm.vec3(0.0)
        self.on_ground = False
        self.flying = False
        self.sprinting = False
        self.swimming = False
        self.spawned = False

    def body_box(self):
        half = PLAYER_WIDTH * 0.5
        feet = self.position.y - EYE_HEIGHT
        return (self.position.x - half, feet, self.position.z - half, self.position.x + half, feet + PLAYER_HEIGHT, self.position.z + half)

    def would_stand_in(self, voxel_world_pos):
        eps = 1e-3
        x0, y0, z0, x1, y1, z1 = self.body_box()
        bx, by, bz = (float(voxel_world_pos[0]), float(voxel_world_pos[1]), float(voxel_world_pos[2]))

        return (x0 < bx + 1.0 - eps and x1 > bx + eps and y0 < by + 1.0 - eps and y1 > by + eps and z0 < bz + 1.0 - eps and z1 > bz + eps)

    def update(self):
        if not self.spawned:
            self.spawn_on_ground()
        self.swimming = self.in_water()
        self.keyboard_control()
        self.mouse_control()
        super().update()

    def handle_event(self, event):
        if event.type == pg.MOUSEBUTTONDOWN:
            voxel_handler = self.app.scene.world.voxel_handler
            if event.button == 1:
                voxel_handler.set_voxel()
            if event.button == 3:
                voxel_handler.switch_mode()

        if event.type == pg.KEYUP:
            if event.key == pg.K_f:
                self.flying = not self.flying
                self.velocity = glm.vec3(0.0)
            elif event.key == pg.K_r:
                self.spawn_on_ground()

    def mouse_control(self):
        mouse_dx, mouse_dy = pg.mouse.get_rel()
        if mouse_dx:
            self.rotate_yaw(delta_x=mouse_dx * MOUSE_SENSITIVITY)
        if mouse_dy:
            self.rotate_pitch(delta_y=mouse_dy * MOUSE_SENSITIVITY)

    def keyboard_control(self):
        key_state = pg.key.get_pressed()
        dt = min(self.app.delta_time * 0.001, MAX_DELTA_TIME)

        forward = glm.vec3(glm.cos(self.yaw), 0.0, glm.sin(self.yaw))
        right = glm.vec3(-glm.sin(self.yaw), 0.0, glm.cos(self.yaw))

        wish = glm.vec3(0.0)
        if key_state[pg.K_w]:
            wish += forward
        if key_state[pg.K_s]:
            wish -= forward
        if key_state[pg.K_d]:
            wish += right
        if key_state[pg.K_a]:
            wish -= right
        if glm.length(wish) > 1e-6:
            wish = glm.normalize(wish)

        vertical = 0.0
        if self.flying:
            if key_state[pg.K_q]:
                vertical += 1.0
            if key_state[pg.K_e]:
                vertical -= 1.0

        self.sprinting = key_state[pg.K_LSHIFT] or key_state[pg.K_RSHIFT]
        self.apply_physics(dt, wish, jump=key_state[pg.K_SPACE], vertical=vertical)

    def apply_physics(self, dt, wish, jump=False, vertical=0.0):
        if dt <= 0.0:
            return

        if self.flying:
            speed = FLY_SPEED
            self.velocity = glm.vec3(wish.x * speed, vertical * speed, wish.z * speed)
            self.position += self.velocity * dt
            self.on_ground = False
            return

        world_voxels = self.app.scene.world.voxels
        self.swimming = self.in_water(world_voxels)

        if self.swimming:
            self.swim(dt, wish, jump)
            return

        was_on_ground = self.on_ground

        speed = SPRINT_SPEED if self.sprinting else WALK_SPEED
        accel = (GROUND_ACCEL if self.on_ground else AIR_ACCEL) * dt
        self.velocity.x = approach(self.velocity.x, wish.x * speed, accel)
        self.velocity.z = approach(self.velocity.z, wish.z * speed, accel)

        if jump and self.on_ground:
            self.velocity.y = JUMP_SPEED
            self.on_ground = False

        self.velocity.y = max(self.velocity.y - GRAVITY * dt, -TERMINAL_VELOCITY)

        blocked = self.move(self.velocity * dt)

        if self.velocity.y < -WATER_ENTRY_SPEED and self.in_water(world_voxels):
            self.velocity.y = -WATER_ENTRY_SPEED

        if AUTO_JUMP and blocked and was_on_ground and glm.length(wish) > 0.1:
            probe = self.position + glm.vec3(wish.x * 0.5, 1.0, wish.z * 0.5)
            if self.is_free(probe):
                self.velocity.y = JUMP_SPEED
                self.on_ground = False


    def in_water(self, world_voxels=None):
        if world_voxels is None:
            world_voxels = self.app.scene.world.voxels
        if self.position.y - EYE_HEIGHT >= WATER_LINE:
            return False
        return footprint_top(world_voxels, self.position.x, self.position.z, PLAYER_WIDTH * 0.5) < WATER_LINE

    def swim(self, dt, wish, jump):
        speed = SWIM_SPRINT_SPEED if self.sprinting else SWIM_SPEED
        accel = SWIM_ACCEL * dt
        self.velocity.x = approach(self.velocity.x, wish.x * speed, accel)
        self.velocity.z = approach(self.velocity.z, wish.z * speed, accel)

        self.velocity.y = max(self.velocity.y, -WATER_ENTRY_SPEED)

        feet = self.position.y - EYE_HEIGHT
        floating = feet >= WATER_LINE - FLOAT_DEPTH

        if jump:
            if floating:
                self.velocity.y = 0.0
            else:
                self.velocity.y = approach(self.velocity.y, SWIM_UP_SPEED, SWIM_VERTICAL_ACCEL * dt)

        else:
            self.velocity.y = approach(self.velocity.y, -SINK_SPEED, SWIM_VERTICAL_ACCEL * dt)

        blocked = self.move(self.velocity * dt)

        if (WATER_CLIMB and jump and blocked and feet >= WATER_LINE - 0.6 and glm.length(wish) > 0.1):
            probe = self.position + glm.vec3(wish.x * 0.5, WATER_CLIMB_HEIGHT, wish.z * 0.5)

            if self.is_free(probe):
                self.velocity.y = WATER_JUMP_SPEED
                self.move(glm.vec3(0.0, self.velocity.y * dt, 0.0))

    def move(self, delta):
        steps = 1 + int(max(abs(delta.x), abs(delta.y), abs(delta.z)) / MAX_SUBSTEP)
        dx, dy, dz = delta.x / steps, delta.y / steps, delta.z / steps

        world_voxels = self.app.scene.world.voxels
        half = PLAYER_WIDTH * 0.5
        blocked = False
        landed = False

        for _ in range(steps):
            if dx:
                before = self.position.x
                self.position.x += dx
                if self.collides(world_voxels):
                    if dx > 0.0:
                        self.position.x = math.floor(self.position.x + half) - half
                    else:
                        self.position.x = math.floor(self.position.x - half) + 1.0 + half
                    if self.collides(world_voxels):
                        self.position.x = before
                    self.velocity.x = 0.0
                    blocked = True

            if dz:
                before = self.position.z
                self.position.z += dz
                if self.collides(world_voxels):
                    if dz > 0.0:
                        self.position.z = math.floor(self.position.z + half) - half
                    else:
                        self.position.z = math.floor(self.position.z - half) + 1.0 + half
                    if self.collides(world_voxels):
                        self.position.z = before
                    self.velocity.z = 0.0
                    blocked = True

            if dy:
                before = self.position.y
                self.position.y += dy
                if self.collides(world_voxels):
                    feet = self.position.y - EYE_HEIGHT
                    if dy > 0.0:
                        self.position.y = (math.floor(feet + PLAYER_HEIGHT) - PLAYER_HEIGHT + EYE_HEIGHT)
                    else:
                        self.position.y = math.floor(feet) + 1.0 + EYE_HEIGHT
                        landed = True
                    if self.collides(world_voxels):
                        self.position.y = before
                    self.velocity.y = 0

        self.on_ground = landed
        return blocked

    def collides(self, world_voxels):
        x0, y0, z0, x1, y1, z1 = self.box(self.position)
        return box_hits(world_voxels, x0, y0, z0, x1, y1, z1)

    def is_free(self, position):
        x0, y0, z0, x1, y1, z1 = self.box(position)
        return not box_hits(self.app.scene.world.voxels, x0, y0, z0, x1, y1, z1)

    def box(self, position):
        half = PLAYER_WIDTH * 0.5
        feet = position.y - EYE_HEIGHT
        return (position.x - half, feet, position.z - half, position.x + half, feet + PLAYER_HEIGHT, position.z + half)

    def spawn_on_ground(self, x=None, z=None):
        world_voxels = self.app.scene.world.voxels
        x = self.position.x if x is None else x
        z = self.position.z if z is None else z

        half = PLAYER_WIDTH * 0.5
        top = -1
        for wx in (int(math.floor(x - half + 1e-4)), int(math.floor(x + half - 1e-4))):
            for wz in (int(math.floor(z - half + 1e-4)), int(math.floor(z + half - 1e-4))):
                top = max(top, highest_solid(world_voxels, wx, wz))

        self.position = glm.vec3(x, top + 1 + EYE_HEIGHT, z)

        for _ in range(8):
            if not self.collides(world_voxels):
                break
            self.position.y += 1.0

        self.velocity = glm.vec3(0.0)
        self.on_ground = True
        self.spawned = True
                
