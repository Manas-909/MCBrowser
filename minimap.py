from settings import *
import moderngl as mgl
import numpy as np
import pygame as pg
from numba import njit

COLUMNS_X = WORLD_W * CHUNK_SIZE
COLUMNS_Z = WORLD_D * CHUNK_SIZE

BLOCK_COLORS = np.array([
    (0.10, 0.11, 0.13),         
    (0.84, 0.79, 0.56),         
    (0.33, 0.61, 0.26),         
    (0.47, 0.33, 0.21),        
    (0.50, 0.50, 0.53),         
    (0.93, 0.95, 0.98),         
    (0.93, 0.60, 0.72),
    (0.44, 0.31, 0.20),  
], dtype='f4')

WATER_SHALLOW = np.array((0.32, 0.66, 0.80), dtype='f4')
WATER_DEEP = np.array((0.10, 0.30, 0.62), dtype='f4')

@njit(cache=True)
def build_top_map(world_voxels):
    height = np.full((COLUMNS_X, COLUMNS_Z), -1, np.int16)
    block = np.zeros((COLUMNS_X, COLUMNS_Z), np.uint8)

    for cx in range(WORLD_W):
        for cz in range(WORLD_D):
            for lz in range(CHUNK_SIZE):
                wz = cz * CHUNK_SIZE + lz
                for lx in range(CHUNK_SIZE):
                    wx = cx * CHUNK_SIZE + lx
                    base = lx + CHUNK_SIZE * lz
                    for cy in range(WORLD_H):
                        chunk_index = cx + WORLD_W * cz + WORLD_AREA * cy
                        for ly in range(CHUNK_SIZE):
                            value = world_voxels[chunk_index, base + CHUNK_AREA * ly]
                            if value != 0:
                                height[wx, wz] = cy * CHUNK_SIZE + ly
                                block[wx, wz] = value
    return height, block

@njit(cache=True)
def column_top(world_voxels, wx, wz):
    cx = wx // CHUNK_SIZE
    cz = wz // CHUNK_SIZE
    lx = wx % CHUNK_SIZE
    lz = wz % CHUNK_SIZE
    base = lx + CHUNK_SIZE * lz

    top = -1
    block = 0
    for cy in range(WORLD_H):
        chunk_index = cx + WORLD_W * cz + WORLD_AREA * cy
        for ly in range(CHUNK_SIZE):
            value = world_voxels[chunk_index, base + CHUNK_AREA * ly]
            if value != 0:
                top = cy * CHUNK_SIZE + ly
                block = value
    return top, block

class Minimap:
    def __init__(self, app):
        self.app = app
        self.ctx = app.ctx
        self.enabled = MINIMAP_ENABLED
        self.height = None
        self.block = None
        self.colours = None
        self.texture = None
        self.program = self.get_program()
        self.vao = self.get_vao()
        self.rebuild()

    def get_program(self):
        with open('shaders/minimap.vert') as file:
            vertex_shader = file.read()

        with open('shaders/minimap.frag') as file:
            fragment_shader = file.read()

        return self.ctx.program(vertex_shader=vertex_shader, fragment_shader=fragment_shader)

    def get_vao(self):
        vertices = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype='f4')
        vbo = self.ctx.buffer(vertices)
        return self.ctx.vertex_array(self.program, [(vbo, '2f', 'in_position')])

    def render(self, size=None):
        if not self.enabled:
            return

        size = size if size is not None else self.ctx.screen.size
        side = self.size_px(size[1])
        margin = side * MINIMAP_MARGIN
        player = self.app.player

        self.ctx.disable(flags=mgl.DEPTH_TEST | mgl.CULL_FACE)

        self.program['u_origin'].value = (margin, margin)
        self.program['u_size'].value = side
        self.program['u_player'].value = (player.position.x, player.position.z)
        self.program['u_yaw'].value = player.yaw
        self.program['u_zoom'].value = MINIMAP_ZOOM
        self.program['u_world'].value = float(COLUMNS_X)
        self.program['u_alpha'].value = MINIMAP_ALPHA
        self.program['u_map'] = 3
        self.texture.use(location=3)

        self.vao.render(mgl.TRIANGLE_STRIP)
        self.ctx.enable(flags=mgl.DEPTH_TEST | mgl.CULL_FACE)

    @staticmethod
    def size_px(window_height):
        side = window_height * MINIMAP_SIZE_PX
        side = max(MINIMAP_SIZE_MIN_PX, MINIMAP_SIZE_MAX_PX, side)
        return float(int(side))

    def rect_px(self, window_size):
        side = self.size_px(window_size[1])
        return side * MINIMAP_MARGIN, side * MINIMAP_MARGIN, side

    def rebuild(self):
        self.height, self.block = build_top_map(self.app.scene.world.voxels)
        self.colours = self.paint_region(0, COLUMNS_X, 0, COLUMNS_Z)

        data = self.colours.transpose(1, 0, 2).tobytes()
        if self.texture is None:
            self.texture = self.ctx.texture((COLUMNS_X, COLUMNS_Z), 3, data)
            self.texture.filter = (mgl.NEAREST, mgl.NEAREST)
            self.texture.repeat_x = False
            self.texture.repeat_y = False
        else:
            self.texture.write(data)

    def paint_region(self, x0, x1, z0, z1):
        h = self.height.astype('f4')
        xs = np.arange(x0, x1)
        zs = np.arange(z0, z1)

        left = h[np.clip(xs - 1, 0, COLUMNS_X - 1)][:, zs]
        right = h[np.clip(xs + 1, 0, COLUMNS_X - 1)][:, zs]
        up = h[x0:x1, np.clip(zs - 1, 0, COLUMNS_Z - 1)]
        down = h[x0:x1, np.clip(zs + 1, 0, COLUMNS_Z - 1)]

        shade = np.clip(1.0 + MINIMAP_HILL_SHADE * (left - right) + MINIMAP_HILL_SHADE * (up - down), 0.72, 1.28)

        top = self.height[x0:x1, zs]
        rgb = BLOCK_COLORS[self.block[x0:x1, zs]] * shade[..., None]

        depth = (np.clip(WATER_LINE - top.astype('f4'), 0.0, 8.0) / 8.0)[..., None]
        water = WATER_SHALLOW + (WATER_DEEP - WATER_SHALLOW) * depth
        rgb = np.where((top < WATER_LINE)[..., None], water * (0.80 + 0.20 * shade[..., None]), rgb)

        return (np.clip(rgb, 0.0, 1.0) * 255.0).astype('uint8')

    def on_voxel_changed(self, world_pos):
        wx, wy, wz = (int(round(v)) for v in world_pos)
        if not (0 <= wx < COLUMNS_X and 0 <= wz < COLUMNS_Z):
            return

        top, block = column_top(self.app.scene.world.voxels, wx, wz)
        self.height[wx, wz] = top
        self.block[wx, wz] = block

        x0, x1 = max(wx - 1, 0), min(wx + 2, COLUMNS_X)
        z0, z1 = max(wz - 1, 0), min(wz + 2, COLUMNS_Z)
        patch = self.paint_region(x0, x1, z0, z1)
        self.colours[x0:x1, z0:z1] = patch
        self.texture.write(patch.transpose(1, 0, 2).tobytes(), viewport=(x0, z0, x1 - x0, z1 - z0))

    def update(self):
        handler = self.app.scene.world.voxel_handler
        if handler.last_change is not None:
            self.on_voxel_changed(handler.last_change)
            handler.last_change = None

    def handle_event(self, event):
        if event.type == pg.KEYDOWN and event.key == pg.K_m:
            self.toggle()

    def toggle(self):
        self.enabled = not self.enabled
        return self.enabled