from settings import *
import math
import moderngl as mgl
import numpy as np
import glm
from numba import njit
from player import is_solid

SQUARE = np.array([[0, 0], [1, 0], [0, 1], [1, 0], [1, 1], [0, 1]], dtype='f4')

VERTS_PER_PETAL = 2 * len(SQUARE)
VBO_FORMAT = '3f 3f 4f 4f'
ATTRS = ('in_shape', 'in_source', 'in_params', 'in_extra')
VERTEX_FLOATS = 14

@njit(cache=True)
def leaf_at(world_voxels, wx, wy, wz):
    cx = wx // CHUNK_SIZE
    cy = wy // CHUNK_SIZE
    cz = wz // CHUNK_SIZE
    chunk_index = cx + WORLD_W * cz + WORLD_AREA * cy
    voxel_index = (wx % CHUNK_SIZE) + CHUNK_SIZE * (wz % CHUNK_SIZE) + CHUNK_AREA * (wy % CHUNK_SIZE)
    return world_voxels[chunk_index, voxel_index] == PETAL_LEAF_ID

@njit(cache=True)
def find_leaf_source(world_voxels, px, py, pz, radius, drop_max, out):
    count = 0
    size = out.shape[0]
    radius_squared = radius * radius

    x0 = max(int(math.floor(px - radius)), 0)
    x1 = min(int(math.ceil(px + radius)), WORLD_W * CHUNK_SIZE - 1)
    z0 = max(int(math.floor(pz - radius)), 0)
    z1 = min(int(math.ceil(pz + radius)), WORLD_D * CHUNK_SIZE - 1)
    y0 = max(int(math.floor(py - radius)), 0)
    y1 = min(int(math.ceil(py + radius)), WORLD_H * CHUNK_SIZE - 2)

    for wx in range(x0, x1 + 1):
        dx = (wx + 0.5) - px
        for wz in range(z0, z1 + 1):
            dz = (wz + 0.5) - pz
            if dx * dx + dz * dz > radius_squared:
                continue

            for wy in range(y0, y1 + 1):
                if not leaf_at(world_voxels, wx, wy, wz):
                    continue
                if is_solid(world_voxels, wx, wy - 1, wz):
                    continue

                lowest = wy - 1 - int(drop_max)
                if lowest < 0:
                    lowest = 0
                floor_y = -1
                for below in range(wy - 1, lowest - 1, -1):
                    if is_solid(world_voxels, wx, below, wz):
                        floor_y = below
                        break

                if floor_y < 0:
                    drop = float(drop_max)
                else:
                    drop = float(wy - floor_y - 1)

                if count < size:
                    out[count, 0] = float(wx)
                    out[count, 1] = float(wy)
                    out[count, 2] = float(wz)
                    count += 1

    return count

def petal_hashes(x, y, z, index):
    seed = (x * 12.9898 + y * 78.233 + z * 37.719 + index * 4.581)[..., None]
    seeds = seed * np.array([1.0, 1.7, 2.3, 3.1, 4.7, 5.3, 6.1, 7.9, 8.3, 9.7])
    return np.sin(seeds) * 0.5 + 0.5

def fall_distance(phase, speed, drop, t):
    return np.mod(t * speed + phase, drop)

def petal_shape(size_a, size_b):
    size_a = np.asarray(size_a, dtype='f4').reshape(-1)
    size_b = np.asarray(size_b, dtype='f4').reshape(-1)
    count = len(size_a)

    side = np.array([0.0] * 6 + [1.0] * 6, dtype='f4')[None, :, None]
    corner = np.tile(SQUARE, (2, 1))[None]
    half = np.where(side < 0.5, size_a[:, None, None], size_b[:, None, None])

    x = (corner[..., 0:1] - (1.0 - side)) * 2.0 * half
    y = (corner[..., 1:2] - side) * 2.0 * half

    overlap = PETAL_OVERLAP * half
    x += np.where(side < 0.5, overlap, -overlap)
    y -= np.where(side < 0.5, overlap, -overlap)

    x -= (size_b - size_a)[:, None, None]
    y -= (size_a - size_b)[:, None, None]
    side = np.broadcast_to(side, (count, VERTS_PER_PETAL, 1))
    return np.concatenate([x, y, side], axis=2).astype('f4')

def petal_vertices(leaves):
    count = len(leaves) * PETAL_PER_LEAF
    if count == 0:
        return np.zeros((0, VERTEX_FLOATS), dtype='f4')

    x = np.repeat(leaves[:, 0], PETAL_PER_LEAF)
    y = np.repeat(leaves[:, 1], PETAL_PER_LEAF)
    z = np.repeat(leaves[:, 2], PETAL_PER_LEAF)
    drop = np.repeat(leaves[:, 3], PETAL_PER_LEAF)
    index = np.tile(np.arange(PETAL_PER_LEAF), len(leaves))

    h = petal_hashes(x, y, z, index)
    drop = np.maximum(drop, PETAL_MIN_DROP)

    source = np.stack([x + 0.5 + (h[:, 0] - 0.5) * 0.9,
                       y,
                       z + 0.5 + (h[:, 1] - 0.5) * 0.9], axis=1).astype('f4')
    params = np.stack([h[:, 2] * drop,
                       PETAL_FALL_MIN + h[:, 3] * (PETAL_FALL_MAX - PETAL_FALL_MIN),
                       drop,                                            
                       PETAL_SIZE * (0.7 + 0.6 * h[:, 4])], axis=1).astype('f4')
    extra = np.stack([PETAL_SWAY * (0.4 + 0.8 * h[:, 5]),
                      PETAL_SPIN_MIN + h[:, 6] * (PETAL_SPIN_MAX - PETAL_SPIN_MIN),
                      0.86 + 0.14 * h[:, 7],
                      h[:, 0] * 6.2832], axis=1).astype('f4')

    shapes = np.asarray(PETAL_SHAPES, dtype='f4')
    which = np.minimum((h[:, 8] * len(shapes)).astype(np.int64), len(shapes) - 1)
    built = petal_shape(shapes[:, 0], shapes[:, 1])

    per_vertex = np.repeat(np.arange(count), VERTS_PER_PETAL)
    data = np.empty((count * VERTS_PER_PETAL, VERTEX_FLOATS), dtype='f4')
    data[:, 0:3] = built[which].reshape(-1, 3)
    data[:, 3:6] = source[per_vertex]
    data[:, 6:10] = params[per_vertex]
    data[:, 10:14] = extra[per_vertex]
    return data

class Petals:
    def __init__(self, app):
        self.app = app
        self.ctx = app.ctx
        self.program = self.get_program()
        self.program['m_proj'].write(app.player.m_proj)
        self.program['bg_color'].write(BG_COLOR)
        self.program['u_light'].write(PETAL_COLOUR_LIGHT)
        self.program['u_dark'].write(PETAL_COLOUR_DARK)

        self.sources = np.zeros((PETAL_SOURCES_MAX, 4), dtype='f4')
        self.vbo = None
        self.vao = None
        self.petals = 0
        self.scanned_at = -1e9
        self.scanned_from = None
        self.scans = 0

    def get_program(self):
        with open('shaders/petals.vert') as file:
            vertex_shader = file.read()

        with open('shaders/petals.frag') as file:
            fragment_shader = file.read()

        return self.ctx.program(vertex_shader=vertex_shader, fragment_shader=fragment_shader)

    def should_rescan(self, position):
        if self.scanned_from is None:
            return True
        if self.app.time - self.scanned_at > PETAL_RESCAN:
            return True

        dx = float(position.x) - self.scanned_from[0]
        dy = float(position.y) - self.scanned_from[1]
        dz = float(position.z) - self.scanned_from[2]
        return dx * dx + dy * dy + dz * dz > PETAL_MOVE_RESCAN * PETAL_MOVE_RESCAN

    def rebuild(self, position):
        world = self.app.scene.world
        found = int(find_leaf_source(world.voxels, float(position.x), float(position.y), float(position.z), PETAL_RADIUS, PETAL_DROP_MAX, self.sources))
        leaves = self.sources[:found]
        self.scanned_at = self.app.time
        self.scanned_from = (float(position.x), float(position.y), float(position.z))
        self.scans += 1

        if found > PETAL_SOURCES_MAX // PETAL_PER_LEAF:
            keep = PETAL_SOURCES_MAX // PETAL_PER_LEAF
            stride = int(math.ceil(found / keep))
            leaves = leaves[::stride]

        self.upload(leaves)

    def upload(self, leaves):
        self.petals = len(leaves) * PETAL_PER_LEAF
        if self.petals == 0:
            self.vbo = None
            self.vao = None
            return

        data = petal_vertices(leaves)
        size = data.nbytes

        if self.vbo is None or size > self.vbo.size:
            self.vbo = self.ctx.buffer(reserve=max(size, 4096))
            self.vao = self.ctx.vertex_array(self.program, [(self.vbo, VBO_FORMAT, *ATTRS)], skip_errors=True)

        self.vbo.write(data)

    def update(self):
        position = self.app.player.position
        if self.should_rescan(position):
            self.rebuild(position)

        self.program['u_time'] = self.app.time
        self.program['m_view'].write(self.app.player.m_view)

    def render(self):
        if self.vao is None or self.petals == 0:
            return

        ctx = self.ctx
        ctx.enable(mgl.BLEND)
        ctx.blend_func = mgl.SRC_ALPHA, mgl.ONE_MINUS_SRC_ALPHA
        ctx.depth_mask = False
        ctx.disable(mgl.CULL_FACE)
        self.vao.render(vertices=self.petals * VERTS_PER_PETAL)
        ctx.depth_mask = True
        ctx.enable(mgl.CULL_FACE)
