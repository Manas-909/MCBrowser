from settings import *
import moderngl as mgl
import numpy as np
import pygame as pg

class Hotbar:
    def __init__(self, app):
        self.app = app
        self.ctx = app.ctx
        self.slots = [None] * HOTBAR_SLOTS
        self.selected = 0
        self.program = self.get_program()
        self.vao = self.get_vao()

    def get_program(self):
        with open('shaders/hotbar.vert') as file:
            vertex_shader = file.read()

        with open('shaders/hotbar.frag') as file:
            fragment_shader = file.read()

        return self.ctx.program(vertex_shader=vertex_shader, fragment_shader=fragment_shader)

    def get_vao(self):
        vertices = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype='f4')
        vbo = self.ctx.buffer(vertices)
        return self.ctx.vertex_array(self.program, [(vbo, '2f', 'in_position')])

    def render(self, size=None):
        size = size if size is not None else self.ctx.screen.size

        self.ctx.disable(flags=mgl.DEPTH_TEST | mgl.CULL_FACE)

        self.program['u_res'].value = size
        self.program['u_slot'].value = self.slot_px(size[1])
        self.program['u_selected'].value = self.selected
        self.program['u_slots'].value = len(self.slots)
        self.program['u_alpha'].value = HOTBAR_ALPHA
        self.vao.render(mgl.TRIANGLE_STRIP)

        self.ctx.enable(flags=mgl.DEPTH_TEST | mgl.CULL_FACE)

    @staticmethod
    def slot_px(window_height):
        side = window_height * HOTBAR_SLOTS_PX
        side = max(HOTBAR_SLOTS_MIN_PX, min(HOTBAR_SLOTS_MAX_PX, side))
        return float(int(side))

    def bar_px(self, window_size):
        slot = self.slot_px(window_size[1])
        return slot * len(self.slots), slot

    def handle_event(self, event):
        if event.type == pg.KEYDOWN:
            if pg.K_1 <= event.key <= pg.K_9:
                self.select(event.key - pg.K_1)
            elif pg.K_KP1 <= event.key <= pg.K_KP9:
                self.select(event.key - pg.K_KP1)
        elif event.type == pg.MOUSEWHEEL:
            self.select(self.selected - event.y)

    def select(self, index):
        if not self.slots:
            return

        self.selected = index % len(self.slots)
