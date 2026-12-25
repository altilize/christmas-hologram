"""Animation state machine and OpenGL rendering."""

import math
from pathlib import Path

import moderngl
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import shaders
from .gestures import Hand, HandRoles, read_shape

ASSETS = Path(__file__).parent.parent / 'assets'
FONT = ASSETS / 'YesevaOne.ttf'

# Settings
PARTICLES = 42000  # lower this on slow GPUs
BOX_SIZE = 1.8  # box edge relative to palm length
FORM = 0.6  # seconds for particles to assemble into an object

# name, two dust colours (linear RGB), room dimming, spin speed (rad/s)
OBJECTS = [
    ('gift', (1, 0.026, 0.065), (1, 0.565, 0.08), 0.16, 0.7),
    ('reindeer', (1, 0.474, 0.13), (1, 0.87, 0.63), 0.20, 0),
    ('globe', (1, 1, 1), (0.62, 0.776, 1), 0.24, 0.35),
    ('tree', (1, 0.565, 0.08), (1, 0.88, 0.55), 0.50, 0.45),
]
GIFT, REINDEER, GLOBE, TREE = range(4)
HALF = 0.57  # half of the box edge


def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def rot(axis, a):
    c, s, m = math.cos(a), math.sin(a), np.eye(4)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    m[i, i] = m[j, j] = c
    m[i, j], m[j, i] = -s, s
    return m


def place(pos, scale):
    m = np.eye(4)
    m[:3, :3] *= scale
    m[:3, 3] = pos
    return m


def gl(m):
    return m.T.astype('f4').tobytes()


def sphere(r, n=24, m=16):
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, n + 1), np.linspace(0, np.pi, m + 1))
    p = np.stack([np.cos(u) * np.sin(v), np.cos(v), np.sin(u) * np.sin(v)], -1)
    q = np.concatenate([p[:-1, :-1], p[:-1, 1:], p[1:, 1:], p[:-1, :-1], p[1:, 1:], p[1:, :-1]], -1).reshape(-1, 3)
    return q * r


def frame_mesh():
    """Twelve cylindrical edges and eight corner nodes."""
    ends, tri = [], []
    a = np.linspace(0, 2 * np.pi, 9)
    ring = np.stack([np.cos(a), np.sin(a)], -1) * 0.0048
    for axis in range(3):
        for s in (-HALF, HALF):
            for t in (-HALF, HALF):
                for k in range(8):
                    for end, r in ((-1, k), (-1, k + 1), (1, k + 1), (-1, k), (1, k + 1), (1, k)):
                        p = np.zeros(3)
                        p[axis] = end * HALF
                        p[(axis + 1) % 3], p[(axis + 2) % 3] = s + ring[r, 0], t + ring[r, 1]
                        tri.append(p)
    ball = sphere(0.02, 16, 10)
    for x in (-HALF, HALF):
        for y in (-HALF, HALF):
            for z in (-HALF, HALF):
                ends.append(ball + (x, y, z))
    return np.concatenate([np.array(tri), *ends])


class Scene:
    def __init__(self, ctx, size, sound=None):
        self.ctx, self.sound = ctx, sound
        self.roles = HandRoles()
        self.phase, self.t, self.i, self.spin = 'hidden', 0.0, 0, 0.0
        self.target = None  # (position, scale, roll, yaw) derived from the hand
        self.pos, self.scale, self.roll, self.yaw, self.on = np.zeros(3), 0.6, 0.0, 0.0, 0.0
        self.time = self.run = self.fall = self.sway = self.storm = 0.0
        self.snow, self.dim, self.solid = 0.1, 0.05, 0.0
        self.manual, self.error = False, ''
        self.u = dict(blast=0.0, morph=0.0, alpha=0.0, glow=0.0, wild=1.0)
        self.speed, self.old_spin, self.old_speed, self.sway_t = 0.0, 0.0, 0.0, 0.0
        self.pace = 0.0
        self.start = dict(self.u)  # particle state when the current phase began
        self.pending = None
        self._build()
        self.resize(size)

    # ---------- Setup ----------
    def _build(self):
        ctx, data = self.ctx, np.load(ASSETS / 'objects.npz')
        P = {k: ctx.program(vertex_shader=v, fragment_shader=f) for k, (v, f) in shaders.PROGRAMS.items()}
        self.P, buf = P, lambda a, t='f4': ctx.buffer(np.ascontiguousarray(a, t).tobytes())
        self.meshes, self.homes = [], []
        for name, *_ in OBJECTS:
            pos, nor, idx = data[f'{name}_pos'], data[f'{name}_nor'], buf(data[f'{name}_idx'], 'u4')
            look, frames = buf(np.concatenate([data[f'{name}_col'], data[f'{name}_mat']], 1)), []
            n = len(pos)
            vb = [buf(np.concatenate([p, q], 1)) for p, q in zip(pos, nor)]
            for f in range(n):  # interpolate each reindeer pose into the next
                frames.append(
                    ctx.vertex_array(
                        P['mesh'],
                        [
                            (vb[f], '3f 3f', 'pos', 'nor'),
                            (vb[(f + 1) % n], '3f 3f', 'pos2', 'nor2'),
                            (look, '3f 3f', 'col', 'mat'),
                        ],
                        idx,
                    )
                )
            self.meshes.append(frames)
            self.homes.append(self._sample(name, data, frames[0]))
        self.run_time = float(data['run_duration'])
        self.run_pos, self.run_nor = data['reindeer_pos'], data['reindeer_nor'].astype('f4')

        rng = np.random.default_rng(1)
        self.dust_buf = [ctx.buffer(reserve=PARTICLES * 12, dynamic=True) for _ in range(8)]
        self.dust = ctx.vertex_array(
            P['dust'],
            [
                (b, '3f', n)
                for b, n in zip(self.dust_buf, ('homeA', 'norA', 'colA', 'matlA', 'homeB', 'norB', 'colB', 'matlB'))
            ]
            + [(buf(rng.random((PARTICLES, 4))), '4f', 'seed')],
        )
        self.flakes = ctx.vertex_array(P['snow'], [(buf(rng.random((1300, 4))), '4f', 'seed')])
        self.inner = ctx.vertex_array(P['inner'], [(buf(rng.random((420, 3))), '3f', 'seed')])
        gp, gc = data['glow_pos'], data['glow_col']
        lamps = np.concatenate([np.c_[gp, gc, np.full(len(gp), 0.12)], [[0, 0.545, 0, 1, 0.72, 0.3, 0.8]]])
        self.lamps = ctx.vertex_array(P['lamp'], [(buf(lamps), '3f 3f 1f', 'pos', 'col', 'size')])
        self.cube = ctx.vertex_array(P['flat'], [(buf(frame_mesh()), '3f', 'pos')])
        self.glass = ctx.vertex_array(P['glass'], [(buf(sphere(0.424, 64, 40)), '3f', 'pos')])
        quad = buf([[0, 0], [1, 0], [0, 1], [1, 1]])
        self.back = ctx.vertex_array(P['back'], [(quad, '2f', 'q')])
        self.label = ctx.vertex_array(P['label'], [(quad, '2f', 'q')])
        self.cam_tex, self.cam_size, self.labels, self.label_on, self.label_text = None, (16, 9), {}, 0.0, ''
        self.tone = self.tone0 = np.array(OBJECTS[0][1:3], float)
        self._load(self.homes[0], self.homes[0], 0)

    def _exposed(self, vao, points):
        """Mask of points visible from outside, tested against depth maps from 32 directions."""
        ctx, n, seen = self.ctx, 768, np.zeros(len(points), bool)
        depth = ctx.depth_texture((n, n))
        fbo, prog = ctx.framebuffer(depth_attachment=depth), self.P['mesh']
        fbo.use()
        ctx.enable_only(moderngl.DEPTH_TEST)
        prog['model'].write(gl(np.eye(4)))
        prog['solid'], prog['step'] = 1.01, 0
        for i in range(32):
            z = 1 - (i + 0.5) / 16
            d = np.array(
                [math.cos(i * 2.39996) * math.sqrt(1 - z * z), z, math.sin(i * 2.39996) * math.sqrt(1 - z * z)]
            )
            right = np.cross((0, 1, 0), d)
            right /= np.linalg.norm(right)
            view = np.eye(4)
            view[:3, :3] = np.stack([right, np.cross(d, right), -d])  # depth increases away from the viewer
            fbo.clear(depth=1)
            prog['vp'].write(gl(view))
            vao.render()
            near = np.frombuffer(depth.read(alignment=1), 'f4').reshape(n, n)
            q = points @ view[:3, :3].T * 0.5 + 0.5
            x, y = np.clip((q[:, :2] * n).astype(int), 0, n - 1).T
            seen |= q[:, 2] < near[y, x] + 0.004
        fbo.release()
        depth.release()
        return seen

    def _sample(self, name, data, vao):
        """Uniform random points on the outer surface: position, normal, colour and material."""
        rng = np.random.default_rng(5)
        tri = data[f'{name}_idx'].reshape(-1, 3).astype(int)
        p = data[f'{name}_pos'][0][tri]
        area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
        many = PARTICLES * 5
        pick = tri[rng.choice(len(tri), many, p=area / area.sum())]
        a, b = np.sqrt(rng.random(many)), rng.random(many)
        weight = np.stack([1 - a, a * (1 - b), a * b], -1)[..., None].astype('f4')
        good = np.nonzero(self._exposed(vao, (data[f'{name}_pos'][0][pick] * weight).sum(1)))[0]
        good = np.resize(good, PARTICLES)
        pick, weight = pick[good], weight[good]
        if name == 'reindeer':
            self.run_pick, self.run_weight = pick, weight
        return tuple(
            (v.astype('f4')[pick] * weight).sum(1)
            for v in (data[f'{name}_pos'][0], data[f'{name}_nor'][0], data[f'{name}_col'], data[f'{name}_mat'])
        )

    def _load(self, a, b, tone):
        self.loaded = b
        for vb, arr in zip(self.dust_buf, (*a, *b)):
            vb.write(arr.tobytes())
        self.u['morph'] = 0.0
        self.tone0, self.tone1 = self.tone, np.array(OBJECTS[tone][1:3], float)

    def resize(self, size):
        self.size = W, H = max(2, size[0]), max(2, size[1])
        self.aspect = W / H
        self.cam_z = 1 / math.tan(math.radians(16))  # the z = 0 plane is 2 units tall
        f, near, far = self.cam_z, 0.1, 30
        proj = np.zeros((4, 4))
        proj[0, 0], proj[1, 1], proj[2, 2], proj[2, 3], proj[3, 2] = (
            f / self.aspect,
            f,
            (far + near) / (near - far),
            2 * far * near / (near - far),
            -1,
        )
        self.vp = proj @ place((0, 0, -self.cam_z), 1)
        self.px = H / 720
        self.labels = {}

    # ---------- Hands ----------
    def to_stage(self, p):
        va = self.cam_size[0] / self.cam_size[1]
        return np.stack(
            [
                (0.5 - p[:, 0]) * 2 * self.aspect * max(1, va / self.aspect),
                (0.5 - p[:, 1]) * 2 * max(1, self.aspect / va),
            ],
            -1,
        )

    def set_hands(self, found, dt):
        hands = [Hand(self.to_stage(a), w, read_shape(w)) for a, w in found]
        holder, event = self.roles.update(hands, min(dt, 0.15))
        if holder:
            self.target = self._box(holder)
        elif not self.roles.holder and not self.manual:
            self.target = None
        if event:
            self.handle(event)

    def _box(self, h):
        s, w = h.s, h.world
        k, tip, thumb = s[5], s[8], s[4]
        scale = min(0.9, max(0.24, max(0.08, np.linalg.norm(s[0] - s[9])) * BOX_SIZE / (2 * HALF)))
        side = 1 if thumb[0] >= k[0] else -1
        # The box sits in the crook of the L: up along the index finger, out towards the thumb.
        pos = np.array([(k[0] + tip[0]) / 2 + side * scale * 0.45, (k[1] + tip[1]) / 2 + scale * 0.08, 0])
        clamp = lambda v: max(-0.6, min(0.6, v))
        roll = clamp(-math.atan2(tip[0] - k[0], max(0.02, tip[1] - k[1])) * 0.6)
        dx, dz = w[17, 0] - w[5, 0], w[17, 2] - w[5, 2]
        yaw = clamp(-math.atan2(dz, abs(dx) + 0.02) * 0.5 * (1 if dx >= 0 else -1)) + side * 0.32
        return pos, scale, roll, yaw

    # ---------- Phases: hidden, form, solid, cloud, leave ----------
    def go(self, phase):
        self.start = dict(self.u)  # the next phase continues from here without a jump
        self.phase, self.t = phase, 0.0

    def _form(self, source, i):
        self.i = i
        self._load(source, self.homes[i], i)
        if self.sound:
            self.sound.form(i)
        self.go('form')
        if self.start['alpha'] < 0.05:
            self.start['blast'], self.tone0 = 1.0, self.tone1  # appear from nothing
        # The old object keeps its own spin while the new one already rotates as particles.
        self.old_spin, self.old_speed = self.spin, self.speed
        self.spin = self.sway_t = self.run = self.pace = 0.0

    def step(self):
        """Reindeer gallop position: (pose index, fraction to the next pose)."""
        f = self.run / self.run_time * len(self.run_pos) % len(self.run_pos)
        return int(f), f % 1

    def home_now(self):
        """Particle positions for the current pose, so a burst starts from the exact visible shape."""
        home = self.homes[self.i]
        if self.i != REINDEER:
            return home
        f, k = self.step()
        pose = lambda v: (
            ((v[f] * (1 - k) + v[(f + 1) % len(v)] * k)[self.run_pick] * self.run_weight).sum(1).astype('f4')
        )
        return pose(self.run_pos), pose(self.run_nor), *home[2:]

    def handle(self, event):
        # Queue gestures that arrive slightly early instead of dropping them.
        early = (event == 'open' and self.phase == 'form' and self.t < FORM * 0.8) or (
            event == 'fist' and self.phase == 'cloud' and self.t < 0.12
        )
        self.pending = event if early else None
        if early:
            return
        ph = self.phase
        if event == 'grab':
            if ph in ('hidden', 'leave'):
                self._form(self.homes[self.i], self.i)
        elif event == 'open' and (ph == 'solid' or ph == 'form'):
            home = self.home_now()
            self._load(home, home, self.i)
            if self.sound:
                self.sound.explode()
            self.go('cloud')
        elif event == 'fist':
            if ph == 'cloud':
                self._form(self.loaded, (self.i + 1) % len(OBJECTS))  # loops back to the gift
        elif event == 'release' and ph in ('form', 'solid', 'cloud'):
            if ph != 'cloud':
                home = self.home_now()
                self._load(home, home, self.i)
            self.go('leave')

    def key_box(self):
        """Keyboard fallback: show the box without a hand."""
        self.manual = not self.manual
        if self.manual:
            self.target = self.target or (np.array([-self.aspect * 0.42, 0.12, 0]), 0.52, 0.05, 0.35)
            self.handle('grab')
        else:
            self.target = None
            self.handle('release')

    def key_trigger(self):
        self.handle('fist' if self.phase == 'cloud' else 'open')

    def update(self, dt):
        self.t += dt
        self.time += dt
        if self.pending:
            self.handle(self.pending)
        t, u, last, s0 = self.t, self.u, self.i == TREE, self.start
        mix = lambda a, b, k: a + (b - a) * k
        self.tone = mix(self.tone0, self.tone1, smooth(t / 0.4))
        solid, box_on = 0.0, 1 if self.target else 0
        u['wild'] = mix(s0['wild'], 1.5 if last and self.phase != 'form' else 1.0, smooth(t / 0.3))
        u['glow'] = mix(s0['glow'], 0.35 if last else 0.0, smooth(t / 0.3))
        ph = self.phase
        if ph == 'form':
            x = min(1, t / FORM)
            u['morph'] = min(1, x / 0.8)
            u['blast'] = s0['blast'] * (1 - x) ** 2.2
            solid = smooth((x - 0.66) / 0.28)
            u['alpha'] = mix(s0['alpha'], 1, smooth(t / 0.1)) * (1 - smooth((t / FORM - 0.9) / 0.25))
            if x >= 1 and t > FORM * 1.3:
                self.go('solid')
        elif ph == 'solid':
            solid, u['alpha'] = 1.0, 0.0
        elif ph == 'cloud':
            solid = 1 - smooth(t / 0.12)
            u['alpha'] = mix(s0['alpha'], 1, smooth(t / 0.05))
            u['blast'] = mix(s0['blast'], 1 + min(0.12, t * 0.03), 1 - math.exp(-t * 6))
        elif ph == 'leave':
            solid = 1 - smooth(t / 0.12)
            u['blast'] = mix(s0['blast'], 1, 1 - math.exp(-t * 5))
            u['alpha'] = mix(s0['alpha'], 1, smooth(t / 0.05)) * (1 - smooth(t / 0.45))
            if t > 0.45:
                u['blast'] = 0.0
                self.go('hidden')
        else:
            u['alpha'] = u['blast'] = 0.0
        self.solid = solid
        # Rotation never stops between phases. The reindeer sways gently to stay in profile.
        self.sway_t += dt
        self.speed = 0.3 * math.cos(self.sway_t * 1.2) if self.i == REINDEER else OBJECTS[self.i][4]
        self.spin += self.speed * dt
        self.old_spin += self.old_speed * dt
        if self.i == REINDEER and ph in ('form', 'solid', 'leave'):
            # Start galloping only after the particles fade, otherwise the legs appear doubled.
            self.pace += ((ph != 'form' or u['alpha'] < 0.05) - self.pace) * min(1, dt * 7)
            self.run += dt * self.pace

        # The box follows the hand. Faster motion gets less smoothing.
        if self.target:
            p, scale, roll, yaw = self.target
            if self.on < 0.02:
                self.pos, self.scale, self.roll, self.yaw = p.copy(), scale, roll, yaw
            k = 1 - math.exp(-dt * (9 + float(np.linalg.norm(p - self.pos)) * 90))
            s = 1 - math.exp(-dt * 8)
            self.pos = self.pos + (p - self.pos) * k
            self.scale += (scale - self.scale) * s
            self.roll += (roll - self.roll) * s
            self.yaw += (yaw - self.yaw) * s
        self.on += (box_on - self.on) * (1 - math.exp(-dt * (9 if box_on else 14)))
        T = self.time
        self.rig = (
            place(self.pos, self.scale)
            @ rot(2, self.roll)
            @ rot(1, self.yaw + math.sin(T * 0.5) * 0.08)
            @ rot(0, 0.12 + math.sin(T * 0.7) * 0.04)
        )

        active, k = self.phase != 'hidden', min(1, dt * 3)
        self.dim += ((0.05 if not active else OBJECTS[self.i][3]) - self.dim) * k
        blizzard = (self.phase == 'cloud' and self.i == GLOBE) or (
            self.phase == 'form' and self.i == TREE and self.t < 0.5
        )
        goal = 1.0 if blizzard else 0.3 if active else 0.1
        self.snow += (goal - self.snow) * min(1, dt * (6 if blizzard else 2.5))
        self.storm += (blizzard - self.storm) * min(1, dt * 2.5)
        self.fall += dt * (1 + self.storm * 4)
        self.sway += dt * (0.008 + self.storm * 0.3)

        if self.error:
            self.label_text = self.error  # camera problems are the only on-screen text
        self.label_on += ((1 if self.error else 0) - self.label_on) * min(1, dt * 9)

    def dust_mats(self):
        """Source and target particle transforms. Both keep rotating while objects change."""
        spun = self.rig @ rot(1, self.spin)
        if self.phase == 'form':
            return self.rig @ rot(1, self.old_spin), spun
        return spun, spun

    # ---------- Rendering ----------
    def set_frame(self, bgr):
        h, w = bgr.shape[:2]
        if not self.cam_tex or self.cam_tex.size != (w, h):
            if self.cam_tex:
                self.cam_tex.release()
            self.cam_tex = self.ctx.texture((w, h), 3, alignment=1)
            self.cam_tex.swizzle = 'BGR1'
            self.cam_size = w, h
        self.cam_tex.write(np.ascontiguousarray(bgr))

    def _label(self, s):
        if s not in self.labels:
            font = ImageFont.truetype(str(FONT), max(16, round(self.size[1] * 0.042)))
            x0, y0, x1, y1 = font.getbbox(s)
            pad = font.size // 2
            im = Image.new('L', (x1 - x0 + pad * 2, y1 - y0 + pad * 2))
            ImageDraw.Draw(im).text((pad - x0, pad - y0), s, 255, font=font)
            self.labels[s] = self.ctx.texture(im.size, 1, im.tobytes(), alignment=1)
        return self.labels[s]

    def render(self, fbo):
        ctx, P, vp, W, H = self.ctx, self.P, self.vp, *self.size
        fbo.use()
        fbo.clear(0.02, 0.03, 0.07, 1, depth=1)
        ctx.enable_only(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA  # all shaders output premultiplied alpha
        if self.cam_tex:
            va = self.cam_size[0] / self.cam_size[1]
            self.cam_tex.use(0)
            P['back']['cover'] = min(1, self.aspect / va), min(1, va / self.aspect)
            P['back']['dim'] = self.dim
            self.back.render(moderngl.TRIANGLE_STRIP)
        spun = self.rig @ rot(1, self.spin)
        if self.solid > 0.01:
            ctx.enable(moderngl.DEPTH_TEST)
            f, part = self.step() if self.i == REINDEER else (0, 0)
            m = P['mesh']
            m['vp'].write(gl(vp))
            m['model'].write(gl(spun))
            m['eye'], m['solid'], m['step'] = (0, 0, self.cam_z), self.solid, part
            self.meshes[self.i][f].render()
        if self.on > 0.01:
            ctx.enable(moderngl.DEPTH_TEST)
            P['flat']['mvp'].write(gl(vp @ self.rig @ place((0, 0, 0), self.on)))
            P['flat']['alpha'] = 0.88 * self.on
            self.cube.render()
        fbo.depth_mask = False
        if self.solid > 0.01 and self.i in (GLOBE, TREE):
            ctx.enable(moderngl.PROGRAM_POINT_SIZE)
            name, vao = ('inner', self.inner) if self.i == GLOBE else ('lamp', self.lamps)
            P[name]['mvp'].write(gl(vp @ spun))
            P[name]['time'], P[name]['k'], P[name]['unit'] = self.time, self.solid, self.scale * H / 2 * self.cam_z
            vao.render(moderngl.POINTS)
            if self.i == GLOBE:
                g = P['glass']
                g['vp'].write(gl(vp))
                g['model'].write(gl(self.rig @ place((0, 0.06, 0), 1)))
                g['eye'], g['k'] = (0, 0, self.cam_z), self.solid
                self.glass.render()
        ctx.enable_only(moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)
        if self.u['alpha'] > 0.005:
            d = P['dust']
            a, b = self.dust_mats()
            d['vp'].write(gl(vp))
            d['matA'].write(gl(a))
            d['matB'].write(gl(b))
            d['eye'] = 0, 0, self.cam_z
            d['scale'], d['time'], d['px'], d['dust1'], d['dust2'] = self.scale, self.time, self.px, *self.tone
            for k, v in self.u.items():
                d[k] = v
            self.dust.render(moderngl.POINTS)
        s = P['snow']
        s['fall'], s['sway'], s['time'], s['amount'], s['storm'], s['px'] = (
            self.fall,
            self.sway,
            self.time,
            self.snow,
            self.storm,
            self.px,
        )
        self.flakes.render(moderngl.POINTS)
        if self.label_on > 0.01 and self.label_text:
            tex = self._label(self.label_text)
            tex.use(0)
            w, h = tex.width / W * 2, tex.height / H * 2
            P['label']['box'], P['label']['k'] = (-w / 2, -0.9, w, h), self.label_on
            P['label']['texel'] = 1 / tex.width, 1 / tex.height
            self.label.render(moderngl.TRIANGLE_STRIP)
        fbo.depth_mask = True
