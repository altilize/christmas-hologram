"""Classifies hand poses from 21 MediaPipe landmarks and assigns a role to each hand."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Hand:
    s: np.ndarray  # 21 x 2, scene coordinates
    world: np.ndarray  # 21 x 3, metres
    shape: str

    @property
    def x(self):
        return float(self.s[9, 0])

    @property
    def y(self):
        return float(self.s[9, 1])


def read_shape(w):
    """Return 'open', 'L', 'fist' or 'other'. Uses 3D landmarks, so distance to the camera does not matter."""
    d = lambda a, b: float(np.linalg.norm(w[a] - w[b])) or 1e-6
    reach = lambda tip, knuckle: d(tip, 0) / d(knuckle, 0)
    index, rest = reach(8, 5), [reach(12, 9), reach(16, 13), reach(20, 17)]
    thumb = d(4, 5) / d(0, 9)
    if index > 1.42 and min(rest) > 1.36:
        return 'open'
    if index > 1.45 and max(rest) < 1.4 and thumb > 0.53:
        return 'L'
    if index < 1.32 and sum(rest) / 3 < 1.32:
        return 'fist'
    return 'other'


class HandRoles:
    """One hand holds the box, the other triggers it. Brief tracking dropouts are filtered out."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.holder = self.trigger = None
        self.lost = self.fist = self.l_time = 0.0
        self.held, self.count = '', 0

    def update(self, hands, dt):
        far = lambda h, p: math.hypot(h.x - p[0], h.y - p[1])
        event = holder = None
        if self.holder:
            near = min(hands, key=lambda h: far(h, self.holder), default=None)
            if near is not None and far(near, self.holder) < 0.7:
                is_trigger = len(hands) == 1 and self.trigger and far(near, self.trigger) < far(near, self.holder)
                if not is_trigger:
                    holder = near
            self.lost = 0 if holder else self.lost + dt
            self.fist = self.fist + dt if holder and holder.shape == 'fist' else 0
            if self.lost > 0.5 or self.fist > 0.2:
                self.reset()
                return None, 'release'
            if holder:
                self.holder = (holder.x, holder.y)
        else:
            l = next((h for h in hands if h.shape == 'L'), None)
            self.l_time = self.l_time + dt if l else 0
            if self.l_time > 0.12:
                self.holder, self.lost, self.fist = (l.x, l.y), 0, 0
                holder, event = l, 'grab'
        if self.holder:
            other = next((h for h in hands if h is not holder and (holder or far(h, self.holder) > 0.5)), None)
            self.trigger = (other.x, other.y) if other else None
            s = other.shape if other and other.shape in ('open', 'fist') else ''
            self.count = self.count + 1 if s and s == self.held else int(bool(s))
            self.held = s
            if not event and self.count == 2:
                event = s  # two consecutive readings
        return holder, event
