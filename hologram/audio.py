"""Synthesised audio: whooshes, bells and the opening of Jingle Bells (1857, public domain)."""

import numpy as np
import pygame

RATE = 44100
E, G, C, D = 659.25, 783.99, 523.25, 587.33
TUNE = [(0, E), (1, E), (2, E), (4, E), (5, E), (6, E), (8, E), (9, G), (10, C), (11.5, D), (12, E)]


def _bells(notes, seconds):
    out = np.zeros(int(RATE * seconds))
    for start, f, vol in notes:
        a = int(start * RATE)
        for ratio, v, length in ((1, 1, 1.5), (2.76, 0.3, 0.7), (5.4, 0.1, 0.3)):
            t = np.arange(min(int(length * RATE), len(out) - a)) / RATE
            out[a : a + len(t)] += (
                vol * v * np.sin(2 * np.pi * f * ratio * t) * np.minimum(1, t / 0.005) * np.exp(-t * 6 / length)
            )
    lag = int(0.19 * RATE)
    for k, v in ((1, 0.3), (2, 0.1)):
        out[k * lag :] += v * out[: -k * lag]
    return out


def _whoosh(up):
    n = int(1.2 * RATE)
    t = np.arange(n) / RATE
    noise = np.random.default_rng(3).standard_normal(n)
    # Sweeping band-pass filter, applied block by block.
    f = (300 * (3200 / 300) ** np.minimum(1, t / 0.6)) if up else (2600 * (240 / 2600) ** (t / 1.2))
    spec, out, size = np.fft.rfftfreq(2048, 1 / RATE), np.zeros(n + 2048), np.hanning(2048)
    for i in range(0, n - 2048, 512):
        c = f[i + 1024]
        out[i : i + 2048] += (
            np.fft.irfft(
                np.fft.rfft(noise[i : i + 2048] * size) * np.exp(-((np.log(spec + 1) - np.log(c)) ** 2) / 0.35)
            )
            * size
        )
    out = out[:n]
    env = (
        np.minimum(t / 0.4, 1) ** 2 * np.clip((0.75 - t) / 0.35, 0, 1)
        if up
        else np.minimum(t / 0.03, 1) * np.exp(-t * 4)
    )
    return out / np.abs(out).max() * env * (0.28 if up else 0.6)


class Sound:
    def __init__(self):
        self.on, self.ok = True, False
        try:
            pygame.mixer.init(RATE, -16, 2, 512)
            self.ok = True
        except pygame.error:
            return  # no audio device: run silently
        self.boom = self._make(_whoosh(False))
        self.forms = []
        for key in (1, 1.122, 1.26, 1.335):
            s = _bells([(0.42 + k * 0.05, f * key, 0.15) for k, f in enumerate((C, E, G, C * 2))], 2.8)
            up = _whoosh(True)
            s[: len(up)] += up
            self.forms.append(self._make(s))
        self.tune = self._make(_bells([(0.45 + b * 0.24, f, 0.24) for b, f in TUNE], 6))

    @staticmethod
    def _make(x):
        s = (np.clip(x * 0.8, -1, 1) * 32767).astype(np.int16)
        return pygame.sndarray.make_sound(np.repeat(s[:, None], 2, 1).copy(order='C'))

    def _play(self, s):
        if self.ok and self.on:
            s.play()

    def explode(self):
        if self.ok:
            self._play(self.boom)

    def form(self, i):
        if not self.ok:
            return
        self._play(self.forms[i])
        if i == 3:
            self._play(self.tune)  # Jingle Bells when the tree lights up

    def toggle(self):
        self.on = not self.on
        if self.ok and not self.on:
            pygame.mixer.stop()
