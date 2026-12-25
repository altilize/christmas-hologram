#!/usr/bin/env python3
"""Christmas Hologram: hand-controlled 3D Christmas objects over a live webcam feed."""

import argparse
import os
import time

os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
os.environ.setdefault('GLOG_minloglevel', '2')

import moderngl
import pygame

from hologram.audio import Sound
from hologram.camera import Camera
from hologram.scene import Scene

WINDOW = 800, 450  # initial window size


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--camera', type=int, default=0, help='webcam index (default: 0)')
    ap.add_argument('--video', help='use a video file instead of the webcam')
    ap.add_argument('--fullscreen', action='store_true', help='start in fullscreen')
    args = ap.parse_args()

    pygame.display.init()
    pygame.display.set_caption('Christmas Hologram')
    for k, v in (
        (pygame.GL_CONTEXT_MAJOR_VERSION, 3),
        (pygame.GL_CONTEXT_MINOR_VERSION, 3),
        (pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE),
        (pygame.GL_MULTISAMPLEBUFFERS, 1),
        (pygame.GL_MULTISAMPLESAMPLES, 4),
        (pygame.GL_DEPTH_SIZE, 24),
    ):
        pygame.display.gl_set_attribute(k, v)
    flags = pygame.OPENGL | pygame.DOUBLEBUF | (pygame.FULLSCREEN if args.fullscreen else pygame.RESIZABLE)
    pygame.display.set_mode((0, 0) if args.fullscreen else WINDOW, flags, vsync=1)
    pygame.mouse.set_visible(not args.fullscreen)

    ctx = moderngl.create_context()
    sound = Sound()
    scene = Scene(ctx, pygame.display.get_window_size(), sound)
    cam = Camera(args.video or args.camera)
    clock, frame_id, hands_id, hands_at = pygame.time.Clock(), 0, 0, time.monotonic()
    keys = {pygame.K_k: scene.key_box, pygame.K_SPACE: scene.key_trigger, pygame.K_m: sound.toggle}
    try:
        while True:
            dt = min(0.05, clock.tick(60) / 1000)
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key in (pygame.K_ESCAPE, pygame.K_q)):
                    return
                if e.type == pygame.KEYDOWN and e.key in keys:
                    keys[e.key]()
            size = pygame.display.get_window_size()
            if size != scene.size:
                scene.resize(size)
            ctx.screen.viewport = (0, 0, *size)
            if cam.frame_id != frame_id:
                frame_id = cam.frame_id
                scene.set_frame(cam.frame)
            if cam.hands_id != hands_id:
                now = time.monotonic()
                hands_id = cam.hands_id
                scene.set_hands(cam.hands, now - hands_at)
                hands_at = now
            scene.error = cam.error
            scene.update(max(dt, 0.001))
            scene.render(ctx.screen)
            pygame.display.flip()
    finally:
        cam.close()
        pygame.quit()


if __name__ == '__main__':
    main()
