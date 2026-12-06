# -*- coding: utf-8 -*-
"""Procedural table textures (deterministic, seed fixed) written as PNG files."""
import os
import numpy as np


def _save(path, img):
    from PIL import Image
    Image.fromarray(img).save(path)


def wood(size=512, seed=7):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / size
    noise = rng.normal(0, 1, (size // 16 + 1, size // 16 + 1)).astype(np.float32)
    from PIL import Image
    n = np.asarray(Image.fromarray(noise).resize((size, size), Image.BICUBIC), dtype=np.float32)
    rings = np.sin((x * 14.0 + 0.35 * n) * np.pi) * 0.5 + 0.5
    fine = rng.normal(0, 1, (size, size)).astype(np.float32) * 0.03
    base = np.array([0.80, 0.65, 0.47], np.float32)
    dark = np.array([0.66, 0.50, 0.33], np.float32)
    t = (rings ** 3)[..., None]
    img = base * (1 - t) + dark * t + fine[..., None]
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def cloth(size=512, squares=8):
    """Red-and-white gingham table cloth."""
    y, x = np.mgrid[0:size, 0:size]
    cell = size // squares
    a = ((x // cell) % 2).astype(np.float32)
    b = ((y // cell) % 2).astype(np.float32)
    red = np.array([0.78, 0.12, 0.14], np.float32)
    white = np.array([0.96, 0.95, 0.92], np.float32)
    mix = (a + b) / 2.0          # 0 white, 0.5 pink, 1 red
    img = white * (1 - mix[..., None]) + red * mix[..., None]
    weave = ((x % 4 == 0) | (y % 4 == 0)).astype(np.float32)[..., None] * 0.04
    return (np.clip(img - weave, 0, 1) * 255).astype(np.uint8)


def ensure(dirpath):
    os.makedirs(dirpath, exist_ok=True)
    out = {}
    for name, fn in (("wood", wood), ("cloth", cloth)):
        p = os.path.join(dirpath, "table_%s.png" % name)
        if not os.path.exists(p):
            _save(p, fn())
        out[name] = p
    return out
