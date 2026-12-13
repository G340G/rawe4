"""The entity: procedural face (for the jumpscare / subliminal flashes) and
silhouettes that hide inside real photographs, getting bolder as the film goes on.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .util import value_noise


def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def make_face(W: int, H: int, rng, texture: Image.Image | None = None, grin=True) -> Image.Image:
    """An elongated pale face with hollow eyes, built from soft fields.
    If a real portrait is given, its high-frequency detail is grafted on so
    the skin reads as photographic under the tape noise."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = W * 0.5, H * 0.50
    X = (xx - cx) / (W * 0.23)
    Y = (yy - cy) / (H * 0.47)
    Xc = X * (1 + 0.45 * np.clip(Y, 0, 1) ** 1.5)          # narrow, long chin
    r = Xc ** 2 + Y ** 2
    head = _smoothstep(1.0, 0.86, r)

    noise = value_noise(rng, H, W, octaves=(6, 12, 24, 48), persistence=0.6)
    shade = 0.98 - 0.30 * Xc ** 2 - 0.08 * Y + (noise - 0.5) * 0.26
    shade *= 1 - 0.55 * np.clip(r, 0, 1) ** 2                          # roundness / falloff

    ey = -0.12 + rng.uniform(-0.03, 0.03)
    ex = 0.34 + rng.uniform(-0.02, 0.04)
    tilt = rng.uniform(-0.05, 0.05)
    big = rng.uniform(0.9, 1.35)
    for s in (-1, 1):
        dx, dy = X - s * ex, Y - (ey + s * tilt)
        socket = np.exp(-((dx ** 2 / (0.032 * big) + dy ** 2 / (0.03 * big)) ** 1.6))
        shade *= 1 - 0.99 * socket
        shade *= 1 - 0.45 * np.exp(-(dx ** 2 / 0.09 + dy ** 2 / 0.06))       # bruised surround
        drip = np.exp(-(dx / 0.02) ** 2) * (dy > 0) * np.exp(-dy / rng.uniform(0.3, 0.8))
        shade *= 1 - 0.6 * drip * (rng.random() < 0.7)
        pdx, pdy = dx - rng.uniform(-0.02, 0.02), dy + 0.015
        shade += 1.1 * np.exp(-(pdx ** 2 + pdy ** 2) / 0.00025)                       # pinpoint pupil
        shade *= 1 - 0.5 * np.exp(-((X - s * 0.5) ** 2 / 0.03 + (Y - 0.2) ** 2 / 0.06))  # hollow cheek
    for s in (-1, 1):
        shade *= 1 - 0.8 * np.exp(-((X - s * 0.05) ** 2 / 0.0012 + (Y - 0.22) ** 2 / 0.003))  # nostrils
    ym = 0.47
    if grin:
        width = rng.uniform(0.6, 0.82)
        gape = rng.uniform(0.07, 0.15)
        curve = ym - 0.22 * X ** 2 + 0.04
        q = (X / width) ** 2 + ((Y - curve) / gape) ** 2
        mouth = _smoothstep(1.0, 0.6, q)
        rim = np.exp(-((q - 0.85) / 0.25) ** 2) * (np.abs(X) < width)
        teeth = (np.sin(X * rng.uniform(70, 95)) > 0.2) * rim * (np.abs(Y - curve) > gape * 0.35)
        shade *= 1 - 0.98 * mouth
        shade += 0.55 * teeth * (1 - mouth * 0.5)
    else:
        line = np.exp(-((Y - ym) / 0.02) ** 2) * _smoothstep(0.3, 0.22, np.abs(X))
        shade *= 1 - 0.9 * line

    if texture is not None:
        # graft only the photograph's fine grain (pores, film grain), not its shapes
        tw, th_ = texture.size
        patch = texture.convert("L").crop((int(tw * 0.3), int(th_ * 0.3), int(tw * 0.7), int(th_ * 0.7)))
        t = patch.resize((W, H), Image.BICUBIC)
        tl = np.asarray(t, np.float32) / 255
        tb = np.asarray(t.filter(ImageFilter.GaussianBlur(1.4)), np.float32) / 255
        shade += np.clip((tl - tb) * 1.2, -0.12, 0.12) * head

    L = np.clip(shade, 0, 1) * head
    fog = value_noise(rng, H, W, octaves=(32, 64, 128)) * 0.07
    L = np.maximum(L, fog * (1 - head))
    rgb = np.stack([L * 232, L * 238, L * 222], axis=-1)
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))


def make_figure(h: int, rng, stoop=None) -> tuple[np.ndarray, list]:
    """Tall thin silhouette. Returns (alpha float32 [h, w], eye positions)."""
    w = int(h * 0.42)
    im = Image.new("L", (w * 2, h * 2), 0)
    d = ImageDraw.Draw(im)
    W, H = w * 2, h * 2
    cx = W // 2 + int(rng.integers(-W // 20, W // 20))
    hr = int(H * 0.055)
    tilt = int(rng.integers(-hr // 2, hr // 2)) if stoop is None else stoop
    hy = int(H * 0.08)
    d.ellipse((cx - hr + tilt, hy - int(hr * 1.3), cx + hr + tilt, hy + int(hr * 1.3)), fill=255)
    d.rectangle((cx - hr // 3, hy + hr, cx + hr // 3, hy + int(hr * 2.4)), fill=255)
    sh = int(W * 0.17)
    sy = hy + int(hr * 2.2)
    d.polygon([(cx - sh, sy + 10), (cx + sh, sy + 10), (cx + int(sh * 0.6), int(H * 0.62)),
               (cx - int(sh * 0.6), int(H * 0.62))], fill=255)
    for s in (-1, 1):  # legs
        d.polygon([(cx + s * int(sh * 0.15), int(H * 0.6)), (cx + s * int(sh * 0.55), int(H * 0.6)),
                   (cx + s * int(sh * 0.42), H), (cx + s * int(sh * 0.22), H)], fill=255)
        ax = cx + s * sh
        d.line([(ax, sy + 14), (ax + s * int(W * 0.04), int(H * 0.5)), (ax + s * int(W * 0.03), int(H * 0.86))],
               fill=255, width=max(3, W // 28))
        for f in range(4):  # long fingers
            d.line([(ax + s * int(W * 0.03), int(H * 0.86)),
                    (ax + s * int(W * 0.03) + (f - 1.5) * 4, int(H * 0.86) + int(H * 0.06))], fill=255, width=2)
    im = im.filter(ImageFilter.GaussianBlur(2.5)).resize((w, h), Image.BILINEAR)
    alpha = np.asarray(im, np.float32) / 255
    eyes = [((cx + tilt) / 2 + s * hr * 0.42 / 1, (hy + hr * 0.1) / 2) for s in (-1, 1)]
    return alpha, eyes


def composite_figure(frame: np.ndarray, alpha_mask, eyes, x: float, y_bottom: float, level: float,
                     glint: float = 0.0, col=(4, 4, 5)) -> np.ndarray:
    H, W = frame.shape[:2]
    fh, fw = alpha_mask.shape
    x0 = int(x * W - fw / 2)
    y0 = int(y_bottom * H - fh)
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(W, x0 + fw), min(H, y0 + fh)
    if dx1 <= dx0 or dy1 <= dy0:
        return frame
    a = alpha_mask[sy0: sy0 + (dy1 - dy0), sx0: sx0 + (dx1 - dx0)][..., None] * level
    region = frame[dy0:dy1, dx0:dx1].astype(np.float32)
    region = region * (1 - a) + np.asarray(col, np.float32) * a
    frame = frame.copy()
    frame[dy0:dy1, dx0:dx1] = region.astype(np.uint8)
    if glint > 0:
        for ex, ey in eyes:
            px, py = int(x0 + ex), int(y0 + ey)
            if 1 <= px < W - 2 and 1 <= py < H - 2:
                frame[py - 1: py + 1, px - 1: px + 1] = np.clip(
                    frame[py - 1: py + 1, px - 1: px + 1].astype(np.float32) + 230 * glint, 0, 255).astype(np.uint8)
    return frame


def composite_lights(frame: np.ndarray, pts, level: float, t: float, rng) -> np.ndarray:
    H, W = frame.shape[:2]
    out = frame.astype(np.float32)
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    for i, (px, py, ph) in enumerate(pts):
        fl = 0.75 + 0.25 * np.sin(t * 7 + ph) + float(rng.normal(0, 0.05))
        cx, cy = px * W + 3 * np.sin(t * 0.7 + ph), py * H
        g = np.exp(-(((xx - cx) / 5) ** 2 + ((yy - cy) / 5) ** 2)) + 0.35 * np.exp(
            -(((xx - cx) / 22) ** 2 + ((yy - cy) / 18) ** 2))
        out += g[..., None] * np.array([255, 214, 150], np.float32) * level * fl
    return np.clip(out, 0, 255).astype(np.uint8)


def composite_face(frame: np.ndarray, face: Image.Image, cx: float, cy: float, size: float, level: float):
    H, W = frame.shape[:2]
    fh = max(8, int(H * size))
    fw = int(fh * face.width / face.height)
    f = np.asarray(face.resize((fw, fh), Image.BILINEAR), np.float32)
    a = np.clip(f.mean(axis=2, keepdims=True) / 140, 0, 1) * level
    x0, y0 = int(cx * W - fw / 2), int(cy * H - fh / 2)
    x1, y1 = min(W, x0 + fw), min(H, y0 + fh)
    sx, sy = max(0, -x0), max(0, -y0)
    x0, y0 = max(0, x0), max(0, y0)
    if x1 <= x0 or y1 <= y0:
        return frame
    out = frame.copy().astype(np.float32)
    ff = f[sy: sy + (y1 - y0), sx: sx + (x1 - x0)]
    aa = a[sy: sy + (y1 - y0), sx: sx + (x1 - x0)]
    out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1 - aa) + ff * aa
    return out.astype(np.uint8)
