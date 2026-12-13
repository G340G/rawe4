"""Small shared helpers: fonts, text layout, easing, colour math."""
from __future__ import annotations

import math
import os
import textwrap
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_FILES = {
    "mono": ["DejaVuSansMono.ttf", "LiberationMono-Regular.ttf", "FreeMono.ttf"],
    "monobold": ["DejaVuSansMono-Bold.ttf", "LiberationMono-Bold.ttf", "FreeMonoBold.ttf"],
    "sans": ["DejaVuSans.ttf", "LiberationSans-Regular.ttf", "FreeSans.ttf"],
    "sansbold": ["DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "FreeSansBold.ttf"],
    "serif": ["DejaVuSerif.ttf", "LiberationSerif-Regular.ttf", "FreeSerif.ttf"],
    "serifbold": ["DejaVuSerif-Bold.ttf", "LiberationSerif-Bold.ttf", "FreeSerifBold.ttf"],
    "condensed": ["DejaVuSansCondensed-Bold.ttf", "DejaVuSans-Bold.ttf", "LiberationSansNarrow-Bold.ttf"],
}
FONT_DIRS = [
    "/usr/share/fonts/truetype/dejavu",
    "/usr/share/fonts/truetype/liberation",
    "/usr/share/fonts/truetype/freefont",
    "/usr/share/fonts/TTF",
    "/usr/share/fonts/dejavu",
    "/Library/Fonts",
    "/System/Library/Fonts/Supplemental",
    "C:/Windows/Fonts",
]


@lru_cache(maxsize=None)
def _font_path(kind: str) -> str | None:
    for name in FONT_FILES.get(kind, FONT_FILES["sans"]):
        for d in FONT_DIRS:
            p = os.path.join(d, name)
            if os.path.exists(p):
                return p
    if kind != "sans":
        return _font_path("sans")
    return None


@lru_cache(maxsize=None)
def font(kind: str = "sans", size: int = 20) -> ImageFont.FreeTypeFont:
    size = max(6, int(size))
    p = _font_path(kind)
    if p:
        return ImageFont.truetype(p, size=size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def text_size(draw: ImageDraw.ImageDraw, s: str, f) -> tuple[int, int]:
    if not s:
        return 0, 0
    l, t, r, b = draw.textbbox((0, 0), s, font=f)
    return r - l, b - t


def wrap_px(draw: ImageDraw.ImageDraw, s: str, f, max_w: int) -> list[str]:
    """Greedy word wrap measured in pixels."""
    out: list[str] = []
    for para in s.split("\n"):
        words = para.split(" ")
        cur = ""
        for wd in words:
            cand = (cur + " " + wd).strip()
            if text_size(draw, cand, f)[0] <= max_w or not cur:
                cur = cand
            else:
                out.append(cur)
                cur = wd
        out.append(cur)
    return out


def fit_font(draw, s: str, kind: str, max_w: int, start: int, minimum: int = 10):
    size = start
    while size > minimum:
        f = font(kind, size)
        if text_size(draw, s, f)[0] <= max_w:
            return f
        size -= 2
    return font(kind, minimum)


def wrap(s: str, width: int) -> str:
    return textwrap.fill(s, width=width)


def clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else hi if x > hi else x


def smooth(x: float) -> float:
    x = clamp(x)
    return x * x * (3 - 2 * x)


def ease_out(x: float) -> float:
    x = clamp(x)
    return 1 - (1 - x) ** 3


def lerp(a, b, t):
    return a + (b - a) * t


def mix_rgb(a, b, t):
    return tuple(int(round(lerp(a[i], b[i], t))) for i in range(3))


def to_np(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.ascontiguousarray(arr.astype(np.uint8)), "RGB")


def cover(img: Image.Image, w: int, h: int, resample=Image.BICUBIC) -> Image.Image:
    """Resize + centre-crop so the image covers w x h."""
    iw, ih = img.size
    s = max(w / iw, h / ih)
    nw, nh = max(w, int(math.ceil(iw * s))), max(h, int(math.ceil(ih * s)))
    img = img.resize((nw, nh), resample)
    x0, y0 = (nw - w) // 2, (nh - h) // 2
    return img.crop((x0, y0, x0 + w, y0 + h))


def value_noise(rng: np.random.Generator, h: int, w: int, octaves=(4, 8, 16, 32), persistence=0.55) -> np.ndarray:
    """Cheap fractal value noise in [0,1] (bilinear-upsampled random grids)."""
    acc = np.zeros((h, w), np.float32)
    amp, total = 1.0, 0.0
    for o in octaves:
        gh, gw = max(2, h // o + 2), max(2, w // o + 2)
        g = rng.random((gh, gw)).astype(np.float32)
        small = Image.fromarray((g * 255).astype(np.uint8), "L").resize((w, h), Image.BICUBIC)
        acc += amp * (np.asarray(small, np.float32) / 255.0)
        total += amp
        amp *= persistence
    acc /= total
    acc -= acc.min()
    acc /= max(1e-6, acc.max())
    return acc


def gaussian_blob(h, w, cx, cy, sx, sy) -> np.ndarray:
    y = np.arange(h, dtype=np.float32)[:, None]
    x = np.arange(w, dtype=np.float32)[None, :]
    return np.exp(-(((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2) * 0.5)
