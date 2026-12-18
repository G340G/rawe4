"""Image treatments for real photographs and the per-frame analogue tape chain.

Everything per-frame is vectorised numpy on a 640x480-ish working raster;
expensive things (grain, chroma noise, vignette, scanline masks) are
precomputed once and shared with worker processes.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .util import cover, font, value_noise

PHOTO_STYLES = ["mono", "duotone", "night", "faded", "xerox", "infrared", "halftone", "archive"]


# ---------------------------------------------------------------------------
# photo treatments (run once per image, before rendering)
# ---------------------------------------------------------------------------
def _lum(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("L"), np.float32) / 255.0


def _duotone(L: np.ndarray, lo, hi, gamma=1.0) -> np.ndarray:
    L = np.clip(L, 0, 1) ** gamma
    lo = np.asarray(lo, np.float32)
    hi = np.asarray(hi, np.float32)
    return lo + (hi - lo) * L[..., None]


def _halftone(L: np.ndarray, cell: int, ink, paper) -> np.ndarray:
    h, w = L.shape
    gh, gw = h // cell, w // cell
    small = L[: gh * cell, : gw * cell].reshape(gh, cell, gw, cell).mean(axis=(1, 3))
    radius = (1 - small) * cell * 0.72                                # dark -> big dot
    yy, xx = np.mgrid[0:cell, 0:cell].astype(np.float32) - (cell - 1) / 2
    dist = np.sqrt(xx ** 2 + yy ** 2)                                 # (cell, cell)
    dots = (dist[None, :, None, :] < radius[:, None, :, None]).astype(np.float32)
    dots = dots.reshape(gh * cell, gw * cell)
    out = np.ones((h, w), np.float32)
    out[: gh * cell, : gw * cell] = 1 - dots
    return _duotone(out, ink, paper)


def treat_photo(img: Image.Image, w: int, h: int, theme: dict, style: str, rng, margin=1.25) -> Image.Image:
    """Crop to 4:3 with headroom for Ken Burns moves, then apply a look."""
    W, H = int(w * margin), int(h * margin)
    img = cover(img, W, H)
    img = ImageOps.autocontrast(img, cutoff=0.5)
    L = _lum(img)
    if style == "mono":
        L = np.clip((L - 0.05) * 1.15, 0, 1) ** 1.1
        out = _duotone(L, (8, 8, 9), (236, 236, 228))
    elif style == "duotone":
        out = _duotone(L, theme["shadow"], theme["highlight"], gamma=1.12)
    elif style == "night":
        out = _duotone(np.clip(L * 1.1, 0, 1), (2, 5, 8), (120, 170, 160), gamma=2.0)
    elif style == "faded":
        a = np.asarray(img, np.float32) / 255.0
        a = 0.12 + a * 0.78
        a = a * np.array([1.08, 0.98, 0.82], np.float32)
        g = a.mean(axis=2, keepdims=True)
        out = (g + (a - g) * 0.45) * 255
    elif style == "xerox":
        n = value_noise(rng, H, W, octaves=(2, 4, 8), persistence=0.7) * 0.25
        L2 = np.clip((L - 0.45 + n - 0.12) * 6.0 + 0.5, 0, 1)
        out = _duotone(L2, (12, 11, 10), (232, 228, 214))
    elif style == "infrared":
        a = np.asarray(img, np.float32) / 255.0
        ir = np.clip(1.4 * a[..., 1] - 0.4 * a[..., 2], 0, 1)          # foliage glows
        out = _duotone(1 - np.clip((ir - 0.2) * 1.6, 0, 1), (10, 2, 4), (250, 214, 210), gamma=0.8)
    elif style == "halftone":
        out = _halftone(np.clip(L * 1.1 - 0.05, 0, 1), cell=max(4, w // 140), ink=(16, 14, 12), paper=(226, 218, 196))
    elif style == "archive":
        # Institutional print: warm paper, coarse halftone, and a slight
        # two-colour registration error. It should look reproduced, not clean.
        paper = _halftone(np.clip((L - 0.07) * 1.18, 0, 1) ** 1.04,
                          cell=max(5, w // 118), ink=(22, 23, 19), paper=(222, 214, 187))
        a = np.asarray(paper, np.float32)
        out = a.copy()
        out[..., 0] = np.roll(a[..., 0], 2, axis=1) * 0.78 + a[..., 0] * 0.22
        out[..., 2] = np.roll(a[..., 2], -1, axis=1) * 0.84 + a[..., 2] * 0.16
        crease = int(rng.uniform(0.18, 0.82) * W)
        out[:, max(0, crease - 1):crease + 1] *= 0.78
        stain = value_noise(rng, H, W, octaves=(8, 16, 32), persistence=0.55)
        out *= (0.96 + stain[..., None] * 0.07)
    else:
        out = np.asarray(img, np.float32)
    sat = theme.get("sat", 0.2)
    if style in ("mono", "duotone", "night", "xerox"):
        orig = np.asarray(img, np.float32)
        out = out * (1 - sat * 0.4) + orig * (sat * 0.4) * (out.mean() / max(1, orig.mean()))
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def kenburns(base: Image.Image, w: int, h: int, p: float, move) -> Image.Image:
    """move = (z0, x0, y0, z1, x1, y1): zoom >= 1, centre in 0..1 of the free margin."""
    z0, x0, y0, z1, x1, y1 = move
    z = z0 + (z1 - z0) * p
    cx = x0 + (x1 - x0) * p
    cy = y0 + (y1 - y0) * p
    BW, BH = base.size
    cw, ch = BW / z, BH / z
    left = (BW - cw) * cx
    top = (BH - ch) * cy
    return base.transform((w, h), Image.EXTENT, (left, top, left + cw, top + ch), Image.BILINEAR)


def random_move(rng):
    z0 = rng.uniform(1.0, 1.12)
    z1 = z0 + rng.uniform(0.06, 0.22) * (1 if rng.random() < 0.75 else -0.6)
    return (z0, rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8), max(1.0, z1), rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8))


def redact(draw: ImageDraw.ImageDraw, box, rng, col=(0, 0, 0)):
    x0, y0, x1, y1 = box
    jitter = lambda: int(rng.integers(-2, 3))  # noqa: E731
    draw.polygon([(x0 + jitter(), y0 + jitter()), (x1 + jitter(), y0 + jitter()),
                  (x1 + jitter(), y1 + jitter()), (x0 + jitter(), y1 + jitter())], fill=col)


def scratches(img: Image.Image, rng, n=2):
    d = ImageDraw.Draw(img)
    w, h = img.size
    for _ in range(n):
        x = int(rng.integers(0, w))
        d.line([(x, 0), (x + int(rng.integers(-6, 7)), h)], fill=(200, 200, 190), width=1)
    for _ in range(int(rng.integers(0, 6))):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        r = int(rng.integers(1, 3))
        c = (10, 10, 10) if rng.random() < 0.6 else (220, 220, 210)
        d.ellipse((x - r, y - r, x + r, y + r), fill=c)
    return img


# ---------------------------------------------------------------------------
# tape chain
# ---------------------------------------------------------------------------
class Tape:
    def __init__(self, w: int, h: int, seed: int, cfg: dict):
        rng = np.random.default_rng(seed ^ 0x7A9E)
        self.w, self.h = w, h
        fxc = cfg.get("fx") or {}
        self.noise = float(fxc.get("noise", 0.09))
        self.scan = float(fxc.get("scanlines", 0.18))
        self.chroma = int(fxc.get("chroma_px", 2))
        self.glitch = float(fxc.get("glitch", 1.0))
        self.vignette_amt = float(fxc.get("vignette", 0.45))

        ys = np.arange(h, dtype=np.float32)
        scan = 1.0 - self.scan * (ys.astype(np.int32) % 2 == 1)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
        vig = 1.0 - self.vignette_amt * np.clip(r - 0.55, 0, 1) ** 1.6
        self.mask = (scan[:, None] * vig)[..., None].astype(np.float32)
        self.ys = ys[:, None, None]

        # VHS luma noise is horizontally smeared: 2-px wide grains, softened along the line
        self.grain = []
        for _ in range(12):
            g = rng.standard_normal((h, (w + 1) // 2, 1)).astype(np.float32)
            g = np.repeat(g, 2, axis=1)[:, :w]
            g = (g + np.roll(g, 1, axis=1)) * 0.7
            self.grain.append(g)
        self.cnoise = []
        for _ in range(8):
            small = rng.standard_normal((h // 4, w // 8, 3)).astype(np.float32)
            self.cnoise.append(np.repeat(np.repeat(small, 4, axis=0), 8, axis=1)[:h, :w])
        self.static = [rng.integers(0, 255, (h, w, 1), dtype=np.uint8) for _ in range(6)]

    def snow(self, rng, level=1.0):
        s = self.static[int(rng.integers(0, len(self.static)))].astype(np.float32) * level
        band = 0.7 + 0.3 * np.sin(self.ys / self.h * 18 + rng.uniform(0, 6))
        return np.clip(np.repeat(s, 3, axis=2) * band, 0, 255).astype(np.uint8)

    def apply(self, frame: np.ndarray, t: float, tension: float, events: list, rng, silent=False) -> np.ndarray:
        h, w = self.h, self.w
        f = frame.astype(np.float32)
        # bandwidth limit: horizontal luma smear + wider colour bleed
        f = f * 0.5 + np.roll(f, 1, axis=1) * 0.32 + np.roll(f, 2, axis=1) * 0.18
        cs = self.chroma + (1 if tension > 0.7 else 0)
        f[..., 0] = np.roll(f[..., 0], cs, axis=1) * 0.6 + np.roll(f[..., 0], cs + 3, axis=1) * 0.4
        f[..., 2] = np.roll(f[..., 2], -max(1, cs // 2), axis=1)
        # rolling hum bar and brightness flicker
        yb = ((t * 0.09) % 1.4 - 0.2) * h
        bar = 1.0 + (0.05 + 0.05 * tension) * np.exp(-((self.ys - yb) / (h * 0.12)) ** 2)
        k = 1.0 + float(rng.normal(0, 0.012 + 0.02 * tension))
        f *= self.mask * bar * k
        # grain + chroma noise
        amp = 255 * self.noise * (0.7 + 0.6 * tension)
        f += self.grain[int(rng.integers(0, len(self.grain)))] * amp
        f += self.cnoise[int(rng.integers(0, len(self.cnoise)))] * (amp * 0.35)
        np.clip(f, 0, 255, out=f)
        out = f.astype(np.uint8)

        for ev in events:
            out = self._event(out, ev, rng)

        # head-switching noise at the bottom (always on: it is what makes it VHS)
        hs = 6 + int(4 * tension)
        shift = int(rng.integers(8, 26))
        out[-hs:] = np.roll(out[-hs:], shift, axis=1)
        out[-hs:, :shift] = (out[-hs:, :shift] * 0.3).astype(np.uint8)
        out[-hs + 1] = np.clip(out[-hs + 1].astype(np.int16) + rng.integers(0, 90, (w, 3)), 0, 255).astype(np.uint8)

        # random dropouts
        if rng.random() < 0.10 + 0.25 * tension * self.glitch:
            for _ in range(int(rng.integers(1, 4))):
                y = int(rng.integers(0, h))
                x = int(rng.integers(0, w - 20))
                ln = int(rng.integers(10, 120))
                out[y, x: x + ln] = 235
        return out

    def _event(self, out: np.ndarray, ev: dict, rng) -> np.ndarray:
        h, w = self.h, self.w
        kind = ev["kind"]
        if kind == "tear":
            y0 = int(ev["y"] * h)
            bh = max(4, int(ev["hgt"] * h))
            y1 = min(h, y0 + bh)
            rows = np.arange(y1 - y0)
            shifts = (ev["amp"] * np.sin(rows / max(1, bh) * np.pi) * (0.7 + 0.6 * rng.random(len(rows)))).astype(np.int32)
            idx = (np.arange(w)[None, :] - shifts[:, None]) % w
            out[y0:y1] = np.take_along_axis(out[y0:y1], idx[..., None].repeat(3, axis=2), axis=1)
        elif kind == "skew":
            rows = np.arange(h)
            shifts = (ev["amp"] * (1 - rows / h) ** 3).astype(np.int32)
            idx = (np.arange(w)[None, :] - shifts[:, None]) % w
            out = np.take_along_axis(out, idx[..., None].repeat(3, axis=2), axis=1)
        elif kind == "roll":
            off = int(ev["off"] * h)
            out = np.roll(out, off, axis=0)
            out[max(0, off - 6): off + 6] = 0
        elif kind == "snow":
            a = ev.get("alpha", 0.6)
            out = (out * (1 - a) + self.snow(rng).astype(np.float32) * a).astype(np.uint8)
        elif kind == "colorloss":
            g = out.mean(axis=2, keepdims=True)
            out = np.repeat(g, 3, axis=2).astype(np.uint8)
        elif kind == "block":
            bs = 16
            for _ in range(int(ev.get("n", 6))):
                by, bx = int(rng.integers(0, h // bs)) * bs, int(rng.integers(0, w // bs)) * bs
                sy, sx = int(rng.integers(0, h // bs)) * bs, int(rng.integers(0, w // bs)) * bs
                bw = bs * int(rng.integers(1, 6))
                bw = min(bw, w - bx, w - sx)
                out[by: by + bs, bx: bx + bw] = out[sy: sy + bs, sx: sx + bw]
        return out


def draw_osd(img: Image.Image, t: float, story, fi: int, fps: int, show_play: bool, small_scale: float):
    """VCR on-screen display: crisp, drawn after the tape chain like a real deck."""
    d = ImageDraw.Draw(img)
    w, h = img.size
    f = font("monobold", int(18 * small_scale))
    col = (236, 236, 236)
    sh = (0, 0, 0)

    def txt(x, y, s):
        d.text((x + 2, y + 2), s, font=f, fill=sh)
        d.text((x, y), s, font=f, fill=col)

    if show_play:
        txt(int(w * 0.06), int(h * 0.07), "PLAY ▶")
    secs = int(t)
    hh, mm = divmod(3 * 60 + 11 + secs // 60, 60)
    txt(int(w * 0.06), int(h * 0.87), f"SP  {hh:02d}:{mm:02d}:{secs % 60:02d}")
    txt(int(w * 0.62), int(h * 0.87), story.air_date)
