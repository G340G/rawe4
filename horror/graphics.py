"""Drawing primitives for the PSA template: logo, bars, cards, charts, map,
posters, newspaper clipping, captions. All sizes scale with frame height."""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .util import font, text_size, wrap_px, fit_font, mix_rgb, value_noise


def roman(n: int) -> str:
    vals = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"),
            (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    out = ""
    for v, s in vals:
        while n >= v:
            out += s
            n -= v
    return out


def centered(d: ImageDraw.ImageDraw, cx, y, s, f, fill, spacing=0):
    if spacing:
        tw = sum(text_size(d, ch, f)[0] + spacing for ch in s) - spacing
        x = cx - tw / 2
        for ch in s:
            d.text((x, y), ch, font=f, fill=fill)
            x += text_size(d, ch, f)[0] + spacing if ch != " " else text_size(d, "n", f)[0] + spacing
        return
    tw, _ = text_size(d, s, f)
    d.text((cx - tw / 2, y), s, font=f, fill=fill)


# ---------------------------------------------------------------------------
# identity
# ---------------------------------------------------------------------------
def draw_logo(d: ImageDraw.ImageDraw, cx, cy, r, col, accent, variant=False, progress=1.0, lw=3):
    """Civic emblem: ring, eye-triangle, three bars. The variant (remembered
    differently) flips the triangle and drops one bar."""
    ang = 360 * min(1.0, progress * 1.4)
    if ang > 0:
        d.arc((cx - r, cy - r, cx + r, cy + r), -90, -90 + ang, fill=col, width=lw)
        d.arc((cx - r * 0.82, cy - r * 0.82, cx + r * 0.82, cy + r * 0.82), 90, 90 + ang, fill=col, width=max(1, lw - 1))
    if progress > 0.5:
        k = r * 0.55
        if not variant:
            tri = [(cx, cy - k), (cx + k * 0.9, cy + k * 0.6), (cx - k * 0.9, cy + k * 0.6)]
        else:
            tri = [(cx, cy + k), (cx + k * 0.9, cy - k * 0.6), (cx - k * 0.9, cy - k * 0.6)]
        d.polygon(tri, outline=col, width=lw)
        er = r * 0.12
        ey = cy + (k * 0.1 if not variant else -k * 0.1)
        d.ellipse((cx - er, ey - er, cx + er, ey + er), fill=accent)
    if progress > 0.8:
        bars = 3 if not variant else 2
        for i in range(bars):
            y = cy + r * 1.25 + i * r * 0.16
            d.line([(cx - r * (0.7 - i * 0.18), y), (cx + r * (0.7 - i * 0.18), y)], fill=col, width=max(1, lw - 1))


def color_bars(w, h, style="smpte", wrong=False) -> Image.Image:
    img = Image.new("RGB", (w, h), (0, 0, 0))
    d = ImageDraw.Draw(img)
    cols = [(192, 192, 192), (192, 192, 0), (0, 192, 192), (0, 192, 0), (192, 0, 192), (192, 0, 0), (0, 0, 192)]
    if style == "ebu":
        cols = [(235, 235, 235)] + cols[1:] + [(16, 16, 16)]
    if wrong:
        cols = list(cols)
        cols[4] = (214, 92, 150)      # the magenta bar was always this colour. wasn't it?
    n = len(cols)
    top = int(h * (0.67 if style == "smpte" else 1.0))
    for i, c in enumerate(cols):
        d.rectangle((i * w / n, 0, (i + 1) * w / n, top), fill=c)
    if style == "smpte":
        cast = [(0, 0, 192), (19, 19, 19), (192, 0, 192), (19, 19, 19), (0, 192, 192), (19, 19, 19), (192, 192, 192)]
        for i, c in enumerate(cast):
            d.rectangle((i * w / n, top, (i + 1) * w / n, int(h * 0.75)), fill=c)
        bottom = [(0, 33, 76), (255, 255, 255), (50, 0, 106), (19, 19, 19), (9, 9, 9), (19, 19, 19), (29, 29, 29), (19, 19, 19)]
        widths = [1.25, 1.25, 1.25, 1.25, 0.33, 0.33, 0.34, 1]
        x = 0.0
        unit = w / sum(widths)
        for c, wd in zip(bottom, widths):
            d.rectangle((x, int(h * 0.75), x + wd * unit, h), fill=c)
            x += wd * unit
    return img


def leader(w, h, n: int, frac: float, s: float) -> Image.Image:
    img = Image.new("RGB", (w, h), (118, 118, 112))
    d = ImageDraw.Draw(img)
    cx, cy, r = w / 2, h / 2, h * 0.38
    d.pieslice((cx - r * 1.6, cy - r * 1.6, cx + r * 1.6, cy + r * 1.6), -90, -90 + 360 * frac, fill=(70, 70, 66))
    d.line([(0, cy), (w, cy)], fill=(20, 20, 20), width=max(1, int(2 * s)))
    d.line([(cx, 0), (cx, h)], fill=(20, 20, 20), width=max(1, int(2 * s)))
    for rr in (r, r * 0.86):
        d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), outline=(236, 236, 230), width=max(2, int(4 * s)))
    f = font("sansbold", int(h * 0.5))
    tw, th = text_size(d, str(n), f)
    d.text((cx - tw / 2, cy - th / 2 - h * 0.06), str(n), font=f, fill=(20, 20, 20))
    return img


# ---------------------------------------------------------------------------
# card scaffolding
# ---------------------------------------------------------------------------
def card_bg(w, h, th: dict, rng=None, grain=True) -> Image.Image:
    bg = np.asarray(th["bg"], np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt(((xx - w / 2) / w) ** 2 + ((yy - h / 2) / h) ** 2)
    light = 1.12 - 0.5 * r
    arr = bg[None, None, :] * light[..., None]
    if grain and rng is not None:
        arr += (value_noise(rng, h, w, octaves=(64, 128), persistence=0.5)[..., None] - 0.5) * 10
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def frame_border(d, w, h, th, s, header=None, footer=None):
    m = int(18 * s)
    d.rectangle((m, m, w - m, h - m), outline=th["dim"], width=max(1, int(s)))
    if header:
        f = font(th["mono"], int(11 * s))
        d.text((m + int(10 * s), m + int(8 * s)), header, font=f, fill=th["dim"])
    if footer:
        f = font(th["mono"], int(11 * s))
        tw, _ = text_size(d, footer, f)
        d.text((w - m - tw - int(10 * s), h - m - int(22 * s)), footer, font=f, fill=th["dim"])


def caption(img: Image.Image, text: str, s: float, frac=1.0, y_frac=0.78):
    """Closed-caption style: white mono on black boxes, lower third."""
    if not text:
        return
    d = ImageDraw.Draw(img)
    w, h = img.size
    f = font("monobold", int(17 * s))
    n = max(1, int(len(text) * min(1.0, frac)))
    lines = wrap_px(d, text[:n], f, int(w * 0.78))[-2:]
    lh = int(24 * s)
    y = int(h * y_frac) - (len(lines) - 1) * lh
    for ln in lines:
        tw, _ = text_size(d, ln, f)
        x = (w - tw) / 2
        d.rectangle((x - 8 * s, y - 3 * s, x + tw + 8 * s, y + lh - 3 * s), fill=(0, 0, 0))
        d.text((x, y), ln, font=f, fill=(244, 244, 244))
        y += lh


def bug(img: Image.Image, text: str, s: float, alpha=0.5):
    w, h = img.size
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    f = font("sansbold", int(15 * s))
    tw, th_ = text_size(d, text, f)
    x, y = w - tw - int(42 * s), int(34 * s)
    d.rectangle((x - 6 * s, y - 4 * s, x + tw + 6 * s, y + th_ + 8 * s), outline=(255, 255, 255, int(255 * alpha)), width=1)
    d.text((x, y), text, font=f, fill=(255, 255, 255, int(255 * alpha)))
    img.paste(Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB"))


def ticker(img: Image.Image, msg: str, t: float, s: float, col_bg=(170, 0, 0), col_fg=(255, 255, 255)):
    d = ImageDraw.Draw(img)
    w, h = img.size
    bh = int(30 * s)
    y = int(h * 0.77)
    d.rectangle((0, y, w, y + bh), fill=col_bg)
    f = font("sansbold", int(17 * s))
    tw, _ = text_size(d, msg, f)
    x = w - (t * 90 * s) % (tw + w)
    d.text((x, y + int(5 * s)), msg, font=f, fill=col_fg)


# ---------------------------------------------------------------------------
# charts (progress p in 0..1 animates them)
# ---------------------------------------------------------------------------
def _axes(d, box, th, s, ymax, ylabels=5, fmt="{:.0f}", ymin=0.0):
    x0, y0, x1, y1 = box
    f = font(th["mono"], int(11 * s))
    d.line([(x0, y0), (x0, y1), (x1, y1)], fill=th["fg"], width=max(1, int(2 * s)))
    for i in range(ylabels + 1):
        y = y1 - (y1 - y0) * i / ylabels
        for x in range(int(x0), int(x1), int(8 * s)):
            d.point((x, y), fill=th["dim"])
        lab = fmt.format(ymin + (ymax - ymin) * i / ylabels)
        tw, _ = text_size(d, lab, f)
        d.text((x0 - tw - 6 * s, y - 7 * s), lab, font=f, fill=th["dim"])


def chart_title(d, w, s, th, title, sub=None):
    f = font(th["head"], int(19 * s))
    d.text((int(48 * s), int(44 * s)), title, font=f, fill=th["fg"])
    if sub:
        d.text((int(48 * s), int(70 * s)), sub, font=font(th["mono"], int(11 * s)), fill=th["dim"])
    d.line([(int(48 * s), int(90 * s)), (w - int(48 * s), int(90 * s))], fill=th["accent"], width=max(1, int(2 * s)))


def line_chart(img, th, s, values, labels, p, title, sub, danger_last=True, step_at=None,
               ylabel_fn=None, note=None, projection=True):
    d = ImageDraw.Draw(img)
    w, h = img.size
    chart_title(d, w, s, th, title, sub)
    box = (int(90 * s), int(120 * s), w - int(60 * s), h - int(120 * s))
    if ylabel_fn:   # zoomed axis: makes the "adjustment" a cliff
        lo, hi = min(values), max(values)
        vmin, vmax = lo - (hi - lo) * 0.35, hi + (hi - lo) * 0.15
    else:
        vmin, vmax = 0.0, max(values) * 1.25
    _axes(d, box, th, s, vmax, fmt="{:.0f}", ymin=vmin)
    x0, y0, x1, y1 = box
    n = len(values)
    pts = [(x0 + (x1 - x0) * (i + 0.5) / n, y1 - (y1 - y0) * (v - vmin) / (vmax - vmin)) for i, v in enumerate(values)]
    fl = font(th["mono"], int(10 * s))
    for i, lab in enumerate(labels):
        tw, _ = text_size(d, lab, fl)
        d.text((pts[i][0] - tw / 2, y1 + 6 * s), lab, font=fl, fill=th["dim"])
    k = p * (n - 1)
    shown = [pts[0]]
    for i in range(1, n):
        if i <= k:
            shown.append(pts[i])
        elif i - 1 < k:
            a = k - (i - 1)
            shown.append((pts[i - 1][0] + (pts[i][0] - pts[i - 1][0]) * a, pts[i - 1][1] + (pts[i][1] - pts[i - 1][1]) * a))
            break
    if len(shown) > 1:
        d.line(shown, fill=th["accent"], width=max(2, int(3 * s)))
    r = 3.5 * s
    for i, (x, y) in enumerate(pts):
        if i <= k:
            c = th["danger"] if (danger_last and i == n - 1) else th["fg"]
            d.ellipse((x - r, y - r, x + r, y + r), fill=c)
    if step_at is not None and k >= step_at:
        x, y = pts[step_at]
        f = font(th["mono"], int(11 * s))
        d.line([(x, y - 40 * s), (x, y - 8 * s)], fill=th["danger"], width=max(1, int(2 * s)))
        d.text((x - 30 * s, y - 58 * s), "ADJUSTED", font=f, fill=th["danger"])
    if p >= 0.999 and projection:
        x, y = pts[-1]
        f = font(th["head"], int(14 * s))
        lab = f"{values[-1]}"
        d.text((x - 20 * s, y - 24 * s), lab, font=f, fill=th["danger"])
        for j in range(6):  # dashed projection off the top of the chart
            a = (x + j * 6 * s, y - j * 22 * s)
            b = (x + (j + 0.6) * 6 * s, y - (j + 0.6) * 22 * s)
            if b[1] > y0 - 30 * s:
                d.line([a, b], fill=th["danger"], width=max(1, int(2 * s)))
    if note:
        d.text((x0, h - int(80 * s)), note, font=font(th["mono"], int(11 * s)), fill=th["dim"])


def bar_chart(img, th, s, values, p, title, sub, peak_col=True, now_bar=True, flash=False):
    d = ImageDraw.Draw(img)
    w, h = img.size
    chart_title(d, w, s, th, title, sub)
    box = (int(80 * s), int(120 * s), w - int(50 * s), h - int(120 * s))
    x0, y0, x1, y1 = box
    vmax = max(values) * 1.2
    _axes(d, box, th, s, vmax, ylabels=4)
    n = len(values) + (1 if now_bar else 0)
    bw = (x1 - x0) / n
    fl = font(th["mono"], int(9 * s))
    peak = int(np.argmax(values))
    for i, v in enumerate(values):
        grow = min(1.0, max(0.0, p * 1.6 - i / n * 0.6))
        bh = (y1 - y0) * v / vmax * grow
        c = th["danger"] if (peak_col and i == peak) else th["fg"]
        d.rectangle((x0 + i * bw + bw * 0.18, y1 - bh, x0 + (i + 1) * bw - bw * 0.18, y1), fill=c)
        if i % 3 == 0:
            d.text((x0 + i * bw + bw * 0.1, y1 + 5 * s), f"{i:02d}", font=fl, fill=th["dim"])
    if now_bar and p > 0.7:
        g = min(1.0, (p - 0.7) / 0.25)
        i = len(values)
        top = y1 - (y1 - y0 + 40 * s) * g
        c = th["danger"] if (not flash) else th["fg"]
        d.rectangle((x0 + i * bw + bw * 0.1, max(0, top), x0 + (i + 1) * bw - bw * 0.1, y1), fill=c)
        d.text((x0 + i * bw - bw * 0.3, y1 + 5 * s), "NOW", font=font(th["mono"], int(11 * s)), fill=th["danger"])


def pie_chart(img, th, s, parts, p, title, sub):
    d = ImageDraw.Draw(img)
    w, h = img.size
    chart_title(d, w, s, th, title, sub)
    cx, cy, r = w * 0.32, h * 0.56, h * 0.27
    total = sum(v for _, v in parts) or 1
    a = -90.0
    cols = [th["fg"], th["dim"], th["danger"], th["accent"]]
    end = -90 + 360 * min(1.0, p * 1.3)
    f = font(th["body"], int(15 * s))
    fb = font(th["head"], int(22 * s))
    for i, (lab, v) in enumerate(parts):
        span = 360 * v / total
        a1 = min(a + span, end)
        if a1 > a:
            d.pieslice((cx - r, cy - r, cx + r, cy + r), a, a1, fill=cols[i % len(cols)], outline=th["bg"], width=max(1, int(2 * s)))
        a += span
        ly = h * 0.36 + i * 58 * s
        if p > 0.3 + i * 0.15:
            d.rectangle((w * 0.62, ly, w * 0.62 + 18 * s, ly + 18 * s), fill=cols[i % len(cols)])
            d.text((w * 0.62 + 28 * s, ly - 6 * s), f"{v}%", font=fb, fill=th["fg"])
            d.text((w * 0.62 + 28 * s, ly + 22 * s), lab, font=f, fill=th["dim"])
    d.ellipse((cx - r * 0.35, cy - r * 0.35, cx + r * 0.35, cy + r * 0.35), fill=th["bg"])


# ---------------------------------------------------------------------------
# map
# ---------------------------------------------------------------------------
def make_map(w, h, th, s, rng, town, landmark):
    paper = mix_rgb(th["bg"], th["fg"], 0.06)
    ink = mix_rgb(th["bg"], th["fg"], 0.55)
    img = Image.new("RGB", (w, h), paper)
    d = ImageDraw.Draw(img)
    for x in range(0, w, int(40 * s)):
        d.line([(x, 0), (x, h)], fill=mix_rgb(paper, ink, 0.18), width=1)
    for y in range(0, h, int(40 * s)):
        d.line([(0, y), (w, y)], fill=mix_rgb(paper, ink, 0.18), width=1)
    # river
    pts = []
    base = rng.uniform(0.2, 0.8) * h
    for x in np.linspace(-20, w + 20, 40):
        pts.append((x, base + math.sin(x / w * 6 + rng.uniform(0, 6)) * h * 0.12))
    d.line(pts, fill=mix_rgb(paper, (60, 110, 160), 0.6), width=int(10 * s))
    # roads
    for _ in range(14):
        x0, y0 = rng.uniform(0, w), rng.uniform(0, h)
        ang = rng.uniform(0, math.pi)
        L = rng.uniform(0.3, 1.0) * w
        x1, y1 = x0 + math.cos(ang) * L, y0 + math.sin(ang) * L
        d.line([(x0, y0), (x1, y1)], fill=ink, width=max(1, int(rng.choice([1, 2, 3]) * s)))
    # blocks
    for _ in range(60):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        bs = rng.uniform(4, 10) * s
        d.rectangle((x, y, x + bs, y + bs * rng.uniform(0.6, 1.4)), fill=mix_rgb(paper, ink, 0.45))
    f = font(th["head"], int(20 * s))
    d.text((int(40 * s), int(36 * s)), town.upper(), font=f, fill=ink)
    d.text((int(40 * s), int(62 * s)), "FIG. — AFFECTED AREA", font=font(th["mono"], int(11 * s)), fill=ink)
    # compass + scale
    cx, cy = w - 60 * s, 70 * s
    d.polygon([(cx, cy - 26 * s), (cx + 8 * s, cy), (cx - 8 * s, cy)], fill=ink)
    d.text((cx - 5 * s, cy - 46 * s), "N", font=font(th["mono"], int(13 * s)), fill=ink)
    d.line([(40 * s, h - 50 * s), (140 * s, h - 50 * s)], fill=ink, width=max(1, int(3 * s)))
    d.text((40 * s, h - 44 * s), "1 MILE", font=font(th["mono"], int(11 * s)), fill=ink)
    centre = (rng.uniform(0.38, 0.55) * w, rng.uniform(0.4, 0.6) * h)
    r = 5 * s
    d.rectangle((centre[0] - r, centre[1] - r, centre[0] + r, centre[1] + r), fill=ink)
    d.text((centre[0] + 9 * s, centre[1] - 6 * s), landmark.upper().replace("THE ", ""),
           font=font(th["mono"], int(10 * s)), fill=ink)
    incidents = [(centre[0] + math.cos(a) * rr, centre[1] + math.sin(a) * rr, rng.uniform(0, 0.85))
                 for a, rr in zip(rng.uniform(0, 2 * math.pi, 26), np.abs(rng.normal(0, 0.18, 26)) * w)]
    home_ang = rng.uniform(0, 2 * math.pi)
    return img, centre, incidents, home_ang


# ---------------------------------------------------------------------------
# paper props
# ---------------------------------------------------------------------------
def paper(w, h, rng, base=(228, 220, 198)) -> Image.Image:
    n = value_noise(rng, h, w, octaves=(8, 32, 96, 192), persistence=0.6)
    arr = np.asarray(base, np.float32)[None, None, :] * (0.88 + 0.16 * n[..., None])
    stains = value_noise(rng, h, w, octaves=(64, 128), persistence=0.5)
    arr *= (1 - 0.12 * np.clip(stains - 0.6, 0, 1)[..., None] * 3)
    arr[..., 2] *= 0.96
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def missing_poster(w, h, rng, person: dict, photo: Image.Image | None, town: str, you=False) -> Image.Image:
    """Physical poster, larger than the frame, so the camera can drift over it."""
    img = paper(w, h, rng)
    d = ImageDraw.Draw(img)
    s = h / 480
    red = (150, 20, 16)
    ink = (24, 20, 18)
    fbig = fit_font(d, "MISSING", "condensed", int(w * 0.84), int(110 * s))
    centered(d, w / 2, int(18 * s), "MISSING", fbig, red)
    pw, ph = int(w * 0.36), int(h * 0.50)
    px, py = int(w * 0.07), int(h * 0.27)
    d.rectangle((px - 4, py - 4, px + pw + 4, py + ph + 4), fill=ink)
    if photo is not None:
        img.paste(photo.resize((pw, ph), Image.BICUBIC), (px, py))
    fl = font("monobold", int(15 * s))
    fv = font("sansbold", int(20 * s))
    x = px + pw + int(24 * s)
    y = py
    rows = ([("NAME", "— — — — —"), ("AGE", "YOUR AGE"), ("LAST SEEN", "NOW"), ("LOCATION", "WATCHING THIS FILM"),
             ("CLOTHING", "WHAT YOU ARE WEARING")] if you else
            [("NAME", person["name"]), ("AGE", str(person["age"])), ("LAST SEEN", person["date"]),
             ("LOCATION", f"NEAR {person['place']}"), ("CLOTHING", person["clothing"])])
    for k, v in rows:
        d.text((x, y), k, font=fl, fill=(110, 100, 90))
        y += int(19 * s)
        for ln in wrap_px(d, v, fv, w - x - int(30 * s)):
            d.text((x, y), ln, font=fv, fill=ink)
            y += int(25 * s)
        y += int(8 * s)
    fb = font("sansbold", int(17 * s))
    msg = ("IF YOU HAVE INFORMATION, YOU ARE THIS PERSON." if you else
           "IF SEEN, DO NOT APPROACH. THEY MAY NOT RECOGNISE YOU.")
    centered(d, w / 2, int(h * 0.83), msg, fb, red)
    centered(d, w / 2, int(h * 0.90), f"{town.upper()} CONSTABULARY  •  INFORMATION LINE OPEN ALL HOURS",
             font("mono", int(12 * s)), ink)
    for _ in range(3):  # tape on the corners
        cx, cy = rng.choice([w * 0.06, w * 0.94]), rng.choice([h * 0.04, h * 0.96])
        d.rectangle((cx - 30 * s, cy - 10 * s, cx + 30 * s, cy + 10 * s), fill=(214, 206, 170))
    return img


def viewer_photo(w, h, rng) -> Image.Image:
    """'Last seen: watching this film' — a person from behind, lit by a TV."""
    arr = np.zeros((h, w, 3), np.float32) + 8
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    tv = (np.abs(xx - w * 0.5) < w * 0.28) & (np.abs(yy - h * 0.38) < h * 0.2)
    arr[tv] = (150, 180, 190)
    glow = np.exp(-(((xx - w * 0.5) / (w * 0.45)) ** 2 + ((yy - h * 0.38) / (h * 0.35)) ** 2))
    arr += glow[..., None] * np.array([40, 60, 70])
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    d.ellipse((w * 0.36, h * 0.42, w * 0.64, h * 0.78), fill=(6, 6, 7))
    d.ellipse((w * 0.08, h * 0.74, w * 0.92, h * 1.35), fill=(6, 6, 7))
    return img.filter(ImageFilter.GaussianBlur(2))


def clipping(w, h, rng, town, year, headline, photo: Image.Image | None, body: list[str]) -> Image.Image:
    img = paper(w, h, rng, base=(222, 214, 190))
    d = ImageDraw.Draw(img)
    s = h / 480
    ink = (28, 26, 24)
    mast = f"THE {town.upper()} GAZETTE"
    fm = fit_font(d, mast, "serifbold", int(w * 0.8), int(50 * s))
    centered(d, w / 2, int(14 * s), mast, fm, ink)
    d.line([(30 * s, 74 * s), (w - 30 * s, 74 * s)], fill=ink, width=max(1, int(2 * s)))
    d.text((30 * s, 80 * s), f"VOL. {roman(year - 1890)}   •   {year}   •   PRICE 20p",
           font=font("serif", int(12 * s)), fill=ink)
    d.line([(30 * s, 98 * s), (w - 30 * s, 98 * s)], fill=ink, width=1)
    fh = fit_font(d, headline, "serifbold", int(w * 0.92), int(40 * s))
    y = int(108 * s)
    for ln in wrap_px(d, headline, fh, int(w * 0.92)):
        d.text((30 * s, y), ln, font=fh, fill=ink)
        y += int(fh.size * 1.1)
    pw = int(w * 0.42)
    phh = int(pw * 1.2)
    if photo is not None:
        img.paste(photo.resize((pw, phh)), (int(30 * s), y + int(8 * s)))
    fb = font("serif", int(12 * s))
    cx0 = int(30 * s) + pw + int(16 * s)
    colw = w - cx0 - int(30 * s)
    yy = y + int(8 * s)
    text = " ".join(body)
    lines = wrap_px(d, text, fb, colw)
    for i, ln in enumerate(lines):
        if yy > h - 30 * s:
            break
        d.text((cx0, yy), ln, font=fb, fill=ink)
        if rng.random() < 0.08:  # redaction bars
            tw, _ = text_size(d, ln, fb)
            a = rng.uniform(0.1, 0.6) * tw
            d.rectangle((cx0 + a, yy + 1, cx0 + a + rng.uniform(30, 90) * s, yy + fb.size), fill=(8, 8, 8))
        yy += int(fb.size * 1.35)
    return img
