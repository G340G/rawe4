"""Image + data sources.

Real photographs come from Wikimedia Commons (free licences only, themed
searches, pre-scaled thumbnails so downloads are small). Anything the user
drops in ./images is used first. When offline, procedural stand-ins
(fog, treelines, houses, corridors, portraits) keep the render working.
"""
from __future__ import annotations

import hashlib
import html
import io
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .util import value_noise, gaussian_blob

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
OPEN_METEO = "https://api.open-meteo.com/v1/forecast"
UA = "analogue-horror-psa-generator/2.0 (python-requests; procedural art)"
FREE_LICENCES = ("CC0", "PUBLIC DOMAIN", "PD", "CC BY", "CC-BY", "NO RESTRICTIONS")
PORTRAIT_QUERIES = ["vintage portrait photograph", "portrait photograph 1950s", "old studio portrait",
                    "portrait photograph 1930s", "school portrait 1970s", "passport photograph old",
                    "portrait of a man 1940s", "portrait of a woman 1920s"]

# A second, deliberately narrower search pool: real public-information material
# rather than generic stock photographs. Commons results keep their own licence
# and author metadata for the per-film credits sidecar.
ARCHIVE_QUERIES = [
    "Survival Under Atomic Attack 1951",
    "Civil Defense Newsletter MSA 1956",
    "Examining sirens for Civil Defense 1951",
    "Family Fallout Shelter Federal Civil Defense 1958",
    "Bush TV22a",
    "air raid warning siren police call box",
    "civil defense shelter interior",
    "British public information film 1970s",
]
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp")


def _session():
    import requests
    s = requests.Session()
    s.headers["User-Agent"] = UA
    return s


def _strip_html(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", s or "")).strip()


def commons_search(sess, query: str, rng, limit=30, timeout=10) -> list[dict]:
    params = {
        "action": "query", "format": "json", "formatversion": 2,
        "generator": "search", "gsrsearch": f"{query} filetype:bitmap", "gsrnamespace": 6,
        "gsrlimit": limit, "gsroffset": int(rng.choice([0, 0, 15, 30, 45])),
        "prop": "imageinfo", "iiprop": "url|mime|size|extmetadata", "iiurlwidth": 960,
    }
    r = sess.get(COMMONS_API, params=params, timeout=timeout)
    r.raise_for_status()
    pages = ((r.json().get("query") or {}).get("pages")) or []
    out = []
    for pg in pages:
        ii = (pg.get("imageinfo") or [{}])[0]
        meta = ii.get("extmetadata") or {}
        lic = _strip_html((meta.get("LicenseShortName") or {}).get("value", ""))
        if not any(k in lic.upper() for k in FREE_LICENCES):
            continue
        if (ii.get("mime") or "").lower() not in ("image/jpeg", "image/png"):
            continue
        if (ii.get("width") or 0) < 500 or (ii.get("height") or 0) < 400:
            continue
        url = ii.get("thumburl") or ii.get("url")
        if not url:
            continue
        out.append(dict(url=url, page=ii.get("descriptionurl", ""), title=pg.get("title", ""),
                        licence=lic, author=_strip_html((meta.get("Artist") or {}).get("value", ""))[:120],
                        query=query))
    return out


def _download(sess, item: dict, cache: Path, timeout=12) -> Image.Image | None:
    key = hashlib.sha1(item["url"].encode()).hexdigest()[:20]
    path = cache / f"{key}.img"
    try:
        if path.exists():
            data = path.read_bytes()
        else:
            r = sess.get(item["url"], timeout=timeout)
            r.raise_for_status()
            if "image" not in (r.headers.get("Content-Type") or "image").lower():
                return None
            data = r.content
            path.write_bytes(data)
        im = Image.open(io.BytesIO(data))
        im.load()
        return im.convert("RGB")
    except Exception:
        return None


def fetch_images(queries: list[str], n_scene: int, n_portrait: int, rng, cache: Path, log=print):
    """Returns (scene_images, portrait_images, credits). Never raises."""
    cache.mkdir(parents=True, exist_ok=True)
    try:
        sess = _session()
    except Exception as e:  # requests missing
        log(f"  [images] offline ({e})")
        return [], [], []

    scenario_qs = list(dict.fromkeys(queries))
    rng.shuffle(scenario_qs)
    archive_qs = list(ARCHIVE_QUERIES)
    rng.shuffle(archive_qs)
    # Keep the story-specific setting visible, but reserve two searches for
    # authentic institutional/archive imagery in every online render.
    scene_qs = scenario_qs[:3] + archive_qs[:2]
    pq = list(rng.choice(PORTRAIT_QUERIES, size=3, replace=False))
    results: dict[str, list] = {}

    def search(q):
        try:
            return q, commons_search(sess, q, rng)
        except Exception as e:
            log(f"  [images] search failed for '{q}': {type(e).__name__}")
            return q, []

    with ThreadPoolExecutor(max_workers=8) as ex:
        for q, items in ex.map(search, scene_qs + pq):
            results[q] = items

    def take(qlist, n):
        picked, seen = [], set()
        rounds = 0
        while len(picked) < n and rounds < 6:
            for q in qlist:
                items = [i for i in results.get(q, []) if i["url"] not in seen]
                if items:
                    it = items[int(rng.integers(0, len(items)))]
                    seen.add(it["url"])
                    picked.append(it)
                    if len(picked) >= n:
                        break
            rounds += 1
        return picked

    scene_items = take(scene_qs, n_scene + 3)
    port_items = take(pq, n_portrait + 2)

    def dl(it):
        return it, _download(sess, it, cache)

    scenes, portraits, credits = [], [], []
    with ThreadPoolExecutor(max_workers=10) as ex:
        for it, im in ex.map(dl, scene_items + port_items):
            if im is None:
                continue
            target = portraits if it in port_items else scenes
            if (target is scenes and len(scenes) < n_scene) or (target is portraits and len(portraits) < n_portrait):
                target.append(im)
                credits.append(it)
    log(f"  [images] commons: {len(scenes)} scenes, {len(portraits)} portraits")
    return scenes, portraits, credits


def load_local_images(folder: Path) -> list[Image.Image]:
    out = []
    if folder.is_dir():
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in IMAGE_EXT:
                try:
                    out.append(Image.open(p).convert("RGB"))
                except Exception:
                    pass
    return out


def fetch_weather(lat, lon, timeout=6):
    try:
        sess = _session()
        r = sess.get(OPEN_METEO, params={"latitude": lat, "longitude": lon,
                                         "current": "temperature_2m,wind_speed_10m"}, timeout=timeout)
        cur = r.json().get("current") or {}
        return dict(temp=cur.get("temperature_2m", "--"), wind=cur.get("wind_speed_10m", "--"))
    except Exception:
        return dict(temp="--", wind="--")


# ---------------------------------------------------------------------------
# procedural stand-ins
# ---------------------------------------------------------------------------
def _sky(rng, w, h, top, bottom):
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    return np.asarray(top, np.float32) * (1 - t) + np.asarray(bottom, np.float32) * t + np.zeros((h, w, 3), np.float32)


def _fog(rng, w, h, strength=0.55):
    n = value_noise(rng, h, w, octaves=(16, 32, 64, 128), persistence=0.6)
    return n[..., None] * strength


def _trees(draw, rng, w, horizon, n, col, hmin, hmax):
    for _ in range(n):
        x = int(rng.integers(-20, w + 20))
        th = int(rng.integers(hmin, hmax))
        tw = int(rng.integers(3, 9))
        draw.polygon([(x - tw, horizon + 4), (x + tw, horizon + 4), (x + 1, horizon - th), (x - 1, horizon - th)],
                     fill=col)
        for _b in range(int(rng.integers(4, 10))):
            by = horizon - int(rng.integers(th // 4, th))
            bl = int(rng.integers(8, 34))
            d = 1 if rng.random() < 0.5 else -1
            draw.line([(x, by), (x + d * bl, by - int(bl * rng.uniform(0.2, 0.9)))], fill=col,
                      width=int(rng.integers(1, 3)))


def synth_scene(rng, w=1024, h=768, kind=None) -> Image.Image:
    kind = kind or rng.choice(["forest", "road", "house", "field", "hallway", "room"])
    if kind in ("forest", "field", "road", "house"):
        base = _sky(rng, w, h, (40, 44, 48), (90, 92, 90))
        img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
        d = ImageDraw.Draw(img)
        horizon = int(h * rng.uniform(0.55, 0.7))
        d.rectangle((0, horizon, w, h), fill=(34, 34, 30))
        if kind == "road":
            vx = w // 2 + int(rng.integers(-80, 80))
            d.polygon([(vx - 6, horizon), (vx + 6, horizon), (w * 0.85, h), (w * 0.15, h)], fill=(52, 52, 52))
            for i in range(8):
                y0 = horizon + (h - horizon) * (i / 8) ** 1.6
                y1 = horizon + (h - horizon) * ((i + 0.4) / 8) ** 1.6
                d.line([(vx, y0), (vx + (w * 0.5 - vx) * (y1 - horizon) / (h - horizon), y1)], fill=(150, 150, 120), width=2)
            pole = int(w * rng.uniform(0.15, 0.3))
            d.line([(pole, horizon - 260), (pole, horizon + 40)], fill=(20, 20, 20), width=5)
        if kind == "house":
            hx = int(w * rng.uniform(0.3, 0.6))
            hw, hh = int(w * 0.28), int(h * 0.22)
            d.rectangle((hx, horizon - hh, hx + hw, horizon + 5), fill=(22, 22, 24))
            d.polygon([(hx - 20, horizon - hh), (hx + hw // 2, horizon - hh - 120), (hx + hw + 20, horizon - hh)],
                      fill=(18, 18, 20))
            wx = hx + int(hw * rng.uniform(0.2, 0.7))
            d.rectangle((wx, horizon - hh + 40, wx + 34, horizon - hh + 84), fill=(200, 170, 90))
        n_trees = {"forest": 70, "field": 14, "road": 30, "house": 24}[kind]
        _trees(d, rng, w, horizon, n_trees, (14, 15, 14), 120 if kind != "forest" else 300, 380 if kind != "forest" else 700)
        arr = np.asarray(img, np.float32)
        fog = _fog(rng, w, h, rng.uniform(0.35, 0.65)) * np.linspace(0.4, 1.0, h, dtype=np.float32)[:, None, None]
        arr = arr * (1 - fog) + 150 * fog
        if kind == "road":
            arr += 120 * gaussian_blob(h, w, w * 0.22, horizon - 250, 90, 160)[..., None] * np.array([1, 0.9, 0.6])
    else:  # interiors
        arr = np.zeros((h, w, 3), np.float32) + 30
        img = Image.fromarray(arr.astype(np.uint8))
        d = ImageDraw.Draw(img)
        cx, cy = w // 2 + int(rng.integers(-60, 60)), int(h * 0.48)
        bw, bh = int(w * 0.16), int(h * 0.22)
        d.polygon([(0, 0), (w, 0), (cx + bw, cy - bh), (cx - bw, cy - bh)], fill=(48, 46, 42))
        d.polygon([(0, h), (w, h), (cx + bw, cy + bh), (cx - bw, cy + bh)], fill=(38, 32, 28))
        d.polygon([(0, 0), (0, h), (cx - bw, cy + bh), (cx - bw, cy - bh)], fill=(62, 58, 52))
        d.polygon([(w, 0), (w, h), (cx + bw, cy + bh), (cx + bw, cy - bh)], fill=(56, 52, 48))
        d.rectangle((cx - bw, cy - bh, cx + bw, cy + bh), fill=(12, 12, 12))
        for side in (-1, 1):
            for k in range(1, 4 if kind == "hallway" else 2):
                f = k / 4
                x = cx + side * (bw + (w / 2 - bw) * (1 - f))
                top = cy - bh - (cy - bh) * (1 - f) * 0.8
                bot = cy + bh + (h - cy - bh) * (1 - f) * 0.9
                dw = 60 * (1 - f) + 8
                d.polygon([(x, top), (x - side * dw, top + 10 * (1 - f)), (x - side * dw, bot - 10), (x, bot)],
                          fill=(24, 20, 18))
        arr = np.asarray(img, np.float32)
        arr += 110 * gaussian_blob(h, w, cx, cy - bh - 60, 120, 60)[..., None]
        arr *= 0.6 + 0.6 * gaussian_blob(h, w, cx, cy, w * 0.5, h * 0.5)[..., None]
    arr += rng.normal(0, 6, arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2))
    return img


def synth_portrait(rng, w=600, h=760) -> Image.Image:
    bgv = rng.uniform(90, 170)
    arr = np.zeros((h, w, 3), np.float32) + bgv
    arr *= (0.75 + 0.35 * gaussian_blob(h, w, w * 0.5, h * 0.35, w * 0.6, h * 0.5))[..., None]
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    skin = int(rng.uniform(130, 200))
    hair = int(rng.uniform(15, 80))
    cx, cy = w // 2, int(h * 0.40)
    d.ellipse((cx - 210, int(h * 0.78), cx + 210, h + 260), fill=(hair + 10,) * 3)  # shoulders
    d.rectangle((cx - 45, cy + 120, cx + 45, int(h * 0.82)), fill=(skin - 25,) * 3)  # neck
    d.ellipse((cx - 125, cy - 175, cx + 125, cy + 165), fill=(hair,) * 3)            # hair
    d.ellipse((cx - 105, cy - 140, cx + 105, cy + 160), fill=(skin,) * 3)            # face
    d.chord((cx - 112, cy - 182, cx + 112, cy - 10), 180, 360, fill=(hair,) * 3)
    for sx in (-1, 1):
        ex = cx + sx * 42
        d.ellipse((ex - 20, cy - 8, ex + 20, cy + 12), fill=(skin - 60,) * 3)
        d.ellipse((ex - 8, cy - 4, ex + 8, cy + 10), fill=(30, 30, 30))
        d.line([(ex - 24, cy - 26), (ex + 22, cy - 30)], fill=(hair,) * 3, width=6)
    d.line([(cx, cy + 10), (cx - 8, cy + 62), (cx + 6, cy + 66)], fill=(skin - 50,) * 3, width=3)
    d.line([(cx - 34, cy + 102), (cx + 34, cy + 102)], fill=(skin - 70,) * 3, width=4)
    img = img.filter(ImageFilter.GaussianBlur(3.2))
    a = np.asarray(img, np.float32) + rng.normal(0, 5, (h, w, 3))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
