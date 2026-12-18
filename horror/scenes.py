"""Per-segment renderers. `prepare()` runs once per segment in the parent
process (heavy, static layers); `render_frame()` runs in worker processes."""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from . import graphics as G
from .entity import composite_face, composite_figure, composite_lights, make_figure
from .fx import kenburns, random_move, scratches, draw_osd
from .util import clamp, ease_out, font, fit_font, mix_rgb, smooth, text_size, to_np, wrap_px

PHOTO_KINDS = {"photo_text", "traits", "signs", "intermission"}
NO_BUG = {"leader", "bars", "black", "scare", "lost", "coda", "interrupt", "silent"}
NO_OSD_PLAY_AFTER = 3.0


class Ctx:
    """Everything a worker needs; built in the parent and inherited via fork."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


# ---------------------------------------------------------------------------
# preparation
# ---------------------------------------------------------------------------
def prepare(ctx: Ctx, segs, rng):
    w, h, s, th, st = ctx.w, ctx.h, ctx.s, ctx.theme, ctx.story
    n_scenes = len(ctx.scenes)
    order = list(rng.permutation(n_scenes))
    img_i = 0
    film_pos = 0.0
    body_total = sum(1 for g in segs if g.kind in PHOTO_KINDS | {"rules", "recap"})
    k_body = 0
    for seg in segs:
        P = seg.params
        P["rng_seed"] = int(rng.integers(0, 2**31))
        if seg.kind in PHOTO_KINDS | {"rules", "recap", "standby", "outro"}:
            P["img"] = int(order[img_i % n_scenes])
            img_i += 1
            P["move"] = random_move(rng)
        if seg.kind in PHOTO_KINDS | {"rules", "recap"}:
            k_body += 1
            film_pos = k_body / max(1, body_total)
            # the entity gets closer and bolder through the film
            P["lurk"] = dict(
                level=float(clamp(0.18 + 0.75 * film_pos * rng.uniform(0.7, 1.2), 0, 0.95)) if rng.random() < 0.8 else 0.0,
                x=float(rng.choice([rng.uniform(0.12, 0.3), rng.uniform(0.7, 0.88)])),
                yb=float(rng.uniform(0.68, 0.86)),
                scale=float(0.22 + 0.45 * film_pos * rng.uniform(0.8, 1.2)),
            )
        k = seg.kind
        if k == "bars":
            img = G.color_bars(w, h, th.get("bars_style", "smpte"),
                               wrong=P.get("final") and "bars_wrong" in st.slips)
            if not P.get("final"):
                d = ImageDraw.Draw(img)
                f = font("monobold", int(15 * s))
                lines = [f"{st.station} MASTER  •  TAPE {st.film_no % 7 + 1} OF 7",
                         f"PIF No.{st.film_no}  “{st.title}”",
                         f"AIR: {st.air_date}   NOT FOR TRANSMISSION AFTER 23:00"]
                y = int(h * 0.36)
                for ln in lines:
                    tw, _ = text_size(d, ln, f)
                    d.rectangle(((w - tw) / 2 - 10 * s, y - 4 * s, (w + tw) / 2 + 10 * s, y + 20 * s), fill=(0, 0, 0))
                    d.text(((w - tw) / 2, y), ln, font=f, fill=(240, 240, 240))
                    y += int(26 * s)
            P["static"] = to_np(img)
        elif k in ("title", "end", "outro", "standby", "section", "traits", "signs", "rules", "recap",
                   "chart_line", "chart_pop", "chart_bar", "chart_pie", "transcript", "silent"):
            bg = G.card_bg(w, h, th, rng)
            d = ImageDraw.Draw(bg)
            G.frame_border(d, w, h, th, s,
                           header=f"{st.agency}  •  PIF No.{st.film_no}" if k not in ("silent",) else None,
                           footer=f"{st.station}  {st.year}" if k not in ("silent",) else None)
            if k in ("rules", "recap") and ctx.scenes:
                ph = kenburns(ctx.scenes[P["img"]], w, h, 0.5, P["move"])
                bg = Image.blend(bg, ph, 0.13)
            if k == "silent":
                bg = Image.new("RGB", (w, h), (4, 4, 5))
            P["bg"] = bg
        if k == "map":
            img, centre, inc, home = G.make_map(w, h, th, s, rng, st.town, st.landmark)
            P.update(bg=img, centre=centre, incidents=inc, home=home)
        elif k == "clipping":
            pw, ph_ = int(w * 1.5), int(h * 1.6)
            m = st.missing[P.get("person", 0)]
            port = ctx.portraits_raw[P.get("person", 0) % len(ctx.portraits_raw)]
            from .fx import treat_photo
            photo = treat_photo(port, int(pw * 0.42), int(pw * 0.5), th, "halftone", rng, margin=1.0)
            head = rng.choice([f"SEARCH FOR {m['name'].split()[0]} CALLED OFF",
                               f"{len(st.missing) + int(rng.integers(2, 9))} NOW MISSING IN {st.town.upper()}",
                               f"FAMILY APPEAL: ‘{m['name'].split()[0].title()} WOULD NEVER JUST LEAVE’"])
            body = [f"Police in {st.town} have said there is “no reason for alarm” following the disappearance of",
                    f"{m['spoken']}, {m['age']}, who was last seen on {m['date'].title()} near {st.landmark}.",
                    "Neighbours describe hearing knocking in the early hours. A spokesperson for the",
                    f"{st.agency.title()} declined to comment on reports of a figure seen in the area,",
                    "and asked residents to keep their curtains closed after dark. “We would ask people not to speculate,”",
                    "the spokesperson said. “Everyone who is missing is accounted for.”",
                    f"The search, which involved over {int(rng.integers(40, 200))} volunteers, was called off on the third night",
                    "after several volunteers failed to return to the meeting point. They have since been found.",
                    "They do not remember the search. They have asked that we stop printing the name."]
            img = G.clipping(pw, ph_, rng, st.town, st.year, head, photo, body)
            img = img.rotate(float(rng.uniform(-3, 3)), resample=Image.BICUBIC, expand=False, fillcolor=(10, 10, 10))
            P["bg"] = img
            P["move"] = (1.0, 0.5, 0.0, 1.25, float(rng.uniform(0.2, 0.8)), 0.55)
        elif k == "missing":
            pw, ph_ = int(w * 1.3), int(h * 1.3)
            idx = P.get("person", 0)
            if P.get("you"):
                photo = G.viewer_photo(400, 520, rng)
            else:
                from .fx import treat_photo
                photo = treat_photo(ctx.portraits_raw[idx % len(ctx.portraits_raw)], 400, 520, th,
                                    str(rng.choice(["mono", "faded", "xerox"])), rng, margin=1.0)
            P["bg"] = G.missing_poster(pw, ph_, rng, st.missing[idx], photo, st.town, you=P.get("you", False))
            P["move"] = (1.0, 0.5, 0.3, float(rng.uniform(1.12, 1.3)), float(rng.uniform(0.3, 0.7)), float(rng.uniform(0.3, 0.6)))
        elif k == "standby":
            bg = G.card_bg(w, h, th, rng)
            d = ImageDraw.Draw(bg)
            cx, cy = w / 2, h * 0.34
            for i, rr in enumerate(np.linspace(h * 0.26, h * 0.07, 6)):
                d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), outline=th["dim"] if i % 2 else th["fg"], width=max(1, int(2 * s)))
            for xx in np.linspace(w * 0.1, w * 0.9, 9):
                d.line([(xx, h * 0.06), (xx, h * 0.12)], fill=th["dim"], width=max(1, int(3 * s)))
            G.draw_logo(d, cx, cy, h * 0.09, th["fg"], th["accent"], lw=max(2, int(3 * s)))
            f = fit_font(d, "PLEASE STAND BY", th["head"], int(w * 0.7), int(44 * s))
            G.centered(d, w / 2, int(h * 0.62), "PLEASE STAND BY", f, th["fg"])
            P["bg"] = bg
        elif k in ("photo_text", "traits", "signs", "intermission"):
            pass

    # On some films, the interruption contains one isolated frame from the
    # user's drawing. It is not a new scene: it is a fault in the recording.
    if getattr(ctx, "anomalies", None):
        for seg in segs:
            if seg.kind == "interrupt" and rng.random() < 0.34:
                seg.params["anomaly_step"] = int(rng.integers(2, max(3, int(seg.dur / 0.13) - 2)))
                seg.params["anomaly_img"] = ctx.anomalies[int(rng.integers(0, len(ctx.anomalies)))]
                seg.params["anomaly_invert"] = bool(rng.random() < 0.18)

    # the entity's body, built once
    ctx.figure = make_figure(int(h * 0.95), rng)
    ctx.crowd = [make_figure(int(h * 0.3), rng) for _ in range(4)]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _lines_started(seg, T):
    return sum(1 for ln in seg.lines if ln.start <= T)


def _active_line(seg, T):
    for ln in seg.lines:
        if ln.start <= T < ln.start + ln.dur + 0.25:
            return ln
    return None


def _scene(ctx, seg, p):
    if not ctx.scenes:
        return Image.new("RGB", (ctx.w, ctx.h), (20, 20, 20))
    return kenburns(ctx.scenes[seg.params["img"]], ctx.w, ctx.h, p, seg.params["move"])


def _lurk(ctx, arr, seg, T, rng, boost=1.0, L=None):
    L = L or seg.params.get("lurk")
    if not L or L["level"] <= 0:
        return arr
    vis = ctx.story.sc["visual"]
    lvl = min(1.0, L["level"] * boost)
    if vis == "lights":
        pts = [(L["x"] + i * 0.05, L["yb"] - 0.25 + 0.01 * i, i * 2.1) for i in range(3)]
        return composite_lights(arr, pts, lvl * 0.9, T, rng)
    if vis == "crowd":
        for i, (a, e) in enumerate(ctx.crowd):
            sc_ = L["scale"] * 1.4
            hh = int(a.shape[0] * sc_ / 0.3 * 0.3)
            if hh < 12:
                continue
            ai = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize((max(4, int(a.shape[1] * hh / a.shape[0])), hh)), np.float32) / 255
            arr = composite_figure(arr, ai, [], L["x"] + (i - 1.5) * 0.06, L["yb"] - 0.02 * (i % 2), lvl * 0.85)
        return arr
    if vis == "face" and rng is not None:
        return composite_face(arr, ctx.face_small, L["x"], L["yb"] - 0.35, 0.16 + L["scale"] * 0.25, lvl * 0.55)
    a, eyes = ctx.figure
    hh = int(ctx.h * L["scale"])
    if hh < 12:
        return arr
    ww = max(4, int(a.shape[1] * hh / a.shape[0]))
    ai = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize((ww, hh), Image.BILINEAR), np.float32) / 255
    ey = [(ex * ww / a.shape[1], eyy * hh / a.shape[0]) for ex, eyy in eyes]
    return composite_figure(arr, ai, ey, L["x"], L["yb"], lvl * 0.9, glint=lvl)


def _fade_col(th, k, a):
    return mix_rgb(th["bg"], th[k], clamp(a))


# ---------------------------------------------------------------------------
# renderers: (ctx, seg, lt, p, T, rng) -> uint8 array
# ---------------------------------------------------------------------------
def r_leader(ctx, seg, lt, p, T, rng):
    third = seg.dur / 3
    n = 3 - min(2, int(lt / third))
    return to_np(G.leader(ctx.w, ctx.h, n, (lt % third) / third, ctx.s))


def r_bars(ctx, seg, lt, p, T, rng):
    return seg.params["static"].copy()


def r_black(ctx, seg, lt, p, T, rng):
    return np.zeros((ctx.h, ctx.w, 3), np.uint8)


def _ident(ctx, seg, lt, d, img, end=False):
    w, h, s, th, st = ctx.w, ctx.h, ctx.s, ctx.theme, ctx.story
    variant = end and "logo_shape" in st.slips
    G.draw_logo(d, w / 2, h * 0.27, h * 0.105, th["fg"], th["accent"], variant=variant,
                progress=clamp(lt / 1.6), lw=max(2, int(3 * s)))
    a1 = clamp((lt - 0.2) / 0.8)
    G.centered(d, w / 2, int(h * 0.085), st.agency, font(th["mono"], int(12 * s)), _fade_col(th, "dim", a1), spacing=int(2 * s))
    no = st.film_no_alt if (end and "film_no" in st.slips) else st.film_no
    a2 = clamp((lt - 1.0) / 0.7)
    G.centered(d, w / 2, int(h * 0.475), f"PUBLIC INFORMATION FILM  No. {no}", font(th["mono"], int(14 * s)),
               _fade_col(th, "accent", a2), spacing=int(1 * s))
    a3 = clamp((lt - 1.5) / 0.7)
    big = "END OF BROADCAST" if end else st.title
    f = fit_font(d, big, th["head"], int(w * 0.84), int(54 * s))
    G.centered(d, w / 2, int(h * 0.54), big, f, _fade_col(th, "fg", a3))
    ul = clamp((lt - 1.8) / 0.8)
    if ul > 0:
        d.line([(w / 2 - w * 0.3 * ul, h * 0.67), (w / 2 + w * 0.3 * ul, h * 0.67)], fill=th["accent"], width=max(1, int(2 * s)))
    a4 = clamp((lt - 2.3) / 0.7)
    sub = ("THIS FILM HAS ALWAYS BEEN PART OF YOUR COMMUNITY" if end else f"FOR THE RESIDENTS OF {st.town.upper()}")
    G.centered(d, w / 2, int(h * 0.70), sub, font(th["body"], int(15 * s)), _fade_col(th, "fg", a4))
    station = st.station_alt if (end and "station_call" in st.slips) else st.station
    a5 = clamp((lt - 2.8) / 0.7)
    G.centered(d, w / 2, int(h * 0.80), f"© {G.roman(st.year)}   {station}", font(th["mono"], int(12 * s)),
               _fade_col(th, "dim", a5))


def r_title(ctx, seg, lt, p, T, rng):
    img = seg.params["bg"].copy()
    _ident(ctx, seg, lt, ImageDraw.Draw(img), img)
    return to_np(img)


def r_end(ctx, seg, lt, p, T, rng):
    img = seg.params["bg"].copy()
    _ident(ctx, seg, lt, ImageDraw.Draw(img), img, end=True)
    return to_np(img)


def r_section(ctx, seg, lt, p, T, rng):
    w, h, s, th, st = ctx.w, ctx.h, ctx.s, ctx.theme, ctx.story
    img = seg.params["bg"].copy()
    d = ImageDraw.Draw(img)
    wipe = ease_out(lt / 0.6)
    d.rectangle((0, h * 0.435, w * wipe, h * 0.44 + 3 * s), fill=th["accent"])
    a = clamp((lt - 0.2) / 0.5)
    n = seg.params["number"]
    d.text((w * 0.09, h * 0.13), "SECTION", font=font(th["mono"], int(16 * s)), fill=_fade_col(th, "dim", a))
    d.text((w * 0.08, h * 0.15), str(n), font=font(th["head"], int(100 * s)), fill=_fade_col(th, "accent", a))
    name = seg.params["name"]
    f = fit_font(d, name, th["head"], int(w * 0.84), int(42 * s))
    b = clamp((lt - 0.45) / 0.5)
    d.text((w * 0.09, h * 0.47), name, font=f, fill=_fade_col(th, "fg", b))
    ent = st.entity_alt if (seg.params.get("alt") and "entity_spelling" in st.slips) else st.entity
    c = clamp((lt - 0.8) / 0.5)
    d.text((w * 0.09, h * 0.585), f"CONCERNING: {ent}", font=font(th["mono"], int(14 * s)), fill=_fade_col(th, "dim", c))
    return to_np(img)


def r_photo_text(ctx, seg, lt, p, T, rng):
    w, h, s, th, st = ctx.w, ctx.h, ctx.s, ctx.theme, ctx.story
    img = _scene(ctx, seg, p)
    arr = _lurk(ctx, np.asarray(img), seg, T, rng)
    img = Image.fromarray(arr)
    d = ImageDraw.Draw(img)
    style = seg.params.get("style")
    f = font("monobold", int(14 * s))
    if style == "intro":
        label = f"{st.town.upper()}, {st.county.upper()}   {st.year}"
        n = int(len(label) * clamp(lt / 1.8))
        d.text((int(30 * s), int(28 * s)), label[:n], font=f, fill=(240, 240, 230))
    elif style == "identify":
        d.text((int(30 * s), int(28 * s)), "FIG. 1 — LOCATION OF A REPORTED ENCOUNTER", font=f, fill=(240, 240, 230))
        L = seg.params.get("lurk")
        if L and L["level"] > 0 and p > 0.45 and ctx.story.sc["visual"] in ("tall", "crowd", "face"):
            bx, by = L["x"] * w, L["yb"] * h - h * L["scale"] * 0.6
            r = h * L["scale"] * 0.5
            col = th["danger"]
            for sx in (-1, 1):
                for sy in (-1, 1):
                    cx, cy = bx + sx * r * 0.6, by + sy * r
                    d.line([(cx, cy), (cx - sx * 14 * s, cy)], fill=col, width=max(1, int(2 * s)))
                    d.line([(cx, cy), (cx, cy - sy * 14 * s)], fill=col, width=max(1, int(2 * s)))
            if int(T * 3) % 2 == 0:
                d.text((bx - r * 0.6, by + r + 6 * s), "ENHANCED", font=font("mono", int(11 * s)), fill=col)
    if ctx.theme_key == "institutional" or seg.params.get("scratch"):
        scratches(img, rng, 1)
    return np.asarray(img)


def r_traits(ctx, seg, lt, p, T, rng):
    w, h, s, th, st = ctx.w, ctx.h, ctx.s, ctx.theme, ctx.story
    img = seg.params["bg"].copy()
    d = ImageDraw.Draw(img)
    pw, ph = int(w * 0.40), int(h * 0.62)
    px, py = int(w * 0.06), int(h * 0.2)
    photo = _scene(ctx, seg, p).resize((pw, ph)) if ctx.scenes else Image.new("RGB", (pw, ph))
    L = seg.params.get("lurk") or {}
    big = dict(L, level=max(0.5, L.get("level", 0.5)), x=0.5, yb=0.95, scale=0.8) if L else None
    arr = np.asarray(photo.resize((w, h)))
    if big:
        arr = _lurk(ctx, arr, seg, T, rng, L=big)
    img.paste(Image.fromarray(arr).resize((pw, ph)), (px, py))
    d.rectangle((px - 2, py - 2, px + pw + 2, py + ph + 2), outline=th["fg"], width=max(1, int(s)))
    d.text((px, py + ph + 8 * s), "FIG. 2 — COMPOSITE FROM WITNESS ACCOUNTS", font=font(th["mono"], int(10 * s)), fill=th["dim"])
    d.text((int(w * 0.06), int(h * 0.1)), "IDENTIFYING CHARACTERISTICS", font=font(th["head"], int(20 * s)), fill=th["fg"])
    x = int(w * 0.51)
    y = int(h * 0.22)
    rows = st.sc["traits"]
    shown = clamp(p * 1.3) * len(rows)
    fk = font(th["mono"], int(11 * s))
    fv = font(th["body"], int(15 * s))
    for i, (k, v) in enumerate(rows):
        if i >= shown:
            break
        d.text((x, y), k, font=fk, fill=th["dim"])
        part = v[: int(len(v) * clamp(shown - i))]
        for ln in wrap_px(d, part, fv, int(w * 0.42)):
            y += int(15 * s)
            d.text((x, y), ln, font=fv, fill=th["danger"] if "NOT" in v and i == len(rows) - 1 else th["fg"])
        y += int(30 * s)
        d.line([(x, y - 8 * s), (w * 0.94, y - 8 * s)], fill=th["dim"], width=1)
    return np.asarray(img)


def r_signs(ctx, seg, lt, p, T, rng):
    w, h, s, th, st = ctx.w, ctx.h, ctx.s, ctx.theme, ctx.story
    img = _scene(ctx, seg, p)
    arr = _lurk(ctx, (np.asarray(img) * 0.55).astype(np.uint8), seg, T, rng)
    img = Image.fromarray(arr)
    d = ImageDraw.Draw(img)
    x0, y0 = int(w * 0.08), int(h * 0.12)
    d.rectangle((x0 - 10 * s, y0 - 10 * s, w * 0.92, y0 + 44 * s), fill=th["panel"])
    d.text((x0, y0), "WARNING SIGNS", font=font(th["head"], int(26 * s)), fill=th["accent"])
    k = _lines_started(seg, T) - 1
    y = y0 + int(70 * s)
    f = font(th["body"], int(18 * s))
    for i, sg in enumerate(st.sc["signs"]):
        if i >= k:
            break
        lines = wrap_px(d, sg, f, int(w * 0.72))
        bh = len(lines) * int(24 * s) + int(12 * s)
        d.rectangle((x0 - 10 * s, y - 6 * s, w * 0.92, y + bh - 6 * s), fill=th["panel"])
        d.text((x0, y), "■", font=f, fill=th["danger"])
        for ln in lines:
            d.text((x0 + 26 * s, y), ln, font=f, fill=th["fg"])
            y += int(24 * s)
        y += int(18 * s)
    return np.asarray(img)


def _chart_p(seg, lt):
    return smooth(clamp((lt - 0.3) / max(0.5, seg.dur * 0.65)))


def r_chart_line(ctx, seg, lt, p, T, rng):
    st, th, s = ctx.story, ctx.theme, ctx.s
    img = seg.params["bg"].copy()
    ent = st.entity
    G.line_chart(img, th, s, st.stats["sightings"], st.stats["months"], _chart_p(seg, lt),
                 f"REPORTS CONCERNING {ent}", f"BY MONTH  •  {st.town.upper()} AND SURROUNDING AREA",
                 note=f"SOURCE: {st.agency}, {st.year}. FIGURES PROVISIONAL.")
    return to_np(img)


def r_chart_pop(ctx, seg, lt, p, T, rng):
    st, th, s = ctx.story, ctx.theme, ctx.s
    img = seg.params["bg"].copy()
    lab = "RESIDENTS COUNTED" if (p < 0.6 or "always" not in st.slips) else "RESIDENTS REMAINING"
    G.line_chart(img, th, s, st.stats["residents"], st.stats["months"], _chart_p(seg, lt),
                 f"POPULATION OF {st.town.upper()}", lab, danger_last=False, step_at=st.stats["drop_at"],
                 ylabel_fn=True, projection=False,
                 note="FIGURES ADJUSTED. DO NOT CONTACT RESIDENTS WHO ARE NO LONGER COUNTED.")
    return to_np(img)


def r_chart_bar(ctx, seg, lt, p, T, rng):
    st, th, s = ctx.story, ctx.theme, ctx.s
    img = seg.params["bg"].copy()
    G.bar_chart(img, th, s, st.stats["hours"], _chart_p(seg, lt), "ENCOUNTERS BY HOUR OF DAY",
                f"ALL REPORTS  •  {st.stats['start_month']} - PRESENT", flash=int(T * 4) % 2 == 0)
    return to_np(img)


def r_chart_pie(ctx, seg, lt, p, T, rng):
    st, th, s = ctx.story, ctx.theme, ctx.s
    img = seg.params["bg"].copy()
    G.pie_chart(img, th, s, st.stats["outcomes"], _chart_p(seg, lt), "OUTCOME OF ENCOUNTERS",
                f"{st.stats['total']} CASES  •  {st.year}")
    return to_np(img)


def r_map(ctx, seg, lt, p, T, rng):
    h, s, th, st = ctx.h, ctx.s, ctx.theme, ctx.story
    P = seg.params
    img = P["bg"].copy()
    d = ImageDraw.Draw(img)
    cx, cy = P["centre"]
    R = h * 0.36 * ease_out(clamp(lt / max(1.0, seg.dur * 0.5)))
    danger = th["danger"]
    for i, (ix, iy, tt) in enumerate(P["incidents"]):
        if p > tt and math.hypot(ix - cx, iy - cy) < max(R, 1) * 1.15:
            r = 3 * s
            d.ellipse((ix - r, iy - r, ix + r, iy + r), fill=danger)
    for k in range(3):
        rr = R * (1 - k * 0.3)
        if rr > 2:
            for a in range(0, 360, 6):
                d.arc((cx - rr, cy - rr, cx + rr, cy + rr), a, a + 3, fill=danger, width=max(1, int(2 * s)))
    if R > 10:
        d.text((cx + R * 0.72, cy - R * 0.72), f"{st.radius} MI", font=font(th["mono"], int(12 * s)), fill=danger)
    last = seg.lines[-1] if seg.lines else None
    if last and T >= last.start:
        a = P["home"]
        hx, hy = cx + math.cos(a) * R * 0.86, cy + math.sin(a) * R * 0.86
        pulse = 6 + 4 * math.sin(T * 8)
        d.ellipse((hx - pulse * s, hy - pulse * s, hx + pulse * s, hy + pulse * s), outline=danger, width=max(1, int(2 * s)))
        d.text((hx + 12 * s, hy - 8 * s), "YOUR HOME", font=font("monobold", int(13 * s)), fill=danger)
    return to_np(img)


def r_poster(ctx, seg, lt, p, T, rng):
    img = kenburns(seg.params["bg"], ctx.w, ctx.h, smooth(p), seg.params["move"])
    if seg.params.get("you") and rng.random() < 0.25:
        arr = np.asarray(img).astype(np.int16)
        arr += rng.integers(-40, 40, arr.shape, dtype=np.int16)
        return np.clip(arr, 0, 255).astype(np.uint8)
    return np.asarray(img)


def r_transcript(ctx, seg, lt, p, T, rng):
    w, h, s, th, st = ctx.w, ctx.h, ctx.s, ctx.theme, ctx.story
    img = seg.params["bg"].copy()
    d = ImageDraw.Draw(img)
    d.text((int(40 * s), int(40 * s)), f"RECORDED CALL  •  {st.missing[1]['date']}  03:1{int(st.seed) % 10}",
           font=font(th["head"], int(18 * s)), fill=th["fg"])
    d.text((int(40 * s), int(64 * s)), "TRANSCRIPT EDITED FOR BROADCAST", font=font(th["mono"], int(11 * s)), fill=th["dim"])
    # oscilloscope
    act = _active_line(seg, T)
    amp = (0.9 if act and act.voice == "entity" else 0.5 if act else 0.05) * h * 0.05
    xs = np.linspace(w * 0.06, w * 0.94, 160)
    ph = T * 20
    ys = h * 0.2 + amp * np.sin(xs / w * 40 + ph) * np.sin(xs / w * 7 + ph * 0.3) + rng.normal(0, amp * 0.25 + 0.5, len(xs))
    d.line(list(zip(xs, ys)), fill=th["accent"] if not (act and act.voice == "entity") else th["danger"], width=max(1, int(2 * s)))
    # typed lines
    items = [(ln, who) for ln, (who, _) in zip(seg.lines[1:], st.sc["transcript"])]
    started = [(ln, who) for ln, who in items if ln.start <= T]
    f = font(th["mono"], int(14 * s))
    fl = font("monobold", int(13 * s))
    y = int(h * 0.30)
    for ln, who in started[-6:]:
        frac = clamp((T - ln.start) / max(0.3, ln.dur * 0.9))
        txt = ln.text[: int(len(ln.text) * frac)]
        col = th["danger"] if who == "UNKNOWN" else th["fg"]
        lab = {"UNKNOWN": "???"}.get(who, who)
        jx = int(rng.integers(-3, 4)) if who == "UNKNOWN" else 0
        d.text((int(44 * s) + jx, y), f"{lab}:", font=fl, fill=th["accent"] if who != "UNKNOWN" else th["danger"])
        for wl in wrap_px(d, txt, f, int(w * 0.68)):
            d.text((int(150 * s) + jx, y), wl, font=f, fill=col)
            y += int(20 * s)
        y += int(10 * s)
    return to_np(img)


def _rules(ctx, seg, T, rules, all_visible, title):
    w, h, s, th = ctx.w, ctx.h, ctx.s, ctx.theme
    img = seg.params["bg"].copy()
    d = ImageDraw.Draw(img)
    ft = fit_font(d, title, th["head"], int(w * 0.84), int(26 * s))
    d.text((int(w * 0.08), int(h * 0.1)), title, font=ft, fill=th["danger"])
    k = len(rules) if all_visible else _lines_started(seg, T) - 1
    y = int(h * 0.22)
    f = font(th["body"], int(18 * s))
    fn = font(th["head"], int(22 * s))
    for i, r in enumerate(rules):
        if i >= k:
            break
        d.text((int(w * 0.08), y - 2 * s), f"{i + 1}.", font=fn, fill=th["accent"])
        for ln in wrap_px(d, r.upper(), f, int(w * 0.76)):
            d.text((int(w * 0.15), y), ln, font=f, fill=th["fg"])
            y += int(24 * s)
        y += int(14 * s)
    return to_np(img)


def r_rules(ctx, seg, lt, p, T, rng):
    st = ctx.story
    ent = st.entity_alt if "entity_spelling" in st.slips else st.entity
    return _rules(ctx, seg, T, seg.params["rules"], False, f"IF YOU ENCOUNTER {ent}:")


def r_recap(ctx, seg, lt, p, T, rng):
    return _rules(ctx, seg, T, seg.params["rules"], True, "TO SUMMARISE:")


def r_interrupt(ctx, seg, lt, p, T, rng):
    w, h, s, st = ctx.w, ctx.h, ctx.s, ctx.story
    step = int(lt / 0.13)
    if seg.params.get("anomaly_step") == step:
        frame = np.asarray(seg.params["anomaly_img"]).copy()
        if seg.params.get("anomaly_invert"):
            frame = 255 - frame
        shift = (-3, 1, 4)[int(T * ctx.fps) % 3]
        return np.roll(frame, shift, axis=1)
    r2 = np.random.default_rng((seg.params["rng_seed"], step))
    roll = r2.random()
    if lt < 0.35 or lt > seg.dur - 0.3 or roll < 0.32:
        return ctx.tape.snow(rng)
    if roll < 0.70:
        words = st.sc["litany"]
        wd = words[(step // 2) % len(words)]
        img = Image.new("RGB", (w, h), (0, 0, 0))
        d = ImageDraw.Draw(img)
        f = fit_font(d, wd, "serifbold", int(w * 0.8), int(150 * s))
        tw, th_ = text_size(d, wd, f)
        jx, jy = r2.integers(-8, 9, 2) * s
        d.text(((w - tw) / 2 + jx, (h - th_) / 2 + jy - 20 * s), wd, font=f, fill=(236, 230, 220))
        return to_np(img)
    if roll < 0.9 and ctx.scenes:
        base = (np.asarray(kenburns(ctx.scenes[int(r2.integers(0, len(ctx.scenes)))], w, h, 0.9,
                                    (1.3, 0.5, 0.5, 1.3, 0.5, 0.5))) * 0.45).astype(np.uint8)
        a, eyes = ctx.figure
        hh = int(h * 0.98)
        ww = int(a.shape[1] * hh / a.shape[0])
        ai = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize((ww, hh)), np.float32) / 255
        ey = [(ex * ww / a.shape[1], eyy * hh / a.shape[0]) for ex, eyy in eyes]
        return composite_figure(base, ai, ey, 0.5 + float(r2.uniform(-0.1, 0.1)), 1.15, 0.95, glint=1.0)
    face = ImageOps.invert(ctx.face) if r2.random() < 0.5 else ctx.face
    return np.asarray(kenburns(face, w, h, 0.5, (1.1, 0.5, 0.5, 1.1, 0.5, 0.5)))


def r_standby(ctx, seg, lt, p, T, rng):
    return to_np(seg.params["bg"])


def r_intermission(ctx, seg, lt, p, T, rng):
    w, h, s = ctx.w, ctx.h, ctx.s
    img = _scene(ctx, seg, p * 0.5)
    d = ImageDraw.Draw(img)
    f = fit_font(d, "INTERMISSION", "serifbold", int(w * 0.7), int(60 * s))
    tw, _ = text_size(d, "INTERMISSION", f)
    d.rectangle(((w - tw) / 2 - 24 * s, h * 0.1, (w + tw) / 2 + 24 * s, h * 0.1 + f.size * 1.4), fill=(0, 0, 0))
    G.centered(d, w / 2, int(h * 0.1 + f.size * 0.15), "INTERMISSION", f, (236, 226, 200))
    G.centered(d, w / 2, int(h * 0.1 + f.size * 1.55), "THE PROGRAMME WILL CONTINUE SHORTLY",
               font("serif", int(14 * s)), (236, 226, 200))
    return np.asarray(img)


def r_silent(ctx, seg, lt, p, T, rng):
    w, h, s = ctx.w, ctx.h, ctx.s
    img = seg.params["bg"].copy()
    d = ImageDraw.Draw(img)
    f = font("monobold", int(20 * s))
    msgs = [(0.05, "THIS SECTION HAS NO SOUND."), (0.35, "IF YOU CAN HEAR SOMETHING,"), (0.6, "IT IS IN THE ROOM WITH YOU.")]
    y = h * 0.38
    for at, m in msgs:
        if p >= at:
            G.centered(d, w / 2, int(y), m, f, (220, 220, 220) if at < 0.6 else ctx.theme["danger"])
        y += 36 * s
    return to_np(img)


def r_outro(ctx, seg, lt, p, T, rng):
    w, h, s, th = ctx.w, ctx.h, ctx.s, ctx.theme
    img = seg.params["bg"].copy()
    d = ImageDraw.Draw(img)
    G.draw_logo(d, w / 2, h * 0.3, h * 0.1, th["fg"], th["accent"], lw=max(2, int(3 * s)))
    f = fit_font(d, "THANK YOU FOR YOUR ATTENTION", th["head"], int(w * 0.8), int(34 * s))
    G.centered(d, w / 2, int(h * 0.56), "THANK YOU FOR YOUR ATTENTION", f, th["fg"])
    if len(seg.lines) > 1 and T >= seg.lines[1].start:
        G.centered(d, w / 2, int(h * 0.68), "YOU MAY NOW LOOK AWAY", font(th["mono"], int(16 * s)), th["dim"])
    return to_np(img)


def r_scare(ctx, seg, lt, p, T, rng):
    w, h = ctx.w, ctx.h
    z0 = 0.95 + 0.5 * ease_out(p * 1.6)
    jx, jy = rng.uniform(0.35, 0.65), rng.uniform(0.35, 0.6)
    img = kenburns(ctx.face, w, h, 0.0, (z0, jx, jy, z0, jx, jy))
    arr = np.asarray(img).astype(np.float32)
    fi = int(lt * ctx.fps)
    if fi % 3 == 1:
        arr = 255 - arr
    arr[..., 0] *= 1.25
    arr[..., 2] *= 0.75
    if fi % 4 == 3:
        arr = arr * 0.4 + ctx.tape.snow(rng).astype(np.float32) * 0.6
    return np.clip(arr, 0, 255).astype(np.uint8)


def r_lost(ctx, seg, lt, p, T, rng):
    w, h, s = ctx.w, ctx.h, ctx.s
    if p < 0.4:
        return ctx.tape.snow(rng)
    img = Image.new("RGB", (w, h), (8, 24, 196))
    d = ImageDraw.Draw(img)
    f = font("monobold", int(24 * s))
    G.centered(d, w / 2, int(h * 0.45), "NO SIGNAL", f, (240, 240, 240))
    return to_np(img)


def r_coda(ctx, seg, lt, p, T, rng):
    w, h, s, th = ctx.w, ctx.h, ctx.s, ctx.theme
    img = Image.new("RGB", (w, h), (2, 2, 3))
    d = ImageDraw.Draw(img)
    f = font("mono", int(18 * s))
    lines = seg.params["text"]
    per = (seg.dur - 1.6) / max(1, len(lines))
    y = h * 0.42 - len(lines) * 13 * s
    for i, ln in enumerate(lines):
        frac = clamp((lt - 0.5 - i * per) / (per * 0.6))
        if frac <= 0:
            break
        col = th["danger"] if i == len(lines) - 1 else (200, 200, 200)
        G.centered(d, w / 2, int(y), ln[: int(len(ln) * frac)], f, col)
        y += 28 * s
    arr = to_np(img)
    if lt > seg.dur - 1.6:   # something in the black screen's reflection
        a, eyes = ctx.figure
        hh = int(h * 0.9)
        ww = int(a.shape[1] * hh / a.shape[0])
        ai = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize((ww, hh)), np.float32) / 255
        lvl = clamp((lt - (seg.dur - 1.6)) / 1.0) * 0.85
        arr = composite_figure(arr, ai, [], 0.78, 1.25, lvl, col=(17, 17, 20))
    return arr


RENDER = {
    "leader": r_leader, "bars": r_bars, "black": r_black, "title": r_title, "section": r_section,
    "photo_text": r_photo_text, "traits": r_traits, "signs": r_signs, "chart_line": r_chart_line,
    "chart_pop": r_chart_pop, "chart_bar": r_chart_bar, "chart_pie": r_chart_pie, "map": r_map,
    "clipping": r_poster, "missing": r_poster, "transcript": r_transcript, "rules": r_rules, "recap": r_recap,
    "interrupt": r_interrupt, "standby": r_standby, "intermission": r_intermission, "silent": r_silent,
    "outro": r_outro, "scare": r_scare, "lost": r_lost, "end": r_end, "coda": r_coda,
}


def render_frame(ctx: Ctx, fi: int) -> bytes:
    T = fi / ctx.fps
    si = ctx.seg_index[fi]
    seg = ctx.segments[si]
    lt = T - seg.start
    p = clamp(lt / max(1e-3, seg.dur))
    rng = np.random.default_rng((ctx.story.seed, fi))
    arr = RENDER[seg.kind](ctx, seg, lt, p, T, rng)
    if arr.shape[0] != ctx.h or arr.shape[1] != ctx.w:
        arr = np.asarray(Image.fromarray(arr).resize((ctx.w, ctx.h)))

    # subliminal flash of the face
    if fi in ctx.flashes:
        face = np.asarray(ctx.face_frame, np.float32)
        arr = np.clip(arr.astype(np.float32) * 0.45 + face * 0.75, 0, 255).astype(np.uint8)

    overlays = seg.kind not in ("scare", "lost", "interrupt", "leader", "black", "bars", "coda")
    if overlays:
        img = Image.fromarray(arr)
        tick = ctx.theme_key == "emergency" and seg.kind in PHOTO_KINDS | {"map", "chart_line"}
        if tick:
            G.ticker(img, ctx.ticker_msg, T, ctx.s)
        if seg.captions:
            ln = _active_line(seg, T)
            if ln is not None:
                cap = ln.caption if ln.caption else ln.text.upper()
                G.caption(img, cap, ctx.s, frac=(T - ln.start) / max(0.4, ln.dur * 0.5), y_frac=0.68 if tick else 0.78)
        if seg.kind not in NO_BUG:
            st = ctx.story
            call = st.station_alt if ("station_call" in st.slips and T > ctx.bug_switch_t) else st.station
            G.bug(img, call, ctx.s, 0.45)
        arr = np.asarray(img)

    events = ctx.glitches.get(fi, [])
    arr = ctx.tape.apply(arr, T, seg.tension, events, rng)

    if seg.kind not in ("scare",):
        img = Image.fromarray(arr)
        draw_osd(img, T, ctx.story, fi, ctx.fps, T < NO_OSD_PLAY_AFTER, ctx.s)
        arr = np.asarray(img)
    return arr.tobytes()
