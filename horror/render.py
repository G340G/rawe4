"""Orchestration: story -> assets -> timeline -> audio -> parallel frames -> ffmpeg."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from . import audio as A
from .entity import make_face
from .fx import Tape, treat_photo
from .scenes import Ctx, prepare, render_frame
from .sources import (fetch_images, fetch_weather, load_local_images, synth_portrait, synth_scene)
from .story import build_story

STYLE_BY_THEME = {
    "civil": ["duotone", "mono", "night", "faded", "archive"],
    "amber": ["duotone", "mono", "xerox", "duotone", "archive"],
    "institutional": ["faded", "halftone", "mono", "faded", "archive"],
    "emergency": ["mono", "xerox", "infrared", "night", "archive"],
    "teal": ["night", "duotone", "infrared", "mono", "archive"],
    "civildefence": ["faded", "mono", "duotone", "night", "archive"],
}

_CTX: Ctx | None = None


def _work(fi: int) -> bytes:
    return render_frame(_CTX, fi)


def _log(msg):
    print(msg, flush=True)


def layout(segs, voices, fps):
    t = 0.0
    for sg in segs:
        sg.start = t
        cur = sg.lead
        for ln in sg.lines:
            v = voices.get(ln.key)
            ln.dur = (len(v) / A.SR) if v is not None else A.estimate_duration(ln.text, ln.voice)
            ln.start = t + cur
            cur += ln.dur + sg.gap
        need = (cur - sg.gap + sg.tail) if sg.lines else 0.0
        dur = max(sg.min_dur, need)
        dur = round(dur * fps) / fps
        sg.dur = max(1.0 / fps, dur)
        t += sg.dur
    return t


def plan_glitches(segs, fps, total_frames, rng, strength=1.0):
    ev = {}

    def add(f0, n, e):
        for f in range(f0, min(total_frames, f0 + n)):
            ev.setdefault(f, []).append(e)

    for sg in segs:
        f0 = int(sg.start * fps)
        nf = int(sg.dur * fps)
        if sg.kind in ("leader", "bars", "black", "coda", "silent"):
            continue
        rate = (0.12 + 0.9 * sg.tension ** 2) * strength      # events per second
        n = rng.poisson(rate * sg.dur)
        for _ in range(n):
            f = f0 + int(rng.integers(0, max(1, nf)))
            kind = rng.choice(["tear", "tear", "skew", "roll", "snow", "colorloss", "block"],
                              p=[0.25, 0.15, 0.15, 0.1, 0.12, 0.13, 0.1])
            if kind == "tear":
                add(f, int(rng.integers(2, 10)), dict(kind="tear", y=float(rng.uniform(0, 0.9)),
                                                     hgt=float(rng.uniform(0.03, 0.18)), amp=float(rng.uniform(8, 50))))
            elif kind == "skew":
                add(f, int(rng.integers(2, 7)), dict(kind="skew", amp=float(rng.uniform(10, 40))))
            elif kind == "roll":
                for j in range(int(rng.integers(2, 5))):
                    add(f + j, 1, dict(kind="roll", off=float(0.15 + 0.2 * j)))
            elif kind == "snow":
                add(f, int(rng.integers(1, 4)), dict(kind="snow", alpha=float(rng.uniform(0.3, 0.8))))
            elif kind == "colorloss":
                add(f, int(rng.integers(6, 24)), dict(kind="colorloss"))
            else:
                add(f, int(rng.integers(1, 3)), dict(kind="block", n=int(rng.integers(4, 14))))
        if sg.kind in ("interrupt", "standby") or sg.kind == "section" and rng.random() < 0.3:
            add(f0, 3, dict(kind="roll", off=0.3))
            add(f0, 4, dict(kind="tear", y=0.4, hgt=0.3, amp=60))
    return ev


def plan_flashes(segs, fps, rng, n_range=(2, 4)):
    cands = [sg for sg in segs if sg.kind in ("photo_text", "traits", "signs", "map", "chart_line",
                                             "chart_bar", "chart_pop", "missing", "rules") and sg.tension >= 0.35]
    flashes, times = set(), []
    if not cands:
        return flashes, times
    n = int(rng.integers(n_range[0], n_range[1] + 1))
    for sg in rng.choice(cands, size=min(n, len(cands)), replace=False):
        f = int((sg.start + sg.dur * rng.uniform(0.3, 0.85)) * fps)
        flashes.update({f, f + 1})
        times.append(f / fps)
    return flashes, times


def _srt_time(t):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_sidecars(story, segs, credits, base: Path, seed):
    srt, script = [], []
    i = 1
    for sg in segs:
        script.append(f"[{sg.start:6.2f}s] {sg.kind.upper()}")
        for ln in sg.lines:
            srt.append(f"{i}\n{_srt_time(ln.start)} --> {_srt_time(ln.start + ln.dur)}\n{ln.caption or ln.text}\n")
            script.append(f"           {ln.voice.upper():9s} {ln.text}")
            i += 1
    base.with_suffix(".srt").write_text("\n".join(srt), encoding="utf-8")
    head = [f"SEED {seed}", f"SCENARIO {story.sc['key']}  THEME {story.theme_key}",
            f"TITLE {story.title}  ENTITY {story.entity}", f"MANDELA SLIPS {sorted(story.slips)}",
            f"TWISTS {sorted(story.twists)}  SECTION NUMBERING {story.section_mode}", ""]
    base.with_suffix(".script.txt").write_text("\n".join(head + script), encoding="utf-8")
    if credits:
        lines = ["Images from Wikimedia Commons (free licences):", ""]
        for c in credits:
            lines.append(f"- {c['title']} — {c.get('author') or 'unknown author'} — {c['licence']} — {c['page']}")
        base.with_suffix(".credits.txt").write_text("\n".join(lines), encoding="utf-8")


def run(cfg: dict, root: Path, out_dir: Path, seed: int | None = None, contact_sheet=False, log=_log):
    t_start = time.time()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    if seed is None:
        seed = cfg.get("seed")
    if seed is None:
        seed = int.from_bytes(os.urandom(4), "little")
    seed = int(seed) & 0x7FFFFFFF
    rng = np.random.default_rng(seed)
    fps = int(cfg.get("fps", 24))
    out_w, out_h = int(cfg.get("width", 960)), int(cfg.get("height", 720))
    scale = float(cfg.get("render_scale", 0.6667))
    w, h = int(out_w * scale) // 2 * 2, int(out_h * scale) // 2 * 2
    work = root / "_arg_work"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    story = build_story(rng, cfg)
    story.seed = seed
    segs = story.segments
    lines = [ln for sg in segs for ln in sg.lines]
    for i, ln in enumerate(lines):
        ln.key = f"{i:03d}"
    log(f"[story] seed={seed} scenario={story.sc['key']} theme={story.theme_key} "
        f"'{story.title}' entity={story.entity} sections={sum(1 for s in segs if s.kind == 'section')} "
        f"slips={sorted(story.slips)} twists={sorted(story.twists)}")

    # ---- fetch images + synthesise speech at the same time ---------------
    ua = cfg.get("user_assets") or {}
    want_scenes = int(cfg.get("scene_images", 8))
    fetch = bool(cfg.get("fetch_images", True))
    with ThreadPoolExecutor(max_workers=3) as ex:
        f_img = ex.submit(fetch_images, story.sc["queries"], want_scenes, 3, np.random.default_rng(seed + 1),
                          root / ".cache" / "commons", log) if fetch else None
        f_tts = ex.submit(A.synth_lines, lines, story, np.random.default_rng(seed + 2), work,
                          bool(cfg.get("tts_enabled", True)), log)
        f_wx = ex.submit(fetch_weather, cfg.get("lat", 41.9), cfg.get("lon", 12.5)) if fetch else None
        scenes_raw, portraits_raw, credits = f_img.result() if f_img else ([], [], [])
        voices = f_tts.result()
        weather = f_wx.result() if f_wx else dict(temp="--", wind="--")
    log(f"[assets] {time.time() - t_start:.1f}s")

    local = load_local_images(root / str(ua.get("images_dir", "images")))
    # These are not ordinary scene photographs. They are reserved for a
    # one-frame splice during the interruption, so the user's drawing remains
    # an intrusion rather than becoming wallpaper.
    anomaly_raw = load_local_images(root / "anomalies")
    anomaly_images = []
    for i, raw in enumerate(anomaly_raw):
        fitted = ImageOps.contain(raw, (w, int(h * 0.78)), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (w, h), story.theme["bg"])
        canvas.paste(fitted, ((w - fitted.width) // 2, (h - fitted.height) // 2))
        anomaly_images.append(treat_photo(canvas, w, h, story.theme, "archive",
                                          np.random.default_rng(seed + 200 + i), margin=1.0))
    bgp = root / str(ua.get("user_bg", "user_bg.png"))
    if bgp.exists():
        local.insert(0, Image.open(bgp).convert("RGB"))
    scenes_raw = local + scenes_raw
    while len(scenes_raw) < 6:
        scenes_raw.append(synth_scene(rng, kind=None))
    facep = root / str(ua.get("user_face", "user_image.png"))
    if facep.exists():
        portraits_raw.insert(0, Image.open(facep).convert("RGB"))
    real_portrait = portraits_raw[0] if portraits_raw else None
    while len(portraits_raw) < 3:
        portraits_raw.append(synth_portrait(rng))

    styles = STYLE_BY_THEME.get(story.theme_key, ["mono", "duotone"])
    jobs = [(im, str(rng.choice(styles)), int(rng.integers(0, 2**31))) for im in scenes_raw[: max(6, want_scenes)]]
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex:
        scenes = list(ex.map(lambda j: treat_photo(j[0], w, h, story.theme, j[1], np.random.default_rng(j[2])), jobs))

    total = layout(segs, voices, fps)
    n_frames = int(round(total * fps))
    log(f"[timeline] {len(segs)} segments, {total:.1f}s, {n_frames} frames @ {w}x{h} -> {out_w}x{out_h}")

    face = make_face(int(w * 1.25), int(h * 1.25), rng, texture=real_portrait)
    ctx = Ctx(w=w, h=h, s=h / 480, fps=fps, story=story, theme=story.theme, theme_key=story.theme_key,
              scenes=scenes, anomalies=anomaly_images, portraits_raw=portraits_raw, face=face,
              face_frame=ImageOps.invert(face.resize((w, h))) if rng.random() < 0.5 else face.resize((w, h)),
              face_small=make_face(150, 200, rng, grin=rng.random() < 0.5),
              tape=Tape(w, h, seed, cfg), segments=segs)
    prepare(ctx, segs, rng)
    seg_index = np.zeros(n_frames, np.int32)
    for i, sg in enumerate(segs):
        a = int(round(sg.start * fps))
        seg_index[a:] = i
    ctx.seg_index = seg_index
    ctx.glitches = plan_glitches(segs, fps, n_frames, rng, float((cfg.get("fx") or {}).get("glitch", 1.0)))
    jcfg = cfg.get("jumpscare") or {}
    ctx.flashes, flash_t = plan_flashes(segs, fps, rng, tuple(jcfg.get("subliminal_flashes", [2, 4])))
    after = [sg.start + sg.dur for sg in segs if sg.kind == "interrupt"]
    ctx.bug_switch_t = after[0] if after else total * 0.7
    ctx.ticker_msg = (f"   EMERGENCY INFORMATION • {story.town.upper()} • REMAIN INDOORS AFTER DARK • "
                      f"CURRENT TEMP {weather['temp']}°C  WIND {weather['wind']} KM/H • "
                      f"DO NOT ANSWER THE DOOR • {story.entity} • THIS IS NOT A TEST •")

    # ---- audio --------------------------------------------------------
    wav = work / "soundtrack.wav"
    A.build_soundtrack(story, segs, voices, total, flash_t, np.random.default_rng(seed + 3), wav)
    log(f"[audio] {time.time() - t_start:.1f}s")

    base = out_dir / f"psa_{stamp}_{story.sc['key']}_{seed}"
    global _CTX
    _CTX = ctx

    if contact_sheet:
        picks = [int((sg.start + sg.dur * 0.75) * fps) for sg in segs]
        picks = [min(n_frames - 1, p) for p in picks]
        tiles = [Image.frombytes("RGB", (w, h), render_frame(ctx, f)) for f in picks]
        cols = 5
        rows = (len(tiles) + cols - 1) // cols
        tw, th = w // 2, h // 2
        sheet = Image.new("RGB", (cols * tw, rows * th))
        for i, t in enumerate(tiles):
            sheet.paste(t.resize((tw, th)), ((i % cols) * tw, (i // cols) * th))
        sheet.save(base.with_suffix(".sheet.jpg"), quality=88)
        log(f"[sheet] {base.with_suffix('.sheet.jpg')}")
        return base.with_suffix(".sheet.jpg")

    # ---- frames -> ffmpeg ---------------------------------------------------
    mp4 = base.with_suffix(".mp4")
    vf = f"scale={out_w}:{out_h}:flags=bicubic,format=yuv420p"
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
           "-i", str(wav), "-vf", vf,
           "-c:v", "libx264", "-preset", str(cfg.get("x264_preset", "veryfast")), "-crf", str(cfg.get("crf", 22)),
           "-maxrate", str(cfg.get("maxrate", "4500k")), "-bufsize", str(cfg.get("bufsize", "9000k")),
           "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", str(mp4)]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    workers = int(cfg.get("workers") or 0) or max(1, (os.cpu_count() or 2) - 1)
    t_r = time.time()
    try:
        method = "fork" if "fork" in mp.get_all_start_methods() else None
        if workers > 1 and method:
            with mp.get_context(method).Pool(workers) as pool:
                for i, buf in enumerate(pool.imap(_work, range(n_frames), chunksize=4)):
                    ff.stdin.write(buf)
                    if i % (fps * 10) == 0:
                        log(f"  frame {i}/{n_frames}  ({(i + 1) / max(1e-3, time.time() - t_r):.1f} fps)")
        else:
            for i in range(n_frames):
                ff.stdin.write(_work(i))
    finally:
        ff.stdin.close()
        rc = ff.wait()
    if rc != 0:
        raise RuntimeError("ffmpeg failed")
    write_sidecars(story, segs, credits, base, seed)
    (base.with_suffix(".json")).write_text(json.dumps(dict(
        seed=seed, scenario=story.sc["key"], theme=story.theme_key, title=story.title, entity=story.entity,
        town=story.town, duration=round(total, 2), slips=sorted(story.slips), twists=sorted(story.twists),
        segments=[dict(kind=s.kind, start=round(s.start, 2), dur=round(s.dur, 2)) for s in segs]), indent=2))
    shutil.rmtree(work, ignore_errors=True)
    log(f"OK: wrote {mp4}  ({total:.1f}s video, rendered in {time.time() - t_start:.1f}s)")
    return mp4
