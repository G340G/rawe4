"""Soundtrack: narration (espeak-ng, processed per character), drones that follow
the story's tension, idents, test tones, stingers, and a tape transport wobble.
Everything is synthesised in numpy on one timeline, written once."""
from __future__ import annotations

import shutil
import subprocess
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SR = 32000

VOICE_BANK = {
    "narrator": [("en-us+m3", 160, 28), ("en+m1", 156, 22), ("en-gb-x-rp+m3", 158, 30), ("en+m4", 162, 26),
                 ("en-us+f2", 162, 40), ("en-gb+f4", 158, 36)],
    "operator": [("en-us+m2", 168, 40), ("en+m6", 165, 38)],
    "caller": [("en-us+f3", 178, 58), ("en+f5", 180, 60), ("en-us+m5", 175, 50)],
    "entity": [("en+croak", 92, 8), ("en-us+m7", 90, 4)],
    "aside": [("en-us+whisper", 120, 30), ("en+whisper", 118, 26)],
}


def tts_binary():
    return shutil.which("espeak-ng") or shutil.which("espeak")


def _read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    if nch > 1:
        data = data.reshape(-1, nch).mean(axis=1)
    if sr != SR and len(data):
        x = np.arange(int(len(data) * SR / sr)) * (sr / SR)
        data = np.interp(x, np.arange(len(data)), data).astype(np.float32)
    # trim leading/trailing silence
    nz = np.nonzero(np.abs(data) > 0.01)[0]
    if len(nz):
        data = data[max(0, nz[0] - 200): nz[-1] + 400]
    return data


def _fast_len(n: int) -> int:
    """Smallest 2^a * 3^b * 5^c >= n (FFT of a prime length is very slow)."""
    best = 1 << (n - 1).bit_length()
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            q = p35
            while q < n:
                q *= 2
            best = min(best, q)
            p35 *= 3
        p5 *= 5
    return best


def fft_filter(x: np.ndarray, lo=None, hi=None) -> np.ndarray:
    if len(x) < 16:
        return x
    m = _fast_len(len(x))
    X = np.fft.rfft(x, n=m)
    f = np.fft.rfftfreq(m, 1 / SR)
    g = np.ones_like(f)
    if lo:
        g *= 1 / (1 + (lo / np.maximum(f, 1)) ** 4)
    if hi:
        g *= 1 / (1 + (f / hi) ** 4)
    return np.fft.irfft(X * g, n=m)[: len(x)].astype(np.float32)


def _norm(x, peak=0.9):
    m = np.max(np.abs(x)) if len(x) else 0
    return x * (peak / m) if m > 1e-6 else x


def _echo(x, taps=((0.11, 0.35), (0.23, 0.2), (0.41, 0.12))):
    out = np.zeros(len(x) + int(SR * max(t for t, _ in taps)) + 1, np.float32)
    out[: len(x)] += x
    for t, g in taps:
        k = int(t * SR)
        out[k: k + len(x)] += x * g
    return out


def process_voice(x: np.ndarray, kind: str, rng) -> np.ndarray:
    if not len(x):
        return x
    if kind == "narrator":
        y = fft_filter(x, 120, 5200)
        y = np.tanh(y * 1.6) / np.tanh(1.6)
        y = _echo(y, ((0.045, 0.18), (0.09, 0.08)))
    elif kind in ("caller", "operator"):
        y = fft_filter(x, 380, 3000)
        y = np.tanh(y * (3.0 if kind == "caller" else 2.0))
        y += rng.normal(0, 0.012, len(y)).astype(np.float32)
    elif kind == "entity":
        rate = rng.uniform(0.72, 0.82)                       # pitch + time down
        idx = np.arange(0, len(x) - 1, rate)
        y = np.interp(idx, np.arange(len(x)), x).astype(np.float32)
        t = np.arange(len(y)) / SR
        y = y * (0.65 + 0.35 * np.sin(2 * np.pi * 31 * t))   # ring-mod grit
        rev = y[::-1] * 0.28                                 # backmasked double
        n = max(len(y), len(rev))
        z = np.zeros(n, np.float32)
        z[: len(y)] += y
        z[: len(rev)] += rev
        y = _echo(fft_filter(z, 70, 3800), ((0.19, 0.45), (0.37, 0.3), (0.61, 0.18)))
    elif kind == "aside":
        y = _echo(fft_filter(x, 300, 6000) * 1.4, ((0.03, 0.4), (0.07, 0.3), (0.13, 0.2)))
    else:
        y = x
    return _norm(y.astype(np.float32), 0.85)


def synth_lines(lines, story, rng, workdir: Path, enabled=True, log=print) -> dict:
    """Render all narration lines in parallel. Returns key -> samples."""
    binary = tts_binary() if enabled else None
    picks = {k: v[int(rng.integers(0, len(v)))] for k, v in VOICE_BANK.items()}
    out = {}
    if not binary:
        log("  [tts] espeak-ng not found: captions only, durations estimated")
        for ln in lines:
            out[ln.key] = None
        return out

    def one(ln):
        v, spd, pit = picks.get(ln.voice, picks["narrator"])
        path = workdir / f"tts_{ln.key}.wav"
        cmd = [binary, "-v", v, "-s", str(spd), "-p", str(pit), "-g", "2", "-w", str(path), ln.text]
        p = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if p.returncode != 0 or not path.exists():
            # voice variant missing on this system: plain voice
            cmd = [binary, "-s", str(spd), "-p", str(pit), "-w", str(path), ln.text]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            raw = _read_wav(path)
        except Exception:
            return ln.key, None
        return ln.key, raw

    with ThreadPoolExecutor(max_workers=8) as ex:
        for key, raw in ex.map(one, lines):
            out[key] = raw
    sub = np.random.default_rng(int(rng.integers(0, 2**31)))
    for ln in lines:
        if out.get(ln.key) is not None:
            out[ln.key] = process_voice(out[ln.key], ln.voice, sub)
    return out


def estimate_duration(text: str, voice: str) -> float:
    wps = {"entity": 1.6, "caller": 3.0, "operator": 2.9, "aside": 2.1}.get(voice, 2.75)
    return 0.4 + len(text.split()) / wps


# ---------------------------------------------------------------------------
# synthesis helpers
# ---------------------------------------------------------------------------
def _t(n):
    return np.arange(n, dtype=np.float32) / SR


def bell(freq, dur=1.6, amp=0.3):
    n = int(dur * SR)
    t = _t(n)
    y = np.zeros(n, np.float32)
    for mult, a, dec in ((1.0, 1.0, 1.4), (2.0, 0.45, 2.4), (2.76, 0.3, 3.2), (5.4, 0.12, 6.0)):
        y += a * np.sin(2 * np.pi * freq * mult * t) * np.exp(-t * dec)
    y *= np.minimum(1, t / 0.004)
    return y * amp


def jingle(rng, wrong=False, root=None):
    root = root or float(rng.choice([261.6, 293.7, 329.6, 349.2]))
    steps = [0, 4, 7, 12] if rng.random() < 0.5 else [0, 7, 4, 12]
    if wrong:
        steps = steps[:-1] + [11]                            # the last note was always this. wasn't it?
    out = np.zeros(int(SR * 3.2), np.float32)
    for i, st in enumerate(steps):
        b = bell(root * 2 ** (st / 12), 2.2, 0.22)
        k = int(i * 0.32 * SR)
        out[k: k + len(b)] += b[: len(out) - k]
    return out


def music_box(dur, rng):
    n = int(dur * SR)
    out = np.zeros(n, np.float32)
    root = float(rng.choice([523.3, 587.3, 659.3]))
    scale = [0, 2, 3, 5, 7, 8, 11, 12]
    melody = [int(rng.choice(scale)) for _ in range(8)]
    step = 0.42
    k = 0
    while k * step < dur - 0.5:
        st = melody[k % len(melody)]
        detune = 1 + 0.004 * k * rng.uniform(0.5, 1.5)      # slowly going out of tune
        b = bell(root * 2 ** (st / 12) * detune, 1.4, 0.10)
        i = int(k * step * SR)
        out[i: i + len(b)] += b[: n - i]
        k += 1
    return out


def stinger(rng, dur=1.6):
    n = int(dur * SR)
    t = _t(n)
    burst = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 7) * 0.9
    scr = np.zeros(n, np.float32)
    for _ in range(7):
        f = rng.uniform(900, 3400)
        scr += np.sin(2 * np.pi * f * t + 3 * np.sin(2 * np.pi * rng.uniform(40, 90) * t))
    scr = np.tanh(scr * 0.8) * np.exp(-t * 2.2) * 0.55
    boom = np.sin(2 * np.pi * (55 - 25 * t) * t) * np.exp(-t * 2.5) * 0.9
    y = burst + scr + boom
    y[: int(0.003 * SR)] *= np.linspace(0, 1, int(0.003 * SR))
    return y


def whoosh(dur=0.45, rng=None):
    n = int(dur * SR)
    t = _t(n)
    x = (rng.standard_normal(n) if rng is not None else np.random.standard_normal(n)).astype(np.float32)
    x = fft_filter(x, 800, 6000)
    env = (t / dur) ** 3
    return x * env * 0.35


def thud(rng):
    n = int(0.7 * SR)
    t = _t(n)
    return (np.sin(2 * np.pi * (70 - 30 * t) * t) * np.exp(-t * 6) * 0.6 +
            rng.standard_normal(n).astype(np.float32) * np.exp(-t * 60) * 0.2)


def breathing(dur, rng):
    n = int(dur * SR)
    t = _t(n)
    x = fft_filter(rng.standard_normal(n).astype(np.float32), 400, 1800)
    period = rng.uniform(2.8, 3.6)
    ph = (t % period) / period
    env = np.where(ph < 0.4, np.sin(np.pi * ph / 0.4), 0.7 * np.sin(np.pi * np.clip((ph - 0.45) / 0.5, 0, 1)))
    env = np.clip(env, 0, 1) ** 1.5 * (0.4 + 0.6 * t / max(dur, 1e-3))
    return x / (np.max(np.abs(x)) + 1e-6) * env * 0.09


def static(n, rng, amp=0.3):
    x = rng.standard_normal(n).astype(np.float32)
    return fft_filter(x, 200, 9000) / 3 * amp


# ---------------------------------------------------------------------------
# mix
# ---------------------------------------------------------------------------
def build_soundtrack(story, segs, voices: dict, total: float, flashes_t: list, rng, out_path: Path):
    n = int(total * SR) + SR
    mix = np.zeros(n, np.float32)
    silent_mask = np.ones(n, np.float32)
    t = _t(n)

    def put(sig, at, gain=1.0):
        i = int(at * SR)
        if i >= n or not len(sig):
            return
        j = min(n, i + len(sig))
        mix[i:j] += sig[: j - i] * gain

    # tension envelope -> drone
    centers = [s.start + s.dur / 2 for s in segs]
    tens = [s.tension for s in segs]
    env = np.interp(t, centers, tens).astype(np.float32)
    k = int(SR * 1.5)
    cs = np.concatenate([[0.0], np.cumsum(env, dtype=np.float64)])
    lo = np.clip(np.arange(n) - k // 2, 0, n)
    hi = np.clip(np.arange(n) + k // 2, 0, n)
    env = ((cs[hi] - cs[lo]) / np.maximum(1, hi - lo)).astype(np.float32)
    f0 = float(rng.uniform(38, 56))
    drone = (np.sin(2 * np.pi * f0 * t) + 0.8 * np.sin(2 * np.pi * f0 * 1.059 * t) +
             0.35 * np.sin(2 * np.pi * f0 * 1.414 * t + np.sin(2 * np.pi * 0.07 * t) * 2) +
             0.15 * np.sin(2 * np.pi * f0 * 4.02 * t))
    wind = fft_filter(rng.standard_normal(n).astype(np.float32), 60, 500)
    wind /= np.max(np.abs(wind)) + 1e-6
    lfo = 0.6 + 0.4 * np.sin(2 * np.pi * 0.05 * t)
    bed = (drone * 0.06 + wind * 0.25 * lfo) * (0.08 + 0.92 * env ** 1.6)
    high = np.sin(2 * np.pi * float(rng.uniform(5200, 7400)) * t) * 0.006 * np.clip(env - 0.6, 0, 1) * 2.5
    tape_hiss = fft_filter(rng.standard_normal(n).astype(np.float32), 2500, 12000) * 0.012
    mains = float(rng.choice([50.0, 60.0]))
    hum = (np.sin(2 * np.pi * mains * t) * 0.012 + np.sin(2 * np.pi * mains * 3 * t) * 0.004)
    duck = np.ones(n, np.float32)

    scare_t = None
    for sg in segs:
        a, b = sg.start, sg.start + sg.dur
        ia, ib = int(a * SR), min(n, int(b * SR))
        if sg.kind == "leader":
            for kk in range(3):
                put(np.sin(2 * np.pi * 1000 * _t(int(0.05 * SR))) * 0.25, a + kk * sg.dur / 3)
        elif sg.kind == "bars":
            fq = 1000.0 if not (sg.params.get("final") and "bars_wrong" in story.slips) else 996.0
            tone = np.sin(2 * np.pi * fq * _t(ib - ia)) * 0.16
            if sg.params.get("final"):
                tone *= 1 + 0.3 * np.sin(2 * np.pi * 0.8 * _t(ib - ia))
            put(tone, a)
            duck[ia:ib] = 0.15
        elif sg.kind == "title":
            put(jingle(np.random.default_rng(story.seed)), a + 0.15)
            duck[ia:ib] = 0.4
        elif sg.kind == "end":
            put(jingle(np.random.default_rng(story.seed), wrong="jingle_wrong" in story.slips), a + 0.15)
            duck[ia:ib] = 0.4
        elif sg.kind == "section":
            put(thud(rng), a + 0.05, 0.8)
            put(bell(float(rng.choice([392.0, 440.0, 466.2])), 1.8, 0.10), a + 0.1)
        elif sg.kind == "interrupt":
            put(static(ib - ia, rng, 0.38), a)
            put(fft_filter(np.sin(2 * np.pi * 41 * _t(ib - ia)) * 0.4, None, 200), a)
        elif sg.kind == "standby":
            put(np.sin(2 * np.pi * 440 * _t(ib - ia)) * 0.035, a)
            duck[ia:ib] = 0.3
        elif sg.kind == "intermission":
            put(music_box(sg.dur, rng), a)
            duck[ia:ib] = 0.25
        elif sg.kind == "silent":
            silent_mask[ia:ib] = 0.0
        elif sg.kind == "scare":
            scare_t = a
            put(stinger(rng), a, 1.0)
        elif sg.kind == "lost":
            put(static(ib - ia, rng, 0.42), a)
        elif sg.kind == "coda":
            duck[ia:ib] = 0.7
    # the drop before the scare: everything thins out
    if scare_t is not None:
        i0, i1 = int((scare_t - 1.6) * SR), int(scare_t * SR)
        if i0 > 0:
            duck[i0:i1] *= np.linspace(1, 0.05, i1 - i0)
    for ft in flashes_t:
        put(whoosh(0.4, rng), max(0, ft - 0.38))
        put(stinger(rng, 0.35) * 0.35, ft)

    mix += (bed + high) * duck
    # voices
    gains = {"narrator": 0.85, "operator": 0.7, "caller": 0.78, "entity": 0.95, "aside": 0.8}
    for sg in segs:
        for ln in sg.lines:
            v = voices.get(ln.key)
            if v is not None:
                put(v, ln.start, gains.get(ln.voice, 0.8))
    mix *= silent_mask
    mix += (tape_hiss + hum) * silent_mask
    for sg in segs:
        if sg.kind == "silent":
            put(breathing(sg.dur, rng), sg.start + 0.5)

    # tape transport: wow & flutter, then gentle saturation
    wob = (np.sin(2 * np.pi * 0.55 * t) * 0.0016 + np.sin(2 * np.pi * 6.5 * t) * 0.00018) * SR
    mix = np.interp(np.arange(n) + wob, np.arange(n), mix).astype(np.float32)
    mix = fft_filter(mix, 40, 11000)
    mix = np.tanh(mix * 1.15) / np.tanh(1.15)
    mix = _norm(mix, 0.92)
    pcm = (np.clip(mix, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return out_path
