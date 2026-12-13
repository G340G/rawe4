#!/usr/bin/env python3
"""Analogue-horror public information film generator.

    python arg_video.py                       # random scenario, theme, seed
    python arg_video.py --seed 1234           # reproducible
    python arg_video.py --scenario choir --theme amber
    python arg_video.py --preview             # half-resolution, fast
    python arg_video.py --sheet               # contact sheet of every segment (no video)
    python arg_video.py --batch 3             # three different films
"""
import argparse
import json
import sys
from pathlib import Path

from horror.render import run
from horror.scenarios import SCENARIOS
from horror.themes import THEMES

ROOT = Path(__file__).resolve().parent


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config.json"))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--scenario", choices=["random"] + [s["key"] for s in SCENARIOS])
    ap.add_argument("--theme", choices=["random"] + sorted(THEMES))
    ap.add_argument("--out", default=str(ROOT / "output"))
    ap.add_argument("--offline", action="store_true", help="no network: procedural images, no weather")
    ap.add_argument("--no-tts", action="store_true")
    ap.add_argument("--preview", action="store_true", help="render at half resolution, faster encode")
    ap.add_argument("--sheet", action="store_true", help="write a contact sheet instead of a video")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--length", choices=["short", "medium", "long"])
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--list", action="store_true", help="list scenarios and themes")
    a = ap.parse_args(argv)

    if a.list:
        for s in SCENARIOS:
            print(f"{s['key']:18s} {s['entity'][0]}")
        print("themes:", ", ".join(sorted(THEMES)))
        return 0

    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    if a.scenario:
        cfg["scenario"] = a.scenario
    if a.theme:
        cfg["theme"] = a.theme
    if a.length:
        cfg["length"] = a.length
    if a.offline:
        cfg["fetch_images"] = False
    if a.no_tts:
        cfg["tts_enabled"] = False
    if a.workers:
        cfg["workers"] = a.workers
    if a.preview:
        cfg["render_scale"] = 0.5
        cfg["width"], cfg["height"] = 640, 480
        cfg["x264_preset"] = "ultrafast"
    for i in range(max(1, a.batch)):
        seed = a.seed + i if a.seed is not None else None
        run(cfg, ROOT, Path(a.out), seed=seed, contact_sheet=a.sheet)
    return 0


if __name__ == "__main__":
    sys.exit(main())
