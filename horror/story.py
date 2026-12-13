"""Story engine: turns a seed into a broadcast — characters, data, Mandela slips,
an avant-garde twist, and the ordered list of segments (the PSA's structure).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from .scenarios import (SCENARIOS, FIRST_NAMES, LAST_NAMES, TOWN_A, TOWN_B, COUNTIES, AGENCIES,
                        LANDMARKS, MONTHS, CLOTHING)
from .themes import THEMES

MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
               "October", "November", "December"]
LENGTHS = {"short": (1, 1), "medium": (2, 3), "long": (4, 5)}   # number of middle sections (lo, hi)
NUM_WORDS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten"]


@dataclass
class Line:
    text: str
    voice: str = "narrator"         # narrator | caller | operator | entity | aside
    caption: str | None = None      # on-screen caption; may disagree with the audio
    start: float = 0.0              # absolute seconds (filled by layout)
    dur: float = 0.0
    key: str = ""                   # tts cache key


@dataclass
class Segment:
    kind: str
    min_dur: float = 3.0
    lines: list[Line] = field(default_factory=list)
    params: dict = field(default_factory=dict)
    tension: float = 0.3
    captions: bool = False
    lead: float = 0.6
    gap: float = 0.32
    tail: float = 0.7
    start: float = 0.0
    dur: float = 0.0


@dataclass
class Story:
    seed: int
    sc: dict
    theme_key: str
    theme: dict
    town: str
    county: str
    agency: str
    station: str
    station_alt: str
    film_no: int
    film_no_alt: int
    title: str
    year: int
    air_date: str
    entity: str
    entity_alt: str
    landmark: str
    radius: float
    missing: list
    stats: dict
    slips: set
    twists: set
    section_mode: str
    rules: list
    rules_flipped: list
    segments: list = field(default_factory=list)


def _ordinal(n):
    suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


def _pick(rng, seq):
    return seq[int(rng.integers(0, len(seq)))]


def _station(rng):
    letters = "ABCDEFGHJKLMNPRSTVWXY"
    call = rng.choice(["W", "K"]) + "".join(rng.choice(list(letters), 3))
    a = list(call)
    i = int(rng.integers(1, 3))
    a[i], a[i + 1] = a[i + 1], a[i]  # remembered with two letters swapped
    alt = "".join(a)
    if alt == call:
        alt = call[:-1] + ("B" if call[-1] != "B" else "D")
    return call, alt


def build_story(rng: np.random.Generator, cfg: dict) -> Story:
    pz = cfg.get("personalization") or {}
    want = (cfg.get("scenario") or "random").lower()
    pool = [s for s in SCENARIOS if s["key"] == want] or SCENARIOS
    sc = copy.deepcopy(_pick(rng, pool))

    tkey = (cfg.get("theme") or "random").lower()
    if tkey not in THEMES:
        tkey = _pick(rng, sorted(THEMES))
    theme = THEMES[tkey]

    town = pz.get("town") or (_pick(rng, TOWN_A) + _pick(rng, TOWN_B))
    county = _pick(rng, COUNTIES) + " County"
    agency = pz.get("agency") or _pick(rng, AGENCIES)
    station, station_alt = _station(rng)
    year = int(rng.integers(1978, 1995))
    month = int(rng.integers(0, 12))
    day = int(rng.integers(1, 29))
    air_date = f"{day:02d} {MONTHS[month]} {year}"
    film_no = int(rng.integers(11, 49))
    film_no_alt = int(str(film_no)[::-1]) if film_no % 11 else film_no + 1
    entity, entity_alt = sc["entity"]
    if pz.get("entity_name"):
        entity = entity_alt = pz["entity_name"].upper()
    title = _pick(rng, sc["titles"])
    landmark = _pick(rng, LANDMARKS)

    # missing persons
    missing = []
    used = set()
    for _ in range(3):
        while True:
            n = f"{_pick(rng, FIRST_NAMES)} {_pick(rng, LAST_NAMES)}"
            if n not in used:
                used.add(n)
                break
        m = int(rng.integers(0, 12))
        missing.append(dict(
            name=n.upper(), spoken=n, age=int(rng.integers(9, 71)),
            date=f"{int(rng.integers(1, 29)):02d} {MONTHS[m]} {year}",
            spoken_date=f"the {_ordinal(int(rng.integers(1, 29)))} of {MONTH_NAMES[m]}",
            clothing=_pick(rng, CLOTHING), place=landmark.replace("the ", "").upper(),
        ))
    if pz.get("missing_name"):
        missing[0]["name"] = pz["missing_name"].upper()
        missing[0]["spoken"] = pz["missing_name"].title()

    # data the graphs show
    n_months = 12
    base = rng.uniform(2, 6)
    growth = rng.uniform(1.22, 1.42)
    sight = [max(0, int(base * growth ** i + rng.normal(0, 1.5))) for i in range(n_months)]
    sight[-1] = int(sight[-2] * rng.uniform(1.8, 2.6)) + 5
    pop0 = int(rng.integers(3000, 9000))
    resid = []
    p = pop0
    drop_at = int(rng.integers(6, 10))
    for i in range(n_months):
        p -= int(rng.integers(0, 8))
        if i == drop_at:
            p -= int(pop0 * rng.uniform(0.06, 0.14))
        resid.append(p)
    hours = []
    ph = sc["peak_hour"]
    for hr in range(24):
        d = min(abs(hr - ph), 24 - abs(hr - ph))
        hours.append(max(0.0, 40 * np.exp(-(d ** 2) / 4.5) + rng.uniform(0, 4)))
    start_month = MONTHS[(month - n_months + 1) % 12]
    stats = dict(sightings=sight, residents=resid, hours=hours, total=int(sum(sight)),
                 months=[MONTHS[(month - n_months + 1 + i) % 12] for i in range(n_months)],
                 start_month=start_month, outcomes=[o for o in sc["outcomes"] if o[1] > 0],
                 drop_at=drop_at, pop0=pop0)

    # Mandela slips: always some, never all
    optional = ["entity_spelling", "station_call", "film_no", "logo_shape", "bars_wrong", "jingle_wrong",
                "rule_count", "caption_mismatch", "always", "section_numbering"]
    k = int(rng.integers(4, 8))
    slips = set(rng.choice(optional, size=k, replace=False).tolist()) | {"rule_flip"}

    twists_pool = ["intermission_doors", "narrator_aside", "silent_section", "viewer_missing"]
    twists = set(rng.choice(twists_pool, size=int(rng.integers(1, 3)), replace=False).tolist())
    if rng.random() < 0.6:
        twists.add("viewer_missing")

    section_mode = _pick(rng, ["skip", "repeat", "zero"]) if "section_numbering" in slips else "normal"

    rules = list(pz.get("entity_rules") or sc["rules"])
    flipped = list(rules)
    fi, ftxt = sc["rule_flip"]
    if fi < len(flipped) and not pz.get("entity_rules"):
        flipped[fi] = ftxt

    st = Story(seed=0, sc=sc, theme_key=tkey, theme=theme, town=town, county=county, agency=agency,
               station=station, station_alt=station_alt, film_no=film_no, film_no_alt=film_no_alt,
               title=title, year=year, air_date=air_date, entity=entity, entity_alt=entity_alt,
               landmark=landmark, radius=round(float(rng.uniform(1.5, 6.5)), 1), missing=missing,
               stats=stats, slips=slips, twists=twists, section_mode=section_mode, rules=rules,
               rules_flipped=flipped)
    st.segments = build_segments(st, rng, cfg)
    return st


# ---------------------------------------------------------------------------
# structure
# ---------------------------------------------------------------------------
def _ent(st: Story, alt=False):
    return st.entity_alt if (alt and "entity_spelling" in st.slips) else st.entity


def _say_entity(st):
    return st.entity.title().replace("The ", "the ")


def _spoken_trait(tr):
    k, v = tr
    v = v.split("(")[0].strip().lower().replace("\u00b0c", " degrees").replace(" m ", " metres ")
    if v.endswith(" m"):
        v = v[:-2] + " metres"
    return f"{k.title()}: {v}."


def build_segments(st: Story, rng, cfg) -> list[Segment]:
    sc = st.sc
    E = _say_entity(st)
    segs: list[Segment] = []
    S = lambda *a, **k: segs.append(Segment(*a, **k))  # noqa: E731
    extra_lines = list((cfg.get("personalization") or {}).get("tts_lines") or [])

    # ---- cold open -----------------------------------------------------
    short = str(cfg.get("length", "medium")) == "short"
    if rng.random() < 0.75 and not short:
        S("leader", 3.2, tension=0.05)
    S("bars", float(rng.uniform(3.0, 4.2)), tension=0.05, params=dict(final=False))
    S("black", 0.5, tension=0.05)
    S("title", 5.5, lead=1.4, tension=0.15, lines=[
        Line(f"A public information film from the {st.agency.title()}."),
        Line(f"{st.title.capitalize()}."),
    ])
    intro = [
        Line(f"This film has been prepared for the residents of {st.town}, and the surrounding area of {st.county}.",
             caption=f"FOR THE RESIDENTS OF {st.town.upper()}"),
        Line("Please watch it in its entirety. Do not leave the room while it is playing.",
             caption="DO NOT LEAVE THE ROOM WHILE IT IS PLAYING"),
    ]
    if rng.random() < 0.6 and not short:
        intro.append(Line("If someone in your household is not watching, please fetch them now.",
                          caption="FETCH THEM NOW"))
    S("photo_text", 6, lines=intro, tension=0.2, captions=True,
      params=dict(img="scene", lurker=0.0, style="intro"))

    # ---- body sections -------------------------------------------------

    def identify():
        out = [Segment("photo_text", 6, captions=True, tension=0.35,
                       lines=[Line(s) for s in sc["description"]],
                       params=dict(img="scene", lurker=0.25, style="identify"))]
        if short:
            return "IDENTIFICATION", out
        out += [Segment("traits", 6, tension=0.4, lines=[
                   Line(f"{E[0].upper() + E[1:]} can be identified by the following characteristics."),
                   Line(_spoken_trait(sc["traits"][int(rng.integers(0, 2))])),
               ], params=dict(img="scene"))]
        return "IDENTIFICATION", out

    def signs():
        return "WARNING SIGNS", [Segment("signs", 6, tension=0.45, lines=[
            Line("Warning signs include the following."), *[Line(s) for s in sc["signs"]]],
            params=dict(img="scene"))]

    def data():
        s = st.stats
        out = [Segment("chart_line", 7, tension=0.45, captions=True, lines=[
            Line(f"Since {MONTH_NAMES[MONTHS.index(s['start_month'])]}, the {st.agency.title()} has received {s['total']} reports concerning {E}."),
            Line("The number of reports is increasing.", caption="THE NUMBER OF REPORTS IS INCREASING"),
        ])]
        extra = []
        extra.append(Segment("chart_pop", 6.5, tension=0.55, captions=True, lines=[
            Line(f"The population of {st.town} has been adjusted to reflect this.",
                 caption="POPULATION ADJUSTED"),
            Line("Please do not attempt to contact residents who are no longer counted."),
        ]))
        ph = sc["peak_hour"]
        h12 = ph % 12 or 12
        hour_word = ("midnight" if ph == 0 else
                     f"{NUM_WORDS[h12].lower() if h12 <= 10 else h12} in the {'morning' if ph < 12 else 'evening'}")
        extra.append(Segment("chart_bar", 6.5, tension=0.5, captions=True, lines=[
            Line(f"Most encounters take place at around {hour_word}."),
            Line("Some take place now.", caption="SOME TAKE PLACE NOW"),
        ]))
        if s["outcomes"]:
            o = s["outcomes"]
            extra.append(Segment("chart_pie", 6.5, tension=0.55, captions=True, lines=[
                Line(f"Of those who encounter {E}, {o[0][1]} percent are recorded as {o[0][0].lower()}."),
                Line(f"{o[-1][1]} percent are recorded as {o[-1][0].lower().replace('.', ',')}."),
            ]))
        rng.shuffle(extra)
        out += extra[: 2 if (cfg.get("length") == "long" or rng.random() < 0.25) else 1]
        return "REPORTED INCIDENTS", out

    def missing():
        ms = st.missing
        out = [Segment("clipping", 5.5, tension=0.5, captions=True, lines=[
            Line("The following residents have not been located."),
        ], params=dict(person=0))]
        for i in range(2):
            m = ms[i]
            out.append(Segment("missing", 5, tension=0.55 + 0.05 * i, captions=True, lines=[
                Line(f"{m['spoken']}, aged {m['age']}. Last seen {m['spoken_date']}, near {st.landmark}."),
            ] + ([Line("If you see this person, do not approach. They may not recognise you.",
                       caption="THEY MAY NOT RECOGNISE YOU")] if i == 0 else []),
                params=dict(person=i, you=False)))
        if "viewer_missing" in st.twists:
            out.append(Segment("missing", 6, tension=0.75, captions=True, lines=[
                Line("The last person on this list has not yet been reported missing."),
                Line("Last seen: now. Watching this film.", caption="LAST SEEN: NOW"),
            ], params=dict(person=2, you=True)))
        return "MISSING PERSONS", out

    def testimony():
        lines = [Line(f"The following call was received on the night of {st.missing[1]['spoken_date']}.")]
        for who, txt in sc["transcript"]:
            v = {"OPERATOR": "operator", "CALLER": "caller", "UNKNOWN": "entity"}.get(who, "caller")
            lines.append(Line(txt, voice=v))
        return "RECORDED CALL", [Segment("transcript", 8, tension=0.7, gap=0.55, lines=lines)]

    def area():
        lines = [Line(f"The affected area currently extends {st.radius} miles from {st.landmark}.",
                      caption=f"AFFECTED AREA: {st.radius} MI")]
        if "always" in st.slips:
            lines.append(Line("It has always extended this far.", caption="IT HAS ALWAYS EXTENDED THIS FAR"))
        lines.append(Line("Your home is within the affected area.", caption="YOUR HOME IS WITHIN THE AFFECTED AREA"))
        return "AFFECTED AREA", [Segment("map", 7, tension=0.6, captions=True, lines=lines)]

    middle = [data, missing, testimony, area, signs]
    rng.shuffle(middle)
    lo, hi = LENGTHS.get(str(cfg.get("length", "medium")), LENGTHS["medium"])
    chosen = [identify] + middle[: int(rng.integers(lo, hi + 1))]
    # keep the call recording late: it is the emotional peak
    if testimony in chosen:
        chosen.remove(testimony)
        chosen.insert(len(chosen) - int(rng.integers(0, 2)), testimony)

    def rules_block():
        lines = [Line(f"If you encounter {E}, follow these instructions exactly.")]
        if short:
            fi = st.sc["rule_flip"][0]
            keep = sorted({fi} | set(range(len(st.rules))[:2]))[:3]
            st.rules = [st.rules[i] for i in keep]
            st.rules_flipped = [st.rules_flipped[i] for i in keep]
            st.sc["rule_flip"] = (keep.index(fi), st.sc["rule_flip"][1])
        for i, r in enumerate(st.rules):
            lines.append(Line(f"{NUM_WORDS[i + 1]}. {r}"))
        return "WHAT YOU MUST DO", [Segment("rules", 8, tension=0.6, lines=lines,
                                            params=dict(rules=st.rules, alt_title=False))]

    sections = [f() for f in chosen] + [rules_block()]

    # section numbering, with the chosen Mandela slip
    numbers = list(range(1, len(sections) + 1))
    withdrawn = None
    if st.section_mode == "skip":
        k = int(rng.integers(1, len(numbers) - 1))
        withdrawn = numbers[k]
        numbers = numbers[:k] + [n + 1 for n in numbers[k:]]
    elif st.section_mode == "repeat":
        k = int(rng.integers(2, len(numbers)))
        numbers = numbers[:k] + [numbers[k - 1]] + [n for n in numbers[k:-1]]
    elif st.section_mode == "zero":
        numbers = [n - 1 for n in numbers]
    st.stats["withdrawn"] = withdrawn

    interrupt_after = int(rng.integers(1, max(2, len(sections) - 1)))
    intermission_after = None
    if "intermission_doors" in st.twists:
        intermission_after = int(rng.integers(0, len(sections) - 1))
        if intermission_after == interrupt_after:
            intermission_after = max(0, intermission_after - 1)
    silent_idx = int(rng.integers(1, len(sections))) if "silent_section" in st.twists else None
    aside_idx = int(rng.integers(1, len(sections))) if "narrator_aside" in st.twists else None

    for si, (name, body) in enumerate(sections):
        n = numbers[si]
        hdr_lines = [Line(f"Section {NUM_WORDS[n] if n <= 10 else n}. {name.capitalize()}.")]
        if withdrawn is not None and n == withdrawn + 1 and si > 0:
            hdr_lines.append(Line(f"Section {NUM_WORDS[withdrawn]} has been withdrawn.",
                                  caption=f"SECTION {withdrawn} HAS BEEN WITHDRAWN"))
        S("section", 3.2, lead=0.9, tension=0.3 + 0.05 * si, lines=hdr_lines, captions=withdrawn is not None,
          params=dict(number=n, name=name, alt=(name == "WHAT YOU MUST DO")))
        if si == silent_idx:
            S("silent", 7.5, tension=0.8, params=dict())
        for seg in body:
            segs.append(seg)
        if si == aside_idx:
            segs[-1].lines.append(Line("I'm sorry. I'm not supposed to read the next part. Please keep watching.",
                                       voice="aside", caption="(UNSCRIPTED)"))
        if si == interrupt_after:
            S("interrupt", float(rng.uniform(4.5, 6.0)), tension=0.95, lead=0.8,
              lines=[Line(" ".join(sc["litany"]).lower(), voice="entity")], params=dict())
            S("standby", 3.0, tension=0.4, captions=True, lead=0.5, lines=[
                Line(_pick(rng, ["We apologise for the interruption.",
                                 "We apologise for the interruption. There was no interruption.",
                                 "Please disregard the previous image. You did not see it."]))])
        if si == intermission_after:
            S("intermission", 9, tension=0.25, lead=1.0, gap=0.8, captions=True, lines=[
                Line("We will now pause briefly."),
                Line("While you wait, please count the doors in the room you are in.",
                     caption="COUNT THE DOORS IN THE ROOM YOU ARE IN"),
                Line("Remember the number.", caption="REMEMBER THE NUMBER"),
            ], params=dict())

    # ---- ending ---------------------------------------------------------
    recap = [Line("To summarise.")]
    if "rule_count" in st.slips:
        recap.append(Line(f"As you will remember, there have always been {NUM_WORDS[len(st.rules) - 1].lower()} instructions.",
                          caption=f"THERE HAVE ALWAYS BEEN {len(st.rules) - 1} INSTRUCTIONS"))
    fi = st.sc["rule_flip"][0]
    flipped_line = Line(st.rules_flipped[fi])
    if "caption_mismatch" in st.slips:
        flipped_line.caption = st.rules[fi].upper()       # the screen says one thing...
    else:
        flipped_line.caption = st.rules_flipped[fi].upper()
    recap.append(flipped_line)
    S("recap", 6, tension=0.55, captions=True, lines=recap, params=dict(rules=st.rules_flipped))

    for ln in extra_lines[:3]:
        segs[-1].lines.append(Line(ln))

    S("outro", 5.0, tension=0.2, lead=0.8, lines=[
        Line("This concludes the film. Thank you for your attention."),
        Line("You may now look away."),
    ], tail=float(rng.uniform(0.6, 1.4)))
    S("scare", float(rng.uniform(0.7, 0.95)), tension=1.0, lead=0.0, tail=0.0)
    S("lost", float(rng.uniform(1.2, 1.8)), tension=0.8)
    S("end", 6.0, tension=0.35, lead=1.0, lines=[
        Line(f"This has been a public information film from the {st.agency.title()}, for the people of {st.town}."),
        Line("Goodnight."),
    ])
    S("bars", 3.2, tension=0.3, params=dict(final=True))
    coda = list(sc["coda"])
    if "intermission_doors" in st.twists:
        coda = ["HOW MANY DOORS DID YOU COUNT?", "THERE IS ONE MORE NOW."] + coda[-1:]
    if withdrawn is not None:
        coda.append(f"SECTION {withdrawn} WAS NEVER BROADCAST.")
    S("coda", 3.0 + 1.6 * len(coda), tension=0.7, params=dict(text=coda))
    return segs
