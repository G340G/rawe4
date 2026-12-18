# Analogue Horror PSA Generator

Every run generates a different **public information film**: an official, calm,
slightly wrong broadcast about something in your town. Each one has a story with
set-ups and pay-offs, real photographs pushed through analogue treatments, animated
graphs, a recorded emergency call, a few subliminal frames and one proper jumpscare.
It all comes out as a VHS off-air recording.

## The film's structure

```
COLD OPEN    leader countdown -> colour bars + 1 kHz tone + tape slate
START SCREEN civic emblem draws itself, agency, "PUBLIC INFORMATION FILM No. 29", title, chime
INTRO        real photo + narration ("Do not leave the room while it is playing.")
SECTION 1    IDENTIFICATION     photo with the entity "ENHANCED", identifying-characteristics table
SECTION n    (shuffled, 1-5 depending on --length)
             REPORTED INCIDENTS  line graph of reports (projection off the chart), population
                                 "adjusted", encounters by hour (+ a bar called NOW), outcome pie
             MISSING PERSONS     newspaper clipping (halftone), posters; the last one is you
             RECORDED CALL       typed transcript in sync with operator / caller / ??? voices
             AFFECTED AREA       map, incident dots, rings growing... "YOUR HOME"
             WARNING SIGNS
  ...        INTERRUPTION        static, the litany word by word, the figure up close
             PLEASE STAND BY     "We apologise for the interruption. There was no interruption."
  ...        INTERMISSION / SILENT SECTION  (avant-garde twists, see below)
SECTION N    WHAT YOU MUST DO   numbered rules
RECAP        "To summarise." (one rule has quietly inverted)
OUTRO        "Thank you for your attention. You may now look away."  -> JUMPSCARE
ENDING       NO SIGNAL -> END OF BROADCAST card -> colour bars -> coda in the dark
```

### Stories
Seven scenarios (`python arg_video.py --list`): *The Long Neighbour*, *The Quiet Hour*,
*The Lamplighters*, *The Familiar*, *The Choir*, *The Second Broadcast*, *The Winter Guest*.
Each one supplies the entity, its traits, warning signs, rules, a call transcript, outcome
statistics, image-search themes, how the entity shows up (tall figure / face / lights /
crowd) and a coda. Town, county, agency, station callsign, year, missing people, data,
section order, theme and narrator voice are drawn from the seed, so two films are never
the same.

### Mandela effect (4-8 per film, always subtle)
The entity is spelled differently later (*NEIGHBOUR / NEIGHBOR*), the station callsign
changes after the interruption, the film number on the end card is reversed, the emblem's
triangle points the other way, the magenta colour bar isn't magenta, the closing chime's
last note is wrong, the narrator miscounts the rules, a caption disagrees with the voice,
"It has always extended this far", sections are skipped, repeated or numbered from zero,
and one rule inverts in the recap.

### Avant-garde twists (1-3 per film)
* **Intermission**: count the doors in your room. The coda tells you there's one more now.
* **Silent section**: no sound, no hiss. "If you can hear something, it is in the room with you." (faint breathing)
* **Narrator aside**: an unscripted, whispered apology.
* **The last missing person** is you. Last seen: now, watching this film.
* The coda fades out over a black screen... with something reflected in it.

### Look
6 themes (`civil`, `amber`, `institutional`, `emergency`, `teal`, `civildefence`). Scene
photographs still come from Wikimedia Commons under free licences, but every online render
now reserves searches for archival public-information material: civil-defence newsletters,
shelters, warning equipment, call boxes and early television hardware. Those photographs are
treated with mono / duotone / night / faded / xerox / infrared / halftone / archive-print looks
and Ken Burns moves. The `archive` treatment adds coarse halftone, warm paper and imperfect
two-colour registration. Per-film `.credits.txt` files retain the Commons title, author,
licence and source page. The tape chain is vectorised numpy: bandwidth smear, chroma bleed, scanlines,
vignette, rolling hum bar, streaky luma grain, chroma noise, head-switching noise,
dropouts, tracking tears, skew, vertical roll, colour-killer and block glitches, with a
crisp VCR OSD over the top. The entity's silhouette hides in photos and gets closer and
bolder as the film goes on.

### Sound
espeak-ng narration with per-character processing (broadcast narrator, telephone caller
and operator, pitched-down ring-modulated backmasked entity, whispered aside). Underneath:
a dissonant drone that follows the story's tension curve, wind, mains hum, tape hiss, the
1 kHz bars tone, a bell ident, a detuning music box, section thuds, whooshes into the
subliminal flashes, and a near-silent drop before the stinger. Wow and flutter go over the
whole mix.

### Speed
* Speech synthesis and image download run concurrently, and all narration lines are synthesised in parallel.
* Frames render at 640x480 in a process pool with heavy layers precomputed, and are piped
  raw into a single ffmpeg (no intermediate JPEGs). ffmpeg upscales to 960x720 and muxes the audio in the same pass.
* About 2-3x real time on a 4-core machine (a 3.5-minute film takes about 80 s).

## Usage

```bash
sudo apt-get install ffmpeg espeak-ng fonts-dejavu-core
pip install -r requirements.txt

python arg_video.py                                  # random everything
python arg_video.py --scenario choir --theme amber --length long
python arg_video.py --seed 1234                      # reproducible
python arg_video.py --preview                        # 640x480, fastest
python arg_video.py --sheet                          # contact sheet of every segment, no video
python arg_video.py --offline                        # procedural images, no network
python arg_video.py --batch 5                        # five different films
```

Outputs in `output/`: the `.mp4`, an `.srt` of the narration, a `.script.txt` (the
narration and the structure, plus which slips and twists were used), a `.json` summary
and `.credits.txt` for the Commons photos.

### Your own material
* Put photos in `images/` and they're used before anything downloaded.
* `user_image.webp` becomes the first missing person's photo (and lends its skin grain to the entity).
* Put distorted derivatives of your own drawing in `anomalies/`. They are kept out of the
  normal photo pool and may appear as a single-frame splice during the interruption (34% chance
  per film). The included variants are a persistence error, a wrongly assembled frame and a
  duplicate image bleeding through the television.
* `user_bg.png` is used as a scene.
* In `config.json` → `personalization`: `town`, `agency`, `entity_name`, `missing_name`,
  `entity_rules` and extra `tts_lines` for the recap.
* `config.json` → `fx` sets noise, scanlines, chroma, vignette and glitch amount.

## Code map

| module | role |
| --- | --- |
| `horror/scenarios.py` | the story material |
| `horror/story.py` | seed → characters, data, slips, twists, ordered segments |
| `horror/sources.py` | Wikimedia Commons (free licences only), local images, procedural fallbacks |
| `horror/fx.py` | photo treatments, Ken Burns, tape chain, VCR OSD |
| `horror/entity.py` | procedural face, silhouettes, lights, compositing |
| `horror/graphics.py` | emblem, bars, cards, charts, map, posters, clipping, captions |
| `horror/scenes.py` | one renderer per segment type |
| `horror/audio.py` | TTS + processing, synthesis, mix |
| `horror/render.py` | orchestration, layout, glitch/flash planning, parallel render → ffmpeg |
