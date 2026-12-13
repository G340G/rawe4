"""Visual themes for the PSA template (card colours, fonts, photo grade)."""

THEMES = {
    # 1980s government information film: royal blue cards, gold accent
    "civil": dict(bg=(14, 32, 86), panel=(8, 20, 58), fg=(236, 240, 255), accent=(255, 206, 64),
                  danger=(232, 44, 40), dim=(130, 150, 205), body="sans", head="sansbold", mono="mono",
                  shadow=(6, 10, 26), highlight=(255, 244, 226), sat=0.35, bars_style="smpte"),
    # teletext / terminal amber monochrome
    "amber": dict(bg=(10, 6, 1), panel=(22, 13, 2), fg=(255, 176, 40), accent=(255, 222, 130),
                  danger=(255, 84, 30), dim=(150, 96, 26), body="mono", head="monobold", mono="mono",
                  shadow=(12, 6, 0), highlight=(255, 214, 150), sat=0.0, bars_style="ebu"),
    # 1970s instructional film: cream paper, serif, oxblood
    "institutional": dict(bg=(222, 210, 182), panel=(238, 229, 206), fg=(32, 27, 22), accent=(140, 30, 22),
                          danger=(150, 18, 10), dim=(112, 100, 84), body="serif", head="serifbold", mono="mono",
                          shadow=(24, 18, 12), highlight=(244, 230, 198), sat=0.15, bars_style="smpte"),
    # emergency alert: black, white, red
    "emergency": dict(bg=(0, 0, 0), panel=(14, 14, 16), fg=(246, 246, 246), accent=(255, 58, 40),
                      danger=(255, 30, 30), dim=(150, 150, 150), body="sansbold", head="condensed", mono="monobold",
                      shadow=(4, 4, 8), highlight=(236, 240, 246), sat=0.0, bars_style="smpte"),
    # cold public-access teal (closest to the original generator's look)
    "teal": dict(bg=(3, 18, 20), panel=(0, 9, 11), fg=(190, 255, 240), accent=(120, 255, 220),
                 danger=(255, 90, 140), dim=(88, 150, 140), body="mono", head="monobold", mono="mono",
                 shadow=(0, 10, 12), highlight=(204, 255, 240), sat=0.25, bars_style="ebu"),
    # faded green civil-defence film
    "civildefence": dict(bg=(20, 34, 24), panel=(10, 20, 14), fg=(224, 232, 206), accent=(214, 190, 90),
                         danger=(200, 50, 36), dim=(120, 140, 110), body="sans", head="sansbold", mono="mono",
                         shadow=(8, 14, 8), highlight=(236, 238, 214), sat=0.25, bars_style="smpte"),
}
