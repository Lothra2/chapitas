"""Musica propia que no va en la rocola: el intro del juego. Se pide igual que las canciones."""

INTRO = dict(
    seg=34, bpm=100, tono="D minor", instrumental=True,
    pide="cinematic instrumental opening theme for a Venezuelan street game, starts almost silent with a lone cuatro "
         "tremolo and a slow deep heartbeat drum, Afro-Venezuelan coastal drums enter and build, hand drums, curbata sticks and "
         "low toms rolling, big brass section swells, rising tension, full stop, then an explosive 2004 reggaeton "
         "dembow drop with a triumphant brass hook, deep sub bass, stadium claps and street crowd shouts, epic, "
         "powerful, no singer, professional studio mix, wide stereo",
    letra="""[Intro - lone cuatro tremolo, heartbeat]

[Build-up - coastal drums enter]

[Build-up - brass rises, drum roll]

[Break - silence]

[Drop - dembow and brass hook]

[Drop - full band, crowd shouts]

[Outro - one big final hit]""")

INTRO_B = dict(
    INTRO, bpm=96, tono="A minor",
    pide="epic movie trailer instrumental with Afro-Caribbean drums, quiet suspense opening with low drone, ticking sticks "
         "and distant street, thunderous coastal hand drums and chant-like brass building bar by bar, riser, sudden silence, "
         "then a massive old school reggaeton dembow drop with horns, sub bass and festival crowd, heroic, sunny and "
         "dangerous, no singer, professional studio mix, wide stereo")

TEMAS = {"intro_a": INTRO, "intro_b": INTRO_B}
