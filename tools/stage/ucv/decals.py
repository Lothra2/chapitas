"""Step: the street decal atlas of the UCV stage (oil, water, patches, manhole, cracks).

The painter is the generic one of tools/stage/signs.py; run from here it writes into this stage's work folder
(work/decals.json and work/tex/decals_*.webp), which detail.py places on the road, the court and the sidewalks.
"""
import cfg
import signs

if __name__ == "__main__":
    signs.make_decals()
