"""Step: build the stage geometry, pack the lightmap charts and cache everything for the bake / export / preview steps."""
import os, sys, pickle, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
import numpy as np
from common import *
import lmpack, stage_build

LM_SIZE = 2048


def main():
    t = time.time()
    mb, meta, infos = stage_build.build()
    print("built:", mb.stats(), round(time.time() - t, 1), "s")
    lmuv, pinfo = lmpack.pack(mb, LM_SIZE)
    B = dict(mb=mb, meta=meta, lmuv=lmuv, packinfo=pinfo, lm_size=LM_SIZE)
    old = os.path.join(WORK, "stage_build.pkl")
    # keep results of later steps (bake / probes) if they exist
    keep = os.path.join(WORK, "stage_results.json")
    if os.path.exists(keep):
        B.update(load_json(keep))
    with open(old, "wb") as f:
        pickle.dump(B, f)
    print("cached", old, round(time.time() - t, 1), "s")


if __name__ == "__main__":
    main()
