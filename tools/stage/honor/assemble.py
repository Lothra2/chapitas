"""Step: build the geometry of the court, pack the lightmap charts and cache everything for the bake / export / preview steps."""
import cfg
from cfg import *
import os, sys, pickle, time
import numpy as np
import lmpack
import build as BD

LM_SIZE = 2048


def main():
    t = time.time()
    mb, meta = BD.build()
    st = mb.stats()
    print("built:", st, round(time.time() - t, 1), "s")
    lmuv, pinfo = lmpack.pack(mb, LM_SIZE)
    B = dict(mb=mb, meta=meta, lmuv=lmuv, packinfo=pinfo, lm_size=LM_SIZE)
    keep = os.path.join(WORK, "stage_results.json")
    if os.path.exists(keep):
        B.update(load_json(keep))
    with open(os.path.join(WORK, "stage_build.pkl"), "wb") as f:
        pickle.dump(B, f)
    import collections
    c = collections.Counter(); dc = collections.Counter()
    for (node, mat, lm), g in mb.groups.items():
        c[node] += sum(len(x) for x in g.T); dc[node] += 1
    print("tris by node:", dict(c))
    print("draws by node:", dict(dc), "total", len(mb.groups))
    print("cached", round(time.time() - t, 1), "s")


if __name__ == "__main__":
    main()
