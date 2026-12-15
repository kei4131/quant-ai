"""Second experiment: keep a known divergence context. Generate execution and a veto filter."""

import os, sys
import search as s, program as p
from pathlib import Path
import numpy as np
import pandas as pd


def setup():
    s.out = Path("../quant-ai/a2/results/anchor")
    s.out.mkdir(exist_ok=True)
    p.choices[0][:] = ["down", "crash", "cool", "flush"]
    p.choices[1][:] = ["any", "zone", "closeLow"]
    p.choices[6][:] = [0.1, 0.25, 0.4]


class Anchor(p.Screen):
    def __init__(self):
        super().__init__()
        for i in range(len(self.periods)):
            js = self.periods[i]
            self.periods[i] = js[self.x["lag24"][js] > 1.5]


if __name__ == "__main__":
    setup()
    sc = Anchor()
    for seed in range(4132, 4140):
        for method in sys.argv[1:]:
            s.run(sc, method, seed, "strategy", 2048)
