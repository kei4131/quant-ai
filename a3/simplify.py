"""Test every proper subtree against its parent on historical BTC only."""

from pathlib import Path
import pandas as pd
import numpy as np
from program import inputs, vm, arity, vocab, conditions, choices

root = Path("../quant-ai")
d = pd.read_pickle("cache/BTC.pkl")
assert d.t.max() == pd.Timestamp("2025-12-31 23:00")
x = inputs(d)
states, areas = conditions(d)
rows = []
for r in pd.read_csv(root / "a2/results/winners.csv").itertuples():
    mask = (
        d.usable
        & (d.trend < -2)
        & states[choices[0].index(r.state)]
        & areas[choices[1].index(r.area)]
    ).values
    tokens = r.formula.split()
    base = vm(tokens, x) > r.cut
    train = mask & (d.t < "2023").values
    later = mask & ~train
    for i in range(1, len(tokens)):
        end = i
        need = 1
        while need:
            need += int(arity[vocab.index(tokens[end])]) - 1
            end += 1
        child = tokens[i:end]
        z = vm(child, x)
        if not (train & ~base).any() or not (train & base).any():
            continue
        cut = z[train & ~base].max()
        mismatch = (z > cut) != base
        rows.append(
            [
                r.name,
                r.formula,
                " ".join(child),
                len(tokens) - len(child),
                cut,
                mismatch[train].sum(),
                mismatch[later].sum(),
                base[later].sum(),
                r.r12,
            ]
        )
t = pd.DataFrame(
    rows,
    columns="name parent child reduction cut mismatch_21_22 mismatch_23_25 later_signals parent_r12".split(),
).drop_duplicates()
t.to_csv(root / "a3/results/subtrees.csv", index=False)
same = t.query("mismatch_21_22==0 and mismatch_23_25==0 and later_signals>0")
print(len(t), same.name.nunique(), same.sort_values("reduction").tail(2))
