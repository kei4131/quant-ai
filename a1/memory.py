import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score


def memory(d):
    features = "body wick m6 m24 trend vol risk span pos fast1 slow1 node1".split()
    fit = d.usable & d.zone & (d.t.shift(-27) < "2024")
    X = StandardScaler().fit(d.loc[fit, features]).transform(d[features])
    up = (d.trend > 2).to_numpy()
    # Hypothetical action cards from hourly bars. Never use an unfinished action.
    pull = d.c - 0.5 * d.atr
    action = np.zeros(len(d))
    filled = np.zeros(len(d), bool)
    for lag in (1, 2, 3):
        ok = (d.l.shift(-lag) < pull).to_numpy() & ~filled
        action[ok] = (d.c.shift(-lag - 23) / pull * 0.9988 / 1.0012 - 1)[ok]
        filled |= ok
    advantage = (
        action - (d.c.shift(-24) / d.o.shift(-1) * 0.9988 / 1.0012 - 1).to_numpy()
    )
    y = (d.ret12 > 0).to_numpy()
    cols = "k20 k80 k200 regime decay outcome advantage tail compact".split()
    hist = np.flatnonzero(d.zone & d.usable)
    rows = []
    for i in hist[d.t.iloc[hist].to_numpy() >= np.datetime64("2024-01-01")]:
        js = hist[hist + 27 < i]
        dist = np.linalg.norm(X[js] - X[i], axis=1)
        order = dist.argsort()
        js = js[order]
        weights = 1 / (dist[order] + 1e-9)

        def average(z, k=80, subset=None, decay=False):
            ix = np.arange(k) if subset is None else np.flatnonzero(subset)[:k]
            w = weights[ix]
            if decay:
                w = w * np.exp2(-(i - js[ix]) / 4380)
            return np.average(z[js[ix]], weights=w)

        pred = [average(y, k) for k in (20, 80, 200)] + [
            average(y, subset=up[js] == up[i]),
            average(y, decay=True),
            average(action, decay=True),
            average(advantage, decay=True),
            average(action > 0.05, 200, decay=True),
            average(y, subset=(js % 4 == 0), decay=True),
        ]
        rows.append([i, len(js), *pred, action[i], filled[i], y[i]])
    cards = pd.DataFrame(
        rows, columns=["idx", "available", *cols, "actual", "filled", "positive"]
    ).set_index("idx")
    cards["frozen"] = d.memory
    cards["blend"] = (cards.frozen + cards.regime + cards.decay) / 3
    cards.to_csv("../quant-ai/a1/results/cards.csv")
    diag = []
    for k in cols + ["frozen", "blend"]:
        for subset, z in [("all", cards), ("up", cards[up[cards.index]])]:
            diag.append(
                [
                    k,
                    subset,
                    len(z),
                    roc_auc_score(z.positive, z[k]),
                    roc_auc_score(z.actual > 0.05, z[k]),
                ]
            )
    pd.DataFrame(diag, columns="model state n auc12 auc_tail".split()).to_csv(
        "../quant-ai/a1/results/retrieval.csv", index=False
    )
    return cards
