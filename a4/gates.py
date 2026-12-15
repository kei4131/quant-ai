"""Expert reliability from matured counterfactual shadow accounts."""

import numpy as np, pandas as pd
from actions import net
from learn import root
from scipy.special import expit

core = ["E1", "B2", "S3"]
expanded = ["E1", "E7", "B2", "S3", "S4_permanent", "B_confirm", "E_confirm"]


def estimate(book, f, keys=None, save=True):
    history = {}
    rows = []
    for key in keys or expanded + ["E_expand", "B_expand"]:
        pending = None
        shadow = []
        active = True
        cusum = 0
        threshold = 0
        history[key] = {}
        for p in book[key]:
            if pending is not None and pending.end <= p.s:
                shadow.append(pending)
                if pending.j >= 0:
                    cusum = min(0, cusum + np.clip(net(pending), -400, 400) - 10)
                    if active and cusum < -550:
                        active = False
                        threshold = cusum
                    if not active:
                        threshold = min(threshold, cusum)
                        if cusum - threshold > 300:
                            active = True
                            cusum = 0
                pending = None
            if pending is None:
                pending = p
            recent = [q for q in shadow[-80:] if q.end >= p.s - 180 * 1440]
            trades = [q for q in recent if q.j >= 0][-16:]
            n = len(trades)
            assert all(q.end <= p.s for q in recent)
            ret = np.array([net(q) for q in trades])
            mean = ret.mean() if n else 0
            # Normal prior 0 +/-100 bp, observation sigma 250 bp
            posterior = ret.sum() / (n + 6.25)
            se = 250 / np.sqrt(n + 6.25)
            row = f[p.a].iloc[p.s // 60 - 1]
            state = row.risk < 0.3 and row.m6 > -2 if key != "E7" else row.accel > 0
            fill = (1 + sum(q.j >= 0 for q in recent)) / (2 + len(recent))
            score = posterior * fill
            z = posterior / se
            history[key][p.s] = dict(
                rolling=float(mean > 0 or n < 5) * 0.5,
                bayes=float(posterior > 0 or n < 3) * 0.5,
                change=float(active) * 0.5,
                state=float(state) * 0.5,
                continuous=0.5 * expit(2 * z),
                select=0.5 * float(score > 0 or n < 3),
                risk=min(0.5, 0.5 * max(0, z + 0.4) / max(1, 1 + row.risk)),
                score=score,
            )
            rows.append(
                dict(
                    expert=key,
                    s=p.s,
                    last=shadow[-1].end if shadow else -1,
                    n=n,
                    mean=mean,
                    post=posterior,
                    se=se,
                    fill=fill,
                    **history[key][p.s]
                )
            )
    if save:
        pd.DataFrame(rows).to_csv(
            root / "reliability.csv.gz",
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )
    return history


def route(keys, mode, book, h):
    seq = []
    for key in keys:
        for p in book[key]:
            d = h[key][p.s]
            score = d["score"] if mode in ["select", "risk"] else 0
            cap = 0.5 if mode == "always" else d[mode]
            if cap > 0:
                seq.append((p, cap, score, key))
    return sorted(seq, key=lambda t: (t[0].s, -t[2]))
