"""SOL memory alternatives. Exact A3 cards remain separate controls."""

import numpy as np, pandas as pd, json
from frozen_features import valid, path
from value import payoff
from actions import net
from learn import root


def memories(d, start, stream):
    valid_mask = valid(d).to_numpy()
    idx = np.array([start + p.s // 60 - 1 for p in stream])
    params = json.loads(path.read_text())["safe"]
    x = (d[params["features"]].to_numpy(float) - params["mean"]) / params["scale"]
    x *= np.sqrt(0.25 + len(params["features"]) * np.array(params["weights"]))
    v, hit, mae = payoff(d, 0.5)
    v36, _, m36 = payoff(d, 0.5, hold=36)
    y = v + 0.15 * mae
    hist = np.flatnonzero(valid(d) & (d.t.shift(-27) - d.t == pd.Timedelta(hours=27)))
    long = np.flatnonzero(valid(d) & (d.t.shift(-39) - d.t == pd.Timedelta(hours=39)))
    state = np.sign(d.trend.to_numpy()) * (d.trend.abs().to_numpy() > 2)
    end = np.array([p.end for p in stream])
    r = np.array([net(p) for p in stream])
    rows = []
    for n, (p, i) in enumerate(zip(stream, idx)):
        if not valid_mask[i]:
            continue
        h = hist[hist + 27 < i]

        def score(h, mode):
            z = np.linalg.norm(x[h] - x[i], axis=1)
            pick = z.argsort()[:100]
            j = h[pick]
            assert np.all(j + (39 if mode == "aligned" else 27) < i)
            w = 1 / (0.1 + z[pick])
            if mode != "expand":
                w *= np.exp2(-(i - j) / 4380)
            if mode == "quality":
                w /= 1 + np.abs(y[j]) / 0.03
            target = v36[j] + 0.15 * m36[j] if mode == "aligned" else y[j]
            return (
                np.average(target, weights=w),
                np.sum(w[j >= start]) / w.sum(),
                w.sum() ** 2 / (w @ w),
            )

        dyn, share, ess = score(h, "dynamic")
        frozen = score(h[h + 27 < start], "static")[0]
        row = dict(
            s=p.s,
            net=r[n],
            hit=p.j >= 0,
            dynamic=dyn,
            static=frozen,
            blend=(dyn + frozen) / 2,
            new_share=share,
            ess=ess,
            latest=int(h.max() - start),
            window=score(h[h >= i - 8760], "window")[0],
            expand=score(h, "expand")[0],
            state=score(h[state[h] == state[i]], "state")[0],
            quality=score(h, "quality")[0],
            aligned=score(long[long + 39 < i], "aligned")[0],
        )
        # Paused model still observes both shadow paths. Only resolved disagreements count.
        diffs = [
            b["net"] * (int(b["dynamic"] > 0) - int(b["static"] > 0))
            for b in rows
            if b["end"] <= p.s and (b["dynamic"] > 0) != (b["static"] > 0) and b["hit"]
        ]
        row["switch"] = frozen if len(diffs) >= 5 and sum(diffs[-12:]) < 0 else dyn
        row["end"] = p.end
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(root / "memory.csv", index=False)
    return {
        k: set(t.s[t[k] > 0])
        for k in "dynamic static blend window expand state quality aligned switch".split()
    }
