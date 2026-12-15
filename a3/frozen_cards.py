import json, numpy as np, pandas as pd
from frozen_features import valid, path
from value import payoff


def cards(d, start, static=False):
    params = json.loads(path.read_text())
    v, _, adverse = payoff(d, 0.5)
    out = pd.DataFrame(index=d.index)
    for k, n in [("safe", 100), ("decay", 80)]:
        z = params[k]
        x = (d[z["features"]].to_numpy(float) - z["mean"]) / z["scale"]
        if k == "safe":
            x = x * np.sqrt(0.25 + len(z["features"]) * np.array(z["weights"]))
        eligible = valid(d) if k == "safe" else d.zone & d.valid
        # Historical outages cannot bridge labels. Only mature rows enter the library.
        complete = d.t.shift(-27) - d.t == pd.Timedelta(hours=27)
        idx = np.flatnonzero(eligible & complete)
        if static:
            idx = idx[idx + 27 < start]
        target = v + 0.15 * adverse if k == "safe" else (d.ret12 > 0).to_numpy(float)
        for i in np.flatnonzero(eligible & (d.index >= start)):
            hist = idx[idx + 27 < i]
            dist = np.linalg.norm(x[hist] - x[i], axis=1)
            pick = dist.argsort()[:n]
            js = hist[pick]
            assert js.max() + 27 < i
            w = np.exp2(-(i - js) / 4380) / (
                dist[pick] + (0.1 if k == "safe" else 1e-9)
            )
            out.loc[i, [k, k + "_latest", k + "_count"]] = [
                np.average(target[js], weights=w),
                js.max(),
                len(hist),
            ]
    return out.iloc[start:].reset_index(drop=True)
