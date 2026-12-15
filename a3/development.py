"""Development process. Read only the historical A0–A2 caches and results."""

import numpy as np, pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import ExtraTreesRegressor
from locked import Plan, account, stats
from program import inputs, vm
import json

root = Path("../quant-ai/a3/results")
d = pd.read_pickle("cache/ETH.pkl")
P = np.load("cache/ETH.npy")
assert d.t.max() == pd.Timestamp("2025-12-31 23:00") and len(P) == 1052640
features = "body wick m6 m24 trend vol risk pos depth width accel duration confluence zone".split()
pull = (d.trend > 2) & (d.zone | d.confluence)
shock = (d.risk > 0.3) & (d.m6 < -2) & (d.wick > 0)
events = d.usable & (pull | shock) & (d.t.diff(245) == pd.Timedelta(hours=245))
train = np.flatnonzero(
    events
    & (d.t.shift(-28) < "2024")
    & (d.t.shift(-28) - d.t == pd.Timedelta(hours=28))
)
test = np.flatnonzero(events & (d.t >= "2024"))
sc = StandardScaler().fit(d.loc[train, features])
X = sc.transform(d[features])
X = np.c_[np.ones(len(d)), X.clip(-5, 5)]
offset = len(d) - len(P) // 60
actions = ["skip", "market", "shallow", "deep", "confirm", "replace", "cancel"]


def outcome(i, a, minute):
    if a == 0:
        return None
    s = (i - offset + 1) * 60 if minute else i + 1
    unit = 60 if minute else 1
    o, l, c = (P[:, 0], P[:, 2], P[:, 3]) if minute else (O, L, C)
    ref = C[i]
    p = ref - ([0, 0, 0.35, 0.75, 0, 0.5, 0.5][a]) * A[i]
    limit = p
    expiry = s + unit * (1 if a in [4, 6] else 3)
    j = -1
    delay = int(minute)
    if a == 1:
        j = s + delay
        expiry = s
    elif a == 4:
        if c[s + unit - 1] > ref:
            j = expiry + delay
    else:
        z = l[s + delay : expiry] < p * 0.9995
        if z.any():
            j = s + delay + int(z.argmax())
        elif a == 5:
            j = expiry
    if j < 0:
        return Plan(
            actions[a],
            "ETH",
            s,
            s + delay,
            limit,
            expiry,
            -1,
            p,
            expiry,
            0.0,
            "expired",
        )
    if a in (1, 4) or j == expiry:
        p = o[j]
    end = (j // unit + 24) * unit
    return Plan(
        actions[a], "ETH", s, s + delay, limit, expiry, j, p, end, c[end - 1], "closed"
    )


O, L, C, A = [d[k].to_numpy() for k in ["o", "l", "c", "atr"]]


def utility(p, unit):
    if p is None:
        return 0.0
    # Half a bp per reserved hour, independent of trading costs.
    return (0 if p.j < 0 else (p.sell / p.p * 0.9988 / 1.0012 - 1) * 10000) - 0.5 * (
        p.end - p.s
    ) / unit


Y = np.array([[utility(outcome(i, a, False), 1) for a in range(7)] for i in train])
tree = ExtraTreesRegressor(
    n_estimators=100, max_depth=6, min_samples_leaf=18, random_state=4131
).fit(X[train], Y)
nn = MLPRegressor(
    hidden_layer_sizes=(16,), alpha=0.1, solver="lbfgs", max_iter=800, random_state=4131
).fit(X[train], Y / 100)
pred = {"tree": tree.predict(X[test]), "mlp": nn.predict(X[test]) * 100}
rows = []
trades = []
decision = []
for method in actions + ["fixed", "rule", "tree", "mlp", "linucb"]:
    last = -1
    stream = []
    pending = []
    prior = X[train].T @ X[train] + 100 * np.eye(X.shape[1])
    gram = np.stack([prior.copy() for _ in actions])
    rhs = X[train].T @ Y
    for k, i in enumerate(test):
        s = (i - offset + 1) * 60
        if s < last:
            continue
        x = X[i]
        if method in actions:
            a = actions.index(method)
        elif method == "fixed":
            a = 2 if pull.iat[i] else 3
        elif method == "rule":
            a = 3 if shock.iat[i] else (2 if d.accel.iat[i] < 0 else 6)
        elif method in pred:
            v = pred[method][k].copy()
            v[0] = 0
            a = v.argmax()
        else:
            # A selected action's reward can enter only on its actual exit or cancellation.
            for t, b, h, past in pending:
                assert t <= s
                gram[b] += np.outer(h, h)
                rhs[:, b] += h * utility(past, 60)
            pending = []
            u = [np.linalg.solve(g, x) for g in gram]
            a = np.argmax(
                [0] + [u[j] @ rhs[:, j] + 15 * np.sqrt(x @ u[j]) for j in range(1, 7)]
            )
        decision.append([method, s, actions[a]])
        p = outcome(i, a, True)
        if p:
            stream.append(p)
            last = p.end
            if method == "linucb":
                pending.append((last, a, x, p))
    info, b, *_ = stats(stream, "solo", {"ETH": P, "BTC": P})
    rows.append(dict(policy=method, **info))
    if len(b):
        trades.append(b.assign(policy=method))
pd.DataFrame(rows).to_csv(root / "policies.csv", index=False)
pd.DataFrame(decision, columns=["method", "signal", "action"]).to_csv(
    root / "decisions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
)
pd.concat(trades).to_csv(
    root / "actions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
)
np.savez_compressed(
    root / "mlp.npz",
    mean=sc.mean_,
    scale=sc.scale_,
    w1=nn.coefs_[0],
    w2=nn.coefs_[1],
    b1=nn.intercepts_[0],
    b2=nn.intercepts_[1],
)
# Simplify the earlier elite expressions using precisely the same historical action masks.
b = pd.read_pickle("cache/BTC.pkl")
assert b.t.max() == d.t.max()
x = inputs(b)
ix = np.flatnonzero((b.trend < -2) & b.usable)
w = pd.read_csv("../quant-ai/a2/results/winners.csv")
mask = []
canonical = []
for r in w.itertuples():
    z = vm(r.formula.split(), x)[ix] > r.cut
    mask.append(z)
    canonical.append(next(j for j, y in enumerate(mask) if np.array_equal(z, y)))
pnl = pd.read_csv("../quant-ai/a2/results/orders.csv.gz").dropna(subset=["fill"])
pnl["day"] = (pnl.end - 1) // 1440
pnl["reward"] = np.log(pnl.sell / pnl.price * 0.9988 / 1.0012)
ret = pnl.pivot_table(
    index="day", columns="name", values="reward", aggfunc="sum", fill_value=0
).reindex(range(731), fill_value=0)
corr = ret.corr()
retained = []
for r in w.sort_values("dev_score", ascending=False).itertuples():
    if r.name in corr and all(abs(corr.loc[r.name, j]) < 0.75 for j in retained):
        retained.append(r.name)
pd.DataFrame(
    dict(
        name=w.name,
        formula=w.formula,
        first_equal_filter=w.name.iloc[canonical].values,
        diverse=w.name.isin(retained),
    )
).to_csv(root / "diversity.csv", index=False)
print(len(train), len(test), len(set(canonical)), len(retained))
