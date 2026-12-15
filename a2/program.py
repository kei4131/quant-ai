"""Constrained prefix programs. Time-series operations run before event compression."""

import numpy as np
import pandas as pd
from language import leaves

extra = "lag24 lag72 rvol rankpos recovery corr range6 diff12 impulse gap".split()
names = leaves + extra
unary = "neg abs tanh square signedroot logabs".split()
binary = "add sub mul min max ratio gt".split()
operators = unary + binary + ["if"]
vocab = names + operators
arity = np.array([0] * len(names) + [1] * len(unary) + [2] * len(binary) + [3])
fields = ["state", "area", "depth", "wait", "hold", "exit", "quantile"]
choices = [
    ["down", "crash", "cool", "flush"],
    ["any", "zone", "closeLow"],
    [0.25, 0.5, 0.75],
    [1, 3],
    [12, 24, 36],
    ["time", "vol"],
    [0.4, 0.6, 0.75],
]
fixed = [0, 0, 1, 1, 1, 0, 1]


def decode(actions):
    return {k: v[int(i)] for k, v, i in zip(fields, choices, actions)}


def inputs(d):
    x = d.copy()
    x["rvol"] = d.m6 / (0.1 + d.span.abs().rolling(24).mean())
    x["rankpos"] = d.pos.rolling(48).rank(pct=True)
    x["recovery"] = (d.c - d.l.rolling(12).min()) / d.atr
    x["corr"] = d.wick.rolling(24).corr(d.vol)
    x["range6"] = (d.h.rolling(6).max() - d.l.rolling(6).min()) / d.atr
    x["diff12"] = d.pos.diff(12)
    x["impulse"] = d.body * d.vol
    x["gap"] = (d.c - d.c.rolling(72).mean()) / d.atr
    return {k: np.nan_to_num(x[k].to_numpy(float)).clip(-50, 50) for k in names}


def conditions(d):
    return [
        np.ones(len(d), bool),
        d.trend.to_numpy() < -6,
        d.risk.to_numpy() < 0,
        d.m6.to_numpy() < 0,
    ], [np.ones(len(d), bool), d.zone.to_numpy(), d.pos.to_numpy() < 0]


ops = dict(
    neg=np.negative,
    abs=np.abs,
    tanh=np.tanh,
    square=np.square,
    signedroot=lambda a: np.sign(a) * np.sqrt(abs(a)),
    logabs=lambda a: np.log1p(abs(a)),
    add=np.add,
    sub=np.subtract,
    mul=np.multiply,
    min=np.minimum,
    max=np.maximum,
    ratio=lambda a, b: a / (0.1 + abs(b)),
    gt=lambda a, b: (a > b).astype(float),
)
ops["if"] = lambda a, b, c: np.where(a > 0, b, c)


def vm(seq, x):
    stack = []
    for t in reversed(seq):
        if t in x:
            stack.append(x[t])
            continue
        stack.append(
            ops[t](*[stack.pop() for _ in range(arity[vocab.index(t)])]).clip(-50, 50)
        )
    assert len(stack) == 1
    return stack[0]


def signal(d, formula, cut, state, area):
    ss, aa = conditions(d)
    return (
        (d.trend < -2)
        & ss[choices[0].index(state)]
        & aa[choices[1].index(area)]
        & (vm(formula.split(), inputs(d)) > cut)
    )


class Screen:
    def __init__(self):
        d = pd.read_pickle("cache/BTC.pkl")
        # Hourly proxy for generation only. Leave room for all possible paths.
        ix = np.flatnonzero(
            d.usable
            & (d.trend < -2)
            & (d.t.diff(245) == pd.Timedelta(hours=245))
            & (d.t.shift(-40) - d.t == pd.Timedelta(hours=40))
        )
        self.ix = ix
        self.x = {k: v[ix] for k, v in inputs(d).items()}
        self.s, self.a = conditions(d.iloc[ix])
        self.periods = [
            np.flatnonzero(((d.t >= lo) & (d.t.shift(-40) < hi)).to_numpy()[ix])
            for lo, hi in [("2021", "2023"), ("2023", "2024"), ("2024", "2026")]
        ]
        self.paths = {}
        c, l = d.c.to_numpy(), d.l.to_numpy()
        for dep in choices[2]:
            price = c[ix] - dep * d.atr.to_numpy()[ix]
            for wait in choices[3]:
                hit = l[ix[:, None] + np.arange(1, wait + 1)] < price[:, None] * 0.9995
                lag = hit.argmax(1) + 1
                for h in choices[4]:
                    for ex in choices[5]:
                        hold = np.where(
                            (d.risk.to_numpy()[ix] > 0.15) & (ex == "vol"), 12, h
                        )
                        end = ix + lag + hold - 1
                        net = c[end] / price * 0.9988 / 1.0012 - 1
                        mae = (
                            np.minimum.reduce(
                                [
                                    np.where(j < hold, l[ix + lag + j], np.inf)
                                    for j in range(h)
                                ]
                            )
                            / price
                            - 1
                        )
                        self.paths[dep, wait, h, ex] = (
                            hit.any(1),
                            np.where(hit.any(1), end, ix + wait),
                            net,
                            mae,
                        )

    def assess(self, seq, act, stage, objective):
        cfg = decode(act)
        z = vm(seq, self.x)
        cut = np.quantile(z[self.periods[0]], cfg["quantile"])
        ok = self.s[act[0]] & self.a[act[1]] & (z > cut)
        p = self.periods[stage]
        fill, end, r, mae = self.paths[tuple(cfg[k] for k in fields[2:6])]
        last = -1
        ids = []
        for j in p[ok[p]]:
            if self.ix[j] < last:
                continue
            last = end[j]
            if fill[j]:
                ids.append(j)
        n = len(ids)
        v = r[ids]
        net = float(np.prod(1 + v) - 1)
        if n < ([35, 15, 1][stage]):
            return -150.0, n, net, cut
        score = v.mean() - 0.65 * v.std() / np.sqrt(n)
        if objective == "path":
            score += (
                0.12 * mae[ids].mean()
                + 0.05 * np.quantile(v, 0.9)
                + 0.0005 * (24 / cfg["hold"] - 1)
            )
        return float(score * 1e4 - 0.3 * len(seq) - 200 / n), n, net, cut
