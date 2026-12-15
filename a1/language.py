import numpy as np
import pandas as pd

leaves = "body wick m6 m24 trend vol risk span pos lagfactor lag12 lag36 depth width accel duration".split()
unary = "neg abs tanh mean12 sd24 rank24 high12 low24 delay6 diff12 norm".split()
binary = "add sub mul min max corr24".split()
vocab = leaves + unary + binary + ["if"]
arity = np.array([0] * len(leaves) + [1] * len(unary) + [2] * len(binary) + [3])


def op(name, x, y=None, z=None):
    if name == "if":
        return np.where(x > 0, y, z)
    if name == "corr24":
        return pd.Series(x).rolling(24).corr(pd.Series(y)).to_numpy()
    if y is not None:
        return dict(
            add=np.add, sub=np.subtract, mul=np.multiply, min=np.minimum, max=np.maximum
        )[name](x, y)
    if name in ("neg", "abs", "tanh"):
        return dict(neg=np.negative, abs=np.abs, tanh=np.tanh)[name](x)
    s = pd.Series(x)
    if name == "diff12":
        return s.diff(12).to_numpy()
    if name == "delay6":
        return s.shift(6).to_numpy()
    if name == "norm":
        return x / (0.05 + s.rolling(24).std().to_numpy())
    w = s.rolling(12 if name.endswith("12") else 24)
    if name == "rank24":
        return w.rank(pct=True).to_numpy()
    return dict(mean12=w.mean, sd24=w.std, high12=w.max, low24=w.min)[name]().to_numpy()


def vm(seq, x):
    stack = []
    for i in reversed(seq):
        n = arity[i]
        if n:
            z = op(vocab[i], *[stack.pop() for _ in range(n)])
            stack.append(np.nan_to_num(z, nan=0).clip(-50, 50))
        else:
            stack.append(x[vocab[i]])
    assert len(stack) == 1
    return stack[0]


def allowed(slots, pos, limit):
    mask = slots[:, None] + arity[None, :] - 1 <= limit - pos - 1
    mask[slots == 0] = False
    mask[slots == 0, 0] = True
    if pos == 0:
        mask[:, arity == 0] = False
    return mask
