from discovery import vm, search
import numpy as np

x = {"a": np.arange(1000.0), "b": np.sin(np.arange(1000.0))}
assert np.allclose(vm("a b sub", x), x["a"] - x["b"])
mask = x["a"] < 800
r = x["b"] * 0.001
s = search(x, mask, r)
r[~mask] = 100
assert search(x, mask, r)[:3] == s[:3]
