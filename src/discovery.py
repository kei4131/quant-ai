import numpy as np
from itertools import combinations
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

OPS = {
    "add": np.add,
    "sub": np.subtract,
    "mul": np.multiply,
    "min": np.minimum,
    "max": np.maximum,
}


def vm(tokens, features):
    stack = []
    for t in tokens.split():
        if t in OPS:
            b, a = stack.pop(), stack.pop()
            stack.append(OPS[t](a, b))
        else:
            stack.append(features[t])
    assert len(stack) == 1
    return stack[0]


def search(x, train, r, seed=4131):
    # Uniform grammar screen then categorical REINFORCE on the same training rows.
    names = list(x)
    forms = names + [f"{a} {b} {op}" for a, b in combinations(names, 2) for op in OPS]
    scores = []
    signals = []
    for formula in forms:
        z = vm(formula, x)
        for direction in [1, -1]:
            cut = np.quantile(direction * z[train], 0.8)
            sig = direction * z > cut
            ret = r[train & sig] * 10000 - 24
            reward = (
                (
                    ret.mean()
                    - ret.std() / np.sqrt(len(ret))
                    - 0.6 * len(formula.split())
                )
                if len(ret) > 99
                else -100
            )
            scores.append(
                dict(
                    formula=formula,
                    direction=direction,
                    cut=cut,
                    n=len(ret),
                    reward=reward,
                )
            )
            signals.append(sig)
    rewards = np.array([s["reward"] for s in scores])
    rng = np.random.default_rng(seed)
    logits = np.zeros(len(scores))
    trace = []
    for epoch in range(80):
        p = np.exp(logits - logits.max())
        p /= p.sum()
        entropy = -p @ np.log(p)
        sample = rng.choice(len(p), 64, p=p)
        adv = (rewards[sample] - p @ rewards) / max(rewards.std(), 1)
        grad = np.bincount(sample, weights=adv, minlength=len(p)) / 64 - p * adv.mean()
        logits += 2 * (grad - 0.08 * p * (np.log(p) + entropy))
        trace.append([epoch, float(p @ rewards), float(entropy), int(p.argmax())])
    elite = []
    for i in np.argsort(-rewards):
        if all(
            abs(np.corrcoef(signals[i][train], signals[j][train])[0, 1]) < 0.65
            for j in elite
        ):
            elite.append(int(i))
        if len(elite) == 5:
            break
    return scores, trace, elite, np.array(signals)


def recall(x, y, train, test):
    scale = StandardScaler().fit(x[train])
    model = KNeighborsRegressor(80, weights="distance").fit(
        scale.transform(x[train]), y[train]
    )
    return model.predict(scale.transform(x[test]))
