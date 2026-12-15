"""Calendar refits and chosen-action feedback only after maturity."""

import numpy as np, pandas as pd, warnings
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.neural_network import MLPRegressor
from actions import ACTIONS, net, out
from pathlib import Path

root = Path("../quant-ai/a4/results")


def learn(a, X, Y, f, plans):
    s = f.s.to_numpy()
    dates = pd.Timestamp("2024") + pd.to_timedelta(s, unit="m")
    quarter = dates.to_period("Q")
    active = np.flatnonzero(s >= 0)
    values = {}
    weights = {}
    log = []
    for q in quarter[active].unique():
        start = int((q.start_time - pd.Timestamp("2024")).total_seconds() / 60)
        test = np.flatnonzero(quarter == q)
        tr = np.flatnonzero(s + 1800 <= start)
        assert (s[tr] + 1800 <= s[test].min()).all()
        for mode in ["expand", "rolling"]:
            train = tr if mode == "expand" else tr[s[tr] >= start - 730 * 1440]
            scale = StandardScaler().fit(X[train])
            Z = scale.transform(X).clip(-5, 5)
            key = str(q) + "_" + mode
            weights[key + "_scale"] = np.stack([scale.mean_, scale.scale_])
            log.append([q, mode, len(train), s[train[-1]] + 1800, start, len(test)])

            def put(name, pred):
                if name not in values:
                    values[name] = np.zeros_like(Y)
                values[name][test] = pred

            tree = ExtraTreesRegressor(
                n_estimators=32, max_depth=5, min_samples_leaf=20, random_state=4131
            ).fit(Z[train], Y[train])
            put(mode, tree.predict(Z[test]))
            for j, t in enumerate(tree.estimators_):
                b = t.tree_
                weights[key + f"_tree{j}"] = np.c_[
                    b.children_left,
                    b.children_right,
                    b.feature,
                    b.threshold,
                    b.value[:, :, 0],
                ]
            if mode == "rolling":
                continue
            if str(q) == "2024Q1":
                first = tree, scale
            put("fixed", first[0].predict(first[1].transform(X[test]).clip(-5, 5)))
            linear = Ridge(alpha=120).fit(Z[train], Y[train])
            put("ridge", linear.predict(Z[test]))
            weights[key + "_linear"] = np.c_[linear.coef_, linear.intercept_]
            mlp = MLPRegressor(
                hidden_layer_sizes=(12,),
                activation="tanh",
                solver="adam",
                max_iter=400,
                random_state=4131,
                alpha=2.0,
                learning_rate_init=0.006,
                tol=0.0002,
            )
            with warnings.catch_warnings(record=True) as w:
                mlp.fit(Z[train], Y[train] / 200)
                log[-1].extend([mlp.n_iter_, len(w)])
            put("mlp", 200 * mlp.predict(Z[test]))
            for j, v in enumerate(mlp.coefs_ + mlp.intercepts_):
                weights[key + "_nn" + str(j)] = v
            # Separate conditional payoff and penetration probability
            hit = f.hit.to_numpy().astype(bool)
            cl = LogisticRegression(C=0.15).fit(Z[train], hit[train])
            h = train[hit[train]]
            reg = Ridge(alpha=100).fit(Z[h], f.base.to_numpy()[h])
            recover = LogisticRegression(C=0.15).fit(
                Z[train], f.market.to_numpy()[train] > 0
            )
            for k, m in [("fill", cl), ("post", reg), ("recover", recover)]:
                weights[key + "_" + k] = np.r_[m.coef_.ravel(), m.intercept_]
            f.loc[test, "phit"] = cl.predict_proba(Z[test])[:, 1]
            f.loc[test, "post"] = reg.predict(Z[test])
            f.loc[test, "precover"] = recover.predict_proba(Z[test])[:, 1]
    np.savez_compressed(root / (a + "_weights.npz"), **weights)
    pd.DataFrame(
        log,
        columns="quarter window n latest_mature cutoff test mlp_iter warnings".split(),
    ).to_csv(root / (a + "_fit.csv"), index=False)
    result = {}
    for name, v in values.items():
        v[:, 0] = 0
        f[name] = v.argmax(axis=1)
        f[name + "_bp"] = v.max(axis=1)
    f["joint"] = np.where(f.phit * f.post > 12, 1, 0)
    f["recovery"] = np.where(f.precover > 0.5, 1, 0)
    f["mix"] = ((values["fixed"] + values["expand"]) / 2).argmax(axis=1)
    f["simple"] = np.where(X[:, 2] < 0, 3, 1)
    for name in [*values, "joint", "recovery", "mix", "simple"]:
        decisions = f[name].to_numpy()
        result[name] = [plans[i][decisions[i]] for i in active if decisions[i]]
    # LinUCB, prior from early full-information simulations; then only chosen rewards
    early = np.flatnonzero(s + 1800 <= 0)
    Z = np.c_[np.ones(len(X)), StandardScaler().fit(X[early]).transform(X).clip(-5, 5)]
    gram = np.stack([Z[early].T @ Z[early] + 120 * np.eye(Z.shape[1]) for _ in ACTIONS])
    rhs = Z[early].T @ Y[early]
    stream = []
    pending = None
    last = -1
    for i in active:
        if s[i] < last:
            continue
        if pending is not None:
            j, k = pending
            assert plans[j][k].end <= s[i]
            gram[k] += np.outer(Z[j], Z[j])
            rhs[:, k] += Z[j] * Y[j, k]
            pending = None
        x = Z[i]
        inv = np.linalg.solve(gram, np.broadcast_to(x, (len(gram), len(x)))[..., None])[
            ..., 0
        ]
        score = (inv * rhs.T).sum(axis=1) + 25 * np.sqrt(inv @ x)
        score[0] = 0
        k = score.argmax()
        f.loc[i, "ucb"] = k
        if k:
            p = plans[i][k]
            last = p.end
            pending = i, k
            stream.append(p)
    result["ucb"] = stream
    np.savez_compressed(root / (a + "_bandit.npz"), gram=gram, rhs=rhs)
    f.to_csv(
        out / (a + "_events.csv.gz"),
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    return result
