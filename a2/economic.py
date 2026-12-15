from program import *
from ledger import Market, choose, evaluate, ledger, columns
from pathlib import Path

root = Path("../quant-ai/a2/results")


def subtrees(seq):
    for i in range(len(seq)):
        slots = 1
        for j in range(i, len(seq)):
            slots += arity[vocab.index(seq[j])] - 1
            if not slots:
                yield seq[i : j + 1]
                break


def run():
    m = Market("BTC")
    d = m.full
    winners = pd.concat(
        [pd.read_csv(f).query("chosen") for f in sorted(root.glob("*.elite"))],
        ignore_index=True,
    )
    assert len(winners) == 112
    ss, aa = conditions(d)
    x = inputs(d)
    screen = Screen()
    rows = []
    subs = []
    logs = []
    seen = {}
    for i, r in winners.iterrows():
        p = r.to_dict()
        name = f'{r.method}_{r.seed}_{r["mode"]}'
        ok = (
            (d.trend < -2)
            & ss[choices[0].index(r.state)]
            & aa[choices[1].index(r.area)]
        )
        args = dict(depth=r.depth, wait=r.wait, hold=r.hold, exit=r.exit)

        def replay(formula, cut, bp=5, delay=1):
            mask = (ok & (vm(formula, x) > cut)).to_numpy()[-len(m.f) :]
            book = choose(m.plans(mask, **args, bp=bp, delay=delay))
            return book, evaluate(book, m)[0]

        seq = r.formula.split()
        book, stats = replay(seq, r.cut)
        logs.extend(ledger(name, book))
        rows.append(
            dict(name=name, **p, **stats, hard=replay(seq, r.cut, 10, 5)[1]["r12"])
        )
        if stats["r12"] > 0:
            for sub in sorted(set(tuple(s) for s in subtrees(seq))):
                z = vm(sub, screen.x)
                cut = np.quantile(z[screen.periods[0]], r["quantile"])
                equal = np.array_equal(z > cut, vm(seq, screen.x) > r.cut)
                subs.append(
                    dict(
                        parent=name,
                        expr=" ".join(sub),
                        cut=cut,
                        same_mask=equal,
                        **replay(sub, cut)[1],
                    )
                )
    results = pd.DataFrame(rows)
    results.to_csv(root / "winners.csv", index=False)
    pd.DataFrame(subs).to_csv(root / "subtrees.csv", index=False)
    pd.DataFrame(logs, columns=columns).to_csv(
        root / "orders.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    print(
        results.groupby(["mode", "method"])
        .agg(
            median=("r12", "median"),
            positive=("r12", lambda r: sum(r > 0)),
            hard=("hard", "median"),
            unique=("unique", "mean"),
        )
        .round(3)
    )
    print(
        results.nlargest(6, "r12")[
            ["name", "formula", "state", "area", "n", "dev", "r12", "hard"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    run()
