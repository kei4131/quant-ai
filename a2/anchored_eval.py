from anchor import *
from ledger import Market, evaluate, choose, ledger, columns

setup()
m = Market("BTC")
d = m.full
rows = []
logs = []
for file in sorted(s.out.glob("*.elite")):
    r = pd.read_csv(file).query("chosen").iloc[0]
    cfg = r.to_dict()
    mask = (d.lag24 > 1.5) & p.signal(
        d, **{k: r[k] for k in ["formula", "cut", "state", "area"]}
    )
    for bp, delay in [(5, 1), (10, 5)]:
        book = choose(
            m.plans(
                mask.to_numpy()[-len(m.f) :],
                bp=bp,
                delay=delay,
                **{k: r[k] for k in ["depth", "wait", "hold", "exit"]},
            )
        )
        name = f"{r.method}_{r.seed}_{bp}"
        rows.append(dict(name=name, bp=bp, **cfg, **evaluate(book, m)[0]))
        logs.extend(ledger(name, book))
pd.DataFrame(rows).to_csv(s.out / "results.csv", index=False)
pd.DataFrame(logs, columns=columns).to_csv(
    s.out / "orders.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
)
print(pd.DataFrame(rows).groupby(["method", "bp"]).r12.describe())
