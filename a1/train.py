from language import *
import torch
from torch import nn
from pathlib import Path
from time import perf_counter
import os, json

out = Path("../quant-ai/a1/results")
device = os.environ.get("A1_DEVICE", "cpu")
torch.set_num_threads(1)
N = len(vocab)


class Policy(nn.Module):
    def __init__(self, method):
        super().__init__()
        self.method = method
        self.bias = nn.Parameter(torch.zeros(12, N))
        if method != "pg":
            self.emb = nn.Embedding(N + 1, 32)
            self.pos = nn.Embedding(12, 32)
            self.head = nn.Linear(32, N)
            if method == "transformer":
                self.net = nn.TransformerEncoderLayer(
                    32, 4, 64, dropout=0, batch_first=True
                )
            else:
                self.net = nn.GRU(32, 32, batch_first=True)

    def forward(self, ids):
        k = ids.shape[1]
        if self.method == "pg":
            return self.bias[:k].expand(len(ids), -1, -1)
        h = self.emb(ids) + self.pos(torch.arange(k, device=device))
        if self.method == "transformer":
            h = self.net(
                h, src_mask=torch.ones(k, k, device=device, dtype=torch.bool).triu(1)
            )
        else:
            h = self.net(h)[0]
        return self.head(h) + self.bias[:k]


def generate(model, limit, batch, parents=None):
    ids = torch.full((batch, 1), N, device=device, dtype=torch.long)
    slots = np.ones(batch, int)
    seq = [[] for _ in slots]
    logp = []
    entropy = []
    for pos in range(limit):
        mask = allowed(slots, pos, limit)
        if model is None:
            chosen = np.array([rng.choice(np.flatnonzero(m)) for m in mask])
            if parents:
                for i, p in enumerate(parents):
                    if pos < len(p) and mask[i, p[pos]] and rng.random() < 0.72:
                        chosen[i] = p[pos]
        else:
            logits = model(ids)[:, -1].masked_fill(
                ~torch.tensor(mask, device=device), -1e9
            )
            dist = torch.distributions.Categorical(logits=logits)
            token = dist.sample()
            logp.append(dist.log_prob(token))
            entropy.append(dist.entropy())
            ids = torch.cat([ids, token[:, None]], 1)
            chosen = token.cpu().numpy()
        for i in np.flatnonzero(slots):
            seq[i].append(int(chosen[i]))
        slots = np.maximum(0, slots + arity[chosen] - 1)
        if slots.max() == 0:
            break
    return [tuple(s) for s in seq], sum(logp), sum(entropy)


def replay(model, pool, limit):
    losses = []
    for seq in pool:
        ids = torch.tensor([[N, *seq[:-1]]], device=device)
        slots = 1
        masks = []
        for j, i in enumerate(seq):
            masks.append(allowed(np.array([slots]), j, limit)[0])
            slots += arity[i] - 1
        logits = model(ids)[0].masked_fill(
            ~torch.tensor(np.array(masks), device=device), -1e9
        )
        losses.append(
            nn.functional.cross_entropy(logits, torch.tensor(seq, device=device))
        )
    return torch.stack(losses).mean()


d = pd.read_pickle("cache/BTC.pkl")
x = {k: d[k].fillna(0).to_numpy(float) for k in leaves}
# Signal at hour i, require confirmation at close i+1, enter i+2.
mask = (d.usable & d.zone & (d.c.shift(-1) > d.c)).to_numpy()
periods = [
    np.flatnonzero(mask & (d.t >= str(y)) & (d.t.shift(-27) < str(end)))
    for y, end in [(2021, 2023), (2023, 2024), (2024, 2026)]
]
ret = (d.c.shift(-13) / d.o.shift(-2) - 1).to_numpy()
mae = (d.l.rolling(12).min().shift(-13) / d.o.shift(-2) - 1).to_numpy()


def evaluate(z, ix, cut):
    ids = []
    last = -1
    for j in ix[z[ix] > cut]:
        if j >= last:
            ids.append(j)
            last = j + 13
    r = ret[ids]
    net = (1 + r) * 0.9988 / 1.0012 - 1
    if len(r) < 2:
        return -150.0, len(r), 0.0 if not len(r) else float(net[0])
    score = 1e4 * (
        net.mean()
        + 0.05 * np.quantile(net, 0.9)
        + 0.10 * mae[ids].mean()
        - 0.6 * net.std() / np.sqrt(len(r))
    )
    return score - min(80, 200 / len(r)), len(r), np.prod(1 + net) - 1


cache = {}


def assess(s):
    if s not in cache:
        z = vm(s, x)
        cut = np.quantile(z[periods[0]], 0.7)
        vals = [evaluate(z, ix, cut) for ix in periods[:2]]
        reward = vals[0][0] - 0.35 * len(s) if vals[0][1] >= 40 else -120.0
        cache[s] = [reward, cut, *vals[0][1:], *vals[1]]
    return cache[s]


records = []
trace = []
winners = []
for method in ["random", "evolve", "pg", "gru", "transformer"]:
    for seed in [4131, 4132]:
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        model = None if method in ["random", "evolve"] else Policy(method).to(device)
        if model:
            optimizer = torch.optim.Adam(
                model.parameters(), lr=0.004 if method != "pg" else 0.05
            )
        pool = {}
        start = perf_counter()
        for epoch in range(16):
            limit = 6 if epoch < 6 else 10
            top = sorted(pool, key=pool.get, reverse=True)[:10]
            parents = (
                [top[rng.integers(len(top))] for _ in range(24)]
                if top and method == "evolve"
                else None
            )
            seq, lp, ent = generate(model, limit, 24, parents)
            reward = []
            for s in seq:
                stats = assess(s)
                reward.append(stats[0] - (5 if s in pool else 0))
                pool[s] = stats[0]
                records.append(
                    [method, seed, epoch, " ".join(vocab[i] for i in s), *stats]
                )
            if model:
                adv = torch.tensor(reward, dtype=torch.float32, device=device).clamp(
                    -60, 100
                )
                adv = (adv - adv.mean()) / (adv.std() + 1e-5)
                loss = -(adv * lp + 0.012 * ent).mean()
                if top:
                    loss = loss + 0.15 * replay(model, top[:3], limit)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            trace.append(
                [
                    method,
                    seed,
                    epoch,
                    len(pool),
                    np.mean(reward),
                    max(pool.values()),
                    ent.mean().item() if model else None,
                ]
            )
        if model:
            np.savez_compressed(
                out / f"{method}{seed}.npz",
                **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()},
            )
        elite = sorted(pool, key=pool.get, reverse=True)[:12]
        win = max(elite, key=lambda s: assess(s)[4])
        for rank, s in enumerate(elite):
            z = vm(s, x)
            stats = assess(s)
            winners.append(
                [
                    method,
                    seed,
                    rank,
                    s == win,
                    " ".join(vocab[i] for i in s),
                    *stats,
                    *evaluate(z, periods[2], stats[1]),
                ]
            )
        print(method, seed, len(pool), round(perf_counter() - start, 2), flush=True)
cols = "formula reward cut fit_n fit_return dev_score dev_n dev_return".split()
for file, rows, fields in [
    ("samples", records, ["method", "seed", "epoch"] + cols),
    ("trace", trace, "method seed epoch unique avg best entropy".split()),
    (
        "elite",
        winners,
        ["method", "seed", "rank", "chosen"] + cols + ["score", "n", "net"],
    ),
]:
    pd.DataFrame(rows, columns=fields).to_csv(out / (file + ".csv"), index=False)
