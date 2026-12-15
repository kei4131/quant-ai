from program import *
import torch, sys, time, os, json
from pathlib import Path
from torch import nn

out = Path("../quant-ai/a2/results")
device = os.getenv("A2_DEVICE", "cpu")
torch.set_num_threads(1)
N = len(vocab)


class Generator(nn.Module):
    def __init__(self, method):
        super().__init__()
        self.method = method
        dim, layers, heads = {
            "T32": (32, 1, 4),
            "T64": (64, 2, 4),
            "T128": (128, 4, 8),
        }.get(method, (32, 1, 1))
        self.bias = nn.Parameter(torch.zeros(16, N))
        if method != "pg":
            self.emb = nn.Embedding(N + 1, dim)
            self.pos = nn.Embedding(16, dim)
            self.head = nn.Linear(dim, N)
            self.net = (
                nn.GRU(dim, dim, batch_first=True)
                if method == "gru"
                else nn.TransformerEncoder(
                    nn.TransformerEncoderLayer(
                        dim, heads, dim * 2, dropout=0, batch_first=True
                    ),
                    layers,
                    enable_nested_tensor=False,
                )
            )
        self.action = nn.Parameter(torch.zeros(len(choices), 4))
        self.mapping = nn.Parameter(torch.zeros(N, len(choices), 4))

    def forward(self, ids):
        k = ids.shape[1]
        if self.method == "pg":
            return self.bias[k - 1].expand(len(ids), -1)
        h = self.emb(ids) + self.pos(torch.arange(k, device=device))
        h = (
            self.net(h)[0]
            if self.method == "gru"
            else self.net(
                h, mask=torch.ones(k, k, device=device, dtype=torch.bool).triu(1)
            )
        )
        return self.head(h[:, -1]) + self.bias[k - 1]


def draw(model, rng, batch, limit, program, parents):
    seq = [[] for _ in range(batch)]
    slots = np.ones(batch, int)
    ids = torch.full((batch, 1), N, dtype=torch.long, device=device)
    lp = ent = 0
    for k in range(limit):
        valid = slots[:, None] + arity <= limit - k
        if k == 0:
            valid[:, arity == 0] = False
        valid[slots == 0] = False
        valid[slots == 0, 0] = True
        if model:
            logits = model(ids).masked_fill(~torch.tensor(valid, device=device), -1e9)
            dist = torch.distributions.Categorical(logits=logits)
            token = dist.sample()
            lp = lp + dist.log_prob(token)
            ent = ent + dist.entropy()
            ids = torch.cat((ids, token[:, None]), 1)
            col = token.cpu().numpy()
        else:
            col = (rng.random(valid.shape) * valid).argmax(1)
            for i, (s, a) in enumerate(parents):
                if k < len(s) and valid[i, s[k]] and rng.random() < 0.72:
                    col[i] = s[k]
        for i in np.flatnonzero(slots):
            seq[i].append(int(col[i]))
        slots = np.maximum(0, slots + arity[col] - 1)
        if not slots.any():
            break
    acts = np.tile(fixed, (batch, 1))
    if program:
        if model:
            mask = torch.tensor(
                np.arange(4)[None, :] < np.array(list(map(len, choices)))[:, None],
                device=device,
            )
            dist = torch.distributions.Categorical(
                logits=(model.mapping[ids[:, 1]] + model.action).masked_fill(
                    ~mask, -1e9
                )
            )
            act = dist.sample()
            lp = lp + dist.log_prob(act).sum(1)
            ent = ent + dist.entropy().sum(1)
            acts = act.cpu().numpy()
        else:
            acts = np.column_stack([rng.integers(len(c), size=batch) for c in choices])
            for i, (s, a) in enumerate(parents):
                acts[i] = np.where(rng.random(len(a)) < 0.65, a, acts[i])
    return [(tuple(s), tuple(map(int, a))) for s, a in zip(seq, acts)], lp, ent


def run(screen, method, seed, mode, budget):
    key = f"{method}_{seed}_{mode}_{budget}"
    dest = out / (key + ".csv.gz")
    if dest.exists() and not os.getenv("A2_FORCE"):
        return
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    obj = "path" if seed % 2 else "net"
    model = None if method in ("random", "evolve") else Generator(method).to(device)
    if model:
        opt = torch.optim.Adam(model.parameters(), lr=0.002 if method != "pg" else 0.04)
    start = time.perf_counter()
    pool = {}
    rows = []

    def assess(item, stage):
        s, a = item
        return screen.assess([vocab[j] for j in s], a, stage, obj)

    batch = 64
    for epoch in range(budget // batch):
        top = sorted(pool, key=lambda item: pool[item][0], reverse=True)[:16]
        parents = (
            [top[rng.integers(len(top))] for _ in range(batch)]
            if top and method == "evolve"
            else []
        )
        seq, lp, ent = draw(
            model, rng, batch, 7 if epoch < 5 else 14, mode == "strategy", parents
        )
        rewards = []
        for item in seq:
            dup = item in pool
            if not dup:
                pool[item] = assess(item, 0)
            rewards.append(pool[item][0] - 6 * dup)
            rows.append(
                [
                    epoch,
                    " ".join(vocab[i] for i in item[0]),
                    *item[1],
                    *pool[item],
                    int(dup),
                ]
            )
        if model:
            adv = torch.tensor(rewards, dtype=torch.float32, device=device).clamp(
                -100, 120
            )
            adv = (adv - adv.mean()) / (adv.std() + 1e-5)
            loss = -(lp * adv + 0.015 * ent).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
    elite = sorted(pool, key=lambda item: pool[item][0], reverse=True)[:16]
    dev = [assess(it, 1) for it in elite]
    chosen = int(np.argmax([d[0] for d in dev]))
    best = []
    for rank, it in enumerate(elite):
        s, a = it
        best.append(
            dict(
                method=method,
                seed=seed,
                mode=mode,
                budget=budget,
                objective=obj,
                rank=rank,
                chosen=rank == chosen,
                formula=" ".join(vocab[i] for i in s),
                **decode(a),
                cut=pool[it][3],
                train=pool[it][2],
                dev=dev[rank][2],
                dev_score=dev[rank][0],
                test=assess(it, 2)[2],
                unique=len(pool),
            )
        )
    if model and seed == 4132:
        np.savez_compressed(
            out / (key + ".npz"),
            **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()},
        )
    pd.DataFrame(best).to_csv(out / (key + ".elite"), index=False)
    pd.DataFrame(
        rows,
        columns=["epoch", "formula", *fields, "score", "n", "net", "cut", "duplicate"],
    ).to_csv(dest, index=False, compression={"method": "gzip", "mtime": 0})
    print(key, round(time.perf_counter() - start, 3), len(pool), flush=True)


if __name__ == "__main__":
    screen = Screen()
    for seed in range(4132, 4140):
        for method in sys.argv[1:]:
            for mode in ["strategy", "factor"]:
                run(screen, method, seed, mode, 1024)
