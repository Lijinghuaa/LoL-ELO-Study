from common import *

ranks = {x["player"]: x["tier"] for x in read("rank") if x["ok"]}
anchors = defaultdict(set)
for x in read("history"):
    if x["player"] in ranks and x["distinct"] == len(x["ids"]):
        for g in x["ids"]:
            anchors[g].add(x["player"])
roles = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]
tiers = "PLATINUM EMERALD DIAMOND MASTER GRANDMASTER CHALLENGER".split()
names = {}
gs = []
finish = {}
for g in read("games"):
    ps = g["players"]
    d = g["duration"]
    if (
        not g.get("version", "").startswith("16.")
        or d < 300
        or any(
            p.get("early")
            or not all(type(p.get(k)) == int for k in ("k", "d", "a", "gold", "damage"))
            for p in ps
        )
    ):
        continue
    dic = {(p["team"], p["pos"]): p for p in ps}
    if not all((t, r) in dic for r in roles for t in (100, 200)):
        continue
    if any(p["win"] != (ps[0]["win"] == (p["team"] == ps[0]["team"])) for p in ps):
        continue
    ps = [dic[t, r] for t in (100, 200) for r in roles]
    ids = tuple(names.setdefault(p["id"], len(names)) for p in ps)
    eligible = sorted(
        (p["id"], i) for i, p in enumerate(ps) if p["id"] in anchors.get(g["game"], ())
    )
    stats = []
    for j, p in enumerate(ps):
        kills = sum(q["k"] for q in ps[j // 5 * 5 : j // 5 * 5 + 5])
        stats.append(
            (
                math.log1p((p["k"] + p["a"]) / max(1, p["d"])),
                math.log1p(60 * p["gold"] / d),
                math.log1p(60 * p["damage"] / d),
                (p["k"] + p["a"]) / max(1, kills),
            )
        )
    finish[(g["time"], d)] = g["end"]
    gs.append(
        (
            g["time"],
            d,
            ids,
            eligible,
            stats,
            int(ps[0]["win"]),
            int(g["version"].split(".")[1]),
        )
    )
del anchors
gs.sort()
print(len(gs), flush=True)
# Each past game measured against earlier samples in the same role and win/loss group.
mu = [[0.0] * 4 for _ in range(10)]
ss = [[0.0] * 4 for _ in range(10)]
ns = [0] * 10
hist = defaultdict(list)
counts = Counter()
X = []
M = []
N = []
opp = []
mem = []
raw = []
sk = 0
for t, d, ids, eligible, stats, w, patch in gs:
    chosen = None
    for p, j in eligible:
        if counts[p] >= 20 and not chosen:
            chosen = p, j
        counts[p] += 1
    if chosen:
        p, j = chosen
        pool = set(ids)
        b = []
        js = (
            [j]
            + [i for i in range(10) if i // 5 == j // 5 and i != j]
            + [i for i in range(10) if i // 5 != j // 5 and i % 5 != j % 5]
        )
        for i in js:
            a = []
            for end, others, vals in reversed(hist[ids[i]]):
                if end < t and pool.isdisjoint(others):
                    a.append(vals)
                    if len(a) == 20:
                        break
            b.append(a)
        if len(b[0]) == 20:

            def avg(a):
                return [sum(v) / len(v) for v in zip(*a)] if a else [0] * 5

            hour = 0  # time-of-day removed in public release
            M.append(
                [
                    ids[j],
                    tiers.index(ranks[p]),
                    j % 5,
                    patch,
                    hour % 24,
                    int((hour // 24 + 3) % 7 >= 5),
                    j // 5,
                    t,
                ]
            )
            X.append([avg(a) for a in b])
            N.append([len(a) for a in b])
            mem.append([ids[i] for i in js])
            raw.append([avg(b[0][:5]), avg(b[0][5:])])
        else:
            sk += 1
    for i, q in enumerate(ids):
        win = w if i < 5 else 1 - w
        k = i % 5 + 5 * win
        v = stats[i]
        n = ns[k]
        if n >= 100:
            z = tuple(
                max(
                    -4, min(4, (v[l] - mu[k][l]) / max(0.0001, math.sqrt(ss[k][l] / n)))
                )
                for l in range(4)
            )
            hist[q].append((finish[t, d], ids[:i] + ids[i + 1 :], z + (win,)))
            if len(hist[q]) > 80:
                hist[q].pop(0)
        for l, val in enumerate(v):
            diff = val - mu[k][l]
            mu[k][l] += diff / (n + 1)
            ss[k][l] += diff * (val - mu[k][l])
        ns[k] += 1
np.savez(
    out / "slots.npz",
    M=np.array(M),
    X=np.array(X),
    N=np.array(N),
    mem=np.array(mem),
    raw=np.array(raw),
)
n = np.array(N)
print(
    len(M),
    sk,
    [
        (k, int((n[:, 1:5].min(1) >= k).sum()), int((n[:, 1:5].max(1) >= k).sum()))
        for k in (1, 3, 5, 10, 20)
    ],
)
