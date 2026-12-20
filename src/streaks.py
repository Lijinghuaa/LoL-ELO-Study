from common import *

ranks = {r["player"]: r["tier"] for r in read("rank") if r["ok"]}
h = defaultdict(set)
for r in read("history"):
    if r["player"] in ranks and r["distinct"] == len(r["ids"]):
        for g in r["ids"]:
            h[g].add(r["player"])
roles = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]
a = defaultdict(list)
valid = 0


def cmp(x, y):
    return (x > y) - (x < y)


for g in read("games"):
    if (
        g["game"] not in h
        or not g.get("version", "").startswith("16.")
        or g["duration"] < 300
    ):
        continue
    ps = g["players"]
    if any(
        p.get("early")
        or p.get("pos") not in roles
        or not all(type(p.get(k)) == int for k in ("k", "d", "a", "gold", "damage"))
        for p in ps
    ):
        continue
    d = {(p["team"], p["pos"]): p for p in ps}
    if not all((t, r) in d for r in roles for t in [100, 200]):
        continue
    if any(p["win"] != (ps[0]["win"] == (p["team"] == ps[0]["team"])) for p in ps):
        continue
    valid += 1
    for p in ps:
        if p["id"] in h[g["game"]]:
            a[p["id"]].append((g["time"], g["game"], int(p["win"])))
order = []
person = []
wins = []
seen = set()
keep = []
for pid, p in enumerate(sorted(a)):
    for i, (t, g, y) in enumerate(sorted(a[p])):
        person.append(pid)
        order.append(i)
        wins.append(y)
        keep.append(i >= 20 and g not in seen)
        if i >= 20:
            seen.add(g)
person, order, wins = map(np.array, (person, order, wins))
ix = np.flatnonzero(keep)


def runs(w):
    # preceding wins since last loss or start of player
    n = np.arange(len(w))
    return n - np.maximum.accumulate(
        np.where((order == 0) | (np.roll(w, 1) == 0), n, 0)
    )


def rates(w):
    r = runs(w)[ix]
    y = w[ix]
    return np.array([y[r == k].mean() for k in range(1, 8)])


r = runs(wins)[ix]
p = person[ix]
y = wins[ix]
obs = rates(wins)
lines = [
    "# 刚好连胜 N 场之后的下一局胜率",
    "",
    f"共 {len(ix):,} 场去重目标比赛，{len(np.unique(p))} 位观察对象。基准胜率 {y.mean():.2%}。每人先保留至少 20 场历史用于判定连胜。只看可见有效单双排，重开和缺失可能打断真实序列。",
    "",
    "|刚好连胜|下一场胜场/场数|玩家数|胜率|按玩家聚类的近似 95% 区间|至少 N 连胜后的胜率|",
    "|---|---:|---:|---:|---|---:|",
]
for k in range(1, 11):
    m = r == k
    rate = y[m].mean()
    u = np.bincount(p[m], y[m] - rate)
    half = 1.96 * np.linalg.norm(u) / m.sum()
    lines.append(
        f"|{k}|{y[m].sum()}/{m.sum()}|{len(set(p[m]))}|{rate:.2%}|[{rate-half:.2%}, {rate+half:.2%}]|{y[r>=k].mean():.2%}|"
    )
lines += [
    "",
    "刚好 N 连胜需要本段连胜前一场为负，至少 N 连胜则允许更长的连胜。另一位同局玩家不再重复计该局。各组的玩家构成和继续排位的选择不同，不能将行间胜率差解释为连胜的因果效应。",
]
(out / "streaks.md").write_text("\n".join(lines), encoding="utf8")
print("\n".join(lines))
