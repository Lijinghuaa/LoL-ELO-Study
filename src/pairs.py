from common import *

f = np.load(out / "derived.npz")
a = f["a"]
ts = f["ts"]
end = f["end"]
ids = a[:, :, 0].tolist()
pid, ch, w, k, d, ass, gold, dmg, dur, patch = a.reshape(-1, 10).T
stat = np.stack(
    [
        100.0 * w,
        (k + ass) / np.maximum(d, 1),
        60.0 * gold / dur,
        60.0 * dmg / dur,
        100.0 * (k + ass) / np.maximum(1, np.repeat(k.reshape(-1, 5).sum(1), 5)),
    ],
    1,
)
s = np.load(out / "slots.npz")
M = s["M"]
X = s["X"]
N = s["N"]
mem = s["mem"]
score = X[:, 0, :4].mean(1)
c25, c10 = np.quantile(score, [0.75, 0.9])
# Use the same target and the same score thresholds as the original study.
pick = np.flatnonzero((np.minimum(N[:, 1:5], N[:, 5:]).max(1) >= 1))
idx = defaultdict(list)
for j in pick:
    idx[(M[j, 7], M[j, 6], mem[j, 1], mem[j, 2])].append(j)
hist = defaultdict(list)
counts = np.zeros(10, int)
H = np.full((len(pick), 9, 20), -1, dtype="i4")
J = []
G = []
for gi in np.argsort(ts, kind="stable"):
    row = ids[gi]
    day = ts[gi]
    for side in (0, 1):
        z = 5 * side
        for u, v in [(1, 2), (0, 2), (0, 1)]:
            for j in idx.get((day, side, row[z + u], row[z + v]), ()):
                r = M[j, 2]
                cols = (
                    [z + r]
                    + [z + i for i in range(5) if i != r]
                    + [5 - z + i for i in range(5) if i != r]
                )
                if not np.array_equal(mem[j], [row[t] for t in cols]):
                    continue
                pool = set(row)
                assert len(pool) == 10
                for l, o in enumerate(cols):
                    n = 0
                    for q in reversed(hist[row[o]]):
                        prev = q // 10
                        if end[prev] < ts[gi] and not any(
                            p in pool and p != row[o] for p in ids[prev]
                        ):
                            H[len(J), l, n] = q
                            n += 1
                            if n == 20:
                                break
                    assert n == N[j, l]
                J.append(j)
                G.append(gi)
    for l, p in enumerate(row):
        key = l % 5 + 5 * w[gi * 10 + l]
        if counts[key] >= 100:
            h = hist[p]
            h.append(gi * 10 + l)
            if len(h) > 80:
                h.pop(0)
        counts[key] += 1
assert len(set(G)) == len(pick) and np.array_equal(np.sort(J), pick)
G = np.asarray(G)
J = np.asarray(J)
P = mem[J, 0]
R = M[J, 2]
S = M[J, 6]
O = np.array([[i for i in range(5) if i != r] for r in R])
cols = np.column_stack([5 * S + R, 5 * S[:, None] + O, 5 * (1 - S[:, None]) + O])
target = 10 * G[:, None] + cols
nn = N[J]
minpair = np.minimum(nn[:, 1:5], nn[:, 5:])


def compute(cap=20, matched=False):
    n = np.minimum(nn, cap)
    if matched:
        n[:, 1:5] = n[:, 5:] = np.minimum(n[:, 1:5], n[:, 5:])
    vals = np.zeros((len(J), 9, 9))
    for l in range(cap):
        b, t = np.where(n > l)
        h = H[b, t, l]
        cur = target[b, t]
        assert (
            (h >= 0).all()
            and (pid[h] == pid[cur]).all()
            and (end[h // 10] < ts[cur // 10]).all()
        )
        vals[b, t, :5] += stat[h]
        vals[b, t, 5] += 100.0 * ((ch[h] == ch[cur]) & (h % 5 == cur % 5))
        vals[b, t, 6] += 100.0 * (h % 5 == cur % 5)
    vals[:, :, :7] /= np.maximum(n[:, :, None], 1)
    vals[:, :, 7] = X[J, :, :4].mean(2) if not matched else np.nan
    vals[:, :, 8] = n
    return vals


V = compute()
assert np.allclose(V[:, :, 0], 100 * X[J, :, 4])
W = compute(matched=True)
high = V[:, 0, 1] >= 4
all8 = minpair.min(1) >= 3
assert len(M) == 138331
print("candidate", len(a), len(M), c25, c10, len(J), np.bincount((minpair >= 3).sum(1)))
labels = [
    "胜率(%)",
    "逐局平均KDA",
    "分均经济",
    "分均英雄伤害",
    "参团率(%)",
    "本局英雄和分路使用率(%)",
    "本局分路使用率(%)",
    "综合分",
    "人均可见场数",
]
summary = [
    [
        "条件",
        "不同对局",
        "目标账号",
        "对位对数",
        "指标",
        "己方",
        "敌方",
        "己方减敌方",
        "近似95%下限",
        "近似95%上限",
    ]
]


def report(tag, mask, valid=None, arr=V, verbose=1, byuser=False):
    if valid is None:
        valid = minpair >= 3
    keep = mask & valid.any(1)
    low = arr[keep, 1:5]
    opp = arr[keep, 5:9]
    pairs = valid[keep]
    avg = lambda v: (v * pairs[:, :, None]).sum(1) / pairs.sum(1)[:, None]
    A = avg(low)
    B = avg(opp)
    ids0 = P[keep]
    un, inv, cnt = np.unique(ids0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    weight = np.ones(len(A)) / len(A) if not byuser else 1 / (len(un) * cnt[inv])
    av = lambda x: weight @ x
    D = A - B
    tmp = np.zeros((len(un), D.shape[1]))
    np.add.at(tmp, inv, (D - av(D)) * weight[:, None])
    hw = 1.96 * np.linalg.norm(tmp, axis=0) * np.sqrt(len(un) / (len(un) - 1))
    val = np.stack([av(A), av(B), av(D), av(D) - hw, av(D) + hw], 1)
    if verbose:
        print(
            tag,
            len(A),
            len(un),
            pairs.sum(),
            np.round(val if verbose == 2 else val[[0, 1, 4, 7]], 4),
        )
    for lab, values in zip(labels, val):
        if np.isfinite(values).all():
            summary.append(
                [tag, len(A), len(un), pairs.sum(), lab, *np.round(values, 6)]
            )
    return keep


base = np.ones(len(J), bool)
quality = score[J] >= c10
q = np.searchsorted(np.quantile(score, [0.25, 0.50, 0.75]), score[J], side="right")
for tag, valid, mask in [
    ("可比对位", minpair >= 3, base),
    ("四路齐全", minpair >= 2, minpair.min(1) >= 2),
]:
    for i in range(4):
        report(tag + "Q" + str(i + 1), mask & (q == i), valid, verbose=0)
with (out / "quartiles.csv").open("w", encoding="utf-8-sig", newline="") as fp:
    csv.writer(fp).writerows(summary)

summary = summary[:1]
base = q == 3
for n in (2, 3, 5, 10):
    for m in (1, 4):
        valid = minpair >= n
        ok = (valid.sum(1) >= m) & base
        for lab, mask in [("总体", ok), ("高KDA", ok & high)]:
            if mask.sum() >= 15:
                report(f"{lab}-{n}-{m}", mask, valid, verbose=0)
                report(f"{lab}等历史-{n}-{m}", mask, valid, arr=W, verbose=0)
with (out / "sensitivity.csv").open("w", encoding="utf-8-sig", newline="") as fp:
    csv.writer(fp).writerows(summary)
# Direct inspection of each same-role pair. G indexes cleaned games, not public game IDs.
np.savez_compressed(
    out / "pair_audit.npz",
    game_index=G,
    quartile=q + 1,
    roles=O,
    history=H,
    counts=nn,
    stats=V,
    slots=target,
)
