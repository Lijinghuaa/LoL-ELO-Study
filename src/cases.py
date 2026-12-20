from common import *

F = np.load(out / "derived.npz")
pid, ch, win, k, d, a, gold, dmg, dur, patch = F["a"].reshape(-1, 10).T
tier = F["tier"]
co = F["co"]
r = np.arange(len(pid)) % 5


def mean(v, key):
    return np.bincount(key, v) / np.maximum(np.bincount(key), 1)


def z(v, key):
    m = mean(v, key)
    s = np.maximum(0.00001, mean(v * v, key) - m**2) ** 0.5
    return np.clip((v - m[key]) / s[key], -3, 3)


def share(v):
    return v / np.maximum(np.repeat(v.reshape(-1, 5).sum(1), 5), 1)


kda = (k + a) / np.maximum(d, 1)
gpm = gold * 60.0 / dur
dpm = dmg * 60.0 / dur
kp = (k + a) / np.maximum(np.repeat(k.reshape(-1, 5).sum(1), 5), 1)
gs = share(gold)
ds = share(dmg)
key = r * 100 + patch
keyw = 2 * key + win
ix = r * 10000 + ch


def score(x, group):
    return sum(z(np.log1p(v), group) for v in x) / len(x)


s = score((kda, gpm, dpm), key)
sw = score((kda, gpm, dpm), keyw)


# One team leader apiece. Exact ties get equal fractions.
def lead(x):
    v = x.reshape(-1, 5)
    m = v == v.max(1, keepdims=True)
    return (m / m.sum(1, keepdims=True)).ravel()


idx = co[:, :80]
future = co[:, 80:]
res = win[idx]
W = res.mean(1)
Y = win[future].mean(1)
score_lead = lead(sw)
L = score_lead[idx]
F2 = score_lead[future]
freq = L.mean(1)
hi = freq >= 0.30
lo = W <= 0.45
target = hi & lo

# Select examples by role/champion and the narrative's counts, never by account ID.
rows = []
for i in np.flatnonzero(target):
    row = co[i]
    for label, role, champ, games in [("A", 3, 429, 47), ("B", 4, 161, 119)]:
        match = (ch[row] == champ) & (r[row] == role)
        if match.sum() != games:
            continue
        for prefix, block in [("前80", row[:80]), ("后40", row[80:]), ("合计", row)]:
            chosen = block[(ch[block] == champ) & (r[block] == role)]
            rows.append(
                [
                    label,
                    prefix,
                    len(block),
                    int(win[block].sum()),
                    float(score_lead[block].sum()),
                    len(chosen),
                    int(win[chosen].sum()),
                ]
            )
        if label == "B":
            other = (pid != pid[row[0]]) & (r == role) & (ch == champ) & (win == 0)
            rows.append(
                [
                    "其他大眼辅助",
                    "败局",
                    int(other.sum()),
                    0,
                    float(score_lead[other].sum()),
                    "",
                    "",
                ]
            )
assert len(rows) == 7
with (out / "cases.csv").open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(
        ["例子", "时期", "总局", "获胜", "自算第一", "指定英雄位置场数", "指定组合获胜"]
    )
    writer.writerows(sorted(rows))
print(len(co), target.sum(), rows)
