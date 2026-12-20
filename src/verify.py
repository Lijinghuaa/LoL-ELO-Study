from common import *

ranks = list(read("rank"))
assert len(ranks) == 1002
for row in ranks:
    assert row["ok"] == (
        row["tier"] in "PLATINUM EMERALD DIAMOND MASTER GRANDMASTER CHALLENGER".split()
        and row["n"] >= 20
        and row["left"] == 0
    )
assert len({g["game"] for g in read("games")}) == 168536
a = np.load(out / "derived.npz")
assert a["a"].shape == (163873, 10, 10) and a["co"].shape == (784, 120)
d = np.load(out / "pair_audit.npz")
q = d["quartile"]
n = d["counts"]
ok = np.minimum(n[:, 1:5], n[:, 5:]) >= 3
assert ok.sum() == 119959 and ok.any(1).sum() == 65892
assert (ok.any(1) & (q == 4)).sum() == 15625
assert ok[q == 4].sum() == 28238
assert ((n[:, 1:].min(1) >= 2) & (q == 4)).sum() == 2147
assert len(set(d["game_index"])) == len(q)
assert (n[:, 0] == 20).all()
print(
    "PASS inclusion rules, raw game count, cleaned shape, case cohort, pair counts, unique targets"
)
