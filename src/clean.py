from common import *


def build():
    a = np.empty((170000, 10, 10), np.int64)
    n = 0
    pid = {}
    games = {}
    finish = []
    roles = "TOP JUNGLE MIDDLE BOTTOM UTILITY".split()
    for g in read("games"):
        ps = g["players"]
        d = g["duration"]
        if (
            not g["version"].startswith("16.")
            or d < 300
            or any(
                p.get("early")
                or not all(
                    type(p.get(k)) == int
                    for k in ("k", "d", "a", "gold", "damage", "champ")
                )
                for p in ps
            )
        ):
            continue
        dic = {(p["team"], p["pos"]): p for p in ps}
        if not all((t, r) in dic for t in [100, 200] for r in roles):
            continue
        if any(p["win"] != (ps[0]["win"] == (p["team"] == ps[0]["team"])) for p in ps):
            continue
        j = 0
        for t in (100, 200):
            for r in roles:
                p = dic[t, r]
                a[n, j] = [
                    pid.setdefault(p["id"], len(pid)),
                    p["champ"],
                    p["win"],
                    p["k"],
                    p["d"],
                    p["a"],
                    p["gold"],
                    p["damage"],
                    d,
                    int(g["version"].split(".")[1]),
                ]
                j += 1
        finish.append(g["end"])
        games[g["game"]] = (n, g["time"])
        n += 1
    ts = np.array([t for j, t in games.values()])
    rank = {v["player"]: v["tier"] for v in read("rank") if v["ok"]}
    tier = "PLATINUM EMERALD DIAMOND MASTER GRANDMASTER CHALLENGER".split()
    cohort = []
    subjects = []
    i = 0
    for v in read("history"):
        p = v["player"]
        if p not in rank or len(v["ids"]) != v["distinct"]:
            continue
        seq = sorted([games[k] for k in v["ids"] if k in games], key=lambda x: x[1])
        if len(seq) < 140:
            continue
        pp = pid[p]
        ix = [10 * j + int(np.flatnonzero(a[j, :, 0] == pp)[0]) for j, t in seq[-120:]]
        cohort.append(ix)
        subjects.append(tier.index(rank[p]))
    np.savez(
        out / "derived.npz",
        end=np.array(finish),
        a=a[:n].astype("i4"),
        ts=ts,
        co=np.array(cohort),
        tier=np.array(subjects),
    )
    print(
        n,
        len(pid),
        len(cohort),
        len(np.unique(np.array(cohort) // 10)),
        Counter(a[:n, 0, 9]),
    )


if __name__ == "__main__":
    build()
