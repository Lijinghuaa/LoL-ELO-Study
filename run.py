"""Recalculate from the three data tables, ignoring previous intermediate files."""

from pathlib import Path
import sys, subprocess, hashlib, csv, time

ROOT = Path(__file__).resolve().parent


def check_manifest():
    for row in (ROOT / "SHA256SUMS").read_text("utf8").splitlines():
        digest, name = row.split("  ", 1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Checksum mismatch: " + name)


def compare():
    for f in (ROOT / "expected").iterdir():
        target = ROOT / "results" / f.name
        if f.suffix == ".csv":

            def table(path):
                with path.open(encoding="utf-8-sig", newline="") as fp:
                    return list(csv.reader(fp))

            a, b = table(f), table(target)
            assert len(a) == len(b), f
            for i, (left, right) in enumerate(zip(a, b)):
                assert len(left) == len(right), i
                for x, y in zip(left, right):
                    if x != y:
                        assert abs(float(x) - float(y)) < 1.1e-6, (f.name, i + 1, x, y)
        else:
            assert f.read_text("utf8") == target.read_text("utf8"), f
        print("PASS", f.name, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    if "--check-files" in sys.argv:
        check_manifest()
        print("Checksums OK")
    elif "--compare" in sys.argv:
        compare()
    else:
        if not (ROOT / "data/games-00.jsonl.gz").exists():
            raise SystemExit(
                "Unpack the matching data bundle under data/. See README.md"
            )
        start = time.monotonic()
        for name in ("clean", "cases", "streaks", "prepare", "pairs", "verify"):
            print("Running", name, flush=True)
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-X",
                    "utf8",
                    str(ROOT / "src" / (name + ".py")),
                ],
                check=True,
            )
        compare()
        print("Finished in", round(time.monotonic() - start, 1), "seconds")
