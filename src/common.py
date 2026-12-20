from pathlib import Path
from collections import defaultdict, Counter
import gzip, json, math, csv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / "results"
out.mkdir(exist_ok=True)


def read(n):
    files = [n + ".jsonl.gz"]
    if n == "games":
        files = [f"games-{i:02d}.jsonl.gz" for i in range(12)]
    for name in files:
        with gzip.open(ROOT / "data" / name, "rt", encoding="utf8") as f:
            for line in f:
                yield json.loads(line)
