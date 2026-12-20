from pathlib import Path
from collections import defaultdict, Counter
import gzip, json, math, csv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / "results"
out.mkdir(exist_ok=True)


def read(n):
    with gzip.open(ROOT / "data" / (n + ".jsonl.gz"), "rt", encoding="utf8") as f:
        for l in f:
            yield json.loads(l)
