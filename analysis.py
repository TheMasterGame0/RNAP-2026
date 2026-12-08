"""Agrega results.jsonl em uma tabela para comparação"""
import json, sys
import numpy as np

METRICS = ["acc", "f1", "acc_hard", "frac_aug"]

def load(path):
    rows = [json.loads(l) for l in open(path)]
    by = {}
    for r in rows:
        by.setdefault(r["scenario"], {})[r["seed"]] = r
    return by

def summary(by):
    print(f"{'cen':4s} " + " ".join(f"{m:>16s}" for m in METRICS))
    for sc in sorted(by):
        cells = []
        for m in METRICS:
            v = np.array([r[m] for r in by[sc].values()]) * 100
            cells.append(f"{v.mean():7.2f} ± {v.std(ddof=1) if len(v) > 1 else 0:5.2f}")
        print(f"{sc:4s} " + " ".join(f"{c:>16s}" for c in cells))


if __name__ == "__main__":
    by = load(sys.argv[1] if len(sys.argv) > 1 else "results.jsonl")
    summary(by)
