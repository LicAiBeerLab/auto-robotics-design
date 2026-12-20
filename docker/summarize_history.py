"""Print evaluations, feasible designs and best rewards stored in ProblemSaver history.pkl files."""
import sys

import dill
import numpy as np


def main(paths):
    for path in paths:
        with open(path, "rb") as f:
            history = dill.load(f)
        values = np.asarray(history["F"], dtype=float)
        feasible = values[np.all(values < 0, axis=1)]
        best = (-feasible.min(axis=0)).round(4).tolist() if len(feasible) else "-"
        print(f"[history] {path}: {len(values)} evaluations, {len(feasible)} feasible, "
              f"best rewards {best}")


if __name__ == "__main__":
    main(sys.argv[1:])
