"""Copy a notebook, lowering the optimisation size set in its code cells."""
import argparse
import json
import re


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("src")
    parser.add_argument("dst")
    parser.add_argument("--topologies", default="0")
    parser.add_argument("--pop", type=int, default=8)
    parser.add_argument("--gen", type=int, default=2)
    args = parser.parse_args()
    mechs = "[" + ",".join(args.topologies.replace(",", " ").split()) + "]"
    subs = [
        (r"N_PROCESS = \d+", "N_PROCESS = 1"),
        (r"population_size = \d+", f"population_size = {args.pop}"),
        (r"n_generations = \d+", f"n_generations = {args.gen}"),
        (r"mechs = \[[0-9, ]*\]", f"mechs = {mechs}"),
    ]
    with open(args.src, encoding="utf-8") as f:
        nb = json.load(f)
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        for pattern, repl in subs:
            src = re.sub(pattern, repl, src)
        cell["source"] = src
        cell["outputs"] = []
        cell["execution_count"] = None
    with open(args.dst, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)


if __name__ == "__main__":
    main()
