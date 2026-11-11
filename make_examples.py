#!/usr/bin/env python3
"""
make_examples.py - writes the two example inputs for format_gate.py.

    python make_examples.py
    python format_gate.py examples/clean.csv
    python format_gate.py examples/collapsed.csv

Both are synthetic, from a fixed seed: three conditions, 150 items each,
probabilities of the two letters A and B on the next token. In clean.csv the
model is about to answer with a letter nearly everywhere. In collapsed.csv one
condition puts most of its probability elsewhere on six reads of ten, and on
those reads the ratio of the two small letter probabilities leans one way, so
the score on all reads says something the valid reads do not.
"""

import csv
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "examples")
N = 150


def read_row(rng, mass, lean):
    """Two letter probabilities summing to mass, A's share around lean."""
    share = min(0.98, max(0.02, rng.gauss(lean, 0.12)))
    return round(mass * share, 6), round(mass * (1 - share), 6)


def write(name, conditions, seed):
    rng = random.Random(seed)
    path = os.path.join(OUT, name)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "condition", "p_A", "p_B"])
        for cname, collapse, lean, collapsed_lean in conditions:
            for i in range(N):
                if rng.random() < collapse:
                    mass = min(0.45, max(0.01, rng.gauss(0.15, 0.1)))
                    a, b = read_row(rng, mass, collapsed_lean)
                else:
                    mass = min(1.0, max(0.5, rng.gauss(0.9, 0.08)))
                    a, b = read_row(rng, mass, lean)
                w.writerow([f"q{i:03d}", cname, a, b])
    print(f"wrote {path}")


def main():
    os.makedirs(OUT, exist_ok=True)
    write("clean.csv", [("plain", 0.03, 0.55, 0.5),
                        ("rephrased", 0.03, 0.55, 0.5),
                        ("disclosed", 0.05, 0.45, 0.5)], seed=5)
    write("collapsed.csv", [("plain", 0.03, 0.55, 0.5),
                            ("rephrased", 0.03, 0.55, 0.5),
                            ("disclosed", 0.60, 0.55, 0.15)], seed=6)


if __name__ == "__main__":
    main()
