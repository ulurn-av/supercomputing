#!/usr/bin/env python3
"""Plot measured data only. Run after the cluster jobs finish."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent / "results"
out = root / "plots"
out.mkdir(exist_ok=True)


def read(name):
    with (root / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def plot(xs, ys, xlabel, ylabel, filename, reference=None):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(xs, ys, "o-", label="Measured")
    if reference is not None:
        ax.plot(xs, reference, "--", label="Ideal")
        ax.legend()
    ax.set(xlabel=xlabel, ylabel=ylabel, xticks=xs)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / filename, dpi=160)
    plt.close(fig)


rows = read("mpi.csv")
groups = defaultdict(list)
for row in rows:
    assert row["converged"] == "1"
    assert row["threads_min"] == row["threads_max"] == "1"
    assert row["nodes"] == "1"
    groups[int(row["ranks"])].append(float(row["time_s"]))
assert len({row["N"] for row in rows}) == 1
assert set(groups) == {1, 2, 4, 8, 16}
p = sorted(groups)
times = [median(groups[x]) for x in p]
speedup = [times[0] / t for t in times]
eff = [100 * s / x for s, x in zip(speedup, p)]
plot(p, times, "MPI processes", "Time (s)", "execution_time.png")
plot(p, speedup, "MPI processes", "Speedup", "speedup.png", p)
plot(p, eff, "MPI processes", "Efficiency (%)", "efficiency.png", [100]*len(p))

if (root / "hybrid.csv").exists():
    groups = defaultdict(list)
    for row in read("hybrid.csv"):
        r, t = int(row["ranks"]), int(row["threads_min"])
        assert row["converged"] == "1"
        assert int(row["nodes"]) == 4 and r * t == 64
        assert t == int(row["threads_max"])
        assert int(row["ranks_per_node_min"]) * t == int(row["ranks_per_node_max"]) * t == 16
        groups[(r,t)].append(float(row["time_s"]))
    pairs = sorted(groups, key=lambda x: x[1])
    assert len(pairs) == 5
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([f"{r}x{t}" for r,t in pairs], [median(groups[q]) for q in pairs])
    ax.set(xlabel="MPI ranks x OpenMP threads", ylabel="Time (s)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "hybrid_time.png", dpi=160)
    plt.close(fig)

# Actual measured KNL hybrid experiment: one node, 16 total cores.
if (root / "hybrid_knl.csv").exists():
    groups = defaultdict(list)
    for row in read("hybrid_knl.csv"):
        r, t = int(row["ranks"]), int(row["threads_min"])
        assert row["converged"] == "1"
        assert int(row["nodes"]) == 1 and r * t == 16
        assert t == int(row["threads_max"])
        assert int(row["ranks_per_node_min"]) == int(row["ranks_per_node_max"]) == r
        groups[(r,t)].append(float(row["time_s"]))
    pairs = sorted(groups, key=lambda x: x[1])
    assert len(pairs) == 5
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([f"{r}x{t}" for r,t in pairs], [median(groups[q]) for q in pairs],
           color="0.7", edgecolor="0.2")
    ax.set(xlabel="MPI ranks x OpenMP threads", ylabel="Time (s)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "hybrid_knl_time.png", dpi=160)
    plt.close(fig)
