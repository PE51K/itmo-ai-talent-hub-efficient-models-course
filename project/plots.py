import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROWS = [
    ("teacher_p1", "Teacher, 1% labels"),
    ("teacher_p5", "Teacher, 5% labels"),
    ("teacher_p10", "Teacher, 10% labels"),
    ("teacher_p25", "Teacher, 25% labels"),
    ("teacher_p100", "Teacher, 100% labels"),
    ("hard_p10", "Student, CE, 10% labels"),
    ("kd_p10", "Student, KD on the 10%"),
    ("kdu_p10", "Student, KD on all texts, 10% labels"),
    ("kdu_p10_t1", "Student, KD on all texts, 10% labels, T = 1"),
    ("kdu_p10_t4", "Student, KD on all texts, 10% labels, T = 4"),
    ("kdu_p10_a1", "Student, KD on all texts, 10% labels, KL only"),
    ("kdu_p10_t4a1", "Student, KD on all texts, 10% labels, T = 4, KL only"),
    ("kdu_p10_ts1", "Student, KD on all texts, 10% labels, teacher seed 1"),
    ("kdu_p10_ts2", "Student, KD on all texts, 10% labels, teacher seed 2"),
    ("hard_kc10", "Student, CE, k-center 10%"),
    ("kdu_kc10", "Student, KD on all texts, k-center 10%"),
    ("hard_p100", "Student, CE, 100% labels"),
    ("kd_p100", "Student, KD, 100% labels"),
]
CURVE = [1, 5, 10, 25, 100]
SIZES = ["17m", "32m", "68m"]


def load(results: Path) -> dict[str, dict]:
    """
    {config: {"n": seeds, "acc": (mean, std), "f1": (mean, std)}} in %, std is None for one seed
    """
    runs = {}
    for path in sorted((results / "runs").glob("*.json")):
        if not path.stem.startswith("bench"):
            runs.setdefault(re.sub(r"_s\d+$", "", path.stem), []).append(json.loads(path.read_text()))
    configs = {}
    for name, group in runs.items():
        configs[name] = {"n": len(group)}
        for key in ["acc", "f1"]:
            v = np.array([r[key] for r in group]) * 100
            configs[name][key] = (v.mean(), v.std(ddof=1) if len(v) > 1 else None)
    # teacher seeds 1 and 2 at 1, 5, 25, 100% were trained on an RTX 4080, only their summary is in the repository
    seeds = results / "teacher_seeds.csv"
    if seeds.exists():
        with seeds.open() as f:
            for r in csv.DictReader(f):
                name, n = f"teacher_{r['subset']}", int(r["n_seeds"])
                if n > configs.get(name, {"n": 0})["n"]:
                    configs[name] = {
                        "n": n,
                        "acc": (float(r["accuracy_mean_pct"]), float(r["accuracy_sample_std_pct"])),
                        "f1": (float(r["f1_mean_pct"]), float(r["f1_sample_std_pct"])),
                    }
    return configs


def cell(config: dict, key: str) -> str:
    mean, std = config[key]
    return f"{mean:.1f}" if std is None else f"{mean:.1f} ± {std:.1f}"


def table(configs: dict) -> str:
    lines = ["| Config | Run | Accuracy, % | F1, % | Seeds |", "|---|---|---|---|---|"]
    for name, label in ROWS:
        if name in configs:
            c = configs[name]
            lines.append(f"| {label} | `{name}` | {cell(c, 'acc')} | {cell(c, 'f1')} | {c['n']} |")
    return "\n".join(lines)


def size_table(configs: dict) -> str:
    lines = ["| Student | `hard_p10`, % | `kdu_p10`, % | `hard_p100`, % |", "|---|---|---|---|"]
    for size in SIZES:
        keys = [k if size == "17m" else f"{k}_{size}" for k in ["hard_p10", "kdu_p10", "hard_p100"]]
        if any(k in configs for k in keys):
            lines.append(f"| Ettin-encoder-{size} | " + " | ".join(cell(configs[k], "acc") if k in configs else "" for k in keys) + " |")
    return "\n".join(lines)


def bench_table(results: Path) -> str:
    paths = [results / "runs" / f"{n}.json" for n in ["bench_sizes", "bench"]]
    paths = [p for p in paths if p.exists()]
    if not paths:
        return ""
    b = json.loads(paths[0].read_text())
    lines = ["| Model | Params, M | Non-embedding params, M | CPU, batch of 32, ms | T4, sentences/s |", "|---|---|---|---|---|"]
    # bench.json of the first Kaggle run is keyed by role, later ones by checkpoint
    for r in [v for v in b.values() if isinstance(v, dict) and "model" in v]:
        gpu = f"{r['gpu_sentences_per_s']:.0f}" if "gpu_sentences_per_s" in r else ""
        lines.append(f"| `{r['model']}` | {r['params'] / 1e6:.1f} | {(r['params'] - r['embedding_params']) / 1e6:.1f} | {r['cpu_batch32_s'] * 1000:.0f} | {gpu} |")
    return "\n".join(lines) + f"\n\nCPU latency with {b['cpu_threads']} PyTorch threads, GPU: {b['env']['device']}."


def curve(configs: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for prefix, label in [("teacher", "Teacher, CE"), ("hard", "Student, CE"), ("kdu", "Student, KD on all texts")]:
        points = [(p, *configs[f"{prefix}_p{p}"]["acc"]) for p in CURVE if f"{prefix}_p{p}" in configs]
        if points:
            xs, means, stds = zip(*points)
            ax.errorbar(xs, means, yerr=[s or 0 for s in stds], marker="o", ms=4, capsize=4, elinewidth=1.5, label=label)
    if "kd_p100" in configs:
        ax.axhline(configs["kd_p100"]["acc"][0], ls="--", c="gray", label="Student, KD, 100% labels")
    ax.set_xscale("log")
    ax.set_xticks(CURVE, [f"{p}%" for p in CURVE])
    ax.set_xlabel("Labeled share of the SST-2 train set")
    ax.set_ylabel("SST-2 validation accuracy, %")
    ax.set_title("Mean ± std over 3 seeds", fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    configs = load(args.results)
    (args.results / "figures").mkdir(exist_ok=True)
    curve(configs, args.results / "figures" / "label_curve.png")
    summary = table(configs) + "\n\n" + size_table(configs) + "\n\n" + bench_table(args.results)
    (args.results / "summary.md").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
