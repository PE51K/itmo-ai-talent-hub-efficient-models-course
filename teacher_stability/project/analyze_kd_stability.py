from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

GROUPS = (
    ("hard_p10", "Student CE, 10% labels"),
    ("kd_p10", "Student KD, labeled 10% only"),
    ("kdu_p10", "Student KD, all texts; 10% labels"),
    ("kdu_p10_ts1", "Student KD, teacher seed 1"),
    ("kdu_p10_ts2", "Student KD, teacher seed 2"),
)
CORE = ("hard_p10", "kd_p10", "kdu_p10")
SEEDS = (0, 1, 2)


def collect(runs_dir: Path) -> dict[str, dict[int, dict]]:
    groups = {}
    for prefix, _ in GROUPS:
        rows = {}
        for seed in SEEDS:
            path = runs_dir / f"{prefix}_s{seed}.json"
            if not path.is_file():
                continue
            obj = json.loads(path.read_text(encoding="utf-8"))
            if obj.get("model") != "student" or obj.get("seed") != seed:
                raise ValueError(f"Unexpected model/seed metadata: {path}")
            if obj.get("subset") != "p10":
                raise ValueError(f"Unexpected labeled subset: {path}")
            expected_teacher = (
                None if prefix == "hard_p10"
                else "teacher_p10_s1" if prefix.endswith("ts1")
                else "teacher_p10_s2" if prefix.endswith("ts2")
                else "teacher_p10"
            )
            if obj.get("teacher") != expected_teacher:
                raise ValueError(f"Unexpected teacher in {path}")
            expected_texts = "subset" if prefix in ("hard_p10", "kd_p10") else "all"
            if obj.get("texts") != expected_texts:
                raise ValueError(f"Unexpected training texts in {path}")
            for metric in ("acc", "f1"):
                value = obj.get(metric)
                if not isinstance(value, (int, float)) or not (0 <= value <= 1):
                    raise ValueError(f"Invalid {metric} in {path}")
            rows[seed] = obj
        groups[prefix] = rows
    return groups


def stats(values: list[float]) -> tuple[float, float | None]:
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else None


def score(rows: dict[int, dict], metric: str) -> tuple[float, float | None]:
    return stats([100 * rows[s][metric] for s in sorted(rows)])


def cell(mean: float, std: float | None) -> str:
    return f"{mean:.2f} ± {std:.2f}" if std is not None else f"{mean:.2f} (1 seed)"


def paired_delta(groups: dict[str, dict[int, dict]], a: str, b: str) -> tuple[float, float]:
    common = sorted(set(groups[a]) & set(groups[b]))
    if len(common) != 3:
        raise ValueError(f"Expected 3 paired seeds for {a} and {b}")
    differences = [100 * (groups[b][s]["acc"] - groups[a][s]["acc"]) for s in common]
    return statistics.mean(differences), statistics.stdev(differences)


def make_plot(groups: dict[str, dict[int, dict]], outfile: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    names = ("CE", "KD labeled only", "KD all texts")
    means = [score(groups[k], "acc")[0] for k in CORE]
    stds = [score(groups[k], "acc")[1] or 0 for k in CORE]
    fig, ax = plt.subplots(figsize=(7.6, 4.7))
    ax.errorbar(range(3), means, yerr=stds, fmt="o", capsize=6, markersize=7)
    ax.set_xticks(range(3), names)
    ax.set_ylabel("SST-2 validation accuracy, %")
    ax.set_title("Student training stability (3 seeds, mean ± sample std)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(outfile, dpi=170)
    plt.close(fig)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze existing KD training seeds")
    parser.add_argument("--runs", required=True, type=Path, help="path to project/results/runs")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "reports")
    args = parser.parse_args()
    groups = collect(args.runs)
    missing = [f"{prefix}_s{seed}" for prefix in CORE for seed in SEEDS if seed not in groups[prefix]]
    if missing:
        parser.error("Missing core results: " + ", ".join(missing))
    args.out.mkdir(parents=True, exist_ok=True)

    csv_path = args.out / "kd_stability_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("run", "description", "n_seeds", "acc_mean_pct", "acc_std_pct", "f1_mean_pct", "f1_std_pct"))
        for key, label in GROUPS:
            rows = groups[key]
            if not rows:
                continue
            am, ast = score(rows, "acc")
            fm, fst = score(rows, "f1")
            writer.writerow((key, label, len(rows), f"{am:.4f}", f"{ast:.4f}" if ast is not None else "", f"{fm:.4f}", f"{fst:.4f}" if fst is not None else ""))

    lines = [
        "# Student KD seed stability on SST-2", "",
        "The comparison uses the existing validation results for Ettin-encoder-17m, with the same fixed labeled 10% subset and student training seeds 0, 1, and 2. The original student runs are not retrained.", "",
        "| Method | Accuracy, % | F1, % | Seeds |", "|---|---:|---:|---:|",
    ]
    for key, label in GROUPS:
        rows = groups[key]
        if not rows:
            continue
        am, ast = score(rows, "acc")
        fm, fst = score(rows, "f1")
        lines.append(f"| {label} | {cell(am, ast)} | {cell(fm, fst)} | {len(rows)} |")

    ce_kdu, ce_kdu_std = paired_delta(groups, "hard_p10", "kdu_p10")
    kd_kdu, kd_kdu_std = paired_delta(groups, "kd_p10", "kdu_p10")
    ce_std = score(groups["hard_p10"], "acc")[1]
    kd_std = score(groups["kd_p10"], "acc")[1]
    kdu_std = score(groups["kdu_p10"], "acc")[1]
    lines += [
        "", "## Interpretation", "",
        f"Using all training texts for distillation improves mean accuracy over CE by {ce_kdu:+.2f} percentage points (sample std of paired differences: {ce_kdu_std:.2f}).",
        f"Compared with KD on the labeled 10% only, the gain is {kd_kdu:+.2f} percentage points (sample std of paired differences: {kd_kdu_std:.2f}).",
        f"Accuracy sample std is {ce_std:.2f} points for CE, {kd_std:.2f} for labeled-only KD, and {kdu_std:.2f} for KD on all texts. Lower observed std indicates less run-to-run variation in this sample, not guaranteed robustness.",
        "", "## Limitations", "",
        "Only three student seeds are available. The labeled subset is fixed, so this estimates training-seed variability, not data-selection variability. All results are SST-2 validation scores, not hidden test scores. Student KD using only labeled texts does not show an accuracy gain over CE in these runs. No statistical significance is claimed.",
    ]
    if groups["kdu_p10_ts1"] and groups["kdu_p10_ts2"]:
        lines.extend(("", "The table also reports KDU trained using teacher seed 1 and teacher seed 2, separating teacher-checkpoint choice from student-seed variation descriptively."))
    image_path = args.out / "kd_stability.png"
    if make_plot(groups, image_path):
        lines += ["", "![Student KD stability](kd_stability.png)"]
    report_path = args.out / "kd_stability.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved: {csv_path}")
    print(f"Saved: {report_path}")
    if image_path.is_file():
        print(f"Saved: {image_path}")
    for key, label in GROUPS:
        if groups[key]:
            am, ast = score(groups[key], "acc")
            print(f"{label}: {cell(am, ast)}% (n={len(groups[key])})")


if __name__ == "__main__":
    main()
