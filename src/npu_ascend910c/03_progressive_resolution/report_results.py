"""Read back the four-card study, verify raw metrics, and summarize paired time to quality."""

import argparse
import csv
import json
from math import isclose
from pathlib import Path
from statistics import fmean, median

from analyze_precision import read_json, require, validate_manifest
from confirm_spatial import ARMS, ORDERS, SEEDS, analyze


LABELS = {"A": "224 throughout", "B": "1+7", "D": "2+6"}


def same_result(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same_result(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(same_result(a, b) for a, b in zip(left, right))
    if isinstance(left, float):
        # Worker and local Python versions use different float summation in macro-F1 recomputation.
        return isclose(left, right, rel_tol=0, abs_tol=1e-14)
    return left == right


def audit(raw):
    validate_manifest(raw)
    allocation = read_json(raw / "allocation.json")
    require([r["seed"] for r in allocation] == list(SEEDS) and
            ["".join(r["order"]) for r in allocation] == list(ORDERS), "Wrong seed cohort or order")
    require(len({r["die"]["physical_card"] for r in allocation}) == 4 and
            all(r["partner"]["physical_card"] == r["die"]["physical_card"] and
                r["partner"]["chip"] != r["die"]["chip"] for r in allocation), "Wrong physical card allocation")
    require(len(list(raw.glob("seed_*/*/receipt.json"))) == 12, "Incomplete result tree")
    o = json.loads(json.dumps(analyze(raw, allocation)))
    require(same_result(o, read_json(raw / "ANALYSIS.json")), "Worker and local results disagree")
    export = []
    for seed in o["seeds"]:
        for arm in ARMS:
            payload = read_json(raw / f"seed_{seed}" / arm / "receipt.json")
            history = []
            for row in payload["history"]:
                sizes, means = row["validation_ce_batch_sizes"], row["validation_ce_batch_means"]
                ce = sum(mean * size for mean, size in zip(means, sizes)) / sum(sizes)
                legacy = fmean(means)
                require(isclose(ce, row["validation_ce"], abs_tol=1e-12) and
                        isclose(legacy, row["validation_ce_legacy_batch_mean"], rel_tol=2e-7, abs_tol=1e-8),
                        "Independent CE readback disagrees")
                row_out = {"seed": seed, "arm": arm, "epoch": row["epoch"],
                           "training_edge": row["training_edge"], "validation_ce_weighted": ce,
                           "validation_ce_legacy": row["validation_ce_legacy_batch_mean"],
                           "macro_f1": o["seeds"][seed][arm]["validation"][row["epoch"] - 1]["macro_f1"],
                           "elapsed_seconds": row["elapsed_since_launch_seconds"]}
                row_out["qualifies"] = ce <= .07 and row_out["macro_f1"] >= .985
                history.append(row_out)
            confirmed = next((right for left, right in zip(history, history[1:])
                              if left["qualifies"] and right["qualifies"]), None)
            reported = o["seeds"][seed][arm]["target"]
            require(reported == ({"epoch": confirmed["epoch"], "seconds": confirmed["elapsed_seconds"]}
                                  if confirmed else None), "Independent target readback disagrees")
            export.extend(history)
    require(len(export) == 96, "Unexpected number of epoch records")
    return o, export


def report(o):
    s, seed_runs = o["summary"], o["seeds"]
    lines = [
        "# One-epoch 160-to-224 switch on four Ascend 910C cards",
        "",
        "Each of four new seeds completed all three eight-epoch schedules on one die of its assigned card. "
        "All validation used 224×224. The target required macro-F1 ≥ 0.985 and sample-weighted CE ≤ 0.07 "
        "for two successive validations. Time was measured from trainer start through the second qualifying validation.",
        "",
        "| Schedule | E3 macro-F1 passes | E3 and E4 both qualify | First confirmation by E4 | Confirmed within 8 epochs | Median E8 run time (s) | E8 paired quality vs A |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in s["arms"].items():
        quality = "Reference" if k == "A" else f"{v['e8_quality_pass_count']}/4"
        lines.append(f"| {LABELS[k]} | {v['e3_macro_f1_passes']}/4 | {v['e3_e4_confirmations']}/4 | "
                     f"{v['by_e4_confirmations']}/4 | {v['target_count']}/4 | {v['median_whole_seconds']:.2f} | {quality} |")
    lines += ["", "| Seed | 224 confirmation (epoch, s) | 1+7 confirmation (epoch, s) | 2+6 confirmation (epoch, s) |",
              "|---:|---:|---:|---:|"]
    for seed, rows in seed_runs.items():
        cells = []
        for k in ARMS:
            mark = rows[k]["target"]
            cells.append(f"{mark['epoch']}, {mark['seconds']:.2f}" if mark else "Unconfirmed")
        lines.append(f"| {seed} | {' | '.join(cells)} |")
    lines += ["", "| Seed | 224 E8 wall time (s) | 1+7 E8 wall time (s) | 2+6 E8 wall time (s) | 1+7 E3 macro-F1 | 1+7 E3 weighted CE | 1+7 E4 macro-F1 | 1+7 E4 weighted CE |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for seed, rows in seed_runs.items():
        a, b, d = (rows[k]["whole_seconds"] for k in ARMS)
        e3, e4 = rows["B"]["validation"][2:4]
        lines.append(f"| {seed} | {a:.2f} | {b:.2f} | {d:.2f} | "
                     f"{e3['macro_f1']:.6f} | {e3['ce']:.6f} | {e4['macro_f1']:.6f} | {e4['ce']:.6f} |")
    lines += ["", "| Paired contrast | Median end-to-end speedup | Pairs with both targets | Median time-to-target speedup | Median target seconds saved |",
              "|---|---:|---:|---:|---:|"]
    for name, data in s["contrasts"].items():
        left, _, right = name.split("_")
        coverage = data["paired_target_coverage"]
        ratio = f"{data['median_paired_target_speedup']:.3f}×" if coverage else "—"
        saving = f"{data['median_paired_target_seconds_saved']:.2f}" if coverage else "—"
        lines.append(f"| {LABELS[left]} vs {LABELS[right]} | {data['median_paired_e2e_speedup']:.3f}× | "
                     f"{coverage}/4 | {ratio} | {saving} |")
    changes = sum(row["target"] != row["legacy_target"] for arms in seed_runs.values() for row in arms.values())
    e3 = [r["B"]["validation"][2] for r in seed_runs.values()]
    e4 = [r["B"]["validation"][3] for r in seed_runs.values()]
    lines += ["", f"For 1+7, {sum(v['ce'] <= .07 for v in e3)} of 4 seeds passed the weighted CE cutoff in epoch 3 "
              f"and {sum(v['macro_f1'] >= .985 for v in e3)} passed the macro-F1 cutoff. "
              f"In epoch 4, {sum(v['ce'] <= .07 and v['macro_f1'] >= .985 for v in e4)} passed both cutoffs in that epoch.",
              "", "At epoch 8, the median paired differences for 1+7 versus full 224 were "
              f"{median(r['B']['ce'] - r['A']['ce'] for r in seed_runs.values()):+.6f} in sample-weighted CE "
              f"and {100 * median(r['B']['macro_f1'] - r['A']['macro_f1'] for r in seed_runs.values()):+.3f} "
              "percentage points in macro-F1.",
              ""]
    for seed, rows in seed_runs.items():
        item = rows["B"]
        if not item["quality_pass"]:
            lines.append(f"At epoch 8, seed {seed} missed the paired terminal quality gate. "
                         f"Its CE increased by {item['ce_increase']:.6f}, macro-F1 fell by "
                         f"{100 * item['macro_f1_drop']:.3f} percentage points, and its largest class recall "
                         f"drop was {100 * item['worst_recall_drop']:.3f} points.")
    lines += [
              "", f"Switching between the weighted and legacy CE changed the first confirmation in {changes} of the 12 runs.",
              "", "All 96 per-epoch measurements are in EPOCH_METRICS.csv. The raw logs and receipts retain "
              "both CE definitions, the batch counts needed for recomputation, the confusion matrices and the seed bindings."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("result_dir", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    result, rows = audit(args.result_dir)
    args.output.mkdir(exist_ok=True)
    (args.output / "REPORT.md").write_text(report(result), encoding="utf-8")
    with (args.output / "EPOCH_METRICS.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
