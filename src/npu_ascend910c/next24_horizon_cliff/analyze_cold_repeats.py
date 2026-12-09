"""Estimate confirmation and wall-time variability for the unchanged training recipe."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median, quantiles

from analyze_locked_geometry import clustered, read, times


def target_epoch(history, f1_floor, ce_ceiling):
    previous_pass = False
    for line in history:
        passed = line["macro_f1"] >= f1_floor and line["ce"] <= ce_ceiling
        if passed and previous_pass:
            return line["epoch"]
        previous_pass = passed
    return None


def paired_rows(path, thresholds):
    data = read(path)
    arms = data["arms"]
    if set(arms) != {"A", "B"} or arms["A"] != arms["B"]:
        raise ValueError(f"Cold configuration differs between arms: {path}")
    out = []
    for seed in data["seed_runs"]:
        if set(seed["runs"]) != {"A", "B"}:
            raise ValueError(f"Missing completed cold arm for seed {seed['seed']} in {path}")
        a, b = (seed["runs"][code] for code in ("A", "B"))
        a3, b3, a4, b4 = a["history"][2], b["history"][2], a["history"][3], b["history"][3]
        row = {
            "cohort": path.parent.name, "seed": seed["seed"], "epoch_budget": data["epochs"],
            "a_target_epoch": a["target"]["epoch"] if a["target"] else None,
            "b_target_epoch": b["target"]["epoch"] if b["target"] else None,
            "a_e34": a["e34"], "b_e34": b["e34"],
            "abs_E4_wall_difference": abs(a4["seconds"] - b4["seconds"]),
            "abs_terminal_wall_difference": abs(a["seconds"] - b["seconds"]),
            "abs_E3_f1_difference": abs(a3["macro_f1"] - b3["macro_f1"]),
            "abs_E4_f1_difference": abs(a4["macro_f1"] - b4["macro_f1"]),
            "abs_E3_wce_difference": abs(a3["ce"] - b3["ce"]),
            "abs_E4_wce_difference": abs(a4["ce"] - b4["ce"]),
            "abs_terminal_wce_difference": abs(a["history"][-1]["ce"] - b["history"][-1]["ce"]),
            **times(a, b),
        }
        for key in ("seconds_saved", "epoch_timing_seconds", "matched_runtime_seconds"):
            val = row[key]
            row[f"abs_{key}"] = abs(val) if val is not None else None
        for label, f1, ce in thresholds:
            row[f"a_{label}"] = target_epoch(a["history"], f1, ce)
            row[f"b_{label}"] = target_epoch(b["history"], f1, ce)
        if (row["a_primary"], row["b_primary"]) != (row["a_target_epoch"], row["b_target_epoch"]):
            raise ValueError(f"Cold target recompute differs for seed {seed['seed']} in {path}")
        out.append(row)
    return out


def summarize(rows, thresholds):
    if not rows:
        return {}
    stats = {}
    for key in (k for k in rows[0] if k.startswith("abs_")):
        values = [r[key] for r in rows if r[key] is not None]
        stats[key] = clustered(rows, key)
        stats[key]["p90"] = quantiles(values, n=10, method="inclusive")[8] if len(values) > 1 else None
    sensitivity = {}
    for label, f1, ce in thresholds:
        pairs = [(r[f"a_{label}"], r[f"b_{label}"]) for r in rows]
        complete = [(a, b) for a, b in pairs if a is not None and b is not None]
        shifts = [abs(a-b) for a, b in complete]
        sensitivity[label] = {
            "f1_floor": f1, "ce_ceiling": ce, "observed_pairs": len(complete),
            "one_arm_censored": sum((a is None) != (b is None) for a, b in pairs),
            "both_censored": sum(a is None and b is None for a, b in pairs),
            "different_epochs": sum(a != b for a, b in complete),
            "median_abs_epoch_shift": median(shifts) if shifts else None,
        }
    return {
        "cohorts": len({r["cohort"] for r in rows}), "seeds": len(rows),
        "a_e34_count": sum(r["a_e34"] for r in rows), "b_e34_count": sum(r["b_e34"] for r in rows),
        "e34_disagreements": sum(r["a_e34"] != r["b_e34"] for r in rows),
        "metrics": stats, "threshold_sensitivity": sensitivity,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    initial = args.worker / "01_baseline" / "RESULT.json"
    extra = sorted(args.worker.glob("*_precision_*_cold*/RESULT.json"))
    thresholds = (
        ("primary", .985, .07),
        ("f1_lower", .984, .07),
        ("f1_higher", .986, .07),
        ("ce_lower", .985, .065),
        ("ce_higher", .985, .075),
    )
    original = paired_rows(initial, thresholds)
    cold = [row for path in extra for row in paired_rows(path, thresholds)]
    if len({r["seed"] for r in original + cold}) != len(original + cold):
        raise ValueError("Cold repeat cohorts reuse a seed")
    result = {
        "initial_cold_reference": summarize(original, thresholds),
        "precision_cold_repeats": summarize(cold, thresholds),
        "scope": "Continuation job only. Threshold sensitivity is descriptive and leaves the original decision fixed.",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "COLD_CALIBRATION.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (args.output / "COLD_PAIRS.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(original[0]))
        writer.writeheader()
        writer.writerows(original + cold)
    print(json.dumps({"initial_cold_pairs": len(original), "precision_cold_pairs": len(cold)}))


if __name__ == "__main__":
    main()
