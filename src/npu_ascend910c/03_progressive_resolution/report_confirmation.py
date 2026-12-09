"""Independently audit the completed spatial trial and export the primary paired contrast."""

import argparse
from datetime import datetime
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median

from analyze_precision import read_json, require, validate_manifest, validated_metrics

ARMS = {"A": (224,) * 8, "B": (160,) * 8, "C": (192,) * 8, "D": (160,) * 4 + (224,) * 4}
SEEDS = {2026120831, 2026120832, 2026120833, 2026120834}
SPLIT = {"validation_samples": 10004, "validation_classes": 9}


def sustained_target(history, key):
    for a, b in zip(history, history[1:]):
        if all(row[f"f1_{key}"] >= .985 and row[f"ce_{key}"] <= .07 for row in (a, b)):
            return b[f"elapsed_{key}_s"]
    return None


def audit(root):
    validate_manifest(root)
    allocation = read_json(root / "allocation.json")
    require({row["seed"] for row in allocation} == SEEDS and len(allocation) == 4,
            "A pre-specified seed is missing or duplicated")
    cards = {row["die"]["physical_card"] for row in allocation}
    require(len(cards) == 4, "Expected four distinct physical cards")
    require(all(row["die"]["physical_card"] == row["partner"]["physical_card"] and
                row["die"]["chip"] != row["partner"]["chip"] for row in allocation), "Invalid die mapping")
    complete = read_json(root / "ANALYSIS.json")
    contrasts = []
    for binding in sorted(allocation, key=lambda row: row["seed"]):
        seed, order = binding["seed"], binding["order"]
        require(set(order) == set(ARMS) and len(order) == len(ARMS), "Missing arm or repeated arm")
        folder = root / f"seed_{seed}"
        exits = read_json(folder / "exits.json")
        require([row["arm"] for row in exits] == order and all(row["exit_code"] == 0 for row in exits),
                f"Unsuccessful run in {seed}")
        start = [datetime.fromisoformat(row["start_utc"]) for row in exits]
        end = [datetime.fromisoformat(row["end_utc"]) for row in exits]
        require(all(s < e for s, e in zip(start, end)) and all(a <= b for a, b in zip(end, start[1:])),
                f"Overlapping paired runs in {seed}")
        receipts = {arm: read_json(folder / arm / "receipt.json") for arm in order}
        ref = receipts["A"]
        for arm, run in receipts.items():
            require((run["seed"], run["mode"], run["evaluation_edge"], run["visible_devices"],
                     run["timing_eligible"]) == (seed, "full", 224, 1, True), "Unexpected execution metadata")
            require(tuple(row["training_edge"] for row in run["history"]) == ARMS[arm],
                    f"Training geometry differs for {seed}/{arm}")
            for key in ("initial_head_sha256", "dataset_sha256", "cache_manifest_sha256",
                        "weights_sha256", "normalization", "optimizer", "env", "torch", "torch_npu"):
                require(run[key] == ref[key], f"Paired binding {key} differs for {seed}/{arm}")
            for reference, candidate in zip(ref["history"], run["history"]):
                require(all(candidate[k] == reference[k] for k in
                            ("epoch", "order_sha256", "examples", "updates", "last_batch", "lr")),
                        f"Paired sample order or work budget differs for {seed}/{arm}")
                require((candidate["examples"], candidate["updates"], candidate["last_batch"]) ==
                        (89996, 1407, 12), f"Wrong sample count for {seed}/{arm}")

        left, right = receipts["A"], receipts["D"]
        epoch_rows = []
        for x, y in zip(left["history"], right["history"]):
            a, d = validated_metrics(x, SPLIT), validated_metrics(y, SPLIT)
            require(a["support"] == d["support"], f"Validation membership differs for seed {seed}")
            epoch_rows.append({"epoch": x["epoch"], "training_edge_A": x["training_edge"],
                               "training_edge_D": y["training_edge"],
                               "ce_A": a["ce"], "ce_D": d["ce"], "f1_A": a["macro_f1"],
                               "f1_D": d["macro_f1"], "loop_A_s": x["training_loop_seconds"],
                               "loop_D_s": y["training_loop_seconds"],
                               "elapsed_A_s": x["elapsed_since_launch_seconds"],
                               "elapsed_D_s": y["elapsed_since_launch_seconds"],
                               "max_recall_drop": max(u - v for u, v in zip(a["recall"], d["recall"]))})
        last = epoch_rows[-1]
        whole_a, whole_d = left["elapsed_seconds"], right["elapsed_seconds"]
        require(all(isfinite(v) and v > 0 for v in (whole_a, whole_d)), "Invalid wall time")
        ratio = whole_a / whole_d
        loop_speedup = sum(row["loop_A_s"] for row in epoch_rows) / sum(row["loop_D_s"] for row in epoch_rows)
        time_a, time_d = sustained_target(epoch_rows, "A"), sustained_target(epoch_rows, "D")
        target_speedup = time_a / time_d if time_a is not None and time_d is not None else None
        ce_delta, f1_delta = last["ce_D"] - last["ce_A"], last["f1_D"] - last["f1_A"]
        passed = (ce_delta <= max(.01, .05 * last["ce_A"]) and f1_delta >= -.005 and
                  last["max_recall_drop"] <= .05)
        reported = complete["seeds"][str(seed)]["D"]
        require(isclose(ratio, reported["whole_speedup"], rel_tol=1e-12) and
                isclose(loop_speedup, reported["loop_speedup"], rel_tol=1e-12) and
                target_speedup == reported["target_speedup"] and
                passed == reported["quality_pass"], "Worker summary disagrees with independent analysis")
        contrasts.append({"seed": seed, "physical_card": binding["die"]["physical_card"],
                          "order": "".join(order), "whole_A_s": whole_a, "whole_D_s": whole_d,
                          "whole_speedup": ratio, "loop_speedup": loop_speedup,
                          "target_A_s": time_a, "target_D_s": time_d, "target_speedup": target_speedup,
                          "delta_CE_D_minus_A": ce_delta,
                          "delta_macro_F1_D_minus_A": f1_delta, "quality_pass": passed,
                          "epoch_rows": epoch_rows})

    ratios = [item["whole_speedup"] for item in contrasts]
    mid = median(ratios)
    faster = sum(ratio > 1 for ratio in ratios)
    quality = sum(item["quality_pass"] for item in contrasts)
    targets = [item["target_speedup"] for item in contrasts if item["target_speedup"] is not None]
    epoch_delta = [{
        "epoch": e + 1,
        "median_CE_D_minus_A": median(p["epoch_rows"][e]["ce_D"] - p["epoch_rows"][e]["ce_A"] for p in contrasts),
        "median_macro_F1_D_minus_A": median(p["epoch_rows"][e]["f1_D"] - p["epoch_rows"][e]["f1_A"] for p in contrasts),
    } for e in range(8)]
    return {"primary_comparison": "D (160, then 224) versus A (224 throughout)",
            "end_to_end_definition": "Trainer elapsed seconds including setup, 8 epochs and validation",
            "median_paired_speedup": mid, "range_paired_speedup": [min(ratios), max(ratios)],
            "median_paired_loop_speedup": median(item["loop_speedup"] for item in contrasts),
            "median_paired_target_speedup": median(targets) if targets else None,
            "paired_target_coverage": len(targets), "paired_epoch_deltas": epoch_delta,
            "median_seconds_saved": median(item["whole_A_s"] - item["whole_D_s"] for item in contrasts),
            "median_delta_CE_D_minus_A": median(item["delta_CE_D_minus_A"] for item in contrasts),
            "median_delta_macro_F1_D_minus_A": median(item["delta_macro_F1_D_minus_A"] for item in contrasts),
            "faster_pairs": faster, "quality_pass_pairs": quality, "eligible": mid >= 1.10 and
            faster >= 3 and quality == 4, "worker_selected_arm": complete["selected_arm"],
            "worker_all_arm_summary": complete["summary"], "pairs": contrasts, "test_split_used": False}


def markdown(result):
    rows = [
        "# Four-card input-size replication",
        "",
        "The primary paired comparison is the 160-to-224 schedule against 224 throughout. Each seed ran both schedules on the same die. "
        "Both use the frozen resident-input BF16 ResNet-18 recipe on PathMNIST-128 with fused AdamW. "
        "All validation used 224×224. End-to-end time includes setup, eight training epochs and validation.",
        "",
        f"The median paired end-to-end speedup was **{result['median_paired_speedup']:.3f}×**. "
        f"{result['faster_pairs']} of 4 runs were faster and {result['quality_pass_pairs']} of 4 passed the frozen terminal quality gates.",
        "",
        "| Seed | A time (s) | D time (s) | Speedup | A CE | D CE | A macro-F1 (%) | D macro-F1 (%) | Gate |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for pair in result["pairs"]:
        e = pair["epoch_rows"][-1]
        gate = "Pass" if pair["quality_pass"] else "Fail"
        rows.append(f"| {pair['seed']} | {pair['whole_A_s']:.3f} | {pair['whole_D_s']:.3f} | "
                    f"{pair['whole_speedup']:.3f}× | {e['ce_A']:.6f} | {e['ce_D']:.6f} | "
                    f"{e['f1_A'] * 100:.3f} | {e['f1_D'] * 100:.3f} | {gate} |")
    e4, e5, e8 = [result["paired_epoch_deltas"][i] for i in (3, 4, 7)]
    rows += ["",
             f"The paired median CE difference was {e4['median_CE_D_minus_A']:+.5f} at epoch 4, "
             f"{e5['median_CE_D_minus_A']:+.5f} in the first epoch restored to 224×224, "
             f"and {e8['median_CE_D_minus_A']:+.5f} at epoch 8. "
             f"The final median paired macro-F1 difference was {100 * e8['median_macro_F1_D_minus_A']:+.3f} percentage points.",
             "",
             "The sustained quality target required macro-F1 of at least 0.985 and CE of at most 0.07 for two consecutive epochs."]
    if result["median_paired_target_speedup"] is not None:
        rows.append(f"The paired median time-to-target speedup was {result['median_paired_target_speedup']:.3f}× "
                    f"among {result['paired_target_coverage']} of 4 pairs that reached the target in both runs.")
    rows += ["",
             "| Candidate vs A | Median end-to-end speedup | Median training-loop speedup | Terminal quality pass |",
             "|---|---:|---:|---:|"]
    labels = {"B": "160 throughout", "C": "192 throughout", "D": "160 for four epochs, then 224"}
    for arm, label in labels.items():
        data = result["worker_all_arm_summary"][arm]
        rows.append(f"| {label} | {data['whole_speedup']:.3f}× | {data['loop_speedup']:.3f}× | "
                    f"{data['quality_pass_count']}/4 |")
    rows += ["", "The source tree contains the logs, confusion matrices, per-epoch timings and terminal receipts from all four arms and seeds. "
             "The JSON analysis includes every epoch and identifies the first 224×224 training epoch after the switch."]
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw_results", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    result = audit(args.raw_results)
    args.output.mkdir(exist_ok=True)
    (args.output / "PRIMARY_CONTRAST.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                                     encoding="utf-8")
    (args.output / "CONFIRMATION_REPORT.md").write_text(markdown(result), encoding="utf-8")
