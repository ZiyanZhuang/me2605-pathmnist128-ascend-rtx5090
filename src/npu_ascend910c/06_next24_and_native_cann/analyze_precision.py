"""Read the frozen Ascend precision study receipts and evaluate its promotion gate."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median


# Reported ratios and their reduction use FP32. Gate on the recomputed integer counts.
FP32_REDUCED_REPORT_TOLERANCE = 2 ** -22


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_manifest(root):
    manifest = root / "MANIFEST.sha256"
    require(manifest.is_file(), f"Missing manifest: {root.name}")
    names = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        relative = Path(name)
        require(not relative.is_absolute() and ".." not in relative.parts, f"Invalid manifest path: {name}")
        path = root / relative
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"Checksum mismatch: {name}")
        names.add(relative.as_posix())
    actual = {f.relative_to(root).as_posix() for f in root.rglob("*") if f.is_file() and f != manifest}
    require(names == actual, f"Incomplete result tree: {root.name}")
    require((root / "terminal.txt").read_text().strip() == "exit_code=0",
            f"Nonzero worker exit: {root.name}")


def run(root, tag, contract, arm, mode, seed):
    row = read_json(root / tag / "receipt.json")
    require(row["dataset_sha256"] == contract["archive_sha256"], f"{tag}: inconsistent dataset")
    require(row["weights_sha256"] == contract["weights_sha256"], f"{tag}: inconsistent initialization")
    require((row["arm"], row["mode"], row["seed"], row["visible_devices"], row["timing_eligible"]) ==
            (arm, mode, seed, 1, True), f"{tag}: inconsistent execution metadata")
    require(row["device_name"] == "Ascend910_9382", f"{tag}: unexpected device")
    return row


def paired(fp32, bf16):
    same = ("initial_head_sha256", "device_ordinal", "device_name", "seed", "optimizer",
            "normalization", "env", "cpu_threads", "hf32", "torch", "torch_npu", "timm")
    require(all(fp32[k] == bf16[k] for k in same), "Run pair has mismatched controls")
    require(len(fp32["history"]) == len(bf16["history"]), "Run pair has unequal epoch coverage")
    matched = ("epoch", "order_sha256", "updates", "examples", "last_batch", "lr")
    for reference, candidate in zip(fp32["history"], bf16["history"]):
        require(all(reference[k] == candidate[k] for k in matched), "Run pair has mismatched batches")


def validated_metrics(row, contract):
    cm = row["confusion"]
    k = contract["validation_classes"]
    require(len(cm) == k and all(len(r) == k for r in cm), "Invalid confusion matrix shape")
    support = list(map(sum, cm))
    predicted = list(map(sum, zip(*cm)))
    require(sum(support) == contract["validation_samples"] and min(support) > 0,
            "Validation population differs from the fixed split")
    require(all(isinstance(v, int) and v >= 0 for r in cm for v in r), "Invalid confusion counts")
    recall = [cm[i][i] / support[i] for i in range(k)]
    f1 = sum(2 * cm[i][i] / (support[i] + predicted[i]) for i in range(k)) / k
    accuracy = sum(cm[i][i] for i in range(k)) / sum(support)
    require(math.isclose(accuracy, row["accuracy"], abs_tol=1e-7), "Inconsistent accuracy")
    require(math.isclose(f1, row["macro_f1"], abs_tol=FP32_REDUCED_REPORT_TOLERANCE),
            "Inconsistent macro F1")
    require(len(row["recall"]) == k and all(math.isclose(a, b, abs_tol=1e-7)
                                          for a, b in zip(recall, row["recall"])), "Inconsistent recall")
    require(math.isfinite(row["validation_ce"]), "Validation CE is not finite")
    return {"ce": row["validation_ce"], "accuracy": accuracy, "macro_f1": f1,
            "recall": recall, "support": support}


def quality(root, contract, seed):
    fp32 = run(root, "quality_fp32", contract, "fp32-deferred", "full", seed)
    bf16 = run(root, "quality_bf16", contract, "bf16-deferred", "full", seed)
    paired(fp32, bf16)
    require(len(fp32["history"]) == contract["quality_epochs"], "Missing full training epochs")
    comparisons = []
    for ref, candidate in zip(fp32["history"], bf16["history"]):
        require((ref["updates"], ref["examples"], ref["last_batch"]) ==
                (contract["train_batches"], contract["train_samples"], contract["train_tail"]),
                "Full training budget or tail does not match the contract")
        left, right = validated_metrics(ref, contract), validated_metrics(candidate, contract)
        require(left["support"] == right["support"], "Validation split differs inside the pair")
        drops = [x - y for x, y in zip(left["recall"], right["recall"])]
        comparisons.append({"epoch": ref["epoch"], "fp32": left, "bf16": right,
                            "bf16_minus_fp32_ce": right["ce"] - left["ce"],
                            "fp32_minus_bf16_macro_f1": left["macro_f1"] - right["macro_f1"],
                            "per_class_recall_drop": drops, "worst_class": drops.index(max(drops)),
                            "worst_class_recall_drop": max(drops),
                            "fp32_training_seconds": ref["training_loop_seconds"],
                            "bf16_training_seconds": candidate["training_loop_seconds"]})
    last = comparisons[-1]
    cutoffs = contract["precision_gate"]
    max_ce = max(cutoffs["maximum_ce_absolute_increase_floor"],
                 cutoffs["maximum_ce_relative_increase"] * last["fp32"]["ce"])
    passes = {"ce": last["bf16_minus_fp32_ce"] <= max_ce,
              "macro_f1": last["fp32_minus_bf16_macro_f1"] <= cutoffs["maximum_macro_f1_drop"],
              "every_class_recall": last["worst_class_recall_drop"] <= cutoffs["maximum_worst_class_recall_drop"]}
    training_ratio = sum(x["fp32_training_seconds"] for x in comparisons) / sum(
        x["bf16_training_seconds"] for x in comparisons)
    return {"seed": seed, "epochs": comparisons, "terminal_quality_checks": passes,
            "terminal_ce_maximum_increase": max_ce, "full_training_speedup": training_ratio,
            "whole_run_speedup": fp32["elapsed_seconds"] / bf16["elapsed_seconds"]}


def screen(root, contract):
    validate_manifest(root)
    seed = contract["screen_seed"]
    ratios = []
    repeats = []
    for i in range(1, contract["timing_repeats"] + 1):
        f = run(root, f"timing_{i}_fp32", contract, "fp32-deferred", "short", seed)
        b = run(root, f"timing_{i}_bf16", contract, "bf16-deferred", "short", seed)
        paired(f, b)
        require(len(f["history"]) == 1 and f["history"][0]["updates"] == contract["timing_steps"],
                "Unexpected short run coverage")
        x = f["history"][0]["seconds_per_measured_update"]
        y = b["history"][0]["seconds_per_measured_update"]
        require(math.isfinite(x) and math.isfinite(y) and min(x, y) > 0, "Invalid timing")
        ratio = x / y
        ratios.append(ratio)
        repeats.append({"repeat": i, "fp32_images_per_second": 64 / x,
                        "bf16_images_per_second": 64 / y, "speedup": ratio})
    val = quality(root, contract, seed)
    cutoffs = contract["precision_gate"]
    speed_checks = {"median_short": median(ratios) >= cutoffs["minimum_median_paired_throughput_ratio"],
                    "each_short": min(ratios) > cutoffs["minimum_throughput_ratio_every_repeat"]}
    passed = all(speed_checks.values()) and all(val["terminal_quality_checks"].values())
    return {"eligible_for_four_card_replication": passed, "same_die_timing": repeats,
            "median_paired_speedup": median(ratios), "throughput_checks": speed_checks,
            "validation": val}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--contract", type=Path, default=Path(__file__).with_name("experiment_contract.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = screen(args.run_root, read_json(args.contract))
    with args.output.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(summary, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps({"eligible_for_four_card_replication": summary["eligible_for_four_card_replication"],
                      "median_paired_speedup": summary["median_paired_speedup"]}))


if __name__ == "__main__":
    main()
