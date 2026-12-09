"""Verify the entire four-card result and apply the frozen selection rule."""

import argparse
from collections import Counter
import json
from math import ceil, exp, isfinite, log
from pathlib import Path
from statistics import median

from analyze_precision import read_json, require, validate_manifest, validated_metrics
from input_cache import sha


def examine(receipt, arm, seed, contract, cache_hash):
    definition = contract["arms"][arm]
    expected = {"dataset_sha256": contract["archive_sha256"], "weights_sha256": contract["weights_sha256"],
                "input_layout": definition["layout"], "arm": contract["precision"], "profile": "wall",
                "mode": "full", "seed": seed, "device_name": "Ascend910_9382",
                "visible_devices": 1, "device_ordinal": 0, "cpu_threads": 4, "timing_eligible": True}
    for key, value in expected.items():
        require(receipt[key] == value, f"{seed}/{arm} unexpected {key}")
    if definition["layout"] == "mmap":
        require(receipt["cache_manifest_sha256"] == cache_hash, "Cache receipt does not match")
    optimizer = receipt["optimizer"]
    require(optimizer["name"] == definition["optimizer"], "Wrong optimizer")
    require(optimizer["zero_grad_set_to_none"] == (definition["adamw"] == "standard"),
            "Wrong gradient reset mode")
    history = receipt["history"]
    require([row["epoch"] for row in history] == list(range(1, contract["quality_epochs"] + 1)),
            "Incomplete epoch coverage")
    quality = [validated_metrics(row, contract) for row in history]
    budget = (contract["train_batches"], contract["train_samples"], contract["train_tail"])
    require(all((row["updates"], row["examples"], row["last_batch"]) == budget for row in history),
            "Training counts differ from the frozen budget")
    timing = {"setup_seconds": receipt["setup_seconds"], "whole_seconds": receipt["elapsed_seconds"],
              "validation_seconds": sum(row["validation_seconds"] for row in history),
              "loop_seconds": sum(row["training_loop_seconds"] for row in history),
              "epoch_loop_seconds": [row["training_loop_seconds"] for row in history]}
    require(all(isfinite(value) and value > 0 for key, value in timing.items()
                if key != "epoch_loop_seconds"), "Invalid timing")
    require(sum(timing[k] for k in ("setup_seconds", "validation_seconds", "loop_seconds")) <=
            timing["whole_seconds"], "Timing components exceed whole-run time")
    return {"timing": timing, "quality": quality}


def compare(reference, candidate, gate):
    a, b = reference["quality"][-1], candidate["quality"][-1]
    drop = [x - y for x, y in zip(a["recall"], b["recall"])]
    ce_limit = max(gate["maximum_ce_absolute_increase_floor"], gate["maximum_ce_relative_increase"] * a["ce"])
    deltas = {"macro_f1_change": b["macro_f1"] - a["macro_f1"], "ce_change": b["ce"] - a["ce"],
              "worst_class_recall_drop": max(drop), "worst_class": drop.index(max(drop))}
    passed = (deltas["macro_f1_change"] >= -gate["maximum_macro_f1_drop"] and
              deltas["ce_change"] <= ce_limit and max(drop) <= gate["maximum_worst_class_recall_drop"])
    return {**deltas, "ce_limit": ce_limit, "validation_gate_pass": passed,
            "whole_run_speedup": reference["timing"]["whole_seconds"] / candidate["timing"]["whole_seconds"],
            "training_loop_speedup": reference["timing"]["loop_seconds"] / candidate["timing"]["loop_seconds"],
            "whole_seconds_saved": reference["timing"]["whole_seconds"] - candidate["timing"]["whole_seconds"],
            "setup_seconds_saved": reference["timing"]["setup_seconds"] - candidate["timing"]["setup_seconds"]}


def analyze(root):
    validate_manifest(root)
    contract = read_json(root / "rsi_contract.json")
    allocation = read_json(root / "allocation.json")
    exits = read_json(root / "worker_exits.json")
    cache = read_json(root / "CACHE.json")
    require(cache["dataset_sha256"] == contract["archive_sha256"], "Cache uses a different archive")
    cache_hash = sha(root / "CACHE.json")
    require(exits == dict.fromkeys(contract["seed_orders"], 0), "Bad seed exit status or denominator")
    require({str(item["seed"]): item["order"] for item in allocation} == contract["seed_orders"],
            "Execution order differs from the contract")
    require(len(allocation) == len({item["used"]["physical_card"] for item in allocation}) == 4,
            "The study did not bind four independent physical cards")
    require(all(item["used"]["physical_card"] == item["allocated_partner"]["physical_card"] and
                item["used"]["chip"] != item["allocated_partner"]["chip"] for item in allocation),
            "Invalid physical-card/die allocation")
    orders = list(contract["seed_orders"].values())
    for position in zip(*orders):
        require(set(position) == set(contract["arms"]), "Order positions are not balanced")
    transitions = Counter(pair for order in orders for pair in zip(order, order[1:]))
    require(len(transitions) == 12 and set(transitions.values()) == {1}, "Carryover is not balanced")
    gate = contract["precision_gate"]
    by_seed = {}
    same = ("initial_head_sha256", "device_ordinal", "device_name", "seed", "normalization",
            "env", "cpu_threads", "hf32", "torch", "torch_npu", "timm")
    matched = ("epoch", "order_sha256", "updates", "examples", "last_batch", "lr")
    arms = ("B", "C", "D")
    for item in allocation:
        seed = item["seed"]
        folder = root / f"seed_{seed}"
        arm_exits = read_json(folder / "exits.json")
        require("".join(row["arm"] for row in arm_exits) == item["order"] and
                all(row["exit_code"] == 0 for row in arm_exits), "Unexpected arm exit/ordering")
        raw = {arm: read_json(folder / arm / "receipt.json") for arm in contract["arms"]}
        data = {arm: examine(row, arm, seed, contract, cache_hash) for arm, row in raw.items()}
        for row in arm_exits:
            timing = data[row["arm"]]["timing"]
            timing["process_wall_seconds"] = row["process_wall_seconds"]
            require(isfinite(timing["process_wall_seconds"]) and
                    timing["process_wall_seconds"] >= timing["whole_seconds"], "Invalid process wall time")
        for arm in arms:
            require(all(raw["A"][key] == raw[arm][key] for key in same), "Paired controls differ")
            require(all(raw["A"]["optimizer"][key] == raw[arm]["optimizer"][key]
                        for key in ("lr", "betas", "eps", "weight_decay")), "Optimization constants differ")
            for index, (left, right) in enumerate(zip(raw["A"]["history"], raw[arm]["history"])):
                require(all(left[key] == right[key] for key in matched), "Minibatch binding differs")
                require(data["A"]["quality"][index]["support"] == data[arm]["quality"][index]["support"],
                        "Validation membership counts differ")
        ratios = {arm: compare(data["A"], data[arm], gate) for arm in arms}
        by_seed[seed] = {"order": item["order"], "data": data, "versus_A": ratios}

    summary = {}
    for arm in arms:
        rows = [item["versus_A"][arm] for item in by_seed.values()]
        counts = sum(row["whole_run_speedup"] > 1 for row in rows)
        quality_count = sum(row["validation_gate_pass"] for row in rows)
        whole = median(row["whole_run_speedup"] for row in rows)
        summary[arm] = {"median_whole_run_speedup": whole,
                        "median_training_loop_speedup": median(row["training_loop_speedup"] for row in rows),
                        "median_process_wall_speedup": median(
                            item["data"]["A"]["timing"]["process_wall_seconds"] /
                            item["data"][arm]["timing"]["process_wall_seconds"] for item in by_seed.values()),
                        "median_setup_seconds_saved": median(row["setup_seconds_saved"] for row in rows),
                        "median_whole_seconds_saved": median(row["whole_seconds_saved"] for row in rows),
                        "faster_whole_run_seed_count": counts, "quality_pass_seed_count": quality_count,
                        "eligible": (quality_count == len(rows) and
                                     counts >= gate["minimum_number_faster"] and
                                     whole >= gate["minimum_median_whole_run_speedup"])}
    selected = max((arm for arm in arms if summary[arm]["eligible"]),
                   key=lambda arm: summary[arm]["median_whole_run_speedup"], default="A")
    factorial = {}
    for key in ("setup_seconds", "loop_seconds", "whole_seconds"):
        within_seed = []
        for item in by_seed.values():
            a, b, c, d = (log(item["data"][arm]["timing"][key]) for arm in "ABCD")
            within_seed.append({"mapped_input": exp(((a - b) + (c - d)) / 2),
                                "fused_adamw": exp(((a - c) + (b - d)) / 2),
                                "interaction": exp(b + c - a - d)})
        factorial[key] = {name: median(row[name] for row in within_seed) for name in within_seed[0]}
    matched_seconds = [
        item["data"][a]["timing"]["whole_seconds"] - item["data"][b]["timing"]["whole_seconds"]
        for item in by_seed.values() for a, b in (("A", "B"), ("C", "D"))
    ]
    cache_saving = median(matched_seconds)
    return {"by_seed": by_seed, "versus_A_summary": summary, "factorial_speedup": factorial,
            "selected_arm": selected, "offline_cache_seconds": cache["build_seconds"],
            "median_cache_matched_whole_seconds_saved": cache_saving,
            "estimated_reuses_to_amortize": ceil(cache["build_seconds"] / cache_saving)
            if cache_saving > 0 else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(analyze(args.results), indent=2, allow_nan=False) + "\n", encoding="utf-8")
