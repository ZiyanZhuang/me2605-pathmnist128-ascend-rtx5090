"""Verify every raw worker receipt before aggregating the four-card replication."""

import argparse
import json
from pathlib import Path
from statistics import median

from analyze_precision import quality, read_json, require, validate_manifest


def summarize(root, contract):
    validate_manifest(root)
    allocation = read_json(root / "allocation.json")
    exits = read_json(root / "worker_exits.json")
    seeds = contract["replication"]["seeds"]
    cards = contract["replication"]["physical_cards"]
    require([row["seed"] for row in allocation] == seeds, "Unexpected seed roster")
    require(exits == {str(seed): 0 for seed in seeds}, "Missing or failed paired workers")
    require(len({row["used"]["physical_card"] for row in allocation}) == cards == len(seeds),
            "Physical cards and paired workers are not one-to-one")
    require(all(row["used"]["physical_card"] == row["allocated_partner"]["physical_card"]
                and row["used"]["logical_device"] != row["allocated_partner"]["logical_device"]
                for row in allocation), "Invalid physical-card pairing")
    results = []
    for row in allocation:
        seed = row["seed"]
        directory = root / f"seed_{seed}"
        validate_manifest(directory)
        result = quality(directory, contract, seed)
        result.update(physical_card=row["used"]["physical_card"],
                      logical_device=row["used"]["logical_device"], order=row["order"])
        results.append(result)
    return {
        "allocation": {"physical_cards": cards, "logical_dies_allocated": 2 * cards,
                       "logical_dies_used": cards, "independent_pairs": len(results)},
        "seed_results": results,
        "all_seed_quality_checks_pass": all(all(r["terminal_quality_checks"].values()) for r in results),
        "median_full_training_speedup": median(r["full_training_speedup"] for r in results),
        "median_whole_run_speedup": median(r["whole_run_speedup"] for r in results),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--contract", type=Path, default=Path(__file__).with_name("experiment_contract.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = summarize(args.run_root, read_json(args.contract))
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k: v for k, v in data.items() if k != "seed_results"}))


if __name__ == "__main__":
    main()
