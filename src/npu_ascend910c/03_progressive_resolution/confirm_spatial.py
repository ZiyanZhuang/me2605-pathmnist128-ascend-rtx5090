"""Confirm admitted spatial training schedules on four assigned physical cards."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from math import isfinite
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

from analyze_probe import ARMS, SPLIT, summarize
from analyze_precision import read_json, require, validated_metrics
from input_cache import DATA_SHA, sha
from run_precision_replication import manifest, physical_map, visible_allocation

RELEASE = Path(__file__).resolve().parent
SEEDS = (2026120831, 2026120832, 2026120833, 2026120834)
EPOCHS = 8
ORDERS = {2: ((0, 1), (1, 0), (0, 1), (1, 0)),
          3: ((0, 1, 2), (2, 1, 0), (1, 2, 0), (0, 2, 1)),
          4: ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))}


def save(path, value):
    pending = path.with_name(path.name + ".pending")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def run_seed(output, seed, die, order):
    folder = output / f"seed_{seed}"
    folder.mkdir()
    env = os.environ.copy()
    env.update(ASCEND_RT_VISIBLE_DEVICES=str(die["logical_device"]), TASK_QUEUE_ENABLE="2",
               OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    statuses = []
    for arm in order:
        edge, restore = ARMS[arm]
        cmd = [sys.executable, "-S", "-B", "-u", str(RELEASE / "train_long.py"),
               "--mode", "full", "--arm", "bf16-deferred", "--input-layout", "mmap", "--adamw", "fused",
               "--batch-path", "resident", "--training-edge", str(edge), "--restore-after", str(restore),
               "--dataset", env["DATASET"],
               "--decoded-dir", env["DECODED_DIR"], "--weights", env["WEIGHTS"],
               "--epochs", str(EPOCHS), "--seed", str(seed), "--out", str(folder / arm)]
        started = datetime.now(timezone.utc).isoformat()
        with (folder / f"{arm}.log").open("wb") as log:
            try:
                code = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                      timeout=900).returncode
            except subprocess.TimeoutExpired:
                code = 124
        statuses.append({"arm": arm, "exit_code": code, "start_utc": started,
                         "end_utc": datetime.now(timezone.utc).isoformat()})
        save(folder / "exits.json", statuses)
        print(f"{seed} {arm} exit={code}", flush=True)
    return statuses


def target(epochs, metrics):
    reached = 0
    for time_row, quality in zip(epochs, metrics):
        eligible = quality["macro_f1"] >= 0.985 and quality["ce"] <= 0.07
        reached = reached + 1 if eligible else 0
        if reached == 2:
            return {"epoch": time_row["epoch"], "seconds": time_row["elapsed_since_launch_seconds"]}
    return None


def analyze(output, allocation):
    data = {}
    for item in allocation:
        seed, order = item["seed"], item["order"]
        folder = output / f"seed_{seed}"
        statuses = read_json(folder / "exits.json")
        require([row["arm"] for row in statuses] == order, "Invalid execution order")
        require(all(row["exit_code"] == 0 for row in statuses), f"Arm failure for seed {seed}")
        raw = {arm: read_json(folder / arm / "receipt.json") for arm in order}
        baseline, comparisons = raw["A"], {}
        for arm, row in raw.items():
            require((row["mode"], row["training_edge"], row["restore_after_epoch"], row["evaluation_edge"], row["seed"],
                     row["dataset_sha256"], row["cache_manifest_sha256"]) ==
                    ("full", *ARMS[arm], 224, seed, DATA_SHA, sha(RELEASE / "cache_pinned.json")),
                    "Dataset, seed or candidate binding differs")
            require((row["visible_devices"], row["device_name"], row["recipe"], row["timing_eligible"],
                     row["optimizer"]["name"]) == (1, "Ascend910_9382", "reference", True, "NpuFusedAdamW"),
                    "Execution scope differs from the contract")
            for field in ("weights_sha256", "initial_head_sha256", "normalization", "optimizer", "hf32",
                          "torch", "torch_npu", "cpu_threads", "env"):
                require(row[field] == baseline[field], f"Paired {field} differs")
            left, right = baseline["history"], row["history"]
            require(len(left) == len(right) == EPOCHS, "Incomplete epoch coverage")
            qa, qb = [], []
            edge, restore = ARMS[arm]
            for a, b in zip(left, right):
                require(all(a[k] == b[k] for k in ("epoch", "order_sha256", "updates", "examples", "last_batch", "lr"))
                        and (b["updates"], b["examples"], b["last_batch"]) == (1407, 89996, 12), "Input order or budget differs")
                require(b["training_edge"] == (224 if restore and b["epoch"] > restore else edge),
                        "Recorded training geometry differs from schedule")
                qa.append(validated_metrics(a, SPLIT))
                qb.append(validated_metrics(b, SPLIT))
                require(qa[-1]["support"] == qb[-1]["support"], "Validation membership differs")
            a, b = qa[-1], qb[-1]
            f1_drop = a["macro_f1"] - b["macro_f1"]
            recall_drop = max(x - y for x, y in zip(a["recall"], b["recall"]))
            ce_increase = b["ce"] - a["ce"]
            whole = row["elapsed_seconds"]
            loop = sum(e["training_loop_seconds"] for e in right)
            require(all(isfinite(x) and x > 0 for x in (whole, loop)), "Invalid times")
            comparisons[arm] = {"whole_seconds": whole, "loop_seconds": loop,
                                "setup_seconds": row["setup_seconds"], "macro_f1": b["macro_f1"],
                                "ce": b["ce"], "macro_f1_drop": f1_drop, "worst_recall_drop": recall_drop,
                                "ce_increase": ce_increase, "quality_pass": f1_drop <= .005 and recall_drop <= .05
                                and ce_increase <= max(.01, .05 * a["ce"]),
                                "npu_peak_allocated_bytes": row["peak_npu_allocated_bytes"],
                                "target": target(right, qb)}
        a = comparisons["A"]
        for row in comparisons.values():
            row["whole_speedup"] = a["whole_seconds"] / row["whole_seconds"]
            row["loop_speedup"] = a["loop_seconds"] / row["loop_seconds"]
            row["target_speedup"] = a["target"]["seconds"] / row["target"]["seconds"] \
                if a["target"] and row["target"] else None
        data[seed] = comparisons

    summary = {}
    for arm in sorted(set(allocation[0]["order"]) - {"A"}):
        rows = [item[arm] for item in data.values()]
        whole = median(row["whole_speedup"] for row in rows)
        loop = median(row["loop_speedup"] for row in rows)
        quality = sum(row["quality_pass"] for row in rows)
        beats = sum(row["whole_speedup"] > 1 for row in rows)
        targets = [row["target_speedup"] for row in rows if row["target_speedup"] is not None]
        summary[arm] = {"whole_speedup": whole, "loop_speedup": loop, "quality_pass_count": quality,
                        "faster_seed_count": beats, "median_setup_seconds": median(row["setup_seconds"] for row in rows),
                        "median_paired_target_speedup": median(targets) if targets else None,
                        "paired_target_coverage": len(targets),
                        "eligible": whole >= 1.10 and beats >= 3 and quality == len(SEEDS)}
    selected = max((arm for arm, row in summary.items() if row["eligible"]),
                   key=lambda arm: summary[arm]["whole_speedup"], default="A")
    return {"selected_arm": selected, "summary": summary, "seeds": data, "epochs": EPOCHS,
            "test_split_used": False}


def main(output):
    output.mkdir(mode=0o700)
    code = 1
    try:
        admission = summarize(RELEASE / "probe_01")
        arms = ["A", *admission["promoted_to_confirmation"]]
        require(len(arms) > 1, "No candidate qualified")
        save(output / "admission.json", admission)
        topology = subprocess.run(["npu-smi", "info", "-m"], check=True,
                                  text=True, capture_output=True, timeout=15).stdout
        (output / "topology.txt").write_text(topology, encoding="utf-8")
        import torch
        import torch_npu

        groups = visible_allocation(physical_map(topology), torch.npu.device_count())
        allocation = [{"seed": seed, "die": group[0], "partner": group[1],
                       "order": [arms[index] for index in order]}
                      for seed, group, order in zip(SEEDS, groups, ORDERS[len(arms)])]
        save(output / "allocation.json", allocation)
        print(json.dumps({"allocation": allocation, "epochs": EPOCHS}), flush=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            tasks = {item["seed"]: pool.submit(run_seed, output, item["seed"], item["die"], item["order"])
                     for item in allocation}
            save(output / "worker_exits.json", {seed: task.result() for seed, task in tasks.items()})
        result = analyze(output, allocation)
        save(output / "ANALYSIS.json", result)
        print(json.dumps(result["summary"]), flush=True)
        code = 0
    finally:
        (output / "terminal.txt").write_text(f"exit_code={code}\n", encoding="utf-8")
        manifest(output)
    return code


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]).resolve()))
