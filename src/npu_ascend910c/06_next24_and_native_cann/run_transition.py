"""Run two four-card checkpoint-fork experiments and retain their receipts."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from math import fsum, isclose, isfinite
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

from analyze_precision import read_json, require, validated_metrics
from input_cache import DATA_SHA, sha
from run_precision_replication import manifest, physical_map, visible_allocation
from transition_rules import SWITCH_STEP, bn_weight, second_moment

RELEASE = Path(__file__).resolve().parent
FIRST = (2026121111, 2026121112, 2026121113, 2026121114)
SECOND = (2026121121, 2026121122, 2026121123, 2026121124)
ORDERS = ("ABDC", "BCAD", "CDBA", "DACB")
PRIMARY = {"A": (0, "none"), "B": (128, "none"), "C": (0, "bounded"), "D": (128, "bounded")}
SPLIT = {"validation_samples": 10004, "validation_classes": 9}


def save(path, value):
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def run_arm(folder, seed, die, tag, extra):
    env = os.environ.copy()
    env.update(ASCEND_RT_VISIBLE_DEVICES=str(die["logical_device"]), TASK_QUEUE_ENABLE="2",
               OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    cmd = [sys.executable, "-S", "-B", "-u", str(RELEASE / "train_long.py"), "--mode", "full",
           "--arm", "bf16-deferred", "--input-layout", "mmap", "--adamw", "fused", "--batch-path", "resident",
           "--training-edge", "160", "--restore-after", "1", "--dataset", env["DATASET"], "--decoded-dir", env["DECODED_DIR"],
           "--weights", env["WEIGHTS"], "--epochs", "8", "--seed", str(seed), "--out", str(folder / tag), *extra]
    started = datetime.now(timezone.utc).isoformat()
    with (folder / f"{tag}.log").open("wb") as log:
        try:
            code = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=900).returncode
        except subprocess.TimeoutExpired:
            code = 124
    result = {"arm": tag, "exit_code": code, "start_utc": started, "end_utc": datetime.now(timezone.utc).isoformat()}
    print(f"{folder.parent.name} {seed} {tag} exit={code}", flush=True)
    return result


def run_seed(phase, item, arms):
    seed, die, order = item["seed"], item["die"], item["order"]
    folder = phase / f"seed_{seed}"
    folder.mkdir()
    exits = [run_arm(folder, seed, die, "parent", ["--fork-e1"])]
    save(folder / "exits.json", exits)
    if exits[0]["exit_code"] != 0:
        return exits
    checkpoint = folder / "parent/transition.pt"
    checkpoint_hash = sha(checkpoint)
    require(checkpoint_hash == read_json(folder / "parent/receipt.json")["transition_checkpoint_sha256"],
            "Parent checkpoint differs from the receipt")
    for arm in order:
        window, bn = arms[arm]
        options = ["--resume", str(checkpoint), "--resume-sha", checkpoint_hash, "--moment-window", str(window),
                   "--bn-policy", bn]
        exits.append(run_arm(folder, seed, die, arm, options))
        save(folder / "exits.json", exits)
    return exits


def validated_epoch(row, parent_seconds):
    quality = validated_metrics(row, SPLIT)
    sizes, means = row["validation_ce_batch_sizes"], row["validation_ce_batch_means"]
    require(sizes == [256] * 39 + [20] and len(means) == 40 and all(isfinite(v) and v >= 0 for v in means),
            "Invalid validation count or losses")
    weighted = fsum(n * m for n, m in zip(sizes, means)) / sum(sizes)
    legacy = fsum(means) / len(sizes)
    require(isclose(weighted, quality["ce"], abs_tol=1e-12) and
            isclose(legacy, row["validation_ce_legacy_batch_mean"], rel_tol=2e-7, abs_tol=1e-8), "CE mismatch")
    require((row["updates"], row["examples"], row["last_batch"]) == (1407, 89996, 12), "Training work differs")
    return {**quality, "legacy_ce": legacy, "epoch": row["epoch"], "edge": row["training_edge"],
            "seconds": parent_seconds + row["elapsed_since_launch_seconds"], "loop_seconds": row["training_loop_seconds"],
            "validation_seconds": row["validation_seconds"], "calibration_seconds": row.get("calibration_seconds", 0.0)}


def target(rows, ce="ce"):
    for a, b in zip(rows, rows[1:]):
        if all(r["macro_f1"] >= .985 and r[ce] <= .07 for r in (a, b)):
            return {"epoch": b["epoch"], "seconds": b["seconds"]}
    return None


def summarize(tables):
    out = {}
    for arm in tables[next(iter(tables))]:
        rows = [r[arm] for r in tables.values()]
        baseline = [r["A"] for r in tables.values()]
        ratios, savings = [], []
        for a, b in zip(baseline, rows):
            if a["target"] and b["target"]:
                ratios.append(a["target"]["seconds"] / b["target"]["seconds"])
                savings.append(a["target"]["seconds"] - b["target"]["seconds"])
        out[arm] = {"e3_f1_passes": sum(r["history"][2]["macro_f1"] >= .985 for r in rows),
                    "e3_e4_passes": sum(r["e3_e4"] for r in rows), "target_count": sum(r["target"] is not None for r in rows),
                    "paired_targets": len(ratios), "target_speedup": median(ratios) if ratios else None,
                    "target_seconds_saved": median(savings) if savings else None,
                    "faster_target_pairs": sum(t > 1 for t in ratios),
                    "median_total_seconds": median(r["seconds"] for r in rows),
                    "total_speedup": median(a["seconds"] / b["seconds"] for a, b in zip(baseline, rows)),
                    "terminal_passes": sum(r["terminal_pass"] for r in rows),
                    "median_terminal_ce": median(r["history"][-1]["ce"] for r in rows),
                    "median_terminal_f1": median(r["history"][-1]["macro_f1"] for r in rows),
                    "median_terminal_min_recall": median(min(r["history"][-1]["recall"]) for r in rows),
                    "median_paired_terminal_ce_delta": median(b["history"][-1]["ce"] - a["history"][-1]["ce"]
                                                               for a, b in zip(baseline, rows))}
    return out


def analyze(phase, allocation, arms):
    tables = {}
    global_exits = read_json(phase / "worker_exits.json")
    for item in allocation:
        seed, order = item["seed"], item["order"]
        folder = phase / f"seed_{seed}"
        exits = read_json(folder / "exits.json")
        require(global_exits[str(seed)] == exits and [r["arm"] for r in exits] == ["parent", *order] and
                all(r["exit_code"] == 0 for r in exits), f"Incomplete experiment for {seed}")
        parent = read_json(folder / "parent/receipt.json")
        require((parent["fork_parent"], parent["seed"], parent["dataset_sha256"], parent["visible_devices"],
                 parent["device_name"], parent["optimizer"]["betas"], parent["cache_manifest_sha256"]) ==
                (True, seed, DATA_SHA, 1, "Ascend910_9382", [.9, .999], sha(RELEASE / "cache_pinned.json")),
                "Parent configuration or device differs")
        require(len(parent["history"]) == 1 and parent["history"][0]["epoch"] == 1 and
                parent["history"][0]["training_edge"] == 160, "Wrong parent training budget")
        require(parent["transition_checkpoint_sha256"] == sha(folder / "parent/transition.pt"), "Parent checkpoint hash differs")
        parent_epoch = validated_epoch(parent["history"][0], 0.0)
        base = read_json(folder / "A/receipt.json")
        leaves = {}
        for arm in arms:
            window, policy = arms[arm]
            raw = read_json(folder / arm / "receipt.json")
            require(raw["timing_eligible"] and (raw["moment_window"], raw["bn_policy"]) == (window, policy), "Wrong branch")
            require(raw["loaded_checkpoint_sha256"] == parent["transition_checkpoint_sha256"] and
                    raw["restored_digests"] == parent["saved_transition_digests"], "Cold-loaded starting state differs")
            require(all(raw[k] == parent[k] for k in ("seed", "device_name", "visible_devices", "weights_sha256", "initial_head_sha256",
                        "dataset_sha256", "cache_manifest_sha256", "optimizer", "normalization", "torch", "torch_npu", "env")),
                    "Fixed environment or model differs")
            require([r["epoch"] for r in raw["history"]] == list(range(2, 9)), "Missing training epochs")
            rows = [parent_epoch]
            for a, b in zip(base["history"], raw["history"]):
                epoch = b["epoch"]
                require(all(a[k] == b[k] for k in ("epoch", "lr", "order_sha256", "updates", "examples", "last_batch")) and
                        b["training_edge"] == 224, "Sample order, budget or geometry differs")
                step = (epoch - 1) * SWITCH_STEP
                for boundary, index in (("first", step + 1), ("last", step + SWITCH_STEP)):
                    beta, mass = b["moment_schedule"][boundary]
                    expected_beta, expected_mass = second_moment(index, window)
                    require(beta == expected_beta and isclose(mass, expected_mass, abs_tol=1e-14), "Moment schedule differs")
                bound = bn_weight(epoch, policy)
                require(b["bn_blend_ceiling"] == bound, "BN schedule differs")
                if bound:
                    require(b["calibration_seconds"] > 0 and len(b["bounded_bn_changes"]) == (1 if policy == "stem" else 20) and
                            all(0 <= r["mean_effective_weight"] <= bound + 1e-6 for r in b["bounded_bn_changes"].values()),
                            "BN adaptation scope differs")
                q = validated_epoch(b, parent["elapsed_seconds"])
                require(q["support"] == parent_epoch["support"], "Validation class support differs")
                rows.append(q)
            qa, qb = validated_epoch(base["history"][-1], 0), rows[-1]
            recall_drop = max(a - b for a, b in zip(qa["recall"], qb["recall"]))
            terminal_pass = (qa["macro_f1"] - qb["macro_f1"] <= .005 and recall_drop <= .05 and
                             qb["ce"] - qa["ce"] <= max(.01, .05 * qa["ce"]))
            leaves[arm] = {"history": rows, "seconds": parent["elapsed_seconds"] + raw["elapsed_seconds"],
                           "parent_seconds": parent["elapsed_seconds"], "branch_seconds": raw["elapsed_seconds"],
                           "cold_load_seconds": raw["cold_load_seconds"], "target": target(rows), "legacy_target": target(rows, "legacy_ce"),
                           "e3_e4": target(rows[2:4]) is not None, "terminal_pass": terminal_pass,
                           "worst_paired_recall_drop": recall_drop}
        tables[seed] = leaves
    return {"arms": arms, "summary": summarize(tables), "seeds": tables, "test_split_used": False}


def next_round(primary):
    summary = primary["summary"]
    base = summary["A"]
    eligible = {arm: row for arm, row in summary.items() if arm != "A" and row["terminal_passes"] == 4 and
                row["e3_e4_passes"] >= base["e3_e4_passes"] and row["paired_targets"] == 4 and
                row["target_speedup"] >= 1.02 and row["total_speedup"] >= .98}
    winner = max(eligible, key=lambda arm: (eligible[arm]["target_speedup"], eligible[arm]["total_speedup"])) if eligible else None
    if winner:
        window, bn = PRIMARY[winner]
        first, second = PRIMARY[winner], (32 if window else 0, "stem" if bn != "none" else "none")
        rationale = "Replicate the qualified effect and test attenuation by a smaller intervention."
    else:
        first, second = (32, "none"), (0, "stem")
        rationale = "All primary candidates missed at least one gate. Test shorter variance exposure and selective BN adaptation."
    return {"selected_primary_arm": winner, "eligible_summary": eligible, "primary_summary": summary,
            "rationale": rationale, "hypotheses": ["A shorter window reduces squared-gradient noise after the switch.",
            "Stem-only adaptation limits propagation of estimation error through deeper BN layers.",
            "Two identical cold branches quantify repeatability at fixed saved state."],
            "arms": {"A": (0, "none"), "B": (0, "none"), "C": first, "D": second}}


def run_round(root, name, groups, seeds, arms):
    phase = root / name
    phase.mkdir()
    allocation = [{"seed": seed, "die": group[0], "partner": group[1], "order": list(order)}
                  for seed, group, order in zip(seeds, groups, ORDERS)]
    save(phase / "allocation.json", allocation)
    save(phase / "arms.json", arms)
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = {item["seed"]: pool.submit(run_seed, phase, item, arms) for item in allocation}
        save(phase / "worker_exits.json", {seed: job.result() for seed, job in tasks.items()})
    result = analyze(phase, allocation, arms)
    save(phase / "ANALYSIS.json", result)
    return result


def main(out):
    out.mkdir(mode=0o700)
    code = 1
    try:
        import torch
        import torch_npu

        topology = subprocess.run(["npu-smi", "info", "-m"], text=True, capture_output=True, check=True).stdout
        (out / "topology.txt").write_text(topology, encoding="utf-8")
        for name in ("RELEASE.sha256", "CONTRACT.md"):
            (out / name).write_bytes((RELEASE / name).read_bytes())
        groups = visible_allocation(physical_map(topology), torch.npu.device_count())
        first = run_round(out, "primary", groups, FIRST, PRIMARY)
        next_steps = next_round(first)
        save(out / "NEXT_EXPERIMENT.json", next_steps)
        run_round(out, "followup", groups, SECOND, next_steps["arms"])
        save(out / "COMPLETION.json", {"primary": len(FIRST), "followup": len(SECOND), "test_split_used": False})
        code = 0
    finally:
        (out / "terminal.txt").write_text(f"exit_code={code}\n", encoding="utf-8")
        manifest(out)
    return code


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]).resolve()))
