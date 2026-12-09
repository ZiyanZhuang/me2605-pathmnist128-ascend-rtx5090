"""Run timed four-card factorial comparisons and a separate transition diagnostic."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from math import fsum, isclose, isfinite
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import shutil

from analyze_precision import read_json, require, validated_metrics
from input_cache import DATA_SHA, sha
from run_precision_replication import manifest, physical_map, visible_allocation

RELEASE = Path(__file__).resolve().parent
SEEDS = (2026121011, 2026121012, 2026121013, 2026121014)
CONFIRMATION_SEEDS = (2026121021, 2026121022, 2026121023, 2026121024)
ARMS = {"A": (224, 0, .999), "B": (160, 1, .999), "C": (224, 0, .99), "D": (160, 1, .99)}
ORDERS = ("ABDC", "BCAD", "CDBA", "DACB")
SPLIT = {"validation_samples": 10004, "validation_classes": 9}


def save(path, value):
    pending = path.with_name(path.name + ".pending")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def run_arm(folder, seed, die, arm, epochs, tag, extra=()):
    env = os.environ.copy()
    env.update(ASCEND_RT_VISIBLE_DEVICES=str(die["logical_device"]), TASK_QUEUE_ENABLE="2",
               OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    edge, switch, beta2 = ARMS[arm]
    cmd = [sys.executable, "-S", "-B", "-u", str(RELEASE / "train_long.py"),
           "--mode", "full", "--arm", "bf16-deferred", "--input-layout", "mmap", "--adamw", "fused",
           "--batch-path", "resident", "--training-edge", str(edge), "--restore-after", str(switch),
           "--beta2", str(beta2), "--dataset", env["DATASET"],
           "--decoded-dir", env["DECODED_DIR"], "--weights", env["WEIGHTS"],
           "--epochs", str(epochs), "--seed", str(seed), "--out", str(folder / tag), *extra]
    started = datetime.now(timezone.utc).isoformat()
    with (folder / f"{tag}.log").open("wb") as log:
        try:
            code = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                  timeout=180 + 90 * epochs).returncode
        except subprocess.TimeoutExpired:
            code = 124
    print(f"{folder.parent.name} {seed} {tag} exit={code}", flush=True)
    return {"arm": tag, "exit_code": code, "start_utc": started, "end_utc": datetime.now(timezone.utc).isoformat()}


def run_seed(output, seed, die, order, epochs):
    folder = output / f"seed_{seed}"
    folder.mkdir()
    statuses = []
    for arm in order:
        statuses.append(run_arm(folder, seed, die, arm, epochs, arm))
        save(folder / "exits.json", statuses)
    return statuses


def verified_epoch(row):
    quality = validated_metrics(row, SPLIT)
    sizes, means = row["validation_ce_batch_sizes"], row["validation_ce_batch_means"]
    require(sizes == [256] * 39 + [20] and len(means) == len(sizes) and
            all(isfinite(v) and v >= 0 for v in means), "Unexpected validation loss batches")
    require(isclose(quality["ce"], fsum(v * n for v, n in zip(means, sizes)) / sum(sizes),
                    rel_tol=1e-12), "Weighted CE differs from raw reductions")
    legacy = row["validation_ce_legacy_batch_mean"]
    require(isclose(legacy, fsum(means) / len(means), rel_tol=2e-7, abs_tol=1e-8),
            "Legacy CE differs from raw reductions")
    return {**quality, "legacy_ce": legacy, "epoch": row["epoch"],
            "seconds": row["elapsed_since_launch_seconds"], "training_edge": row["training_edge"]}


def target(epochs, metric="ce"):
    for left, right in zip(epochs, epochs[1:]):
        if all(row["macro_f1"] >= .985 and row[metric] <= .07 for row in (left, right)):
            return {"epoch": right["epoch"], "seconds": right["seconds"]}
    return None


def summaries(seeds):
    arms = {}
    available = set(next(iter(seeds.values())))
    for arm in sorted(available):
        rows = [pair[arm] for pair in seeds.values()]
        arms[arm] = {"e3_macro_f1_passes": sum(row["validation"][2]["macro_f1"] >= .985 for row in rows),
                     "e3_e4_confirmations": sum(row["e3_e4_confirmed"] for row in rows),
                     "by_e4_confirmations": sum(row["confirmed_by_epoch_4"] for row in rows),
                     "target_count": sum(row["target"] is not None for row in rows),
                     "median_whole_seconds": median(row["whole_seconds"] for row in rows),
                     "end_quality_pass_count": sum(row["quality_pass"] for row in rows)}
    contrasts = {}
    for candidate, control in (("B", "A"), ("C", "A"), ("D", "A"), ("D", "B"), ("D", "C")):
        if not {candidate, control} <= available:
            continue
        whole, target_times, target_savings = [], [], []
        for pair in seeds.values():
            a, b = pair[control], pair[candidate]
            whole.append(a["whole_seconds"] / b["whole_seconds"])
            if a["target"] and b["target"]:
                target_times.append(a["target"]["seconds"] / b["target"]["seconds"])
                target_savings.append(a["target"]["seconds"] - b["target"]["seconds"])
        contrasts[f"{candidate}_vs_{control}"] = {
            "median_paired_e2e_speedup": median(whole), "paired_target_coverage": len(target_times),
            "median_paired_target_speedup": median(target_times) if target_times else None,
            "median_paired_target_seconds_saved": median(target_savings) if target_savings else None,
            "faster_target_pairs": sum(ratio > 1 for ratio in target_times),
        }
    interactions = {}
    if available == set(ARMS):
        for seed, table in seeds.items():
            a, b, c, d = (table[arm] for arm in "ABCD")
            t = [row["target"]["seconds"] for row in (a, b, c, d) if row["target"]]
            interactions[seed] = {
                "beta2_by_geometry_target_seconds": (t[3] - t[1]) - (t[2] - t[0]) if len(t) == 4 else None,
                "beta2_by_geometry_terminal_ce": (d["ce"] - b["ce"]) - (c["ce"] - a["ce"]),
            }
    return {"arms": arms, "contrasts": contrasts, "interactions_by_seed": interactions}


def analyze(output, allocation, epochs):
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
                    ("full", *ARMS[arm][:2], 224, seed, DATA_SHA, sha(RELEASE / "cache_pinned.json")),
                    "Dataset, seed or candidate binding differs")
            require((row["visible_devices"], row["device_name"], row["recipe"], row["timing_eligible"],
                     row["optimizer"]["name"]) == (1, "Ascend910_9382", "reference", True, "NpuFusedAdamW"),
                    "Execution scope differs from the contract")
            require(row["optimizer"]["betas"] == [.9, ARMS[arm][2]], "Wrong AdamW betas")
            require(all(row["optimizer"][k] == baseline["optimizer"][k] for k in row["optimizer"] if k != "betas"),
                    "Other optimizer settings differ")
            for field in ("weights_sha256", "initial_head_sha256", "normalization", "hf32",
                          "torch", "torch_npu", "cpu_threads", "env"):
                require(row[field] == baseline[field], f"Paired {field} differs")
            left, right = baseline["history"], row["history"]
            require(len(left) == len(right) == epochs, "Incomplete epoch coverage")
            require([e["epoch"] for e in right] == list(range(1, epochs + 1)), "Unexpected epoch order")
            qa, qb = [], []
            edge, restore, _ = ARMS[arm]
            for a, b in zip(left, right):
                require(all(a[k] == b[k] for k in ("epoch", "order_sha256", "updates", "examples", "last_batch", "lr"))
                        and (b["updates"], b["examples"], b["last_batch"]) == (1407, 89996, 12), "Input order or budget differs")
                require(b["training_edge"] == (224 if restore and b["epoch"] > restore else edge),
                        "Recorded training geometry differs from schedule")
                qa.append(verified_epoch(a))
                qb.append(verified_epoch(b))
                require(qa[-1]["support"] == qb[-1]["support"], "Validation membership differs")
            a, b = qa[-1], qb[-1]
            f1_drop = a["macro_f1"] - b["macro_f1"]
            recall_drop = max(x - y for x, y in zip(a["recall"], b["recall"]))
            ce_increase = b["ce"] - a["ce"]
            whole = row["elapsed_seconds"]
            loop = sum(e["training_loop_seconds"] for e in right)
            require(all(isfinite(x) and x > 0 for x in (whole, loop)), "Invalid times")
            reached = target(qb)
            comparisons[arm] = {"whole_seconds": whole, "loop_seconds": loop,
                                "setup_seconds": row["setup_seconds"], "macro_f1": b["macro_f1"],
                                "ce": b["ce"], "macro_f1_drop": f1_drop, "worst_recall_drop": recall_drop,
                                "ce_increase": ce_increase, "quality_pass": f1_drop <= .005 and recall_drop <= .05
                                and ce_increase <= max(.01, .05 * a["ce"]),
                                "npu_peak_allocated_bytes": row["peak_npu_allocated_bytes"],
                                "target": reached, "legacy_target": target(qb, "legacy_ce"),
                                "confirmed_by_epoch_4": reached is not None and reached["epoch"] <= 4,
                                "e3_e4_confirmed": target(qb[2:4]) is not None,
                                "validation": qb}
        data[seed] = comparisons

    return {"summary": summaries(data), "seeds": data, "epochs": epochs,
            "test_split_used": False}


def verify_replay(writer, reader):
    require(reader["restored_digests"] == writer["saved_transition_digests"] and
            reader["loaded_checkpoint_sha256"] == writer["transition_checkpoint_sha256"],
            "Cold readback binding differs")
    a, b = writer["history"][-1], reader["history"][0]
    require((a["epoch"], b["epoch"]) == (2, 2) and all(
        a[k] == b[k] for k in ("examples", "updates", "last_batch", "order_sha256", "training_edge", "lr")),
        "Cold replay does not match continuation work")
    direct = writer["transition_diagnostics"][-1]
    resumed = reader["transition_diagnostics"][0]
    left, right = direct["update_probes"], resumed["update_probes"]
    require(len(left) == len(right) and len(left) == 7, "Incomplete replay probes")
    for x, y in zip(left, right):
        require(all(x[k] == y[k] for k in ("update_in_epoch", "batch_size", "ids_sha256")) and
                all(x["layers"][k]["step_before"] == y["layers"][k]["step_before"] for k in x["layers"]),
                "Cold replay batch or optimizer step differs")
    f1 = abs(verified_epoch(a)["macro_f1"] - verified_epoch(b)["macro_f1"])
    ce = abs(a["validation_ce"] - b["validation_ce"])
    first_loss = abs(left[0]["loss"] - right[0]["loss"])
    first_update_delta = max(abs(left[0]["layers"][key]["relative_update_norm"] -
                                 right[0]["layers"][key]["relative_update_norm"]) for key in left[0]["layers"])
    return {"checkpoint_sha256": reader["loaded_checkpoint_sha256"], "exact_state_digests_at_readback": True,
            "first_full_batch_loss_abs_delta": first_loss,
            "first_full_batch_relative_update_max_abs_delta": first_update_delta,
            "last_tail_batch_loss_abs_delta": abs(left[-1]["loss"] - right[-1]["loss"]),
            "epoch2_macro_f1_abs_delta": f1, "epoch2_weighted_ce_abs_delta": ce,
            "epoch2_exact_model_digest": direct["native_model_sha256"] == resumed["native_model_sha256"],
            "same_first_update_within_tolerance": first_loss <= .002 and first_update_delta <= 2e-5,
            "epoch2_quality_within_tolerance": f1 <= .001 and ce <= .002}


def diagnostic_seed(output, seed, die, order):
    folder = output / f"seed_{seed}"
    folder.mkdir()
    statuses = []
    for arm in order:
        opts = ["--diagnostics"]
        if arm == "B":
            opts.append("--checkpoint-transition")
        statuses.append(run_arm(folder, seed, die, arm, 2, arm, opts))
        save(folder / "exits.json", statuses)
    writer = folder / "B" / "receipt.json"
    if writer.is_file():
        hashed = read_json(writer)["transition_checkpoint_sha256"]
        opts = ("--diagnostics", "--resume", str(folder / "B" / "transition.pt"), "--resume-sha", hashed)
        statuses.append(run_arm(folder, seed, die, "B", 2, "B_cold", opts))
        save(folder / "exits.json", statuses)
    return statuses


def analyze_diagnostics(output, allocation):
    by_seed = {}
    for item in allocation:
        seed = item["seed"]
        folder = output / f"seed_{seed}"
        exits = read_json(folder / "exits.json")
        require([row["arm"] for row in exits] == item["order"] + ["B_cold"] and
                all(row["exit_code"] == 0 for row in exits), f"Diagnostic failure for {seed}")
        receipts = {arm: read_json(folder / arm / "receipt.json") for arm in ARMS}
        arms = {}
        baseline = receipts["A"]
        for arm, row in receipts.items():
            require(row["diagnostics"] and not row["timing_eligible"] and
                    row["calibration_samples"] == 2048 and row["initial_head_sha256"] == baseline["initial_head_sha256"] and
                    row["calibration_ids_sha256"] == baseline["calibration_ids_sha256"], "Diagnostic binding differs")
            require(row["optimizer"]["betas"] == [.9, ARMS[arm][2]], "Wrong diagnostic optimizer")
            epochs = []
            for e, taps, reference in zip(row["history"], row["transition_diagnostics"], baseline["history"]):
                require(e["order_sha256"] == reference["order_sha256"] and
                        [t["update_in_epoch"] for t in taps["update_probes"]] == [1, 8, 32, 128, 512, 1406, 1407] and
                        taps["update_probes"][-1]["batch_size"] == 12, "Diagnostic work differs")
                native = verified_epoch(e)
                calibrated = verified_epoch({**e, **taps["validation_with_calibrated_bn"]})
                require(native["support"] == calibrated["support"], "BN comparison validation populations differ")
                epochs.append({"epoch": e["epoch"], "native_ce": native["ce"], "calibrated_ce": calibrated["ce"],
                               "native_macro_f1": native["macro_f1"], "calibrated_macro_f1": calibrated["macro_f1"],
                               "bn_layers": len(taps["bn_layer_changes"])})
            require(len(epochs) == 2, "Diagnostic epoch count differs")
            arms[arm] = epochs
        replay = verify_replay(receipts["B"], read_json(folder / "B_cold" / "receipt.json"))
        by_seed[seed] = {"bn_counterfactual": arms, "cold_replay": replay}
    return {"seeds": by_seed, "timing_eligible": False}


def allocation_for(groups, seeds, orders):
    return [{"seed": seed, "die": group[0], "partner": group[1], "order": list(order)}
            for seed, group, order in zip(seeds, groups, orders)]


def timed_phase(directory, allocation, epochs):
    directory.mkdir()
    save(directory / "allocation.json", allocation)
    print(json.dumps({"phase": directory.name, "allocation": allocation, "epochs": epochs}), flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = {i["seed"]: pool.submit(run_seed, directory, i["seed"], i["die"], i["order"], epochs)
                 for i in allocation}
        save(directory / "worker_exits.json", {s: t.result() for s, t in tasks.items()})
    result = analyze(directory, allocation, epochs)
    save(directory / "ANALYSIS.json", result)
    return result


def admission(result):
    d = result["summary"]["arms"]["D"]
    t = result["summary"]["contrasts"]["D_vs_A"]
    gates = {"four_e4_confirmations": d["e3_e4_confirmations"] == 4,
             "four_terminal_quality_passes": d["end_quality_pass_count"] == 4,
             "time_to_target": t["paired_target_coverage"] == 4 and t["median_paired_target_speedup"] >= 1.05,
             "whole_run_at_least_as_fast": t["median_paired_e2e_speedup"] >= 1}
    return {"all_pass": all(gates.values()), "gates": gates}


def main(output):
    output.mkdir(mode=0o700)
    code = 1
    try:
        for name in ("CONTRACT.md", "RELEASE.sha256"):
            shutil.copyfile(RELEASE / name, output / name)
        topology = subprocess.run(["npu-smi", "info", "-m"], check=True,
                                  text=True, capture_output=True, timeout=15).stdout
        (output / "topology.txt").write_text(topology, encoding="utf-8")
        import torch
        import torch_npu

        groups = visible_allocation(physical_map(topology), torch.npu.device_count())
        allocation = allocation_for(groups, SEEDS, ORDERS)
        primary = timed_phase(output / "factorial", allocation, 8)
        gate = admission(primary)
        save(output / "ADMISSION.json", gate)
        diagnostic = output / "diagnostics"
        diagnostic.mkdir()
        save(diagnostic / "allocation.json", allocation)
        print(json.dumps({"phase": diagnostic.name, "epochs": 2}), flush=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            tasks = {i["seed"]: pool.submit(diagnostic_seed, diagnostic, i["seed"], i["die"], i["order"])
                     for i in allocation}
            save(diagnostic / "worker_exits.json", {s: t.result() for s, t in tasks.items()})
        evidence = analyze_diagnostics(diagnostic, allocation)
        save(diagnostic / "ANALYSIS.json", evidence)
        if gate["all_pass"]:
            confirm = allocation_for(groups, CONFIRMATION_SEEDS, ("AD", "DA", "AD", "DA"))
            timed_phase(output / "long_confirmation", confirm, 16)
        save(output / "COMPLETION.json", {"factorial": "factorial", "diagnostics": "diagnostics",
                                          "long_confirmation_executed": gate["all_pass"], "test_split_used": False})
        code = 0
    finally:
        (output / "terminal.txt").write_text(f"exit_code={code}\n", encoding="utf-8")
        manifest(output)
    return code


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]).resolve()))
