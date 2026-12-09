"""Verify the four-card release and regenerate study tables from raw receipts."""

import argparse
import csv
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path
from statistics import median

from analyze_precision import read_json, require
from run_precision_replication import physical_map
from run_study import (ARMS, CONFIRMATION_SEEDS, ORDERS, SEEDS, admission, analyze,
                       analyze_diagnostics, verify_replay)

RELEASE = Path(__file__).resolve().parent


def digest(path):
    result = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def verify_manifest(root, name="MANIFEST.sha256", full=True):
    listed = set()
    for line in (root / name).read_text(encoding="utf-8").splitlines():
        expected, rel = line.split("  ", 1)
        path = (root / rel).resolve()
        require(path.is_relative_to(root.resolve()) and path not in listed, "Unsafe or repeated manifest path")
        require(digest(path) == expected, f"Hash differs for {path}")
        listed.add(path)
    if full:
        files = {p.resolve() for p in root.rglob("*") if p.is_file() and p != root / name}
        require(listed == files, f"Incomplete manifest for {root}")
    return len(listed)


def same_result(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same_result(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(same_result(a, b) for a, b in zip(left, right))
    if isinstance(left, float):
        return isclose(left, right, rel_tol=0, abs_tol=1e-14)
    return left == right


def agree(recomputed, saved):
    require(same_result(json.loads(json.dumps(recomputed)), read_json(saved)), f"Worker and local outputs differ for {saved}")


def verify_allocation(path, topology, seeds, orders):
    allocation = read_json(path / "allocation.json")
    require([row["seed"] for row in allocation] == list(seeds) and
            ["".join(row["order"]) for row in allocation] == list(orders), "Wrong seed cohort or run order")
    require(len({row["die"]["physical_card"] for row in allocation}) == 4, "Expected four physical cards")
    for row in allocation:
        a, b = row["die"], row["partner"]
        require(a["physical_card"] == b["physical_card"] and a["chip"] != b["chip"] and
                all(topology[p["logical_device"]] == p for p in (a, b)), "Wrong die mapping")
    return allocation


def receipt(folder, seed, arm):
    return read_json(folder / f"seed_{seed}" / arm / "receipt.json")


def independent_validation(row):
    counts = row["confusion"]
    tp = [counts[i][i] for i in range(9)]
    actual = [sum(counts[i]) for i in range(9)]
    predicted = [sum(line[i] for line in counts) for i in range(9)]
    f1 = fsum(2 * t / (a + p) for t, a, p in zip(tp, actual, predicted)) / 9
    sizes, means = row["validation_ce_batch_sizes"], row["validation_ce_batch_means"]
    require(sizes == [256] * 39 + [20] and sum(actual) == 10004, "Wrong validation sample set")
    ce, legacy = fsum(n * m for n, m in zip(sizes, means)) / sum(sizes), fsum(means) / len(means)
    require(isclose(ce, row["validation_ce"], abs_tol=1e-12) and
            isclose(legacy, row["validation_ce_legacy_batch_mean"], rel_tol=2e-7, abs_tol=1e-8), "CE reducer mismatch")
    return {"macro_f1": f1, "ce": ce, "legacy_ce": legacy, "worst_recall": min(t / a for t, a in zip(tp, actual))}


def read_timed(folder, allocation, epochs):
    data = analyze(folder, allocation, epochs)
    agree(data, folder / "ANALYSIS.json")
    observed_epochs, runs = [], []
    shots = sum(len(i["order"]) for i in allocation)
    require(len(list(folder.glob("seed_*/*/receipt.json"))) == shots, "Wrong number of timed runs")
    for item in allocation:
        seed = item["seed"]
        for arm in item["order"]:
            raw = receipt(folder, seed, arm)
            summary = data["seeds"][seed][arm]
            rows = []
            for row in raw["history"]:
                row_out = {"seed": seed, "arm": arm, "physical_card": item["die"]["physical_card"],
                           "epoch": row["epoch"], "training_edge": row["training_edge"],
                           "seconds": row["elapsed_since_launch_seconds"], "loop_seconds": row["training_loop_seconds"],
                           "validation_seconds": row["validation_seconds"], **independent_validation(row)}
                rows.append(row_out)
            require(all(a["seconds"] < b["seconds"] for a, b in zip(rows, rows[1:])), "Clock not monotonic")
            for metric, key in (("ce", "target"), ("legacy_ce", "legacy_target")):
                target = next((b for a, b in zip(rows, rows[1:]) if all(
                    x["macro_f1"] >= .985 and x[metric] <= .07 for x in (a, b))), None)
                require((None if target is None else {k: target[k] for k in ("epoch", "seconds")}) == summary[key],
                        "Independent target evaluation differs")
            observed_epochs.extend(rows)
            final = rows[-1]
            runs.append({"seed": seed, "arm": arm, "e3_f1": rows[2]["macro_f1"], "e3_ce": rows[2]["ce"],
                         "e4_f1": rows[3]["macro_f1"], "e4_ce": rows[3]["ce"], "e3_e4": summary["e3_e4_confirmed"],
                         "target_epoch": (summary["target"] or {}).get("epoch"),
                         "target_seconds": (summary["target"] or {}).get("seconds"),
                         "legacy_target_epoch": (summary["legacy_target"] or {}).get("epoch"),
                         "total_seconds": summary["whole_seconds"], "loop_seconds": fsum(r["loop_seconds"] for r in rows),
                         "validation_seconds": fsum(r["validation_seconds"] for r in rows), "setup_seconds": summary["setup_seconds"],
                         "terminal_f1": final["macro_f1"],
                         "terminal_ce": final["ce"], "terminal_legacy_ce": final["legacy_ce"],
                         "terminal_min_class_recall": final["worst_recall"], "terminal_quality_pass": summary["quality_pass"],
                         "max_paired_recall_drop": summary["worst_recall_drop"], "peak_bytes": summary["npu_peak_allocated_bytes"]})
    return data, observed_epochs, sorted(runs, key=lambda row: (row["seed"], row["arm"]))


def read_diagnostics(folder, timed, allocation):
    result = analyze_diagnostics(folder, allocation)
    agree(result, folder / "ANALYSIS.json")
    require(len(list(folder.glob("seed_*/*/receipt.json"))) == 20, "Wrong number of diagnostic receipts")
    recorded_exits = read_json(folder / "worker_exits.json")
    observations, moments, replays = [], [], []
    for item in allocation:
        seed = item["seed"]
        exits = read_json(folder / f"seed_{seed}/exits.json")
        require(exits == recorded_exits[str(seed)] and [r["arm"] for r in exits] == item["order"] + ["B_cold"] and
                all(r["exit_code"] == 0 for r in exits), "Diagnostic subprocess failed or order differs")
        baseline = receipt(folder, seed, "A")
        for arm in ARMS:
            raw = receipt(folder, seed, arm)
            primary = receipt(timed, seed, arm)
            require(raw["diagnostics"] and not raw["timing_eligible"] and raw["calibration_samples"] == 2048 and
                    raw["calibration_ids_sha256"] == baseline["calibration_ids_sha256"] and
                    len(raw["history"]) == len(raw["transition_diagnostics"]) == 2, "Wrong diagnostic scope")
            require(all(raw[k] == primary[k] for k in (
                "weights_sha256", "dataset_sha256", "cache_manifest_sha256", "initial_head_sha256", "seed",
                "evaluation_edge", "training_edge", "restore_after_epoch", "optimizer")), "Diagnostic differs from timed arm")
            for epoch, taps, control in zip(raw["history"], raw["transition_diagnostics"], primary["history"]):
                require(all(epoch[k] == control[k] for k in (
                    "epoch", "updates", "examples", "last_batch", "order_sha256", "training_edge")), "Diagnostic work differs")
                native = independent_validation(epoch)
                calibrated = independent_validation(taps["validation_with_calibrated_bn"])
                require(len(taps["bn_layer_changes"]) == 20, "Unexpected BatchNorm layer count")
                observations.append({"seed": seed, "arm": arm, "epoch": epoch["epoch"], "native_ce": native["ce"],
                                     "calibrated_ce": calibrated["ce"], "ce_change": calibrated["ce"] - native["ce"],
                                     "native_f1": native["macro_f1"], "calibrated_f1": calibrated["macro_f1"],
                                     "f1_change": calibrated["macro_f1"] - native["macro_f1"],
                                     "bn_layers": len(taps["bn_layer_changes"])})
                samples = taps["update_probes"]
                require([r["update_in_epoch"] for r in samples] == [1, 8, 32, 128, 512, 1406, 1407] and
                        [r["batch_size"] for r in samples] == [64] * 6 + [12], "Wrong transition probes")
                for step in samples:
                    require(len(step["layers"]) == 6, "Wrong layer-probe count")
                    for layer, metrics in step["layers"].items():
                        require(metrics["step_before"] == (epoch["epoch"] - 1) * 1407 + step["update_in_epoch"] - 1,
                                "Unexpected optimizer step")
                        moments.append({"seed": seed, "arm": arm, "epoch": epoch["epoch"], "update": step["update_in_epoch"],
                                        "layer": layer, "batch_size": step["batch_size"], "batch_sha256": step["ids_sha256"],
                                        **metrics})
        replay = verify_replay(receipt(folder, seed, "B"), receipt(folder, seed, "B_cold"))
        require(same_result(replay, result["seeds"][seed]["cold_replay"]), "Replay summary differs from recomputation")
        require(replay["checkpoint_sha256"] == digest(folder / f"seed_{seed}" / "B" / "transition.pt"), "Cold replay hash differs")
        replays.append({"seed": seed, **replay})
    return observations, moments, replays


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def worksheet(timed, diagnostic, seed):
    arm = "D"
    raw = receipt(timed, seed, arm)
    rows = [raw["history"][i] for i in (2, 3)]
    text = ["# Author verification worksheet", "", "The first prespecified seed is the worked example. "
            "The figures below were derived by the analysis script. There is space for independent review.", "",
            f"## {seed}, arm {arm}, consecutive validations", "",
            "| Epoch | Full-batch CE sum (39 means) | Tail CE mean | Weighted CE | Legacy CE | Macro-F1 | Elapsed (s) |",
            "|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        q = independent_validation(row)
        means = row["validation_ce_batch_means"]
        text.append(f'| {row["epoch"]} | {fsum(means[:-1]):.10f} | {means[-1]:.10f} | {q["ce"]:.8f} | '
                    f'{q["legacy_ce"]:.8f} | {q["macro_f1"]:.8f} | {row["elapsed_since_launch_seconds"]:.4f} |')
    bn_source = receipt(diagnostic, seed, "B")
    native = independent_validation(bn_source["history"][0])
    adjusted = independent_validation(bn_source["transition_diagnostics"][0]["validation_with_calibrated_bn"])
    checkpoint = bn_source["transition_checkpoint_sha256"]
    text.extend(["", "Compute weighted CE as `(256 × full-batch sum + 20 × tail mean) / 10004`. "
                 "For each confusion matrix, compute each class F1 as `2 TP / (row sum + column sum)`, then take the "
                 "mean across the nine classes. Compare both epochs with the cutoffs. Use the second validation's "
                 "elapsed time only when the pair qualifies.", "",
                 f"## {seed}, arm B, fixed-weight normalization and checkpoint", "",
                 f"E1 native CE was {native['ce']:.8f} and calibrated CE was {adjusted['ce']:.8f}. "
                 f"The change was {adjusted['ce'] - native['ce']:+.8f}. Inspect the native model digest and "
                 "calibrated validation in `transition_diagnostics`.", "",
                 f"Hash `evidence/study_01/diagnostics/seed_{seed}/B/transition.pt`. The receipt records SHA-256 "
                 f"`{checkpoint}`. Compare the writer's saved state digests with `B_cold/receipt.json`. "
                 "First-update agreement and complete-epoch repeatability have distinct tolerances.", "",
                 "## Independent author record", "", "- Reviewer and date", "- Recomputed values and decision",
                 "- Receipt paths and any discrepancy", ""])
    return "\n".join(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw", type=Path)
    ap.add_argument("derived", type=Path)
    ap.add_argument("--preflight", type=Path, required=True)
    args = ap.parse_args()
    raw, derived, preflight = args.raw, args.derived, args.preflight
    manifest_entries = verify_manifest(raw)
    preflight_entries = verify_manifest(preflight)
    verify_manifest(RELEASE, "RELEASE.sha256", full=False)
    verify_manifest(RELEASE, "PHYSICAL_PREFLIGHT.sha256", full=False)
    require(digest(raw / "RELEASE.sha256") == digest(RELEASE / "RELEASE.sha256"), "Worker release differs")
    require((raw / "terminal.txt").read_text().strip() == "exit_code=0", "Worker did not complete successfully")
    qualification = read_json(RELEASE / "PREFLIGHT_ANALYSIS.json")
    require(digest(preflight / "MANIFEST.sha256") == qualification["manifest_sha256"], "Wrong preflight pilot")
    for name, expected in qualification["training_source_sha256"].items():
        require(digest(RELEASE / name) == expected, "Current trainer differs from the pilot")
    replay = verify_replay(read_json(preflight / "writer/receipt.json"), read_json(preflight / "reader/receipt.json"))
    require(same_result(replay, qualification["cold_replay"]), "Preflight readback differs")

    topology = physical_map((raw / "topology.txt").read_text(encoding="utf-8"))
    timed, diagnostic = raw / "factorial", raw / "diagnostics"
    allocation = verify_allocation(timed, topology, SEEDS, ORDERS)
    require(read_json(diagnostic / "allocation.json") == allocation, "Diagnostic card binding differs")
    data, epochs, endpoints = read_timed(timed, allocation, 8)
    bn, moments, replays = read_diagnostics(diagnostic, timed, allocation)
    decision = admission(data)
    agree(decision, raw / "ADMISSION.json")
    completion = read_json(raw / "COMPLETION.json")
    require(completion["test_split_used"] is False and completion["long_confirmation_executed"] == decision["all_pass"],
            "Completion or promotion differs")
    derived.mkdir(parents=True, exist_ok=True)
    results = {"factorial": data, "admission": decision, "completion": completion, "preflight": qualification,
               "verified_manifest_entries": manifest_entries, "verified_preflight_entries": preflight_entries,
               "bn": bn, "replays": replays, "endpoints": endpoints,
               "diagnostic_e2_probes": [r for r in moments if r["epoch"] == 2 and
                                       r["layer"] in {"conv1.weight", "layer4.0.conv1.weight"}]}
    write_rows(derived / "ALL_EPOCHS.csv", epochs)
    write_rows(derived / "ALL_SEEDS.csv", endpoints)
    write_rows(derived / "BN_COUNTERFACTUAL.csv", bn)
    write_rows(derived / "MOMENT_PROBES.csv", moments)
    write_rows(derived / "COLD_REPLAY.csv", replays)
    (derived / "AUTHOR_VERIFICATION.md").write_text(worksheet(timed, diagnostic, SEEDS[0]), encoding="utf-8")
    if decision["all_pass"]:
        path = raw / "long_confirmation"
        confirm = verify_allocation(path, topology, CONFIRMATION_SEEDS, ("AD", "DA", "AD", "DA"))
        results["confirmation"], long_epochs, long_runs = read_timed(path, confirm, 16)
        write_rows(derived / "CONFIRMATION_EPOCHS.csv", long_epochs)
        write_rows(derived / "CONFIRMATION_SEEDS.csv", long_runs)
    (derived / "VERIFIED_RESULTS.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"manifest_entries": manifest_entries, "epochs": len(epochs), "endpoints": len(endpoints),
                      "bn": len(bn), "probes": len(moments), "replays": len(replays), "admission": decision}))


if __name__ == "__main__":
    main()
