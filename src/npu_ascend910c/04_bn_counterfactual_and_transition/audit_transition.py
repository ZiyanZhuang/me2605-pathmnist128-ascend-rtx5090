"""Read back the checkpoint-fork cohorts and independently rebuild their endpoint tables."""

import argparse
import csv
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path
from statistics import median

from analyze_precision import read_json, require
from run_precision_replication import physical_map
from run_transition import FIRST, ORDERS, PRIMARY, RELEASE, SECOND, analyze, next_round


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(8 << 20), b""):
            h.update(data)
    return h.hexdigest()


def verify_manifest(folder, name="MANIFEST.sha256", complete=True):
    entries = {}
    for row in (folder / name).read_text(encoding="utf-8").splitlines():
        expected, rel = row.split("  ", 1)
        path = (folder / rel).resolve()
        require(path.is_relative_to(folder.resolve()) and path not in entries, "Unexpected digest path")
        require(digest(path) == expected, f"Readback mismatch for {path}")
        entries[path] = expected
    if complete:
        files = {p.resolve() for p in folder.rglob("*") if p.is_file() and p != folder / name}
        require(set(entries) == files, f"Manifest coverage differs for {folder}")
    return len(entries)


def same(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(same(x,y) for x,y in zip(left,right))
    if isinstance(left, float):
        return isclose(left, right, rel_tol=0, abs_tol=1e-13)
    return left == right


def check_saved(obj, path):
    require(same(json.loads(json.dumps(obj)), read_json(path)), f"Worker and local calculations differ: {path}")


def own_epoch(row):
    sizes, means = row["validation_ce_batch_sizes"], row["validation_ce_batch_means"]
    require(sizes == [256] * 39 + [20], "Validation size/order differs")
    ce, legacy = fsum(a*b for a,b in zip(sizes,means))/sum(sizes), fsum(means)/len(means)
    require(isclose(ce, row["validation_ce"], abs_tol=1e-12) and
            isclose(legacy, row["validation_ce_legacy_batch_mean"], abs_tol=1e-8, rel_tol=2e-7), "CE readback error")
    cm = row["confusion"]
    actual, predicted = list(map(sum,cm)), list(map(sum,zip(*cm)))
    require(len(cm) == len(predicted) == 9 and sum(actual) == 10004, "Unexpected confusion matrix size")
    f1 = fsum(2 * cm[i][i] / (actual[i] + predicted[i]) for i in range(9)) / 9
    recalls = [cm[i][i]/actual[i] for i in range(9)]
    return {"ce": ce, "legacy_ce": legacy, "macro_f1": f1, "min_recall": min(recalls)}


def first_pair(rows, threshold, metric):
    for i in range(1,len(rows)):
        if all(r["macro_f1"] >= threshold and r[metric] <= .07 for r in rows[i-1:i+1]):
            return rows[i]
    return None


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cohort(phase, topology, seeds, arms):
    allocation = read_json(phase / "allocation.json")
    require([row["seed"] for row in allocation] == list(seeds) and
            ["".join(row["order"]) for row in allocation] == list(ORDERS), "Wrong preregistered allocation")
    require(len({r["die"]["physical_card"] for r in allocation}) == 4 and
            all(r["die"]["physical_card"] == r["partner"]["physical_card"] and r["die"]["chip"] != r["partner"]["chip"] and
                all(topology[d["logical_device"]] == d for d in (r["die"],r["partner"])) for r in allocation), "Wrong die mapping")
    require(len(list(phase.glob("seed_*/*/receipt.json"))) == 20, "Unexpected number of original receipts")
    result = analyze(phase, allocation, arms)
    check_saved(result, phase / "ANALYSIS.json")
    per_epoch, endpoints, sensitivity = [], [], []
    for seed in seeds:
        directory = phase / f"seed_{seed}"
        parent = read_json(directory / "parent/receipt.json")
        for arm, (window, policy) in arms.items():
            source = read_json(directory / arm / "receipt.json")
            raw = parent["history"] + source["history"]
            rows = []
            for row in raw:
                artifact = {"phase": phase.name, "seed": seed, "arm": arm, "window": window, "bn_policy": policy,
                            "epoch": row["epoch"], "edge": row["training_edge"],
                            "seconds": row["elapsed_since_launch_seconds"] + (parent["elapsed_seconds"] if row["epoch"] > 1 else 0),
                            "validation_seconds": row["validation_seconds"], "calibration_seconds": row.get("calibration_seconds", 0.0),
                            "train_loop_seconds": row["training_loop_seconds"], **own_epoch(row)}
                rows.append(artifact)
            per_epoch.extend(rows)
            require(all(x["seconds"] < y["seconds"] for x,y in zip(rows,rows[1:])), "Elapsed timing is not monotonic")
            branch = result["seeds"][seed][arm]
            first = first_pair(rows,.985,"ce")
            alternate = first_pair(rows,.985,"legacy_ce")
            for observed, field in ((first,"target"),(alternate,"legacy_target")):
                reference = None if observed is None else {k: observed[k] for k in ("epoch","seconds")}
                require(branch[field] == reference, "Independent target readback differs")
            for floor in (.9849, .985, .9851):
                hit = first_pair(rows,floor,"ce")
                sensitivity.append({"phase":phase.name,"seed":seed,"arm":arm,"f1_cutoff":floor,
                                    "e3_e4": first_pair(rows[2:4],floor,"ce") is not None,
                                    "target_epoch": hit["epoch"] if hit else None, "target_seconds": hit["seconds"] if hit else None})
            endpoints.append({"phase":phase.name,"seed":seed,"arm":arm,"window":window,"bn_policy":policy,
                              "e3_f1":rows[2]["macro_f1"],"e3_ce":rows[2]["ce"],"e4_f1":rows[3]["macro_f1"],"e4_ce":rows[3]["ce"],
                              "e3_e4":branch["e3_e4"],"target_epoch":first["epoch"] if first else None,
                              "target_seconds":first["seconds"] if first else None,"legacy_target_epoch":alternate["epoch"] if alternate else None,
                              "legacy_target_seconds":alternate["seconds"] if alternate else None,
                              "total_seconds":branch["seconds"],"parent_seconds":branch["parent_seconds"],
                              "branch_seconds":branch["branch_seconds"],"cold_load_seconds":branch["cold_load_seconds"],
                              "calibration_seconds":fsum(r["calibration_seconds"] for r in rows),
                              "terminal_ce":rows[-1]["ce"],"terminal_legacy_ce":rows[-1]["legacy_ce"],
                              "terminal_f1":rows[-1]["macro_f1"],"terminal_min_recall": rows[-1]["min_recall"],
                              "worst_paired_recall_drop":branch["worst_paired_recall_drop"],"terminal_pass":branch["terminal_pass"]})
    return result, per_epoch, endpoints, sensitivity


def noise(follow):
    rows = []
    for seed,pair in follow["seeds"].items():
        a,b = pair["A"],pair["B"]
        rows.append({"seed":seed,"a_target_epoch":(a["target"] or {}).get("epoch"),"b_target_epoch":(b["target"] or {}).get("epoch"),
                     "seconds_difference":b["target"]["seconds"]-a["target"]["seconds"] if a["target"] and b["target"] else None,
                     "e8_ce_difference":b["history"][-1]["ce"]-a["history"][-1]["ce"],
                     "e8_f1_difference":b["history"][-1]["macro_f1"]-a["history"][-1]["macro_f1"],
                     "total_seconds_difference":b["seconds"]-a["seconds"]})
    return rows


def interactions(primary):
    rows = []
    for seed,pair in primary["seeds"].items():
        times = [pair[arm]["target"]["seconds"] for arm in "ABCD" if pair[arm]["target"]]
        ce = [pair[arm]["history"][-1]["ce"] for arm in "ABCD"]
        rows.append({"seed":seed,"target_seconds":times[3]-times[1]-times[2]+times[0] if len(times) == 4 else None,
                     "terminal_ce":ce[3]-ce[1]-ce[2]+ce[0]})
    return rows


def treatment_against_repeats(follow):
    rows = []
    for seed,pair in follow["seeds"].items():
        a,b = pair["A"],pair["B"]
        for arm in "CD":
            s = pair[arm]
            t = [r["target"]["seconds"] for r in (a,b,s) if r["target"]]
            rows.append({"seed":seed,"arm":arm,"seconds_vs_both_mean": t[2]-(t[0]+t[1])/2 if len(t) == 3 else None,
                         "faster_than_both":len(t) == 3 and t[2] < min(t[:2]),
                         "ce_delta_vs_both_mean":s["history"][-1]["ce"]-(a["history"][-1]["ce"]+b["history"][-1]["ce"])/2})
    return rows


def author_worksheet(raw):
    seed = FIRST[0]
    folder = raw/f"primary/seed_{seed}"
    parent = read_json(folder/"parent/receipt.json")
    chosen = read_json(folder/"B/receipt.json")
    epochs = [e for e in chosen["history"] if e["epoch"] in (3,4)]
    rows = [f"# Author verification worksheet\n\nWorked example for the first fixed seed {seed}, arm B.",
            "\n| Epoch | Sum of 39 full-batch CE means | 20-sample tail mean | Weighted CE | Macro-F1 | Branch elapsed (s) |",
            "|---:|---:|---:|---:|---:|---:|"]
    for e in epochs:
        means = e["validation_ce_batch_means"]
        q = own_epoch(e)
        rows.append(f'| {e["epoch"]} | {fsum(means[:-1]):.12f} | {means[-1]:.12f} | {q["ce"]:.9f} | '
                    f'{q["macro_f1"]:.9f} | {e["elapsed_since_launch_seconds"]:.5f} |')
    rows += ["", "Compute `(256 × sum + 20 × tail) / 10004`. Recompute macro-F1 by averaging the nine class F1 values, "
             "using `2 × diagonal / (row support + column support)` for each class. Inspect the unrounded values at the cutoff.",
             "", f"The measured parent elapsed time was {parent['elapsed_seconds']:.5f} seconds. Add the confirming branch validation's "
             "elapsed seconds to that parent total. The parent time includes checkpoint save, and the branch time includes cold readback.",
             "", "Hash `primary/seed_2026121111/parent/transition.pt` under `evidence/study_01`. Compare with the value",
             f"`{parent['transition_checkpoint_sha256']}` and review the five restored digest fields in every branch receipt.",
             "", "## Author review record", "", "- Reviewer and date", "- Operand checks and resulting decision", "- Evidence paths and discrepancies", ""]
    return "\n".join(rows)


def main(raw, pilot, output):
    counts = {"worker":verify_manifest(raw), "pilot":verify_manifest(pilot),
              "release":verify_manifest(RELEASE,"RELEASE.sha256",False),"qualification":verify_manifest(RELEASE,"PHYSICAL_PREFLIGHT.sha256",False)}
    require(digest(raw / "RELEASE.sha256") == digest(RELEASE / "RELEASE.sha256"), "Worker release differs")
    require((raw/"terminal.txt").read_text().strip() == "exit_code=0", "Worker did not finish successfully")
    require(read_json(raw/"COMPLETION.json") == {"primary":4,"followup":4,"test_split_used":False}, "Unexpected completion marker")
    qualification = read_json(RELEASE/"PHYSICAL_PREFLIGHT.json")
    require(digest(pilot/"MANIFEST.sha256") == qualification["manifest_sha256"], "Wrong qualification pilot")
    topology = physical_map((raw/"topology.txt").read_text(encoding="utf-8"))
    primary, pe, pr, ps = cohort(raw/"primary",topology,FIRST,PRIMARY)
    selection = next_round(primary)
    check_saved(selection,raw/"NEXT_EXPERIMENT.json")
    base = primary["summary"]["A"]
    documented = {k:r for k,r in primary["summary"].items() if k != "A" and r["terminal_passes"] == 4 and
                  r["e3_e4_passes"] >= base["e3_e4_passes"] and r["paired_targets"] == 4 and
                  r["target_speedup"] >= 1.02 and r["total_speedup"] >= .99}
    documented_choice = max(documented, key=lambda arm: documented[arm]["target_speedup"]) if documented else None
    require(documented_choice == selection["selected_primary_arm"], "Written and implemented decisions diverge")
    followup, fe, fr, fs = cohort(raw/"followup",topology,SECOND,selection["arms"])
    repeats = noise(followup)
    effects = interactions(primary)
    relative = treatment_against_repeats(followup)
    output.mkdir(parents=True,exist_ok=True)
    write_csv(output/"ALL_EPOCHS.csv",pe+fe)
    write_csv(output/"ALL_ENDPOINTS.csv",pr+fr)
    write_csv(output/"SENSITIVITY.csv",ps+fs)
    write_csv(output/"REPEATED_CONTROLS.csv",repeats)
    write_csv(output/"PRIMARY_INTERACTION.csv",effects)
    write_csv(output/"FOLLOWUP_VS_BOTH_BASELINES.csv",relative)
    (output/"AUTHOR_VERIFICATION.md").write_text(author_worksheet(raw),encoding="utf-8")
    result = {"verified_manifest_counts":counts,"primary":primary,"followup":followup,"selection":selection,
              "documented_gate_readback":{"selected_arm":documented_choice,"written_end_to_end_floor":.99,
                                          "worker_end_to_end_floor":.98,"same_selection":True},
              "repeatability":repeats,"interaction":effects,"followup_vs_both":relative,
              "endpoints":pr+fr,"sensitivity":ps+fs,"test_split_used":False}
    (output/"VERIFIED_RESULTS.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"counts":counts,"trajectories":len(pr+fr),"epoch_rows":len(pe+fe),"selected":selection["selected_primary_arm"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    parser.add_argument("pilot",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    main(args.raw,args.pilot,args.output)
