"""Audit four-card worker evidence and export all paired and per-step measurements."""

import argparse
import csv
from datetime import datetime
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path
from statistics import median
from zipfile import ZIP_DEFLATED, ZipFile

from analyze_precision import read_json, require
from input_cache import sha
from mechanisms import residual_scale
from grad_norm import CALIBRATION, WINDOW_END
from run_campaign import analyze, assess_campaign, choose_clip
from run_transition import save
from seal_grad import ROOT, manifest, prove


def same(a, b):
    def compare(x, y):
        if type(x) is not type(y):
            return False
        if isinstance(x, dict):
            return x.keys() == y.keys() and all(compare(v, y[k]) for k, v in x.items())
        if isinstance(x, list):
            return len(x) == len(y) and all(compare(u, v) for u, v in zip(x, y))
        if isinstance(x, float):
            return isclose(x, y, rel_tol=1e-12, abs_tol=1e-12)
        return x == y
    return compare(json.loads(json.dumps(a)), json.loads(json.dumps(b)))


def csv_table(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def export(out, matches):
    endpoints, epochs, gradients, transitions, failures = [], [], [], [], []
    for round_dir, attempt, result in matches:
        for item in result["seed_runs"]:
            seed, runs = item["seed"], item["runs"]
            folder = attempt / f"seed_{seed}"
            for error in item["exits"]:
                if error["exit_code"]:
                    failures.append({"round": round_dir.name, "seed": seed, **error})
            parent_path = folder / "parent/receipt.json"
            if not parent_path.exists():
                continue
            parent = read_json(parent_path)
            initial = parent["history"][0]
            for tag, run in runs.items():
                raw = read_json(folder / tag / "receipt.json")
                final = run["history"][-1]
                policy = raw["campaign"]["grad_policy"]
                endpoints.append({"round": round_dir.name, "seed": seed, "arm": tag, "policy": policy,
                    "residual": raw["campaign"]["residual"], "epochs": len(run["history"]), "target_e34": run["e34"],
                    "target_epoch": run["target"] and run["target"]["epoch"],
                    "target_seconds": run["target"] and run["target"]["seconds"],
                    "legacy_target_epoch": run["legacy_target"] and run["legacy_target"]["epoch"],
                    "legacy_target_seconds": run["legacy_target"] and run["legacy_target"]["seconds"],
                    "total_seconds": run["seconds"], "terminal_weighted_ce": final["ce"],
                    "terminal_legacy_ce": final["legacy_ce"], "terminal_macro_f1": final["macro_f1"],
                    "terminal_min_recall": min(final["recall"]), "checkpoint_sha256": raw["loaded_checkpoint_sha256"]})
                for quality in run["history"]:
                    raw_epoch = initial if quality["epoch"] == 1 else raw["history"][quality["epoch"]-2]
                    if quality["epoch"] > 1:
                        method = raw["campaign"]["residual"]
                        recorded = raw_epoch["mechanisms"]
                        require(recorded["residual_scale"] == residual_scale(method,quality["epoch"]) and
                                recorded["residual_blocks"] == (2 if method == "deep75" else 0),
                                "Recorded residual intervention differs")
                    summary = quality["grad_summary"] or {}
                    epochs.append({"round": round_dir.name, "seed": seed, "arm": tag, "policy": policy,
                        "epoch": quality["epoch"], "edge": quality["edge"], "macro_f1": quality["macro_f1"],
                        "weighted_ce": quality["ce"], "legacy_ce": quality["legacy_ce"],
                        "loop_seconds": quality["loop_seconds"], "elapsed_seconds": quality["seconds"],
                        "grad_samples": summary.get("sample_count"), "grad_p50": summary.get("p50"),
                        "grad_p95_nearest": summary.get("p95_nearest"), "grad_max": summary.get("max"),
                        "exposed_steps": summary.get("eligible_steps"), "clipped_steps": summary.get("clipped_steps")})
                    if quality["epoch"] > 1:
                        trace = raw_epoch["train/grad_norm"]
                        if trace:
                            gradients.extend({"round": round_dir.name, "seed": seed, "arm": tag, "policy": policy,
                                "epoch": quality["epoch"], "step": k, "train/grad_norm": norm, "scale": c,
                                "derived_post_norm": norm*c} for k,norm,c in trace["samples"])
                if raw["history"][0]["train/grad_norm"]:
                    pre = initial["train/grad_norm"]["samples"]
                    post = raw["history"][0]["train/grad_norm"]
                    e1 = median(v for i,v,_ in pre if i > initial["updates"]-32)
                    e2 = median(v for i,v,_ in post["samples"] if i <= 32)
                    window = [(v,c) for step,v,c in post["samples"] if CALIBRATION < step <= WINDOW_END]
                    energy = fsum(v*v for v,c in window)
                    removed = fsum(v*v*(1-c*c) for v,c in window)
                    transitions.append({"round": round_dir.name, "seed": seed, "arm": tag, "policy": policy,
                        "residual": raw["campaign"]["residual"], "E1_last32_grad_p50": e1, "E2_first32_grad_p50": e2,
                        "transition_ratio": e2 / e1, "E2_q90_threshold": post["calibrated_thresholds"]["q90"],
                        "E2_q70_threshold": post["calibrated_thresholds"]["q70"], "E2_grad_p95": post["summary"]["p95_nearest"],
                        "E2_clip_count": post["summary"]["clipped_steps"], "E2_clip_eligible": post["summary"]["eligible_steps"],
                        "window_raw_squared_norm_sum": energy, "window_squared_norm_removed_fraction": removed/energy})
            gradients.extend({"round": round_dir.name, "seed": seed, "arm": "parent", "policy": "monitor",
                "epoch": 1, "step": k, "train/grad_norm": norm, "scale": c,
                "derived_post_norm": norm*c} for k,norm,c in initial["train/grad_norm"]["samples"])
    for name, rows in (("ALL_SEEDS",endpoints),("ALL_EPOCHS",epochs),("GRAD_NORM_SAMPLES",gradients),
                       ("TRANSITION_NORMS",transitions),("PROCESS_FAILURES",failures)):
        csv_table(out / f"{name}.csv", rows)
    return {"trajectory_count": len(endpoints), "trajectory_epoch_count": len(epochs), "gradient_samples": len(gradients),
            "failed_processes": len(failures), "legacy_target_changes": sum(
                r["target_epoch"] != r["legacy_target_epoch"] for r in endpoints)}


def author_example(out, pilot, first):
    check = next(x for x in pilot["e2_receipts"]["q70"]["proofs"] if x["coefficient"] < 1)
    tau = pilot["e2_receipts"]["q70"]["thresholds"]["q70"]
    folder, attempt, result = first
    sample = next(x for x in result["seed_runs"] if "B" in x["runs"] and "D" in x["runs"])
    seed, arms = sample["seed"], sample["runs"]
    original = read_json(attempt / f"seed_{seed}/D/receipt.json")
    final = original["history"][-1]
    means, sizes = final["validation_ce_batch_means"], final["validation_ce_batch_sizes"]
    weighted, legacy = fsum(k*v for k,v in zip(sizes,means))/sum(sizes), fsum(means)/len(means)
    a,b = (arms[tag]["target"] for tag in ("B","D"))
    timing = f"Targets were {a['seconds']:.5f} s in B and {b['seconds']:.5f} s in D." if a and b else \
             "A paired target time is censored where a branch missed the sustained gate."
    lines = ["# Author verification worksheet", "",
             "1. Read the q70 pilot receipt. For the first E2 active proof, sort the first 32 pre-clip norms "
             "and select the 23rd order statistic as the q70 threshold.",
             f"2. At step {check['step']}, τ = {tau:.8f} and the measured pre-clip norm is {check['raw']:.8f}. "
             f"The coefficient min(1, τ/(norm+1e−6)) is {check['coefficient']:.8f}. "
             f"The device independently measured a post-clip norm of {check['observed_post']:.8f}.",
             f"3. In {folder.name}, use fixed seed {seed} and branch D. Verify the parent and both restored digests. "
             f"Using the {sum(sizes)} individual weights yields CE {weighted:.10f}. "
             f"Giving all {len(sizes)} batches equal weight yields CE {legacy:.10f}.",
             "4. Check macro-F1 and each class recall from the integer confusion matrix. Find the earliest "
             "two consecutive qualifying validations. " + timing, ""]
    (out/"AUTHOR_VERIFICATION.md").write_text("\n".join(lines),encoding="utf-8")


def main(worker, out):
    out.mkdir(exist_ok=True, parents=True)
    received = manifest(worker, worker / "MANIFEST.sha256", complete=True)
    release = manifest(ROOT, ROOT / "RELEASE.sha256")
    bound = manifest(ROOT, ROOT / "GRAD_PREFLIGHT.sha256")
    for name in ("RELEASE.sha256","GRAD_PREFLIGHT.sha256","GRAD_PREFLIGHT.json","CONTRACT.md","GRAD_MATH.json"):
        require(sha(worker / name) == sha(ROOT / name), f"Worker binding differs: {name}")
    preflight = prove(ROOT / "evidence/preflight_02")
    require(same(preflight, read_json(ROOT / "GRAD_PREFLIGHT.json")), "Independent numerical proof differs")
    terminal, budget = (read_json(worker / name) for name in ("TERMINAL.json","BUDGET.json"))
    elapsed = datetime.fromisoformat(terminal["utc"]).timestamp() - budget["start_unix"]
    require(terminal["status"] == "complete" and not terminal["test_split_used"] and
            budget["budget_seconds"] == 7200 and 0 < elapsed <= 7205, "Worker time or state differs")
    matched = []
    for result in sorted(worker.glob("*/RESULT.json")):
        folder = result.parent
        cached, plan = read_json(result), read_json(folder / "PLAN.json")
        attempt = folder / cached["attempt"]
        require(same(plan,read_json(attempt / "PLAN.json")), "Attempt differs from frozen plan")
        cards = [x["die"]["physical_card"] for x in plan["allocation"]]
        require(len(set(cards)) == 4, "Study did not use four physical cards")
        checked = analyze(attempt, plan)
        checked["attempt"] = cached["attempt"]
        require(same(checked, cached), f"Independent receipt replay differs in {folder.name}")
        matched.append((folder, attempt, checked))
    results = [x[2] for x in matched]
    require(len(results) == terminal["completed_rounds"] and len(results) >= 2, "Incomplete replication")
    choice = choose_clip(*results[:2])
    selection = assess_campaign(results, choice)
    require(same(choice, read_json(worker/"CLIP_CHOICE.json")) and
            same(selection, read_json(worker/"SELECTION.json")), "Adaptive decision differs")
    counts = export(out, matched)
    author_example(out, preflight, matched[0])
    outcome = {"worker_elapsed_seconds": elapsed, "seconds_unspent": terminal["budget_remaining_seconds"],
               "worker_files_verified": received, "release_files_verified": release, "pilot_bindings_verified": bound,
               "counts": counts, "selection": selection,
               "rounds": [{k: v for k, v in r.items() if k != "seed_runs"} for r in results],
               "original_seed_count": len({x["seed"] for r in results for x in r["seed_runs"]}), "test_split_used":False}
    save(out / "AUDIT.json", outcome)
    print(json.dumps({"seconds": elapsed, **counts, "rounds":len(results), "worker_files_verified":received}))


def package(destination):
    names = ["CONTRACT.md","RELEASE.sha256","GRAD_PREFLIGHT.sha256","GRAD_PREFLIGHT.json","GRAD_MATH.json","JOB.json",
             "seal_grad.py","audit_grad.py","report_grad.py","recover_worker_progress.py","EVIDENCE_README.md",
             "RESEARCH_LOG.md","GradNorm_Study.pdf"]
    names.extend(name for line in (ROOT/"RELEASE.sha256").read_text().splitlines() for name in [line.split("  ",1)[1]])
    names.extend(p.relative_to(ROOT).as_posix() for d in ("evidence","derived","monitor")
                 for p in (ROOT/d).rglob("*") if p.is_file() and p.suffix != ".pt")
    files = sorted(set(names))
    checksums = {name:sha(ROOT/name) for name in files}
    pending = destination.with_suffix(".zip.pending")
    with ZipFile(pending,"w",ZIP_DEFLATED,compresslevel=4) as archive:
        for name in files:
            archive.write(ROOT/name,name)
        archive.writestr("BUNDLE.sha256","".join(f"{h}  {name}\n" for name,h in checksums.items()))
    with ZipFile(pending) as archive:
        require(set(archive.namelist()) == set(files)|{"BUNDLE.sha256"}, "Evidence archive coverage differs")
        for name,h in checksums.items():
            require(sha256(archive.read(name)).hexdigest()==h,f"Archive member differs: {name}")
    pending.replace(destination)
    print(f"Verified {len(files)} archived entries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.worker.resolve(),args.output.resolve())
