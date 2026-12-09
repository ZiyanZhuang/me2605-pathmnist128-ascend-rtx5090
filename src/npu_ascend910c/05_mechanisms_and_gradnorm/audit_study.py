"""Audit either sealed phase, regenerate paired metrics and export original sample coverage."""

import argparse
import csv
from datetime import datetime
import json
from math import fsum,isclose
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent


def equivalent(x,y):
    a,b = json.loads(json.dumps(x)),json.loads(json.dumps(y))
    def check(u,v):
        if type(u) is not type(v):
            return False
        if isinstance(u,dict):
            return u.keys()==v.keys() and all(check(w,v[k]) for k,w in u.items())
        if isinstance(u,list):
            return len(u)==len(v) and all(check(w,z) for w,z in zip(u,v))
        if isinstance(u,float):
            return isclose(u,v,rel_tol=1e-12,abs_tol=1e-12)
        return u==v
    return check(a,b)


def table(path, rows):
    if not rows:
        return
    with path.open("w",newline="",encoding="utf-8") as stream:
        csvout = csv.DictWriter(stream,fieldnames=list(rows[0]))
        csvout.writeheader()
        csvout.writerows(rows)


def breakdown(raw):
    history = raw["history"]
    metrics = {"setup":raw["setup_seconds"],"checkpoint_load":raw.get("cold_load_seconds",0),
               "training_loop":fsum(x["training_loop_seconds"] for x in history),
               "validation":fsum(x["validation_seconds"] for x in history)}
    metrics["remaining"] = raw["elapsed_seconds"] - fsum(metrics.values())
    if metrics["remaining"] < -1e-4:
        raise ValueError("Wall-time decomposition overlaps")
    return metrics


def export(phase, verified, out, read_json, require):
    from mechanisms import residual_scale

    seeds, epochs, gradients, failures, decomposition, control_exposure = [], [], [], [], [], []
    analysis = []
    unique = set()
    trainer_seconds, distinct_train_epochs = 0., 0
    for folder,attempt,cohort in verified:
        analysis.append({k:v for k,v in cohort.items() if k != "seed_runs"})
        for sample in cohort["seed_runs"]:
            seed,arms = sample["seed"],sample["runs"]
            require(seed not in unique,"Reused seed between independent cohorts")
            unique.add(seed)
            base = attempt/f"seed_{seed}"
            for e in sample["exits"]:
                trainer_seconds += e["elapsed_seconds"]
                if e["exit_code"]:
                    failures.append({"round":folder.name,"seed":seed,**e})
            if not (base/"parent/receipt.json").is_file():
                continue
            parent = read_json(base/"parent/receipt.json")
            distinct_train_epochs += len(parent["history"])
            parent_row = parent["history"][0]
            for tag, observed in arms.items():
                raw = read_json(base/tag/"receipt.json")
                config = raw["campaign"]
                history = observed["history"]
                distinct_train_epochs += len(raw["history"])
                endpoint = history[-1]
                hit,old = observed["target"],observed["legacy_target"]
                seeds.append({"round":folder.name,"seed":seed,"arm":tag,"epochs":len(history),
                    "config":json.dumps(config,sort_keys=True),"E3_E4": observed["e34"],
                    "target_epoch":hit["epoch"] if hit else None,"target_seconds":hit["seconds"] if hit else None,
                    "legacy_epoch":old["epoch"] if old else None,"legacy_seconds":old["seconds"] if old else None,
                    "fixed_seconds":observed["seconds"],"weighted_ce":endpoint["ce"],"legacy_ce":endpoint["legacy_ce"],
                    "macro_f1":endpoint["macro_f1"],"minimum_class_recall":min(endpoint["recall"]),
                    "checkpoint_sha256":raw["loaded_checkpoint_sha256"]})
                decomposition.append({"round":folder.name,"seed":seed,"arm":tag,
                    "common_parent":parent["elapsed_seconds"],"branch_seconds":raw["elapsed_seconds"],**breakdown(raw)})
                for view, measured in zip(history,[parent_row,*raw["history"]]):
                    if measured["epoch"] > 1:
                        actual = measured["mechanisms"]
                        expect = 2 if config["residual"] == "deep75" else 0
                        require(actual["residual_scale"]==residual_scale(config["residual"],measured["epoch"]) and
                                actual["residual_blocks"]==expect,"Recorded residual coefficient differs")
                    epochs.append({"round":folder.name,"seed":seed,"arm":tag,"epoch":view["epoch"],"edge":view["edge"],
                        "weighted_ce":view["ce"],"legacy_ce":view["legacy_ce"],"macro_f1":view["macro_f1"],
                        "minimum_class_recall":min(view["recall"]),"elapsed_seconds":view["seconds"],
                        "training_loop_seconds":view["loop_seconds"],"validation_seconds":view["validation_seconds"],
                        "order_sha256":measured["order_sha256"],
                        **{f"recall_{i}":r for i,r in enumerate(view["recall"])}})
                    trace = measured["train/grad_norm"]
                    if trace and measured["epoch"] > 1:
                        gradients.extend({"round":folder.name,"seed":seed,"arm":tag,"epoch":view["epoch"],
                                          "step":i,"train/grad_norm":x,"clip_scale":s} for i,x,s in trace["samples"])
                    control = measured.get("transition_control")
                    if control and measured["epoch"]==2:
                        lr = control["learning_rate"]
                        spans = [(a[1],b[0]-a[0]) for a,b in zip(lr,lr[1:])]
                        moment = control["moment"] or {}
                        control_exposure.append({"round":folder.name,"seed":seed,"arm":tag,
                            "lr_policy":config["lr_policy"],"first_moment":config["first_moment"],
                            "minimum_lr_factor":min((x[0] for x in spans),default=1),
                            "lr_reduced_updates":sum(k for f,k in spans if f<1),
                            "removed_nominal_lr_exposure":fsum((1-f)*k for f,k in spans),
                            "moment_projected_tensors":moment.get("negative_tensors"),
                            "moment_max_post_opposition":moment.get("max_relative_opposing_dot_after")})
            gradients.extend({"round":folder.name,"seed":seed,"arm":"parent","epoch":1,
                              "step":i,"train/grad_norm":x,"clip_scale":s} for i,x,s in parent_row["train/grad_norm"]["samples"])
    for name,rows in (("ALL_SEEDS",seeds),("ALL_EPOCHS",epochs),("GRADIENT_SAMPLES",gradients),
                      ("WALL_TIME_COMPONENTS",decomposition),("CONTROL_EXPOSURE",control_exposure),("FAILURES",failures)):
        table(out/f"{name}.csv",rows)
    stages = {"seed_count":len(unique),"trajectories":len(seeds),"epochs_including_forks":len(epochs),
              "distinct_completed_training_epochs":distinct_train_epochs,
              "trainer_process_die_hours":trainer_seconds/3600,
              "gradient_samples":len(gradients),"failures":len(failures),
              "legacy_target_changes":sum(r["target_epoch"]!=r["legacy_epoch"] for r in seeds)}
    if decomposition:
        groups = [r for r in decomposition if r["arm"] == "A"]
        keys = ("setup","checkpoint_load","training_loop","validation","remaining","common_parent")
        stages["reference_wall_fraction_medians"] = {
            k: median(x[k]/(x["branch_seconds"]+x["common_parent"]) for x in groups) for k in keys}
    if control_exposure:
        feed = [x for x in control_exposure if x["lr_policy"] in ("rms32","rms64")]
        stages["feedback_actuation"] = {"trajectories":len(feed),
            "trajectories_with_lr_reduction":sum(x["lr_reduced_updates"]>0 for x in feed),
            "median_steps_reduced":median(x["lr_reduced_updates"] for x in feed) if feed else None,
            "minimum_applied_factor":min((x["minimum_lr_factor"] for x in feed),default=None)}
    return stages,analysis


def verify(phase, local, raw, out):
    sys.path.insert(0,str(local))
    from analyze_precision import read_json,require
    from input_cache import sha
    from run_campaign import analyze,factorial
    from run_transition import save
    if phase == "optimization":
        from qualify_opt import prove,verify_manifest
        from run_opt import promotion,rank_screen,score
    else:
        from seal_grad import manifest as verify_manifest
        from run_replication import replication_metrics
    out.mkdir(parents=True,exist_ok=True)
    files = verify_manifest(raw,raw/"MANIFEST.sha256",complete=True)
    release = verify_manifest(local,local/"RELEASE.sha256")
    require(sha(raw/"RELEASE.sha256")==sha(local/"RELEASE.sha256"),"Worker release mismatch")
    terminal,budget = read_json(raw/"TERMINAL.json"),read_json(raw/"BUDGET.json")
    elapsed = datetime.fromisoformat(terminal["utc"]).timestamp()-budget["start_unix"]
    desired = 28800 if phase=="optimization" else 5400
    require(terminal["status"]=="complete" and not terminal["test_split_used"] and
            budget["budget_seconds"]==desired and 0 < elapsed <= desired+5,"Unexpected worker terminal or budget")
    cohorts = []
    for path in sorted(raw.glob("*/RESULT.json")):
        saved,plan = read_json(path),read_json(path.parent/"PLAN.json")
        attempt = path.parent/saved["attempt"]
        require(equivalent(plan,read_json(attempt/"PLAN.json")) and
                len({x["die"]["physical_card"] for x in plan["allocation"]})==4,"Plan or topology differs")
        actual = analyze(attempt,plan)
        actual["attempt"] = saved["attempt"]
        require(equivalent(actual,saved),f"Independent replay differs at {path.parent.name}")
        cohorts.append((path.parent,attempt,actual))
        if phase=="optimization":
            original = read_json(path.parent/"INTERPRETATION.json")
            require(equivalent(original["scores"],{a:score(actual,a) for a in actual["arms"] if a!="A"}),
                    "Optimization gate differs")
            if "factorial" in original:
                require(equivalent(original["factorial"],factorial(actual["seed_runs"])),"Interaction differs")
    results = [item[2] for item in cohorts]
    require(len(results)==terminal["completed_rounds"], "Completed cohort count differs")
    if phase=="replication":
        require(len(results)==1 and results[0]["epochs"]==24,"Replication did not complete its 24-epoch quartet")
        require([x["seed"] for x in results[0]["seed_runs"]]==list(range(2026122411,2026122415)),
                "Independent replication seed list differs")
        scientific = replication_metrics(results[0])
        require(equivalent(scientific,read_json(raw/"REPLICATION.json")),"Replication summary differs")
    else:
        scientific = promotion(results)
        require(equivalent(scientific,read_json(raw/"SELECTION.json")),"Adaptive campaign verdict differs")
        preregistered = read_json(raw/"FOLLOWUP.json")
        for family in preregistered:
            complete = next(x for x in results if x["name"]==f"{family}_screen")
            require(equivalent(preregistered[family],rank_screen(complete)),"Family selection differs")
        proof = prove(raw.with_name(raw.name+"_preflight"))
        original = read_json(raw/"OPT_PREFLIGHT.json")
        require(equivalent(proof,{k:v for k,v in original.items() if k!="assigned_cards"}),"Hardware proof differs")
        scientific["engineering_proof"] = original
        handoff = read_json(raw/"HANDOFF.json")
        previous = ROOT/"replication/evidence/study_01"
        require(handoff["replication_receipt_sha256"]==sha(previous/"REPLICATION.json") and
                handoff["replication_manifest_sha256"]==sha(previous/"MANIFEST.sha256"),"Phase handoff differs")
        scientific["handoff"] = handoff
    count,summaries = export(phase,cohorts,out,read_json,require)
    result = {"phase":phase,"counts":count,"budget_seconds":desired,"elapsed_seconds":elapsed,
              "seconds_remaining":terminal["budget_remaining_seconds"],"raw_files_verified":files,
              "release_files_verified":release,"cohorts":summaries,"scientific":scientific,"test_split_used":False}
    save(out/"AUDIT.json",result)
    print(json.dumps({"phase":phase,"elapsed_seconds":elapsed,"verified":files,**count}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("replication","optimization"))
    args = parser.parse_args()
    local = ROOT/args.phase
    verify(args.phase,local,local/"evidence/study_01",local/"derived")
