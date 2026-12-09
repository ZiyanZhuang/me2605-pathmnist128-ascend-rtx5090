"""Verify the campaign release and independently recompute published quality endpoints."""

import argparse
import csv
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path
from statistics import median

from analyze_precision import read_json, require
from campaign_design import BASE, FAMILIES, ORDERS, evidence_rank, qualifies

ROOT = Path(__file__).resolve().parent


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(8 << 20),b""):
            h.update(block)
    return h.hexdigest()


def manifest(root, name="MANIFEST.sha256", complete=True):
    known = set()
    for line in (root/name).read_text(encoding="utf-8").splitlines():
        expected, rel = line.split("  ",1)
        candidate = (root/rel).resolve()
        require(candidate.is_relative_to(root.resolve()) and candidate not in known,"Unsafe manifest entry")
        require(digest(candidate) == expected,f"Hash mismatch in {candidate}")
        known.add(candidate)
    if complete:
        require(known == {p.resolve() for p in root.rglob("*") if p.is_file() and p != root/name}, "Manifest membership differs")
    return len(known)


def epoch(row, elapsed):
    sizes = row["validation_ce_batch_sizes"]
    means = row["validation_ce_batch_means"]
    require(sizes == [256]*39+[20] and len(means) == 40,"Validation CE population differs")
    ce, legacy = fsum(n*m for n,m in zip(sizes,means))/10004, fsum(means)/40
    require(isclose(ce,row["validation_ce"],abs_tol=1e-12) and
            isclose(legacy,row["validation_ce_legacy_batch_mean"],rel_tol=2e-7,abs_tol=1e-8),"CE reduction differs")
    cm = row["confusion"]
    supports = list(map(sum,cm))
    preds = list(map(sum,zip(*cm)))
    require(len(cm) == len(preds) == 9 and sum(supports) == 10004 and min(supports) > 0,"Confusion matrix coverage differs")
    f1 = fsum(2*cm[i][i]/(supports[i]+preds[i]) for i in range(9))/9
    recall = [cm[i][i]/supports[i] for i in range(9)]
    return {"epoch":row["epoch"],"edge":row["training_edge"],"ce":ce,"legacy_ce":legacy,"macro_f1":f1,
            "minimum_recall":min(recall),"recall":recall,"seconds":elapsed+row["elapsed_since_launch_seconds"],
            "train_seconds":row["training_loop_seconds"],"validation_seconds":row["validation_seconds"]}


def observed(rows, metric="ce", cutoff=.985):
    qualifies = [r["macro_f1"] >= cutoff and r[metric] <= .07 for r in rows]
    for i,ready in enumerate(qualifies[1:],start=1):
        if ready and qualifies[i-1]:
            return {"epoch":rows[i]["epoch"],"seconds":rows[i]["seconds"]}
    return None


def close(left, right):
    if left is None or right is None:
        return left is right
    return isclose(left,right,rel_tol=0,abs_tol=1e-12)


def array(rows,path):
    if rows:
        with path.open("w",encoding="utf-8",newline="") as out:
            w=csv.DictWriter(out,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def audit_round(directory):
    plan = read_json(directory/"PLAN.json")
    result = read_json(directory/"RESULT.json")
    attempt = directory/result["attempt"]
    require(plan == read_json(attempt/"PLAN.json") and plan["arms"] == result["arms"] and plan["epochs"] == result["epochs"],
            "Plan differs between original and executed round")
    require(len({a["die"]["physical_card"] for a in plan["allocation"]}) == 4 and
            all(a["die"]["physical_card"] == a["partner"]["physical_card"] and a["die"]["chip"] != a["partner"]["chip"] for a in plan["allocation"]) and
            [a["order"] for a in plan["allocation"]] == list(ORDERS[len(plan["arms"])]), "Card pairing differs")
    require(not result["test_split_used"], "Probe admits test data")
    summary, epochs, decisions, failures = [], [], [], []
    for item, recorded in zip(plan["allocation"],result["seed_runs"]):
        seed = item["seed"]
        require(seed == recorded["seed"], "Seed allocation differs")
        rr = attempt/f"seed_{seed}"
        exits = read_json(rr/"exits.json")
        require(exits == recorded["exits"], "Exit records differ")
        failures.extend({"round":directory.name,"seed":seed,**x} for x in exits if x["exit_code"] != 0)
        if plan["fork"] and (rr/"parent/receipt.json").exists():
            parent = read_json(rr/"parent/receipt.json")
            require(digest(rr/"parent/transition.pt") == parent["transition_checkpoint_sha256"],"Parent binary differs")
        else:
            parent = None
        checked = {}
        for arm, admitted in recorded["runs"].items():
            raw = read_json(rr/arm/"receipt.json")
            require(raw["seed"] == seed and raw["campaign"] == plan["arms"][arm],"Wrong treatment receipt")
            parent_time = parent["elapsed_seconds"] if parent else 0.0
            if parent:
                require(raw["restored_digests"] == parent["saved_transition_digests"] and
                        raw["loaded_checkpoint_sha256"] == parent["transition_checkpoint_sha256"],"Branch restore differs")
            history = ([epoch(parent["history"][0],0.0)] if parent else []) + [epoch(e,parent_time) for e in raw["history"]]
            require(len(history) == len(admitted["history"]) == plan["epochs"],"Incomplete budget")
            for a,b in zip(history,admitted["history"]):
                require(all(close(a[k],b[k]) for k in ("ce","legacy_ce","macro_f1","seconds")) and a["epoch"] == b["epoch"],
                        "Local epoch calculations differ")
                epochs.append({"round":directory.name,"seed":seed,"arm":arm,**{k:v for k,v in a.items() if k!="recall"}})
            target, legacy = observed(history),observed(history,"legacy_ce")
            require(target == admitted["target"] and legacy == admitted["legacy_target"], "Local target calculations differ")
            elapsed = raw["elapsed_seconds"] + parent_time
            require(close(elapsed,admitted["seconds"]),"Fixed-budget duration differs")
            final = history[-1]
            early = observed(history[2:4]) is not None
            require(early == admitted["e34"],"E3/E4 gate differs")
            checked[arm] = {"final":final,"e8":history[7] if len(history)>=8 else None,"target":target,"seconds":elapsed,"e34":early}
            summary.append({"round":directory.name,"seed":seed,"arm":arm,"epochs":len(history),"fork":plan["fork"],
                            "recipe":json.dumps(plan["arms"][arm],sort_keys=True),"target_epoch":target["epoch"] if target else None,
                            "target_seconds":target["seconds"] if target else None,"legacy_epoch":legacy["epoch"] if legacy else None,
                            "e34":early,"whole_seconds":elapsed,"train_seconds":fsum(e["train_seconds"] for e in history),
                            "terminal_ce":final["ce"],"terminal_f1":final["macro_f1"],"terminal_min_recall":final["minimum_recall"],
                            "legacy_ce":final["legacy_ce"]})
            for cutoff in (.9849,.985,.9851):
                test = observed(history,cutoff=cutoff)
                decisions.append({"round":directory.name,"seed":seed,"arm":arm,"f1_cutoff":cutoff,
                                  "target_epoch":test["epoch"] if test else None,"target_seconds":test["seconds"] if test else None})
        recorded["recomputed"] = checked
    for arm, published in result["contrasts"].items():
        pairs = [(r["recomputed"]["A"],r["recomputed"][arm]) for r in result["seed_runs"]
                 if {"A",arm} <= set(r["recomputed"])]
        targets = [(a["target"]["seconds"],b["target"]["seconds"]) for a,b in pairs if a["target"] and b["target"]]
        ratios = [a["seconds"]/b["seconds"] for a,b in pairs]
        delta = [b["final"]["ce"]-a["final"]["ce"] for a,b in pairs]
        terminal = [a["final"]["macro_f1"]-b["final"]["macro_f1"] <= .005 and
                    max(x-y for x,y in zip(a["final"]["recall"],b["final"]["recall"])) <= .05 and
                    b["final"]["ce"]-a["final"]["ce"] <= max(.01,.05*a["final"]["ce"]) for a,b in pairs]
        require(published["pairs"] == len(pairs) and published["target_pairs"] == len(targets) and
                published["terminal_passes"] == sum(terminal) and published["e34_passes"] == sum(b["e34"] for a,b in pairs) and
                close(published["full_speedup"],median(ratios) if ratios else None) and
                close(published["target_speedup"],median(a/b for a,b in targets) if targets else None) and
                close(published["ce_delta"],median(delta) if delta else None),"Local contrasts differ")
    for r in result["seed_runs"]:
        r.pop("recomputed")
    return result,summary,epochs,decisions,failures


def duplicate_controls(blocks):
    comparisons = []
    for block in blocks:
        arms = block["arms"]
        for repeat,spec in arms.items():
            if repeat == "A" or spec != BASE:
                continue
            pairs = [s["runs"] for s in block["seed_runs"] if {"A",repeat} <= set(s["runs"])]
            control_delta = [abs(r["A"]["target"]["seconds"]-r[repeat]["target"]["seconds"]) for r in pairs
                             if r["A"]["target"] and r[repeat]["target"]]
            for arm,recipe in arms.items():
                if recipe == BASE:
                    continue
                eligible = [r for r in pairs if arm in r and all(r[k]["target"] for k in ("A",repeat,arm))]
                times = [[r[k]["target"]["seconds"] for k in ("A",repeat,arm)] for r in eligible]
                comparisons.append({"round":block["name"],"epochs":block["epochs"],"arm":arm,"recipe":json.dumps(recipe,sort_keys=True),
                          "duplicate":repeat,"candidate_target_triples":len(times),"faster_than_both":sum(c < min(a,b) for a,b,c in times),
                          "seconds_saved_vs_a_median":median(a-c for a,b,c in times) if times else None,
                          "seconds_saved_vs_duplicate_median":median(b-c for a,b,c in times) if times else None,
                          "speedup_vs_duplicate_median":median(b/c for a,b,c in times) if times else None,
                          "duplicate_absolute_target_difference_median":median(control_delta) if control_delta else None,
                          "duplicate_absolute_target_difference_max":max(control_delta) if control_delta else None})
    return comparisons


def witnessed_composition(blocks):
    by_name = {block["name"]:block for block in blocks}
    components = []
    for name in FAMILIES:
        screen, confirmation = (by_name.get(name+"_"+suffix) for suffix in ("screen","confirm"))
        if screen is None or confirmation is None:
            continue
        for arm,spec in confirmation["arms"].items():
            if spec == BASE:
                continue
            earlier = [v for tag,v in screen["contrasts"].items() if screen["arms"][tag] == spec]
            later = confirmation["contrasts"][arm]
            if any(qualifies(later).values()) and any(any(qualifies(v).values()) for v in earlier):
                components.append({"family":name,"recipe":spec,"screen":earlier[0],"independent":later})
    actual=by_name.get("composite",{}).get("arms",{})
    return {"independently_witnessed_components":components,"worker_composite_arms":actual}


def paired_quality(blocks):
    rows = []
    for block in blocks:
        for seed in block["seed_runs"]:
            controls = seed["runs"]
            if "A" not in controls:
                continue
            for arm,r in controls.items():
                if arm == "A":
                    continue
                for e in sorted({min(8,block["epochs"]),block["epochs"]}):
                    a,b = controls["A"]["history"][e-1],r["history"][e-1]
                    d = [x-y for x,y in zip(a["recall"],b["recall"])]
                    worst = max(range(len(d)),key=d.__getitem__)
                    flags = []
                    if b["ce"]-a["ce"] > max(.01,.05*a["ce"]):
                        flags.append("CE")
                    if a["macro_f1"]-b["macro_f1"] > .005:
                        flags.append("macro-F1")
                    if d[worst] > .05:
                        flags.append("class-recall")
                    rows.append({"round":block["name"],"seed":seed["seed"],"arm":arm,"epoch":e,
                                 "recipe":json.dumps(block["arms"][arm],sort_keys=True),"is_duplicate_reference":block["arms"][arm] == BASE,
                                 "paired_ce_increase":b["ce"]-a["ce"],"paired_f1_drop":a["macro_f1"]-b["macro_f1"],
                                 "worst_recall_class_index":worst,"worst_recall_drop":d[worst],"passed":not flags,
                                 "triggered_limits":"+".join(flags)})
    return rows


def main(raw,preflight,out):
    verified = {"worker":manifest(raw),"pilot":manifest(preflight),"release":manifest(ROOT,"RELEASE.sha256",False),
                "pilot_binding":manifest(ROOT,"PHYSICAL_PREFLIGHT.sha256",False)}
    require(digest(raw/"RELEASE.sha256") == digest(ROOT/"RELEASE.sha256"),"Wrong worker release")
    require(read_json(ROOT/"PHYSICAL_PREFLIGHT.json")["source_manifest_sha256"] == digest(preflight/"MANIFEST.sha256"),
            "Wrong pilot evidence")
    terminal = read_json(raw/"TERMINAL.json")
    budget = read_json(raw/"BUDGET.json")
    require(terminal["status"] == "complete" and not terminal["test_split_used"] and budget["budget_seconds"] == 36000,
            "Campaign is incomplete or scope differs")
    outputs = [audit_round(p.parent) for p in sorted(raw.glob("*/RESULT.json"))]
    blocks = [x[0] for x in outputs]
    require(len(blocks) == terminal["completed_rounds"],"Wrong number of rounds")
    sel = read_json(raw/"SELECTION.json")
    require(json.loads(json.dumps(evidence_rank(blocks))) == sel["ranked"], "Cohort ranking differs")
    out.mkdir(parents=True,exist_ok=True)
    for pos,name in enumerate(("ENDPOINTS","EPOCHS","SENSITIVITY","FAILURES"),start=1):
        array([r for p in outputs for r in p[pos]],out/(name+".csv"))
    placebo = duplicate_controls(blocks)
    array(placebo,out/"DUPLICATE_CONTROLS.csv")
    fidelity = paired_quality(blocks)
    array(fidelity,out/"TERMINAL_QUALITY_PAIRS.csv")
    unique_training_epochs = sum(sum(len(r["history"])-int(block["fork"]) for r in seed["runs"].values()) +
                                 int(any(x["tag"] == "parent" and x["exit_code"] == 0 for x in seed["exits"]))
                                 for block in blocks for seed in block["seed_runs"])
    trainer_seconds = fsum(x["elapsed_seconds"] for block in blocks for seed in block["seed_runs"] for x in seed["exits"])
    exported = {"verified_entries":verified,"terminal":terminal,"budget":budget,"selection":sel,
                "composition_audit":witnessed_composition(blocks),"duplicate_controls":placebo,
                "rounds":[{k:v for k,v in block.items() if k != "seed_runs"} for block in blocks],
                "counts":{"paired_trajectories":sum(len(x[1]) for x in outputs),"epoch_rows":sum(len(x[2]) for x in outputs),
                          "distinct_completed_train_epochs":unique_training_epochs,"trainer_process_die_hours":trainer_seconds/3600,
                          "failures":sum(len(x[4]) for x in outputs)},"test_split_used":False}
    (out/"AUDIT.json").write_text(json.dumps(exported,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"verified":verified,"counts":exported["counts"],"rounds":len(blocks)}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("raw","preflight","output"):
        ap.add_argument(name,type=Path)
    args = ap.parse_args()
    main(args.raw,args.preflight,args.output)
