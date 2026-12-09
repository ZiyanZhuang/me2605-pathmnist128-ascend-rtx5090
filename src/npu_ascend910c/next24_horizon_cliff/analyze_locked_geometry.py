"""Analyze the locked geometry recipe on fresh seeds, separating threshold and runtime shifts."""
import argparse
import csv
import json
import random
from pathlib import Path
from statistics import median, quantiles


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def times(a,c):
    t,u=a["target"],c["target"]
    if not t or not u:
        return {key:None for key in ("target_ratio","seconds_saved","epoch_timing_seconds","matched_runtime_seconds")}
    i=t["epoch"]-1
    j=u["epoch"]-1
    ai,aj=(a["history"][e]["seconds"] for e in (i,j))
    ci,cj=(c["history"][e]["seconds"] for e in (i,j))
    runtime=((ai-ci)+(aj-cj))/2
    timing=((ai-aj)+(ci-cj))/2
    if abs((ai-cj)-(runtime+timing)) >= 1e-7:
        raise ValueError("Timing decomposition does not sum to the paired observation")
    return {"target_ratio":ai/cj,"seconds_saved":ai-cj,
            "epoch_timing_seconds":timing,"matched_runtime_seconds":runtime}


def cohort_pairs(f,policy):
    doc=read(f)
    arm=next((k for k,x in doc["arms"].items() if x==policy),None)
    if not arm or arm=="A":
        return []
    args=[]
    for seedrow in doc["seed_runs"]:
        runs=seedrow["runs"]
        if "A" not in runs or arm not in runs:
            args.append({"cohort":f.parent.name,"seed":seedrow["seed"],"epochs":doc["epochs"],"observed":False})
            continue
        a,c=runs["A"],runs[arm]
        a_loop=a["history"][1]["loop_seconds"]
        c_loop=c["history"][1]["loop_seconds"]
        item={"cohort":f.parent.name,"seed":seedrow["seed"],"epochs":doc["epochs"],"arm":arm,"observed":True,
              "baseline_E3_E4":a["e34"],"candidate_E3_E4":c["e34"],
              "baseline_target_epoch":a["target"]["epoch"] if a["target"] else None,
              "candidate_target_epoch":c["target"]["epoch"] if c["target"] else None,
              "fixed_ratio":a["seconds"]/c["seconds"],
              "E2_baseline_loop_seconds":a_loop,"E2_candidate_loop_seconds":c_loop,
              "E2_loop_ratio":a_loop/c_loop,"E2_loop_seconds_saved":a_loop-c_loop,**times(a,c)}
        for ep in (8,24,40,64):
            if len(a["history"]) >= ep:
                item[f"E{ep}_ce_delta"]=c["history"][ep-1]["ce"]-a["history"][ep-1]["ce"]
                item[f"E{ep}_legacy_delta"]=c["history"][ep-1]["legacy_ce"]-a["history"][ep-1]["legacy_ce"]
                item[f"E{ep}_f1_delta"]=c["history"][ep-1]["macro_f1"]-a["history"][ep-1]["macro_f1"]
        args.append(item)
    return args


def clustered(rows,key):
    groups={}
    for x in rows:
        if x.get(key) is not None:
            groups.setdefault(x["cohort"],[]).append(x[key])
    batches=list(groups.values())
    values=[v for cohort in batches for v in cohort]
    if not values:
        return {"cohorts":0,"seeds":0,"median":None,"range":None,"cluster_bootstrap_95":None}
    limits=None
    if len(batches)>=3:
        rng=random.Random(260010056)
        estimates=[]
        for _ in range(6000):
            resampled=[x for block in rng.choices(batches,k=len(batches)) for x in rng.choices(block,k=len(block))]
            estimates.append(median(resampled))
        qs=quantiles(estimates,n=200,method="inclusive")
        limits=[qs[4],qs[194]]
    return {"cohorts":len(batches),"seeds":len(values),"median":median(values),
            "range":[min(values),max(values)],"cluster_bootstrap_95":limits}


def metrics(rows):
    ok=[r for r in rows if r["observed"]]
    k=("target_ratio","seconds_saved","epoch_timing_seconds","matched_runtime_seconds","E2_loop_seconds_saved",
       "E2_loop_ratio","E2_baseline_loop_seconds","E2_candidate_loop_seconds",
       "E8_ce_delta","E24_ce_delta","E40_ce_delta","E64_ce_delta","E24_legacy_delta","E40_legacy_delta")
    return {"cohorts":len({x["cohort"] for x in rows}),"seeds":len(rows),"completed_pairs":len(ok),
            "censored_targets":sum(x["target_ratio"] is None for x in ok),
            "E3_E4_baseline":sum(x["baseline_E3_E4"] for x in ok),
            "E3_E4_candidate":sum(x["candidate_E3_E4"] for x in ok),
            "E3_E4_gain":sum(x["candidate_E3_E4"] and not x["baseline_E3_E4"] for x in ok),
            "E3_E4_loss":sum(x["baseline_E3_E4"] and not x["candidate_E3_E4"] for x in ok),
            "measures":{key:clustered(rows,key) for key in k},
            "fixed_ratio_by_terminal_epoch":{str(ep):clustered([x for x in rows if x["epochs"]==ep],"fixed_ratio")
                                             for ep in sorted({x["epochs"] for x in rows})}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    chosen=read(args.stage/"GEOMETRY_CHOICE.json")
    policy=chosen["recipe"]
    held=sorted(args.stage.glob("*_geometry_independent_*/RESULT.json"))
    extra=sorted(args.stage.glob("*_precision_*_geometry*/RESULT.json"))
    pairs={scope:[pair for src in sources for pair in cohort_pairs(src,policy)]
           for scope,sources in (("frozen_held_out",held),("precision_followups",extra))}
    args.out.mkdir(parents=True,exist_ok=True)
    report={"fixed_recipe":policy,"sampling":
            "Resample whole independent cohort IDs, then seeds within each selected cohort, with replacement. "
            "Fixed 6,000 draws, descriptive intervals, screens excluded.",
            "symmetric_timing_decomposition":"Half the time gap at each arm's confirming epoch for runtime, with the remaining confirmation-epoch component.",
            "scopes":{scope:metrics(rows) for scope,rows in pairs.items()}}
    (args.out/"LOCKED_GEOMETRY_METRICS.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",
                                                       encoding="utf-8")
    raw=[{**x,"sample_scope":scope} for scope,rows in pairs.items() for x in rows]
    if raw:
        with (args.out/"LOCKED_GEOMETRY_PAIRS.csv").open("w",encoding="utf-8",newline="") as s:
            writer=csv.DictWriter(s,fieldnames=list(dict.fromkeys(key for row in raw for key in row)))
            writer.writeheader()
            writer.writerows(raw)
    print(json.dumps({scope:{key:section[key] for key in ("cohorts","completed_pairs","E3_E4_gain","E3_E4_loss")}
                      for scope,section in report["scopes"].items()}))


if __name__=="__main__":
    main()

