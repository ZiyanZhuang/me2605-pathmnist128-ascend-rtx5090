"""Evaluate causal anchor alternatives on fixed logged reference gradients."""

import argparse
import csv
import json
from math import ceil,fsum,isclose,sqrt
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"optimization"))
from transition_control import multiplier


def rms(values):
    return sqrt(fsum(x*x for x in values)/len(values))


def anchors(initial,transition):
    first,late = rms(transition),rms(initial)
    q85 = sorted(transition)[ceil(.85*len(transition))-1]
    winsorized = rms([min(q85,x) for x in transition])
    return {"first_E2_rms":first,"winsorized_E2_rms":winsorized,"geometric_E1_E2_rms":sqrt(first*late)}


def replay(parent,branch):
    initial = [v for i,v,_ in parent["train/grad_norm"]["samples"] if i>1375]
    early = [v for i,v,_ in branch["train/grad_norm"]["samples"] if i<=256]
    if len(initial)!=32 or len(early)!=256:
        raise ValueError("Fixed-trace prefix does not match the sealed sampling schedule")
    blocks = [rms(early[k:k+32]) for k in range(0,len(early),32)]
    output = {}
    for name,reference in anchors(initial,early[:32]).items():
        config = [1.]+[max(.65,min(1.,sqrt(reference/max(x,1e-12)))) for x in blocks[:-1]]
        if name=="first_E2_rms":
            equivalent = [multiplier("rms32",i*32+1,blocks[:i]) for i in range(8)]
            if any(not isclose(a,b,abs_tol=1e-12) for a,b in zip(config,equivalent)):
                raise ValueError("First-block replay differs from sealed controller")
        scaled = [a*b for a,b in zip(config,blocks)]
        output[name] = {"anchor":reference,"reduced_updates":32*sum(c<1 for c in config),
                        "min_factor":min(config),"removed_nominal_lr_steps":fsum(32*(1-c) for c in config),
                        "raw_step_magnitude_proxy_peak_ratio":max(scaled)/max(blocks),
                        "post_calibration_proxy_peak_ratio":max(scaled[1:])/max(blocks[1:])}
    return output


def load(file):
    return json.loads(file.read_text(encoding="utf-8"))


def main(raw,out):
    trials = []
    out.mkdir(parents=True,exist_ok=True)
    for path in sorted(raw.glob("*/RESULT.json")):
        result = load(path)
        if result["epochs"] < 8:
            continue
        for item in result["seed_runs"]:
            folder = path.parent/result["attempt"]/f"seed_{item['seed']}"
            if "A" not in item["runs"]:
                continue
            parent = load(folder/"parent/receipt.json")["history"][0]
            arm = load(folder/"A/receipt.json")["history"][0]
            trials.extend({"cohort":path.parent.name,"seed":item["seed"],"anchor_policy":policy,**values}
                          for policy,values in replay(parent,arm).items())
    check = {}
    for policy in anchors([1]*32,[1]*32):
        rows = [x for x in trials if x["anchor_policy"]==policy]
        check[policy] = {"seed_traces":len(rows),"actuated_traces":sum(x["reduced_updates"]>0 for x in rows),
                         "median_reduced_updates":median(x["reduced_updates"] for x in rows),
                         "median_min_factor":median(x["min_factor"] for x in rows),
                         "median_peak_proxy_ratio":median(x["raw_step_magnitude_proxy_peak_ratio"] for x in rows),
                         "median_post_calibration_peak_ratio":median(x["post_calibration_proxy_peak_ratio"] for x in rows)}
    with (out/"DYNAMIC_ANCHOR_REPLAY.csv").open("w",encoding="utf-8",newline="") as stream:
        data = csv.DictWriter(stream,fieldnames=list(trials[0]))
        data.writeheader()
        data.writerows(trials)
    evidence = {"scope":"Retrospective replay on unchanged reference gradients. The raw LR–norm proxy is not an AdamW update or quality outcome.",
                "all_policies":check,"uses_future_samples":False,"test_split_used":False}
    (out/"DYNAMIC_ANCHOR_REPLAY.json").write_text(json.dumps(evidence,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(evidence))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    main(args.raw,args.out)
