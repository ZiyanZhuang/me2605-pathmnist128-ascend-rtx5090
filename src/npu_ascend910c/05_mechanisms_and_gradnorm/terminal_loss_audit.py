"""Recompute paired terminal CE contributions over fixed validation batches."""

import argparse
import csv
import json
from math import fsum,isclose
from pathlib import Path
from statistics import median


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(raw,out):
    examples,contributions = [],[]
    for path in sorted(raw.glob("*/RESULT.json")):
        result = load(path)
        if result["epochs"] < 16:
            continue
        for seed_run in result["seed_runs"]:
            seed,runs = seed_run["seed"],seed_run["runs"]
            if "A" not in runs:
                continue
            root = path.parent/result["attempt"]/f"seed_{seed}"
            baseline = load(root/"A/receipt.json")["history"][-1]
            for arm,branch in runs.items():
                if arm=="A":
                    continue
                tuned=load(root/arm/"receipt.json")["history"][-1]
                sizes = baseline["validation_ce_batch_sizes"]
                assert sizes==tuned["validation_ce_batch_sizes"]==[256]*39+[20]
                differences = [x-y for x,y in zip(tuned["validation_ce_batch_means"], baseline["validation_ce_batch_means"])]
                terms = [c*n/sum(sizes) for c,n in zip(differences,sizes)]
                weighted = fsum(terms)
                legacy = fsum(differences)/len(differences)
                a,b = runs["A"]["history"][-1],branch["history"][-1]
                assert isclose(weighted,b["ce"]-a["ce"],abs_tol=1e-12)
                assert isclose(legacy,b["legacy_ce"]-a["legacy_ce"],abs_tol=1e-12)
                positive = sorted((v for v in terms if v>0),reverse=True)
                top = max(range(len(terms)),key=terms.__getitem__)
                examples.append({"cohort":path.parent.name,"seed":seed,"arm":arm,"epoch":result["epochs"],
                    "weighted_ce_delta":weighted,"legacy_ce_delta":legacy,
                    "ce_guard_failed":weighted>max(.01,.05*a["ce"]),"f1_drop":a["macro_f1"]-b["macro_f1"],
                    "worst_recall_drop":max(x-y for x,y in zip(a["recall"],b["recall"])),
                    "positive_batches":len(positive),"worst_batch_index_1based":top+1,
                    "largest_weighted_batch_contribution":terms[top],
                    "top5_fraction_of_positive_mass":fsum(positive[:5])/fsum(positive) if positive else None,
                    "tail_weighted_contribution":terms[-1]})
                contributions.extend({"cohort":path.parent.name,"seed":seed,"arm":arm,"batch_index_1based":i,
                    "validation_patches":n,"CE_delta":d,"weighted_contribution":w}
                    for i,(n,d,w) in enumerate(zip(sizes,differences,terms),1))
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in (("TERMINAL_LOSS_PAIRS",examples),("TERMINAL_BATCH_CONTRIBUTIONS",contributions)):
        with (out/f"{name}.csv").open("w",encoding="utf-8",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    failures=[x for x in examples if x["ce_guard_failed"]]
    output={"pairs":len(examples),"ce_guard_failures":len(failures),
            "median_top5_fraction_in_failures":median(r["top5_fraction_of_positive_mass"] for r in failures) if failures else None,
            "failures":failures,
            "scope":"Fixed validation batch indices, weighted against a same-card reference. No inference about individual patches or patients."}
    (out/"TERMINAL_BATCH_AUDIT.json").write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in output.items() if k!="failures"}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    check(args.raw,args.out)
