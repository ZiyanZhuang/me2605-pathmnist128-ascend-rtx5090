"""Recompute course experiment endpoints from branch receipts and the shared E1 state.

Run against read-only worker evidence or a copy containing the cohort plans and receipts.
"""
import argparse
import csv
import hashlib
import json
from math import fsum, isclose, isfinite
from pathlib import Path
from statistics import median

EXPECTED_DATA = "7188079f004943aa2114118010d9be2f7df758ad226a547616dd2c36d9cbdbac"
EXPECTED_WEIGHTS = "80c49dee3da4822c009c5a7fe591e9223c5a2cfcf95a4067ca4dfb5a7b89c612"


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(value, expected, message, *, rel_tol=2e-7, abs_tol=1e-8):
    require(isfinite(value) and isclose(value,expected,rel_tol=rel_tol,abs_tol=abs_tol),message)


def measure(row, parent_seconds):
    sizes, counts = row["validation_ce_batch_sizes"], row["validation_ce_batch_means"]
    require(sizes == [256]*39+[20] and len(counts) == len(sizes),"Unexpected validation support")
    weighted = fsum(n*m for n,m in zip(sizes,counts))/10004
    legacy = fsum(counts)/40
    conf = row["confusion"]
    require(len(conf)==9 and all(len(r)==9 and all(isinstance(x,int) and x >= 0 for x in r) for r in conf),
            "Expected a 9-class integer confusion matrix")
    support = tuple(map(sum,conf))
    columns = tuple(map(sum,zip(*conf)))
    require(min(support)>0 and sum(support)==10004,"Validation class coverage or count differs")
    recalls = tuple(conf[c][c]/support[c] for c in range(9))
    macro_f1 = fsum(2*conf[c][c]/(support[c]+columns[c]) for c in range(9))/9
    accuracy = sum(conf[c][c] for c in range(9))/10004
    check(weighted,row["validation_ce"],"Weighted CE mismatch",rel_tol=0,abs_tol=1e-12)
    check(legacy,row["validation_ce_legacy_batch_mean"],"Equal-batch CE mismatch")
    check(macro_f1,row["macro_f1"],"Macro-F1 mismatch")
    check(accuracy,row["accuracy"],"Accuracy mismatch")
    for actual,expected in zip(recalls,row["recall"]):
        check(actual,expected,"Class recall mismatch")
    require((row["updates"],row["examples"],row["last_batch"]) == (1407,89996,12),"Training work differs")
    seconds = parent_seconds + row["elapsed_since_launch_seconds"]
    require(seconds > 0 and isfinite(seconds),"Unusable epoch time")
    return {"epoch":row["epoch"],"ce":weighted,"ce_equal_batch":legacy,"macro_f1":macro_f1,
            "accuracy":accuracy,"recall":recalls,"support":support,"seconds":seconds}


def onset(history, ce="ce"):
    for previous,current in zip(history,history[1:]):
        require(current["epoch"] == previous["epoch"]+1,"Nonadjacent epoch histories")
        if all(x["macro_f1"]>=.985 and x[ce]<=.07 for x in (previous,current)):
            return current["epoch"],current["seconds"]
    return None,None


def safe(base,new):
    return (new["ce"]-base["ce"] <= max(.01,.05*base["ce"]) and base["macro_f1"]-new["macro_f1"] <= .005
            and max(a-b for a,b in zip(base["recall"],new["recall"])) <= .05)


def expected_raw(record):
    require(record["dataset_sha256"]==EXPECTED_DATA and record["weights_sha256"]==EXPECTED_WEIGHTS,
            "Wrong data or initial weights")
    require(record["timing_eligible"] and record["visible_devices"]==1 and record["device_name"]=="Ascend910_9382",
            "Unexpected measurement path")


def audit(result, verify_checkpoints=False):
    aggregate = read(result)
    folder = result.parent
    plan=read(folder/"PLAN.json")
    require(plan["epochs"]==aggregate["epochs"] and plan["arms"]==aggregate["arms"] and
            aggregate["test_split_used"] is False,"Result and plan differ")
    require(len(plan["allocation"])==4,"Expected four seed slots")
    allocation={x["seed"]:x for x in plan["allocation"]}
    require(len(allocation)==4 and len({x["die"]["physical_card"] for x in allocation.values()})==4,
            "Expected four separate physical cards")
    epochs=plan["epochs"]
    attempt=folder/aggregate["attempt"]
    measured=[]
    for row in aggregate["seed_runs"]:
        seed=row["seed"]
        source=attempt/f"seed_{seed}"
        statuses=read(source/"exits.json")
        require(statuses==row["exits"] and list(x["tag"] for x in statuses[1:])==
                list(allocation[seed]["order"]),"Exit order differs")
        require(statuses[0]["tag"]=="parent" and statuses[0]["exit_code"]==0,"Missing successful E1")
        parent=read(source/"parent"/"receipt.json")
        expected_raw(parent)
        require(parent["seed"]==seed and parent["fork_parent"] and parent["history"][0]["training_edge"]==160,
                "Wrong E1 parent")
        if verify_checkpoints:
            require(digest(source/"parent"/"transition.pt")==parent["transition_checkpoint_sha256"],
                    "Parent checkpoint hash mismatch")
        shared=parent["elapsed_seconds"]
        e1=measure(parent["history"][0],0)
        histories={}
        before={}
        for entry in statuses[1:]:
            tag=entry["tag"]
            item={"round":folder.name,"candidate":tag,"seed":seed,"epoch_budget":epochs,
                  "physical_card":allocation[seed]["die"]["physical_card"],"exit_code":entry["exit_code"]}
            if entry["exit_code"] != 0:
                require(tag not in row["runs"],"Failed arm was aggregated")
                measured.append(item)
                continue
            record=read(source/tag/"receipt.json")
            expected_raw(record)
            require(record["campaign"]==plan["arms"][tag] and record["seed"]==seed
                    and record["loaded_checkpoint_sha256"]==parent["transition_checkpoint_sha256"]
                    and record["restored_digests"]==parent["saved_transition_digests"],"E1 or paired settings differ")
            values=[e1]+[measure(x,shared) for x in record["history"]]
            require([x["epoch"] for x in values]==list(range(1,epochs+1)) and
                    all(x["support"]==e1["support"] for x in values) and
                    all(x["seconds"]<y["seconds"] for x,y in zip(values,values[1:])),"Epoch scope changed")
            before[tag]=[x.get("base_order_sha256",x["order_sha256"]) for x in record["history"]]
            histories[tag]=values
            epoch,current=onset(values)
            legacy_epoch,legacy_seconds=onset(values,ce="ce_equal_batch")
            e34=onset(values[2:4])[0] == 4 if epochs>=4 else None
            aggregate_row=row["runs"][tag]
            require(epoch==(aggregate_row["target"]["epoch"] if aggregate_row["target"] else None) and
                    legacy_epoch==(aggregate_row["legacy_target"]["epoch"] if aggregate_row["legacy_target"] else None),
                    "First target mismatch")
            if epoch:
                check(current,aggregate_row["target"]["seconds"],"Target time mismatch")
            check(record["elapsed_seconds"]+shared,aggregate_row["seconds"],"Fixed-budget time mismatch")
            final=values[-1]
            item.update(target_epoch=epoch,target_seconds=current,legacy_target_epoch=legacy_epoch,
                        legacy_target_seconds=legacy_seconds,e34=e34,fixed_seconds=record["elapsed_seconds"]+shared,
                        terminal_ce=final["ce"],terminal_legacy_ce=final["ce_equal_batch"],
                        terminal_macro_f1=final["macro_f1"],worst_recall=min(final["recall"]))
            for ep in (8,24):
                if len(values)>=ep:
                    item[f"e{ep}_ce"]=values[ep-1]["ce"]
            measured.append(item)
        if "A" in before:
            require(all(v==before["A"] for v in before.values()),"Seed order diverged")
            for item in measured:
                if item["seed"]==seed and item["candidate"] in histories:
                    h=histories[item["candidate"]]
                    item["terminal_safe_vs_A"]=safe(histories["A"][-1],h[-1])
                    for ep in (8,24):
                        if epochs>=ep:
                            item[f"e{ep}_safe_vs_A"]=safe(histories["A"][ep-1],h[ep-1])
    return measured


def summary(rows):
    report=[]
    for cohort in dict.fromkeys(row["round"] for row in rows):
        group=[row for row in rows if row["round"]==cohort and row["exit_code"]==0]
        base={row["seed"]:row for row in group if row["candidate"]=="A"}
        for arm in sorted({row["candidate"] for row in group}-{"A"}):
            pairs=[(base[row["seed"]],row) for row in group if row["candidate"]==arm and row["seed"] in base]
            timed=[(a["target_seconds"],b["target_seconds"]) for a,b in pairs
                   if a["target_seconds"] is not None and b["target_seconds"] is not None]
            if not pairs:
                continue
            def comparison(key):
                values=[b[key]-a[key] for a,b in pairs if key in a and key in b]
                return median(values) if values else None
            report.append({"round":cohort,"arm":arm,"pairs":len(pairs),"observed_target_pairs":len(timed),
                           "paired_e34_count":sum(b["e34"] is True for a,b in pairs),
                           "baseline_e34_count":sum(a["e34"] is True for a,b in pairs),
                           "median_seconds_saved":median(a-b for a,b in timed) if timed else None,
                           "median_target_speedup":median(a/b for a,b in timed) if timed else None,
                           "median_fixed_speedup":median(a["fixed_seconds"]/b["fixed_seconds"] for a,b in pairs),
                           "e8_ce_delta":comparison("e8_ce"),"e24_ce_delta":comparison("e24_ce"),
                           "terminal_ce_delta":comparison("terminal_ce"),"terminal_legacy_delta":comparison("terminal_legacy_ce"),
                           "terminal_safe":sum(b["terminal_safe_vs_A"] for a,b in pairs)})
    return report


def table(path, rows):
    if not rows:
        return
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("worker_root",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--verify-checkpoints",action="store_true")
    args=p.parse_args()
    files=sorted(args.worker_root.glob("**/RESULT.json"))
    require(bool(files),"No completed cohorts")
    groups=[audit(x,args.verify_checkpoints) for x in files]
    trials=[{**r,"round":file.parent.relative_to(args.worker_root).as_posix()}
            for file,group in zip(files,groups) for r in group]
    args.output.mkdir(parents=True,exist_ok=True)
    table(args.output/"ALL_SEEDS.csv",trials)
    table(args.output/"PAIRED_SUMMARY.csv",summary(trials))
    print(json.dumps({"completed_cohorts":len(files),"all_branches":len(trials),
                      "failed_branches":sum(x["exit_code"]!=0 for x in trials),
                      "legacy_target_epoch_disagreements":sum("target_epoch" in x and
                           x["target_epoch"]!=x["legacy_target_epoch"] for x in trials)},allow_nan=False))


if __name__ == "__main__":
    main()

