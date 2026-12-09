"""Summarize raw CANN export time without double-counting overlapping streams."""
import csv
import json
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import median
import sys


def union_length(intervals):
    maximum=None
    used=Decimal(0)
    for start,stop in sorted(intervals):
        if maximum is None or start>=maximum:
            used+=stop-start
            maximum=stop
        elif stop>maximum:
            used+=stop-maximum
            maximum=stop
    return used


def rows(csv_path):
    with csv_path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def trace(folder):
    candidates=list(folder.glob("PROF_*/mindstudio_profiler_output/op_summary_*.csv"))
    if len(candidates)!=1:
        raise RuntimeError(f"Expected one operator table for {folder}")
    data=rows(candidates[0])
    events=[]
    families=defaultdict(float)
    formats=defaultdict(float)
    for row in data:
        start=Decimal(row["Task Start Time(us)"].strip())
        duration=Decimal(row["Task Duration(us)"].strip())
        op=row["OP Type"]
        events.append((start,start+duration,op))
        families[op]+=float(duration)
        if op=="TransData":
            formats[row.get("Input Formats","")+" → "+row.get("Output Formats","")]+=float(duration)
    every=union_length((a,b) for a,b,_ in events)
    rest=union_length((a,b) for a,b,op in events if op!="TransData")
    component=union_length((a,b) for a,b,op in events if op=="TransData")
    if not every:
        raise ValueError(f"No kernel time in {folder}")
    return {"seed":folder.parent.name,"trace":folder.name,"kernel_instances":len(events),
            "summed_task_seconds":sum(families.values())/1e6,"kernel_union_seconds":float(every)/1e6,
            "transdata_sum_share":families.get("TransData",0)/sum(families.values()),
            "transdata_exclusive_union_fraction":float((every-rest)/every),
            "transdata_union_fraction":float(component/every),
            "top_types":sorted(families.items(),key=lambda x:-x[1])[:10],
            "transdata_format_us":sorted(formats.items(),key=lambda x:-x[1])[:8]}


def main(root,output):
    results=[]
    errors=[]
    for f in sorted(root.glob("seed_*/*/export_receipt.json")):
        r=json.loads(f.read_text())
        try:
            results.append(trace(f.parent))
        except (ValueError,RuntimeError,ArithmeticError,KeyError) as e:
            errors.append({"source":r["source"],"problem":str(e)})
    groups={}
    for name in sorted({r["trace"] for r in results}):
        group=[r for r in results if r["trace"]==name]
        groups[name]={"count":len(group),"median_transdata_summed_share":median(r["transdata_sum_share"] for r in group),
                      "median_transdata_exclusive_union_fraction":median(r["transdata_exclusive_union_fraction"] for r in group),
                      "median_summed_task_seconds":median(r["summed_task_seconds"] for r in group)}
    output.write_text(json.dumps({"traces":results,"groups":groups,"errors":errors},indent=2,ensure_ascii=False),
                      encoding="utf-8")
    print(json.dumps({"count":len(results),"groups":groups,"unavailable_operator_tables":len(errors)}))


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))

