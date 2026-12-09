"""Extend the 24-hour experiment under the shared worker-time budget."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from math import isclose
from pathlib import Path
from statistics import median
import os
import subprocess
import sys
import time

from analyze_precision import read_json, require
from geometry_schedule import WIDTHS
from input_cache import DATA_SHA, sha
from grad_norm import verify_trace
from run_campaign import MONITOR, RELEASE, now, relative_to
from run_next24 import InitialStudy
from run_precision_replication import manifest, physical_map, visible_allocation
from run_transition import save
from train_long import WEIGHTS_SHA

TOTAL_BUDGET=86400
CLOSEOUT_RESERVE=2400


def v(**changes):
    return {**MONITOR,**changes}


def previous_elapsed(p):
    b=read_json(p/"BUDGET.json")
    t=read_json(p/"TERMINAL.json")
    require((p/"MANIFEST.sha256").is_file(),"Previous worker snapshot was not sealed")
    elapsed=datetime.fromisoformat(t["utc"]).timestamp()-b["start_unix"]
    require(0 < elapsed <= b["budget_seconds"]+60,"Invalid previous worker budget")
    return {"path":str(p),"status":t["status"],"seconds":elapsed,
            "budget":b["budget_seconds"],"manifest_sha256":sha(p/"MANIFEST.sha256")}


def admit(root, sources):
    import torch
    import torch_npu

    logs=[previous_elapsed(p) for p in sources]
    remaining=int(TOTAL_BUDGET-sum(r["seconds"] for r in logs))
    require(CLOSEOUT_RESERVE < remaining <= TOTAL_BUDGET,"Continuation exceeds the remaining worker budget")
    hardware=subprocess.check_output(["npu-smi","info","-m"],text=True,timeout=20)
    cards=visible_allocation(physical_map(hardware),torch.npu.device_count())
    require(sha(Path(os.environ["DATASET"]))==DATA_SHA and sha(Path(os.environ["WEIGHTS"]))==WEIGHTS_SHA,
            "Frozen starting inputs differ")
    require((torch.__version__,torch_npu.__version__)==("2.7.1+cpu","2.7.1"),"Runtime changed")
    (root/"topology_admission.txt").write_text(hardware,encoding="utf-8")
    start=time.time()
    save(root/"BUDGET.json",{"budget_seconds":remaining,"start_unix":start,"deadline_unix":start+remaining,
                             "start_utc":now(),"release_sha256":sha(RELEASE/"RELEASE.sha256"),
                             "physical_cards":cards,"prior_worker_runs":logs,"test_split_used":False})


def score(record,tag,noise):
    row=relative_to(record["seed_runs"],"A",tag)
    safe=(row["pairs"]==row["e8_quality_passes"]==row["terminal_passes"]==4 and
          (record["epochs"]<24 or row["e24_quality_passes"]==4) and
          row["e34_passes"]>=row["baseline_e34_passes"] and row["full_speedup"]>=.99)
    matched=row["target_pairs"]==4
    speed=bool(safe and matched and noise is not None and row["target_speedup"]>=1.02
               and row["seconds_saved"]>noise and row["faster_pairs"]>=3)
    ce_24=[]
    if record["epochs"]>=24:
        ce_24=[group["runs"][tag]["history"][23]["ce"]-group["runs"]["A"]["history"][23]["ce"]
               for group in record["seed_runs"] if {"A",tag} <= set(group["runs"])]
    quality=bool(safe and row["ce_delta"]<=-.002 and row["lower_ce_pairs"]>=3 and
                 (not ce_24 or (median(ce_24)<=-.002 and sum(x<0 for x in ce_24)>=3)))
    return {**row,"safe":safe,"speed":speed,"quality":quality,"e24_ce_delta":median(ce_24) if ce_24 else None}


class CampaignExtension(InitialStudy):
    seed_base=2026127100

    def __init__(self,root):
        super().__init__(root)
        self.noise=None
        self.decisions=[]

    def run_one(self,name,specs,epochs,prediction,critique):
        estimate=max(self.seconds_per_epoch(),32)*epochs*len(specs)*1.15+300
        if self.remaining()<estimate+CLOSEOUT_RESERVE:
            self.note("wave_unfit",round=name,estimated=estimate,epochs=epochs)
            return None
        found=self.wave(name,specs,epochs,prediction,critique)
        values={arm:score(found,arm,self.noise) for arm in found["arms"] if arm!="A"}
        if len(found["arms"])==4:
            values["paired_B_D"]=relative_to(found["seed_runs"],"B","D")
            values["paired_C_D"]=relative_to(found["seed_runs"],"C","D")
        detail={"name":name,"epoch_budget":epochs,"evidence":values,
                "gate_noise_seconds":self.noise,"completed_utc":now()}
        self.decisions.append(detail)
        save(self.root/"INTERPRETATIONS.json",self.decisions)
        where=self.root/f"{len(self.completed):02d}_{name}"
        save(where/"INTERPRETATION.json",detail)
        return found

    def one_geometry(self,folder,item,baseline):
        folder=folder/f"seed_{item['seed']}"
        folder.mkdir()
        parent=baseline/f"seed_{item['seed']}"/"parent"/"transition.pt"
        i=item["seed"]%3
        ordered=(160,192,224)
        measurements=[self.replay(folder,item,parent,e,64,tapped=True,steps=48) for e in ordered[i:]+ordered[:i]]
        if all(x["exit_code"]==0 for x in measurements):
            by_edge={x["edge"]:x for x in measurements}
            taps=[by_edge[e]["rows"]["update_probes"][0] for e in ordered]
            require(len({x["ids_sha256"] for x in taps})==1 and
                    all(x["restored_digests"]==measurements[0]["restored_digests"] for x in measurements),
                    "Probe input/state changed")
            scales={}
            key="relative_update_norm_excluding_weight_decay"
            for edge,row in zip(ordered,taps):
                ratio=[row["layers"][k][key]/taps[0]["layers"][k][key]
                       for k in row["layers"] if not k.startswith("fc.")]
                scales[edge]=median(ratio)
        else:
            scales={}
        return {"seed":item["seed"],"first_step_ratio":scales,
                "records":[{k:v for k,v in x.items() if k not in ("rows","restored_digests")} for x in measurements]}

    def geometry_proof(self,baseline):
        block=self.root/"01_baseline"
        records=block/baseline["attempt"]
        items=read_json(block/"PLAN.json")["allocation"]
        folder=self.root/"geometry_proof"
        folder.mkdir()
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures=[pool.submit(self.one_geometry,folder,item,records) for item in items]
            data=[f.result() for f in futures]
        ready=all(len(x["first_step_ratio"])==3 for x in data)
        intermediate=sum(bool(r["first_step_ratio"]) and
                         r["first_step_ratio"][192] <= max(1.,r["first_step_ratio"][224])
                         for r in data)
        early=max(0,sum(bool(r["first_step_ratio"]) and r["first_step_ratio"][224]>=1.15 for r in data))
        save(self.root/"GEOMETRY_PROOF.json",{"all_matched":ready,"intermediate_scale_seeds":intermediate,
             "high_224_first_step_seeds":early,"seeds":data})
        self.note("three_canvas_probe_verified",retained=ready,intermediate_scales=intermediate,
                  high_224_first_step_seeds=early)
        return ready,early

    def one_layout(self,folder,item,baseline):
        directory=folder/f"seed_{item['seed']}"
        directory.mkdir()
        parent=baseline/f"seed_{item['seed']}"/"parent"/"transition.pt"
        policies=("none","channels-last","channels-last-conv")
        warm=[self.replay(directory,item,parent,224,64,label=f"_wall_{policy}",steps=192,
                          options=("--system-policy",policy)) for policy in policies]
        plain_again=self.replay(directory,item,parent,224,64,label="_wall_repeat",steps=192)
        taps={batch:[self.replay(directory,item,parent,224,batch,label=f"_proof_{policy}",
                                 steps=48,tapped=True,options=("--system-policy",policy))
                     for policy in policies] for batch in (64,12)}
        measured={}
        for ix,policy in enumerate(policies[1:],1):
            owned=[warm[0],warm[ix],plain_again]+[block[j] for block in taps.values() for j in (0,ix)]
            if any(r["exit_code"]!=0 for r in owned):
                measured[policy]={"verified":False,"reason":"short diagnostic exit",
                               "exits":{r["tag"]:r["exit_code"] for r in owned}}
                continue
            base,target,repeat=[r["rows"]["seconds_per_measured_update"] for r in owned[:3]]
            checks=[]
            for batch,rows in taps.items():
                ra,rb=rows[0],rows[ix]
                a,b=[r["rows"]["update_probes"][0] for r in (ra,rb)]
                comparison=[(g,h) for xs,ys in zip(a["logits"],b["logits"]) for g,h in zip(xs,ys)]
                maximum=max(abs(g-h) for g,h in comparison)
                signal=max(abs(g) for g,_ in comparison)
                checks.append({"batch":batch,"same_pixels":a["input_sha256"]==b["input_sha256"],
                    "same_ids":a["ids_sha256"]==b["ids_sha256"],
                    "same_restore":ra["restored_digests"]==rb["restored_digests"],
                    "layout_present":b["input_channels_last"] and
                        (policy!="channels-last-conv" or rb["conv1_weight_channels_last"]),
                    "maximum_logit_difference":maximum,"predeclared_logit_tolerance":.05+.01*signal,
                    "loss_difference":abs(a["loss"]-b["loss"])})
            accepted=all(x["same_pixels"] and x["same_ids"] and x["same_restore"] and x["layout_present"]
                         and x["maximum_logit_difference"]<=x["predeclared_logit_tolerance"]
                         and x["loss_difference"]<=.005 for x in checks)
            measured[policy]={"verified":accepted,"ratio":base/target,"seconds_saved":base-target,
                              "reference_jitter":abs(base-repeat),"checks":checks}
        deferred=self.replay(directory,item,parent,224,64,label="_wall_defer_repair",steps=192,
                             options=("--system-policy","defer-monitor"))
        deferred_proof={"exit_code":deferred["exit_code"]}
        if deferred["exit_code"]==0 and warm[0]["exit_code"]==0:
            row=deferred["rows"]
            recorded=verify_trace(row,"monitor")
            deferred_proof.update(numerical_telemetry_verified=True,summary=recorded,
                matched_order=row["order_sha256"]==warm[0]["rows"]["order_sha256"],
                wall_ratio=warm[0]["rows"]["seconds_per_measured_update"]/row["seconds_per_measured_update"])
        return {"seed":item["seed"],"candidates":measured,"defer_monitor_repair":deferred_proof}

    def screen_layout(self,baseline):
        source=read_json(RELEASE/"CANN_OPERATOR_SUMMARY.json")
        available=source["groups"].get("224_b64_l1",{})
        if (available.get("count",0)<4 or available.get("median_transdata_exclusive_union_fraction",0)<.10):
            self.note("layout_probe_not_admitted",profile=available)
            return None
        block=self.root/"01_baseline"
        items=read_json(block/"PLAN.json")["allocation"]
        folder=self.root/"layout_proof"
        folder.mkdir()
        with ThreadPoolExecutor(max_workers=4) as pool:
            tasks=[pool.submit(self.one_layout,folder,item,block/baseline["attempt"]) for item in items]
            evidence=[f.result() for f in tasks]
        qualified={}
        for p in ("channels-last","channels-last-conv"):
            records=[x["candidates"][p] for x in evidence]
            if not all(r["verified"] for r in records):
                continue
            ratios=[r["ratio"] for r in records]
            if (sum(x>1 for x in ratios)>=3 and median(ratios)>=1.05 and
                    median(r["seconds_saved"] for r in records)>median(r["reference_jitter"] for r in records)):
                qualified[p]=median(ratios)
        save(folder/"LAYOUT_PROOF.json",{"profile_basis":available,"seed_records":evidence,"qualified":qualified})
        self.note("layout_probe_verified",qualified=qualified)
        if not qualified:
            return None
        p=max(qualified,key=qualified.get)
        specs=(MONITOR,MONITOR,v(system_policy=p))
        result=self.run_one("layout_e8",specs,8,
            "Preserving convolution layout can reduce traced TransData work.",
            "Check cold end-to-end time with all layout transforms and raw validation retained.")
        if result:
            observed=score(result,"C",self.noise)
            if observed["safe"] and observed["full_speedup"]>=1.02:
                return specs
        return None

    def screen_geometry(self,ready):
        if not ready:
            return None
        options=[]
        for window in WIDTHS:
            name=f"geometry_{window}_e8"
            arms=(MONITOR,*(v(geometry_policy=f"{law}-{window}") for law in ("ramp","reverse","jump")))
            result=self.run_one(name,arms,8,
                "Equal area or equal shape-count budgets can still differ in quality because the 224 entry point changes.",
                "Validate timing on cold-start full trajectories. Interpret reverse as a shape-order control.")
            if result:
                a=score(result,"B",self.noise)
                d=score(result,"D",self.noise)
                for tag,value in (("B",a),("D",d)):
                    options.append((window,tag,value))
        acceptable=[x for x in options if x[2]["safe"]]
        if not acceptable:
            save(self.root/"GEOMETRY_CHOICE.json",{"choices":options,"selected":None})
            return None
        best=max(acceptable,key=lambda x:(x[2]["speed"],x[2]["quality"],
                   x[2]["e34_passes"],x[2]["full_speedup"] or 0,-(x[2]["ce_delta"] or 0),-x[0]))
        window,tag,stats=best
        recipe=v(geometry_policy=f"{'ramp' if tag=='B' else 'jump'}-{window}")
        save(self.root/"GEOMETRY_CHOICE.json",{"choices":options,"selected":best,"recipe":recipe,
             "independent_confirmatory_gates":True})
        if tag=="B":
            controls=(MONITOR,v(geometry_policy=f"reverse-{window}"),recipe,v(geometry_policy=f"jump-{window}"))
        else:
            controls=(MONITOR,MONITOR,recipe,v(geometry_policy=f"ramp-{window}"))
        return controls

    def screen_dose(self,strong):
        if strong<3:
            self.note("dose_screen_not_admitted",high_224_first_step_seeds=strong)
            return None
        specs=(MONITOR,v(relative_policy="shadow"),v(relative_policy="preset-early"),v(relative_policy="preset-late"))
        result=self.run_one("timing_dose_e8",specs,8,
            "The same amount of early learning-rate suppression can matter differently before or after the first 32 updates.",
            "Compare early vs late timing and the readback shadow. Check the actual scaled step and fixed eta times decay.")
        if result is None:
            return None
        self.verify_dose(result)
        early,late=(score(result,k,self.noise) for k in "CD")
        if not early["safe"] and not late["safe"]:
            return None
        if early["safe"] and (not late["safe"] or (early["speed"],early["quality"],early["e34_passes"])>=
                               (late["speed"],late["quality"],late["e34_passes"])):
            return specs
        return specs[:2]+(specs[3],specs[2])

    def verify_dose(self,result):
        folder=self.root/f"{len(self.completed):02d}_{result['name']}"/result["attempt"]
        all_rows=[]
        for seedrow in result["seed_runs"]:
            ratios={}
            for arm in "BCD":
                if arm not in seedrow["runs"]:
                    continue
                file=folder/f"seed_{seedrow['seed']}"/arm/"receipt.json"
                r=read_json(file)["history"][0]["relative_step_control"]
                blocks=r["blocks"]
                pattern=[z["factor"] for z in blocks]
                policy=result["arms"][arm]["relative_policy"]
                expected={"shadow":[1.]*8,"preset-early":[.85]+[1.]*7,
                          "preset-late":[1.,.85]+[1.]*6}[policy]
                require(pattern==expected,"Pre-registered dose schedule changed")
                require(all(isclose(x["lr"]*x["weight_decay"],x["nominal_lr"]*x["nominal_decay"],rel_tol=1e-12)
                            for x in blocks),"Nominal decay changed")
                removed=sum((x["nominal_lr"]-x["lr"])*32 for x in blocks)
                ratios[arm]={"lr_deficit":removed,"factors":pattern}
            if "C" in ratios and "D" in ratios:
                require(isclose(ratios["C"]["lr_deficit"],ratios["D"]["lr_deficit"],rel_tol=1e-12),
                        "Static controls have unequal LR budgets")
            all_rows.append({"seed":seedrow["seed"],"arms":ratios})
        save(folder.parent/"DOSE_PROOF.json",all_rows)

    def execute(self):
        baseline=self.run_one("baseline",(MONITOR,MONITOR),8,
            "Cold repeats can change whether the two-epoch gate is reached.",
            "Estimate unmodified recipe variation on the same worker and compare continuous and threshold readouts.")
        require(baseline is not None and baseline["contrasts"]["B"]["pairs"]==4,"Missing four cold repeats")
        ref=baseline["contrasts"]["B"]
        self.noise=ref["median_abs_target_difference"]
        layout=self.screen_layout(baseline)
        ready,strong=self.geometry_proof(baseline)
        geometry=self.screen_geometry(ready)
        dose=self.screen_dose(strong)
        protocols={k:x for k,x in (("geometry",geometry),("dose",dose),("layout",layout)) if x}
        promotion={p:[] for p in protocols}
        for ep in (24,40,40):
            for key,specs in protocols.items():
                j=len(promotion[key])+1
                wave=self.run_one(f"{key}_independent_{j}",specs,ep,
                    "A stable advantage should replicate from the identical within-seed E1 on fresh seeds.",
                    "Require E8/E24/terminal safety. Compare held-out seeds with the chronological and physical controls.")
                if wave:
                    if key=="dose":
                        self.verify_dose(wave)
                    promotion[key].append({"epochs":ep,"metrics":score(wave,"C",self.noise)})
        results={}
        for key,tests in promotion.items():
            gates={}
            for mark in ("speed","quality"):
                usable=[x for x in tests if x["metrics"][mark]]
                gates[mark]=bool(len(usable)>=2 and any(x["epochs"]>=40 for x in usable)
                                 and all(x["metrics"]["safe"] for x in tests))
            results[key]={"tested":tests,"promoted":gates}
        first_result={"independent_confirmation":results,"noise_seconds":self.noise,"verified_utc":now()}
        save(self.root/"FROZEN_CONFIRMATION.json",first_result)
        promoted=[key for key,summary in results.items() if any(summary["promoted"].values())]
        if {"geometry","dose"}<=set(promoted):
            combin=(MONITOR,geometry[2],dose[2],{**geometry[2],"relative_policy":dose[2]["relative_policy"]})
            self.run_one("sealed_combination",combin,40,"Geometry and early LR affect different intervention points.",
                         "Treat interaction as exploratory. Compare each component and combination on all four seeds.")
        elif "layout" in promoted and len(promoted)>1:
            second=geometry[2] if "geometry" in promoted else dose[2]
            merged={**second,"system_policy":layout[2]["system_policy"]}
            self.run_one("layout_strategy_combination",(MONITOR,layout[2],second,merged),40,
                         "The input representation and an independently qualified training strategy may complement each other.",
                         "Retain matched initial states and measure the joint practical gain.")

        repeat=1
        while self.remaining()>CLOSEOUT_RESERVE+1800:
            alternatives=[k for k,s in results.items() if s["tested"] and
                          any(t["metrics"]["safe"] for t in s["tested"])]
            title=alternatives[(repeat-1)%len(alternatives)] if alternatives else "cold"
            specs=protocols.get(title,(MONITOR,MONITOR))
            ep=(40,64,40,24)[(repeat-1)%4] if title!="cold" else (24,40)[(repeat-1)%2]
            name=f"precision_{repeat:02d}_{title}"
            job=self.run_one(name,specs,ep,
                 "Replicate the fixed contrast to narrow seed and long-horizon uncertainty.",
                 "No updating of the frozen promotion verdict. Log late quality tails and timing differences on independent seeds.")
            if job is None and ep>24:
                job=self.run_one(name+"_e24",specs,24,
                    "A full shorter pair fits the final resource window.",
                    "Update uncertainty only. The frozen gate verdict stays unchanged.")
            if job is None:
                break
            if title=="dose":
                self.verify_dose(job)
            repeat+=1
        save(self.root/"SELECTION.json",{**first_result,"additional_precision_cohorts":repeat-1,
             "completed_rounds":len(self.completed),"test_split_used":False,"remaining_seconds":self.remaining()})


def main(root,sources):
    import fcntl

    root.mkdir(mode=0o700)
    with root.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status="failed"
        try:
            admit(root,sources)
            study=CampaignExtension(root)
            study.execute()
            status="complete"
        except BaseException as exc:
            save(root/"INTERRUPTION.json",{"utc":now(),"exception":repr(exc)})
            raise
        finally:
            m=read_json(root/"BUDGET.json") if (root/"BUDGET.json").is_file() else {}
            save(root/"TERMINAL.json",{"status":status,"utc":now(),"test_split_used":False,
                 "remaining_seconds":max(0,m["deadline_unix"]-time.time()) if m else None})
            manifest(root)


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve(),[Path(s).resolve() for s in sys.argv[2:]])

