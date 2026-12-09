"""Test vendor-native input layouts if the shared compute budget permits a complete probe."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from statistics import median
import os
import subprocess
import sys
import time

from analyze_precision import read_json, require
from input_cache import DATA_SHA, sha
from run_campaign import MONITOR, RELEASE, now
from run_next24 import InitialStudy
from run_precision_replication import manifest, physical_map, visible_allocation
from run_transition import save
from train_long import WEIGHTS_SHA

POLICIES=("none","ascend-internal","ascend-blocked-input")


def admit(root,previous_paths):
    import torch
    import torch_npu

    earlier=[]
    for p in previous_paths:
        b=read_json(p/"BUDGET.json")
        terminal=read_json(p/"TERMINAL.json")
        seconds=datetime.fromisoformat(terminal["utc"]).timestamp()-b["start_unix"]
        require(seconds>0 and (p/"MANIFEST.sha256").is_file(), "Previous worker evidence is incomplete")
        earlier.append({"path":str(p),"seconds":seconds,"status":terminal["status"],
                        "manifest_sha256":sha(p/"MANIFEST.sha256")})
    balance=int(86400-sum(x["seconds"] for x in earlier))
    require(balance>=1000,"Remaining worker budget cannot contain the native-format qualification")
    hardware=subprocess.check_output(["npu-smi","info","-m"],text=True,timeout=20)
    cards=visible_allocation(physical_map(hardware),torch.npu.device_count())
    require((torch.__version__,torch_npu.__version__)==("2.7.1+cpu","2.7.1"),"Runtime mismatch")
    require(sha(Path(os.environ["DATASET"]))==DATA_SHA and sha(Path(os.environ["WEIGHTS"]))==WEIGHTS_SHA,
            "Pinned inputs changed")
    (root/"topology_admission.txt").write_text(hardware,encoding="utf-8")
    start=time.time()
    save(root/"BUDGET.json",{"budget_seconds":balance,"start_unix":start,"deadline_unix":start+balance,
                             "start_utc":now(),"release_sha256":sha(RELEASE/"RELEASE.sha256"),
                             "physical_cards":cards,"prior_worker_runs":earlier,"test_split_used":False})


class Native(InitialStudy):
    seed_base=2026129500

    def probe(self,folder,item,checkpoint):
        directory=folder/f"seed_{item['seed']}"
        directory.mkdir()
        cp=checkpoint/directory.name/"parent"/"transition.pt"
        wall=[self.replay(directory,item,cp,224,64,steps=128,label=f"_{policy}_wall",
                          options=("--system-policy",policy)) for policy in POLICIES]
        tapped={b:[self.replay(directory,item,cp,224,b,steps=48,tapped=True,label=f"_{policy}_proof",
                               options=("--system-policy",policy)) for policy in POLICIES] for b in (64,12)}
        result={}
        for i,choice in enumerate(POLICIES[1:],1):
            relevant=[wall[0],wall[i]]+[g[j] for g in tapped.values() for j in (0,i)]
            if any(x["exit_code"] for x in relevant):
                result[choice]={"input_check":False,"exits":{r["tag"]:r["exit_code"] for r in relevant}}
                continue
            timings=[x["rows"]["seconds_per_measured_update"] for x in relevant[:2]]
            details=[]
            for batch,group in tapped.items():
                aa,bb=group[0],group[i]
                a,b=[x["rows"]["update_probes"][0] for x in (aa,bb)]
                delta=max(abs(x-y) for ar,br in zip(a["logits"],b["logits"]) for x,y in zip(ar,br))
                tolerance=.05+.01*max(abs(x) for ar in a["logits"] for x in ar)
                details.append({"batch":batch,"matched_state":aa["restored_digests"]==bb["restored_digests"],
                                "same_image":a["input_sha256"]==b["input_sha256"],"same_ids":a["ids_sha256"]==b["ids_sha256"],
                                "actual_format":b["input_npu_format"],"format_correct":choice!="ascend-blocked-input"
                                or b["input_npu_format"]==3,"max_logit_difference":delta,
                                "max_logit_tolerance":tolerance,"loss_difference":abs(a["loss"]-b["loss"])})
            passed=all(r["matched_state"] and r["same_image"] and r["same_ids"] and r["format_correct"]
                       and r["max_logit_difference"]<=r["max_logit_tolerance"] and r["loss_difference"]<=.005
                       for r in details)
            result[choice]={"input_check":passed,"timing_ratio":timings[0]/timings[1],"details":details}
        return {"seed":item["seed"],"selected_die":item["die"],"candidates":result}

    def execute(self):
        baseline=self.wave("native_parent_control",(MONITOR,MONITOR),4,
                           "An unchanged checkpoint path establishes the ancestry and diagnostic budget.",
                           "Cold baseline copies corroborate the native default and its uncertainty.")
        require(baseline["contrasts"]["B"]["pairs"]==4,"Four native-format parent checks required")
        evidence=self.root/"01_native_parent_control"
        items=read_json(evidence/"PLAN.json")["allocation"]
        folder=self.root/"native_layout_probe"
        folder.mkdir()
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures=[pool.submit(self.probe,folder,item,evidence/baseline["attempt"]) for item in items]
            records=[f.result() for f in futures]
        accepted={}
        for p in POLICIES[1:]:
            values=[r["candidates"][p] for r in records]
            if all(r["input_check"] for r in values):
                ratios=[v["timing_ratio"] for v in values]
                if median(ratios)>=1.05 and sum(x>1 for x in ratios)>=3:
                    accepted[p]=median(ratios)
        save(self.root/"NATIVE_FORMAT_PROOF.json",{"records":records,"qualified":accepted,
             "terminal_quality_study_requires_additional_time":True,"test_split_used":False})
        if accepted and self.remaining()>1500:
            choice=max(accepted,key=accepted.get)
            specs=(MONITOR,{**MONITOR,"system_policy":choice})
            if choice=="ascend-blocked-input":
                specs=(MONITOR,{**MONITOR,"system_policy":"ascend-internal"},specs[-1])
            self.wave("native_layout_e8",specs,8,"Use the backend-native format if exact input checks passed.",
                      "The 8-epoch follow-up is exploratory. A throughput gain under this API does not establish admission.")
        self.note("native_format_terminal",qualified=accepted)


def main(root, earlier):
    import fcntl

    root.mkdir(mode=0o700)
    with root.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        terminal="failed"
        try:
            admit(root,earlier)
            s=Native(root)
            s.execute()
            terminal="complete"
        except BaseException as exc:
            save(root/"INTERRUPTION.json",{"utc":now(),"exception":repr(exc)})
            raise
        finally:
            save(root/"TERMINAL.json",{"utc":now(),"status":terminal,"test_split_used":False})
            manifest(root)


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve(),list(map(Path,sys.argv[2:])))

