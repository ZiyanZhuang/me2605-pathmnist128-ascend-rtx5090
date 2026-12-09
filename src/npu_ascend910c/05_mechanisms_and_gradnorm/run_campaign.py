"""Execute staged, paired real-data studies under a fixed worker-time budget."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import json
from math import isfinite
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

from analyze_precision import read_json, require
from campaign_design import BASE, FAMILIES, ORDERS, PRIOR, compose, confirm, evidence_rank, families, qualifies
from input_cache import DATA_SHA, sha
from run_precision_replication import manifest, physical_map, visible_allocation
from run_transition import save, target, validated_epoch

RELEASE = Path(__file__).resolve().parent
BUDGET_SECONDS = 36000
SEED_BASE = 2026121200


def now():
    return datetime.now(timezone.utc).isoformat()


def terminal_quality(base, new):
    return (base["macro_f1"]-new["macro_f1"] <= .005 and
            max(a-b for a,b in zip(base["recall"],new["recall"])) <= .05 and
            new["ce"]-base["ce"] <= max(.01,.05*base["ce"]))


def summarize(pairs, arm):
    paired = [(r["A"],r[arm]) for r in pairs if "A" in r and arm in r]
    early = [(a["target"]["seconds"],b["target"]["seconds"]) for a,b in paired if a["target"] and b["target"]]
    saved = [a-b for a,b in early]
    ce = [b["history"][-1]["ce"]-a["history"][-1]["ce"] for a,b in paired]
    return {"pairs":len(paired),"target_pairs":len(early),"faster_pairs":sum(d > 0 for d in saved),
            "target_speedup":median(a/b for a,b in early) if early else None,
            "seconds_saved":median(saved) if saved else None,"median_abs_target_difference":median(abs(d) for d in saved) if saved else None,
            "ce_delta":median(ce) if ce else None,"lower_ce_pairs":sum(x < 0 for x in ce),
            "e34_passes":sum(b["e34"] for a,b in paired),"baseline_e34_passes":sum(a["e34"] for a,b in paired),
            "terminal_passes":sum(terminal_quality(a["history"][-1],b["history"][-1]) for a,b in paired),
            "e8_quality_passes":sum(terminal_quality(a["history"][7],b["history"][7]) for a,b in paired if len(a["history"]) >= 8),
            "full_speedup":median(a["seconds"]/b["seconds"] for a,b in paired) if paired else None,
            "full_seconds_delta":median(b["seconds"]-a["seconds"] for a,b in paired) if paired else None}


def verify_arm(raw, expected, plan, seed):
    require(raw["campaign"] == expected and raw["seed"] == seed and raw["timing_eligible"] and
            raw["dataset_sha256"] == DATA_SHA and raw["cache_manifest_sha256"] == sha(RELEASE/"cache_pinned.json"),
            "Arm configuration differs from the plan")
    require((raw["device_name"],raw["visible_devices"],raw["training_edge"],raw["restore_after_epoch"],
             raw["evaluation_edge"],raw["optimizer"]["betas"]) == ("Ascend910_9382",1,160,1,224,[.9,.999]),
            "Device or base settings differ")
    first = 1 if not plan["fork"] or raw["fork_parent"] else 2
    last = 1 if raw["fork_parent"] else plan["epochs"]
    require([r["epoch"] for r in raw["history"]] == list(range(first,last+1)) and
            all(r["training_edge"] == (160 if r["epoch"] == 1 else 224) for r in raw["history"]),
            "Wrong epoch count or geometry")


def analyze(attempt, plan):
    results = []
    for item in plan["allocation"]:
        seed = item["seed"]
        folder = attempt/f"seed_{seed}"
        exits = read_json(folder/"exits.json")
        successful = {r["tag"] for r in exits if r["exit_code"] == 0}
        raw = {tag:read_json(folder/tag/"receipt.json") for tag in successful}
        parent = raw.pop("parent",None)
        if parent:
            verify_arm(parent,BASE,plan,seed)
            require(sha(folder/"parent/transition.pt") == parent["transition_checkpoint_sha256"], "Parent checksum changed")
        baseline = raw.get("A",next(iter(raw.values()),None))
        choices = {}
        for arm, record in sorted(raw.items()):
            spec = plan["arms"][arm]
            verify_arm(record,spec,plan,seed)
            if parent:
                require(record["restored_digests"] == parent["saved_transition_digests"] and
                        record["loaded_checkpoint_sha256"] == parent["transition_checkpoint_sha256"], "Cold start mismatch")
            require(all(record[k] == baseline[k] for k in ("initial_head_sha256","weights_sha256","normalization","optimizer",
                        "torch","torch_npu","cpu_threads","batch_path","set_to_none") if k in baseline), "Frozen model differs")
            require(spec["head_scale"] == 1.0 or record["applied_head_sha256"] != record["initial_head_sha256"], "Head intervention absent")
            for a,b in zip(baseline["history"],record["history"]):
                require(all(a[key] == b[key] for key in ("epoch","updates","examples","order_sha256","lr","last_batch")), "Mismatched work")
                m = b["mechanisms"]
                require(bool(m["transport_factors"]) == (b["epoch"] == 2 and spec["transport"] != "none"), "Wrong transport boundary")
                require(b["epoch"] < 4 or m["residual_scale"] == 1.0, "Residual ramp did not end")
            parent_seconds = parent["elapsed_seconds"] if parent else 0
            history = ([validated_epoch(parent["history"][0],0)] if parent else []) + [
                validated_epoch(epoch,parent_seconds) for epoch in record["history"]]
            require(len(history) == plan["epochs"] and all(isfinite(r["seconds"]) and r["seconds"] > 0 for r in history) and
                    all(a["seconds"] < b["seconds"] for a,b in zip(history,history[1:])), "Invalid chronology")
            require(all(r["support"] == history[0]["support"] for r in history), "Validation supports changed")
            choices[arm] = {"history":history,"target":target(history),"legacy_target":target(history,"legacy_ce"),
                            "e34":target(history[2:4]) is not None,"seconds":record["elapsed_seconds"]+parent_seconds,
                            "branch_seconds":record["elapsed_seconds"],"shared_seconds":parent_seconds,
                            "peak_bytes":record["peak_npu_allocated_bytes"]}
        results.append({"seed":seed,"runs":choices,"exits":exits})
    contrasts = {arm:summarize([r["runs"] for r in results],arm) for arm in plan["arms"]}
    return {"name":plan["name"],"epochs":plan["epochs"],"fork":plan["fork"],"arms":plan["arms"],"seed_runs":results,
            "contrasts":contrasts,"gates":{arm:qualifies(s) for arm,s in contrasts.items() if arm != "A"},
            "math_prediction":plan["prediction"],"critique":plan["critique"],"test_split_used":False}


class Campaign:
    def __init__(self, root):
        self.root = root
        self.completed = []
        file = root/"BUDGET.json"
        if file.exists():
            budget = read_json(file)
            require(budget["release_sha256"] == sha(RELEASE/"RELEASE.sha256"), "Resume release differs")
        else:
            start = time.time()
            budget = {"start_unix":start,"start_utc":now(),"deadline_unix":start+BUDGET_SECONDS,
                      "budget_seconds":BUDGET_SECONDS,"release_sha256":sha(RELEASE/"RELEASE.sha256")}
            save(file,budget)
        self.deadline = budget["deadline_unix"]
        for name in ("RELEASE.sha256","CONTRACT.md","MATH.json"):
            if not (root/name).exists():
                (root/name).write_bytes((RELEASE/name).read_bytes())
            require(sha(root/name) == sha(RELEASE/name), f"Resume binding differs for {name}")
        import torch
        import torch_npu

        topology = subprocess.run(["npu-smi","info","-m"],text=True,capture_output=True,check=True,timeout=20).stdout
        self.cards = visible_allocation(physical_map(topology),torch.npu.device_count())
        boot = len(list(root.glob("topology_*.txt")))+1
        (root/f"topology_{boot:02}.txt").write_text(topology,encoding="utf-8")
        self.note("worker_started",cards=self.cards,boot=boot)

    def remaining(self):
        return max(0,self.deadline-time.time())

    def note(self,event,**data):
        row = {"utc":now(),"event":event,"remaining_seconds":self.remaining(),**data}
        save(self.root/"PROGRESS.json",row)
        with (self.root/"EVENTS.jsonl").open("a",encoding="utf-8") as stream:
            stream.write(json.dumps(row,allow_nan=False)+"\n")
        print(json.dumps(row,allow_nan=False),flush=True)

    def launch(self, folder, item, tag, epochs, spec, extra):
        env = os.environ.copy()
        env.update(ASCEND_RT_VISIBLE_DEVICES=str(item["die"]["logical_device"]),TASK_QUEUE_ENABLE="2",
                   OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4")
        command = [sys.executable,"-S","-B","-u",str(RELEASE/"train_long.py"),"--mode","full","--arm","bf16-deferred",
                   "--input-layout","mmap","--adamw","fused","--batch-path","resident","--training-edge","160","--restore-after","1",
                   "--dataset",env["DATASET"],"--decoded-dir",env["DECODED_DIR"],"--weights",env["WEIGHTS"],"--epochs",str(epochs),
                   "--seed",str(item["seed"]),"--out",str(folder/tag),*extra]
        for name,value in spec.items():
            command.extend(("--"+name.replace("_","-"),str(value)))
        started = now()
        before = time.monotonic()
        with (folder/f"{tag}.log").open("wb") as log:
            try:
                timeout = min(240+60*epochs,self.remaining()-45)
                rc = subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=timeout).returncode if timeout > 0 else 124
            except subprocess.TimeoutExpired:
                rc = 124
        return {"tag":tag,"exit_code":rc,"start_utc":started,"end_utc":now(),"elapsed_seconds":time.monotonic()-before}

    def seed(self, attempt, item, plan):
        folder = attempt/f"seed_{item['seed']}"
        folder.mkdir()
        exits, extra = [], []
        if plan["fork"]:
            exits.append(self.launch(folder,item,"parent",plan["epochs"],BASE,["--fork-e1"]))
            save(folder/"exits.json",exits)
            if exits[0]["exit_code"] != 0:
                return exits
            cp = folder/"parent/transition.pt"
            cp_sha = sha(cp)
            require(cp_sha == read_json(folder/"parent/receipt.json")["transition_checkpoint_sha256"], "Parent write hash mismatch")
            extra += ["--resume",str(cp),"--resume-sha",cp_sha]
        for arm in item["order"]:
            exits.append(self.launch(folder,item,arm,plan["epochs"],plan["arms"][arm],extra))
            save(folder/"exits.json",exits)
        return exits

    def wave(self,name,specs,epochs,prediction,critique):
        index = len(self.completed)+1
        folder = self.root/f"{index:02d}_{name}"
        folder.mkdir(exist_ok=True)
        path = folder/"PLAN.json"
        if path.exists():
            plan = read_json(path)
            require(plan["arms"] == dict(zip("ABCD",specs)), "Resume strategy differs")
        else:
            allocation = [{"seed":SEED_BASE+index*10+i+1,"die":card[0],"partner":card[1],"order":order}
                          for i,(card,order) in enumerate(zip(self.cards,ORDERS[len(specs)]))]
            plan = {"name":name,"epochs":epochs,"arms":dict(zip("ABCD",specs)),"allocation":allocation,
                    "fork":all(s["head_scale"] == 1.0 for s in specs),"prediction":prediction,"critique":critique,
                    "planned_utc":now()}
            save(path,plan)
        result = folder/"RESULT.json"
        if result.exists():
            block = read_json(result)
        else:
            require(all(i["die"] in [g[0] for g in self.cards] for i in plan["allocation"]),"Resume cards differ")
            attempt = folder/f"attempt_{1+len(list(folder.glob('attempt_*'))):02}"
            attempt.mkdir()
            save(attempt/"PLAN.json",plan)
            self.note("round_started",round=folder.name,epochs=plan["epochs"],arms=plan["arms"],attempt=attempt.name)
            with ThreadPoolExecutor(max_workers=4) as pool:
                workers = [pool.submit(self.seed,attempt,item,plan) for item in plan["allocation"]]
                save(attempt/"worker_exits.json",[w.result() for w in workers])
            block = analyze(attempt,plan)
            block["attempt"] = attempt.name
            save(result,block)
            self.note("round_verified",round=folder.name,contrasts=block["contrasts"],gates=block["gates"],critique=critique)
        self.completed.append(block)
        return block

    def seconds_per_epoch(self):
        rows = [e["loop_seconds"]+e["validation_seconds"] for b in self.completed[-8:]
                for seed in b["seed_runs"] for r in seed["runs"].values() for e in r["history"] if e["epoch"] > 1]
        return max(31,median(rows)*1.12) if rows else 38

    def execute(self):
        screens, repeats = {}, {}
        for name,specs,prediction,critique in families():
            if self.remaining() < 1200 and not any(self.root.glob(f"*_{name}_screen/RESULT.json")):
                break
            screens[name] = self.wave(name+"_screen",specs,8,prediction,critique)
        for name in screens:
            if self.remaining() < 1200 and not any(self.root.glob(f"*_{name}_confirm/RESULT.json")):
                break
            specs,prediction,critique = confirm(name,screens[name])
            repeats[name] = self.wave(name+"_confirm",specs,8,prediction,critique)
        candidate = compose([(screens.get(n),repeats.get(n)) for n in FAMILIES])
        if self.remaining() >= 1600 or any(self.root.glob("*_composite/RESULT.json")):
            distinct = candidate if candidate != PRIOR else {**BASE,"transport":"stage125","bn_training":"tail"}
            self.wave("composite",(BASE,BASE,candidate,distinct),8,
                      "Joint treatments may improve validation reliability when their effects address distinct failure modes.",
                      "The composite is exploratory and must survive independent longer horizons; measure duplicate-baseline variation.")
        endurance = 1
        while True:
            name = f"endurance_{endurance:02}"
            prior = list(self.root.glob(f"*_{name}/PLAN.json"))
            ranked = evidence_rank(self.completed)
            choice = ranked[0]["spec"] if ranked else candidate
            rival = next((r["spec"] for r in ranked if r["spec"] != choice), PRIOR if choice != PRIOR else candidate)
            repeat = endurance % 3 == 1 or rival == choice
            specs = (BASE,BASE,choice) if repeat else (BASE,choice,rival)
            if prior:
                saved = read_json(prior[0])
                epochs = saved["epochs"]
                specs = tuple(saved["arms"].values())
            else:
                cap = (16,24,32,48)[(endurance-1)%4]
                available = self.remaining()-180
                epochs = min(cap,int(available//(self.seconds_per_epoch()*len(specs))))
                if epochs < 8:
                    specs = (BASE,choice)
                    epochs = min(8,int(available//(self.seconds_per_epoch()*len(specs))))
                if epochs < 2:
                    break
            self.wave(name,specs,epochs,
                      "Independent longer trajectories test whether early quality and speed persist under additional optimization.",
                      "Check terminal class recall and weighted CE plus the eight-epoch anchor. Replays bound threshold timing noise.")
            endurance += 1
        output = evidence_rank(self.completed)
        save(self.root/"SELECTION.json",{"ranked":output,"completed_rounds":len(self.completed),
              "qualified_timing":next((r["spec"] for r in output if r["time_gates"] >= 2 and r["safe_cohorts"] == r["cohorts"]),None),
              "qualified_quality":next((r["spec"] for r in output if r["quality_gates"] >= 2 and r["safe_cohorts"] == r["cohorts"]),None),
              "test_split_used":False})


def main(root):
    root.mkdir(mode=0o700,exist_ok=True)
    with root.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not (root/"TERMINAL.json").exists(),"Study is already terminal")
        campaign = Campaign(root)
        try:
            campaign.execute()
        except BaseException as exc:
            save(root/"INTERRUPTION.json",{"exception":repr(exc),"utc":now(),"remaining":campaign.remaining()})
            raise
        campaign.note("campaign_completed",rounds=len(campaign.completed))
        save(root/"TERMINAL.json",{"status":"complete","utc":now(),"completed_rounds":len(campaign.completed),
                                  "budget_remaining_seconds":campaign.remaining(),"test_split_used":False})
        manifest(root)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
