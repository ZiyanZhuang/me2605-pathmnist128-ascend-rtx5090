"""Execute staged, paired real-data studies under a fixed worker-time budget."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from math import isfinite
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

from analyze_precision import read_json, require
from campaign_design import BASE, ORDERS, qualifies
from grad_norm import verify_trace
from geometry_schedule import area as geometry_area, schedule as geometry_schedule
from transition_control import verify_controls
from input_cache import DATA_SHA, sha
from run_precision_replication import manifest, physical_map, visible_allocation
from run_transition import save, target, validated_epoch

RELEASE = Path(__file__).resolve().parent
BUDGET_SECONDS = 7200
SEED_BASE = 2026122200
MONITOR = {**BASE, "grad_policy": "monitor"}
Q90 = {**BASE, "grad_policy": "q90"}
Q70 = {**BASE, "grad_policy": "q70"}
SCREEN = (BASE, MONITOR, Q90, Q70)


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
            "e24_quality_passes":sum(terminal_quality(a["history"][23],b["history"][23]) for a,b in paired if len(a["history"]) >= 24),
            "full_speedup":median(a["seconds"]/b["seconds"] for a,b in paired) if paired else None,
            "full_seconds_delta":median(b["seconds"]-a["seconds"] for a,b in paired) if paired else None}


def relative_to(seed_runs, reference, arm):
    return summarize([{"A": item["runs"][reference], "candidate": item["runs"][arm]}
                      for item in seed_runs if reference in item["runs"] and arm in item["runs"]], "candidate")


def factorial(seed_runs):
    named = {}
    for row in seed_runs:
        runs = row["runs"]
        if set(runs) != set("ABCD"):
            continue
        a, b, c, d = (runs[k] for k in "ABCD")
        seconds = [v["target"]["seconds"] for v in (a,b,c,d)] if all(v["target"] for v in (a,b,c,d)) else None
        ce = [v["history"][-1]["ce"] for v in (a,b,c,d)]
        named[row["seed"]] = {"target_seconds": (seconds[3]-seconds[1])-(seconds[2]-seconds[0]) if seconds else None,
                              "weighted_ce": (ce[3]-ce[1])-(ce[2]-ce[0])}
    return named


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
    for row in raw["history"]:
        segments=geometry_schedule(expected["geometry_policy"],row["updates"]) if row["epoch"]==2 else ()
        require(tuple(map(tuple,row["geometry_segments"]))==segments, "Geometry schedule changed within an arm")
        observed=geometry_area(segments) if segments else row["updates"]*row["training_edge"]**2
        require(observed==row["canvas_area_updates"], "Canvas area telemetry differs")
        verify_trace(row, expected["grad_policy"])
        verify_controls(row, expected)
        require(not row["train/grad_norm"] or not row["train/grad_norm"]["post_proofs"], "Diagnostic proof leaked into timed arm")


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
            verify_arm(parent,MONITOR,plan,seed)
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
                require(all(a[key] == b[key] for key in ("epoch","updates","examples","base_order_sha256","lr","last_batch")), "Mismatched work")
                if b["epoch"] == 2 and spec["data_policy"] != "original":
                    require(b["transition_partition"]["unique_members"] == 16384 and
                            b["transition_partition"]["regrouped_frequency_error"] < b["transition_partition"]["original_frequency_error"],
                            "Transition partition proof is invalid")
                elif a["transition_partition"] is None:
                    require(a["order_sha256"] == b["order_sha256"], "Unexpected order change")
                m = b["mechanisms"]
                require(bool(m["transport_factors"]) == (b["epoch"] == 2 and spec["transport"] != "none"), "Wrong transport boundary")
                require(b["epoch"] < 4 or m["residual_scale"] == 1.0, "Residual ramp did not end")
            parent_seconds = parent["elapsed_seconds"] if parent else 0
            history = ([validated_epoch(parent["history"][0],0)] if parent else []) + [
                validated_epoch(epoch,parent_seconds) for epoch in record["history"]]
            raw_rows = (parent["history"] if parent else []) + record["history"]
            for value, source in zip(history, raw_rows):
                value["grad_summary"] = None if source["train/grad_norm"] is None else source["train/grad_norm"]["summary"]
                value["has_transition_control"] = source["transition_control"] is not None
            require(len(history) == plan["epochs"] and all(isfinite(r["seconds"]) and r["seconds"] > 0 for r in history) and
                    all(a["seconds"] < b["seconds"] for a,b in zip(history,history[1:])), "Invalid chronology")
            require(all(r["support"] == history[0]["support"] for r in history), "Validation supports changed")
            choices[arm] = {"history":history,"target":target(history),"legacy_target":target(history,"legacy_ce"),
                            "e34":target(history[2:4]) is not None,"seconds":record["elapsed_seconds"]+parent_seconds,
                            "branch_seconds":record["elapsed_seconds"],"shared_seconds":parent_seconds,
                            "peak_bytes":record["peak_npu_allocated_bytes"]}
        results.append({"seed":seed,"runs":choices,"exits":exits})
    contrasts = {arm:summarize([r["runs"] for r in results],arm) for arm in plan["arms"]}
    matched = {tag: relative_to(results, "B", tag) for tag in plan["arms"] if tag in "CD"} if plan["arms"].get("B") == MONITOR else {}
    return {"name":plan["name"],"epochs":plan["epochs"],"fork":plan["fork"],"arms":plan["arms"],"seed_runs":results,
            "contrasts":contrasts,"gates":{arm:qualifies(s) for arm,s in contrasts.items() if arm != "A"},
            "matched_monitor_contrasts": matched,
            "factorial_interaction": factorial(results) if plan["name"] == "residual_factorial" else {},
            "math_prediction":plan["prediction"],"critique":plan["critique"],"test_split_used":False}


class Campaign:
    budget_seconds = BUDGET_SECONDS
    seed_base = SEED_BASE

    def __init__(self, root):
        self.root = root
        self.completed = []
        file = root/"BUDGET.json"
        if file.exists():
            budget = read_json(file)
            require(budget["release_sha256"] == sha(RELEASE/"RELEASE.sha256"), "Resume release differs")
        else:
            start = time.time()
            budget = {"start_unix":start,"start_utc":now(),"deadline_unix":start+self.budget_seconds,
                      "budget_seconds":self.budget_seconds,"release_sha256":sha(RELEASE/"RELEASE.sha256")}
            save(file,budget)
        self.deadline = budget["deadline_unix"]
        for name in ("RELEASE.sha256","CONTRACT.md","OPT_MATH.json"):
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
            exits.append(self.launch(folder,item,"parent",plan["epochs"],MONITOR,["--fork-e1"]))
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
            allocation = [{"seed":self.seed_base+index*10+i+1,"die":card[0],"partner":card[1],"order":order}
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
        first = self.wave("clip_screen", SCREEN, 8,
                          "Upper-tail control may lower squared gradient input to AdamW after the resolution switch.",
                          "Separate instrumentation overhead and downstream E8 quality from the measured norm reduction.")
        second = self.wave("clip_replication", SCREEN, 8,
                           "A practical early gain should repeat on independent same-card seeds.",
                           "Compare to both the base recipe and the instrumented reference.")
        selection = choose_clip(first, second)
        save(self.root/"CLIP_CHOICE.json", selection)
        chosen = selection["follow_up"]
        if self.remaining() >= 1500 or any(self.root.glob("*_residual_factorial/RESULT.json")):
            self.wave("residual_factorial", (MONITOR, {**MONITOR, "residual": "deep75"}, chosen,
                                            {**chosen, "residual": "deep75"}), 8,
                      "Deep residual damping may attenuate part of the transition independently of uniform clipping.",
                      "Check each signed within-seed interaction and the terminal gate before attributing complementarity.")
        index = 1
        while True:
            name = f"budget_replay_{index:02}"
            available = self.remaining() - 200
            seconds = self.seconds_per_epoch()
            cap = 16 if index == 1 else 24
            specs = (BASE, MONITOR, chosen)
            epochs = min(cap, int(available // (seconds * 3)))
            if epochs < 8:
                specs = (MONITOR, chosen)
                epochs = min(8, int(available // (seconds * 2)))
            if epochs < 2:
                break
            self.wave(name, specs, epochs,
                      "Late quality can diverge even when the brief transition intervention has already ended.",
                      "Preserve E8 and the terminal epoch. Fits below E8 are budget-closeout diagnostics.")
            index += 1
        save(self.root/"SELECTION.json", assess_campaign(self.completed, selection))


def choose_clip(first, repeat):
    reference = {"C": Q90, "D": Q70}
    candidates = {}
    for tag in reference:
        independent = [round_["matched_monitor_contrasts"][tag] for round_ in (first, repeat)]
        against_off = [round_["contrasts"][tag] for round_ in (first, repeat)]
        candidates[tag] = {"matched": independent, "against_off": against_off,
                           "timing_passes": sum(qualifies(x)["time"] and qualifies(y)["time"]
                                                 for x,y in zip(independent, against_off)),
                           "quality_passes": sum(qualifies(x)["quality"] and qualifies(y)["quality"]
                                                  for x,y in zip(independent, against_off))}
    def rank(tag):
        item = candidates[tag]
        pairs = item["matched"] + item["against_off"]
        return (item["timing_passes"] == 2, item["quality_passes"] == 2, min(x["terminal_passes"] for x in pairs),
                median(x["target_speedup"] or 0 for x in item["matched"]), tag == "C")
    chosen = max(reference, key=rank)
    return {"follow_up": reference[chosen], "chosen_tag": chosen, "candidates": candidates,
            "rule": "Prioritize replicated gates, paired terminal passes, monitor-paired median target ratio, then q90."}


def assess_campaign(rounds, selection):
    statuses = {}
    for tag, spec in (("C",Q90),("D",Q70)):
        actual = []
        for block in rounds:
            if block["epochs"] < 8:
                continue
            for arm, configuration in block["arms"].items():
                if configuration == spec:
                    actual.append({"cohort": block["name"], "arm": arm,
                                   "terminal_passes": block["contrasts"][arm]["terminal_passes"],
                                   "e8_passes": block["contrasts"][arm]["e8_quality_passes"],
                                   "monitor_terminal_passes": block["matched_monitor_contrasts"].get(arm, {}).get("terminal_passes")})
        safe = all(x["terminal_passes"] == x["e8_passes"] == 4 and x["monitor_terminal_passes"] in (None,4)
                   for x in actual)
        statuses[spec["grad_policy"]] = {**selection["candidates"][tag], "all_full_rounds_safe": safe,
            "quality_followups": actual, "promoted_timing": safe and selection["candidates"][tag]["timing_passes"] == 2,
            "promoted_quality": safe and selection["candidates"][tag]["quality_passes"] == 2}
    return {"completed_rounds": len(rounds), "policies": statuses, "test_split_used": False}


def main(root, campaign_class=Campaign):
    import fcntl

    root.mkdir(mode=0o700,exist_ok=True)
    with root.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not (root/"TERMINAL.json").exists(),"Study is already terminal")
        campaign = campaign_class(root)
        try:
            campaign.execute()
        except BaseException as exc:
            save(root/"INTERRUPTION.json",{"exception":repr(exc),"utc":now(),"remaining":campaign.remaining()})
            manifest(root)
            raise
        campaign.note("campaign_completed",rounds=len(campaign.completed))
        save(root/"TERMINAL.json",{"status":"complete","utc":now(),"completed_rounds":len(campaign.completed),
                                  "budget_remaining_seconds":campaign.remaining(),"test_split_used":False})
        manifest(root)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
