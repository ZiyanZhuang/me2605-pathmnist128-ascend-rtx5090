"""Run the four-card matched measurement stage and protect the in-worker research clock."""
from concurrent.futures import ThreadPoolExecutor
from math import isfinite
import os
from pathlib import Path
from statistics import median, quantiles
import subprocess
import sys
import time

from analyze_precision import read_json, require
from input_cache import DATA_SHA, sha
from run_campaign import Campaign, MONITOR, RELEASE, now
from run_precision_replication import manifest, physical_map, visible_allocation
from run_transition import save
from train_long import WEIGHTS_SHA

BUDGET = 24 * 3600
ANALYSIS_RESERVE = 3600
CONTINUATION = "next24_followup_v1"


def budget(root):
    import torch
    import torch_npu

    topology = subprocess.check_output(["npu-smi", "info", "-m"], text=True, timeout=20)
    cards = visible_allocation(physical_map(topology), torch.npu.device_count())
    require(sha(Path(os.environ["DATASET"])) == DATA_SHA, "The original image archive differs")
    require(sha(Path(os.environ["WEIGHTS"])) == WEIGHTS_SHA, "The frozen initializer differs")
    require(torch.__version__ == "2.7.1+cpu" and torch_npu.__version__ == "2.7.1", "Unexpected training runtime")
    (root / "topology_admission.txt").write_text(topology, encoding="utf-8")
    start = time.time()
    save(root / "BUDGET.json", {
        "start_unix": start, "deadline_unix": start + BUDGET, "start_utc": now(), "budget_seconds": BUDGET,
        "release_sha256": sha(RELEASE / "RELEASE.sha256"),
        "data_sha256": DATA_SHA, "weights_sha256": WEIGHTS_SHA, "physical_cards": cards,
        "validation_split": "frozen train/validation cache", "test_split_used": False,
    })


class InitialStudy(Campaign):
    seed_base = 2026126000
    budget_seconds = BUDGET

    def replay(self, folder, item, parent, edge, batch, profile="wall", tapped=False, steps=52, options=(), label=""):
        tag = f"{edge}_b{batch}_{'taps' if tapped else profile}{label}"
        env = os.environ.copy()
        env.update(ASCEND_RT_VISIBLE_DEVICES=str(item["die"]["logical_device"]),
                   TASK_QUEUE_ENABLE="2", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
        command = [
            sys.executable, "-S", "-B", "-u", str(RELEASE / "train_long.py"), "--mode", "short",
            "--arm", "bf16-deferred", "--input-layout", "mmap", "--adamw", "fused", "--batch-path", "resident",
            "--dataset", env["DATASET"], "--decoded-dir", env["DECODED_DIR"], "--weights", env["WEIGHTS"],
            "--seed", str(item["seed"]), "--grad-policy", "monitor", "--out", str(folder / tag),
            "--resume", str(parent), "--resume-sha", sha(parent),
            "--training-edge", "160", "--restore-after", "1", "--epochs", "8", "--profile", profile,
            "--replay-edge", str(edge), "--replay-batch", str(batch), "--steps", str(steps),
        ]
        command.extend(options)
        if tapped:
            command.append("--replay-taps")
        started = time.monotonic()
        with (folder / (tag + ".log")).open("wb") as log:
            try:
                code = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=240).returncode
            except subprocess.TimeoutExpired:
                code = 124
        result = {"tag": tag, "edge": edge, "batch": batch, "profile": profile, "tapped": tapped,
                  "exit_code": code, "seconds": time.monotonic()-started}
        save(folder / (tag + ".exit.json"), result)
        if code == 0:
            raw = read_json(folder / tag / "receipt.json")
            row, = raw["history"]
            require(raw["loaded_checkpoint_sha256"] == command[command.index("--resume-sha")+1] and
                    raw["visible_devices"] == 1 and (row["epoch"],row["training_edge"],row["last_batch"],row["updates"])
                    == (2,edge,batch,steps) and not raw["timing_eligible"], "Invalid diagnostic receipt")
            result["rows"] = row
            result["restored_digests"] = raw["restored_digests"]
            result["conv1_weight_channels_last"] = raw["conv1_weight_channels_last"]
            result["conv1_weight_stride"] = raw["conv1_weight_stride"]
        return result

    def probe_seed(self, folder, item, baseline):
        directory = folder / f"seed_{item['seed']}"
        directory.mkdir()
        parent = baseline / f"seed_{item['seed']}" / "parent" / "transition.pt"
        parent_receipt = read_json(parent.with_name("receipt.json"))
        ordered = (160,224) if item["seed"] % 2 else (224,160)
        taps = {e:self.replay(directory,item,parent,e,64,tapped=True,steps=256) for e in ordered}
        a,b = (taps[e] for e in (160,224))
        require(a["exit_code"] == b["exit_code"] == 0, "One or more held-work diagnostics failed")
        x,y = a["rows"],b["rows"]
        require(x["order_sha256"] == y["order_sha256"] and a["restored_digests"] == b["restored_digests"]
                == parent_receipt["saved_transition_digests"], "Geometry pair has different initial state or data")
        ratios = {}
        for u,v in zip(x["update_probes"],y["update_probes"]):
            require(u["ids_sha256"] == v["ids_sha256"] and u["update_in_epoch"] == v["update_in_epoch"],
                    "Different real mini-batch")
            for layer,stats in u["layers"].items():
                denominator = stats["relative_update_norm_excluding_weight_decay"]
                observed = v["layers"][layer]["relative_update_norm_excluding_weight_decay"]
                require(isfinite(denominator) and denominator > 0 and isfinite(observed), "Bad update scale")
                ratios.setdefault(layer,[]).append(observed/denominator)
        conv = [v for name,v in ratios.items() if not name.startswith("fc.")]
        first = [v[0] for v in conv]
        tail = [item for values in conv for item in values]
        summary = {"seed":item["seed"],"physical_card":item["die"]["physical_card"],
                   "matched_first_step_ratio":median(first),"matched_window_q90_ratio":quantiles(tail,n=10,method="inclusive")[8],
                   "matched_ratios_by_layer":ratios,"order_sha256":x["order_sha256"],
                   "restored_digests":a["restored_digests"]}
        save(directory/"GEOMETRY_PAIR.json",summary)
        wall = [self.replay(directory,item,parent,e,n) for e in ordered for n in (64,12)]
        l0 = [self.replay(directory,item,parent,e,64,"l0") for e in ordered]
        l1 = [self.replay(directory,item,parent,e,n,"l1") for e in ordered for n in (64,12)]
        for blocks in (wall,l0,l1):
            for value in blocks:
                value.pop("rows",None)
                value.pop("restored_digests",None)
        return {**summary,"wall":wall,"l0":l0,"l1":l1}

    def execute(self):
        first = self.wave("aa_cold_baseline",(MONITOR,MONITOR),8,
                          "Duplicate same-card E8 clocks estimate run-to-run numerical and timing variation.",
                          "The timing noise threshold also includes cases with an epoch-level confirmation shift.")
        repeat = first["contrasts"]["B"]
        require(repeat["pairs"] == 4, "All four cold-baseline pairs are required")
        folder = self.root / "geometry_and_profile"
        folder.mkdir()
        plan = read_json(self.root / "01_aa_cold_baseline" / "PLAN.json")
        baseline = self.root / "01_aa_cold_baseline" / first["attempt"]
        self.note("geometry_replay_started", allocation=plan["allocation"])
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(self.probe_seed,folder,item,baseline) for item in plan["allocation"]]
            records = [f.result() for f in futures]
        stage = {"geometry":records,"cold_repeat":repeat,"used_test_split":False,
                 "profile_errors":[{"seed":s["seed"],**p} for s in records
                                   for k in ("wall","l0","l1") for p in s[k] if p["exit_code"]]}
        save(self.root / "INITIAL_RESULT.json",stage)
        self.note("initial_measurements_complete",seeds=len(records),profile_errors=len(stage["profile_errors"]))

    def continue_study(self):
        next_path = RELEASE.parent / CONTINUATION
        self.note("awaiting_followup_release", path=str(next_path))
        admission_limit = min(self.deadline - ANALYSIS_RESERVE, time.time()+35*60)
        while time.time() < admission_limit and not (next_path / "READY.sha256").is_file():
            time.sleep(5)
        if not (next_path / "READY.sha256").is_file():
            return "initial_complete_wait_expired"
        subprocess.run(["sha256sum", "-c", "READY.sha256"], cwd=next_path, check=True, timeout=60)
        verified = sha(next_path / "READY.sha256")
        self.note("followup_release_admitted", sha256=verified)
        subprocess.run([sys.executable,"-S","-B","-u",str(next_path/"execute.py"),str(self.root),
                        str(self.deadline),str(RELEASE)], cwd=next_path, check=True,
                       timeout=max(1,self.remaining()-ANALYSIS_RESERVE))
        return "complete"


def main(root):
    import fcntl

    root.mkdir(mode=0o700)
    with root.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status = "failed"
        try:
            budget(root)
            study = InitialStudy(root)
            study.execute()
            status = study.continue_study()
        except BaseException as exc:
            save(root/"INTERRUPTION.json",{"utc":now(),"exception":repr(exc)})
            raise
        finally:
            save(root/"TERMINAL.json",{"status":status,"utc":now(),"test_split_used":False})
            manifest(root)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())

