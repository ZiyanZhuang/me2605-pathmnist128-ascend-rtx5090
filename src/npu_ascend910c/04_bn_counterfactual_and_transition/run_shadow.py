"""Run the target-device fixed-weight diagnostic after the independent cohort."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

from analyze_precision import read_json, require
from input_cache import sha
from run_precision_replication import manifest, physical_map, visible_allocation
from run_transition import SECOND, save

HERE = Path(__file__).resolve().parent


def run_one(out, original, seed, die):
    parent = original / f"seed_{seed}/parent"
    receipt = read_json(parent / "receipt.json")
    check = parent / "transition.pt"
    require(sha(check) == receipt["transition_checkpoint_sha256"], "Parent SHA differs")
    folder = out / f"seed_{seed}"
    env = os.environ.copy()
    env.update(ASCEND_RT_VISIBLE_DEVICES=str(die["logical_device"]), TASK_QUEUE_ENABLE="2",
               OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    cmd = [sys.executable,"-S","-B","-u",str(HERE/"train_long.py"),"--mode","full","--arm","bf16-deferred",
           "--input-layout","mmap","--adamw","fused","--batch-path","resident","--training-edge","160",
           "--restore-after","1","--dataset",env["DATASET"],"--decoded-dir",env["DECODED_DIR"],"--weights",env["WEIGHTS"],
           "--epochs","4","--resume",str(check),"--resume-sha",receipt["transition_checkpoint_sha256"],"--bn-shadow",
           "--seed",str(seed),"--out",str(folder)]
    start = datetime.now(timezone.utc).isoformat()
    with (out/f"seed_{seed}.log").open("wb") as log:
        try:
            rc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=600).returncode
        except subprocess.TimeoutExpired:
            rc = 124
    return {"seed":seed,"exit_code":rc,"started_utc":start,"finished_utc":datetime.now(timezone.utc).isoformat()}


def main(out, original):
    out.mkdir(mode=0o700)
    code = 1
    try:
        import torch
        import torch_npu

        source = original / "followup"
        topology = subprocess.run(["npu-smi","info","-m"],capture_output=True,text=True,check=True).stdout
        (out/"topology.txt").write_text(topology,encoding="utf-8")
        groups = visible_allocation(physical_map(topology),torch.npu.device_count())
        allocation = [{"seed":seed,"die":pair[0],"partner":pair[1]} for seed,pair in zip(SECOND,groups)]
        save(out/"allocation.json",allocation)
        (out/"SHADOW_RELEASE.sha256").write_bytes((HERE/"SHADOW_RELEASE.sha256").read_bytes())
        for i in allocation:
            print(json.dumps(i),flush=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = [pool.submit(run_one,out,source,i["seed"],i["die"]) for i in allocation]
            exits = [r.result() for r in results]
        save(out/"worker_exits.json",exits)
        require(all(r["exit_code"] == 0 for r in exits), "A diagnostic branch failed")
        save(out/"COMPLETION.json",{"seeds":len(exits),"timing_eligible":False,"test_split_used":False})
        code = 0
    finally:
        (out/"terminal.txt").write_text(f"exit_code={code}\n",encoding="utf-8")
        manifest(out)
    return code


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve()))
