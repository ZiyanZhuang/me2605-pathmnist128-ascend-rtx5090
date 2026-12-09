"""Execute the frozen four-card RSI study, with independent seeds and serial arms."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from analyze_precision import read_json, require
from input_cache import sha
from run_precision_replication import manifest, physical_map, visible_allocation


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_seed(release, out, contract, item):
    seed = item["seed"]
    folder = out / f"seed_{seed}"
    folder.mkdir()
    env = os.environ.copy()
    env.update(ASCEND_RT_VISIBLE_DEVICES=str(item["used"]["logical_device"]),
               OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    exits = []
    for arm in item["order"]:
        definition = contract["arms"][arm]
        cmd = [sys.executable, "-S", "-B", "-u", str(release / "train_rsi.py"),
               "--mode", "full", "--arm", contract["precision"],
               "--input-layout", definition["layout"], "--adamw", definition["adamw"],
               "--dataset", env["DATASET"], "--decoded-dir", env["DECODED_DIR"],
               "--weights", env["WEIGHTS"], "--epochs", str(contract["quality_epochs"]),
               "--seed", str(seed), "--out", str(folder / arm)]
        started = datetime.now(timezone.utc).isoformat()
        before = time.monotonic()
        print(f"seed={seed} arm={arm} starting", flush=True)
        with (folder / f"{arm}.log").open("wb") as log:
            try:
                code = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                      timeout=1200).returncode
            except subprocess.TimeoutExpired:
                code = 124
        exits.append({"arm": arm, "exit_code": code, "utc_start": started,
                      "process_wall_seconds": time.monotonic() - before})
        save(folder / "exits.json", exits)
        print(f"seed={seed} arm={arm} exit={code}", flush=True)
    return int(any(row["exit_code"] for row in exits))


def main(out):
    release = Path(__file__).resolve().parent
    contract = read_json(release / "rsi_contract.json")
    out.mkdir(mode=0o700)
    status = 1
    try:
        for path in ("rsi_contract.json", "RELEASE.sha256", "PREFLIGHT.sha256"):
            shutil.copyfile(release / path, out / path)
        cache = Path(os.environ["DECODED_DIR"]) / "CACHE.json"
        shutil.copyfile(cache, out / "CACHE.json")
        require(sha(cache) == sha(release / "cache_pinned.json"), "Frozen cache manifest mismatch")
        topology = subprocess.run(["npu-smi", "info", "-m"], check=True, capture_output=True,
                                  text=True, encoding="utf-8", timeout=15).stdout
        (out / "topology.txt").write_text(topology, encoding="utf-8")
        import torch
        import torch_npu

        groups = visible_allocation(physical_map(topology), torch.npu.device_count())
        require(len(groups) == len(contract["seed_orders"]), "Allocation and seeds do not match")
        allocation = [{"seed": int(seed), "order": order, "used": group[0],
                       "allocated_partner": group[1]} for (seed, order), group in
                      zip(contract["seed_orders"].items(), groups)]
        save(out / "allocation.json", allocation)
        print(json.dumps({"four_card_allocation": allocation}), flush=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            workers = {item["seed"]: pool.submit(run_seed, release, out, contract, item)
                       for item in allocation}
            exits = {seed: job.result() for seed, job in workers.items()}
        save(out / "worker_exits.json", exits)
        print(json.dumps({"worker_exits": exits}), flush=True)
        status = int(any(exits.values()))
    finally:
        (out / "terminal.txt").write_text(f"exit_code={status}\n", encoding="utf-8")
        manifest(out)
    return status


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]).resolve()))
