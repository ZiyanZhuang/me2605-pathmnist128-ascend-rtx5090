"""Launch one independent paired PathMNIST seed per assigned physical card."""

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import time

from analyze_precision import read_json, require, screen


def physical_map(text):
    result = {}
    for line in text.splitlines():
        columns = line.split()
        if len(columns) >= 5 and columns[4].startswith("Ascend910"):
            card, chip, logical = map(int, columns[:3])
            require(logical not in result, "Duplicate logical device in npu-smi")
            result[logical] = {"physical_card": card, "chip": chip, "logical_device": logical}
    return result


def visible_allocation(topology, runtime_count):
    runtime_mask = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    container_mask = os.environ.get("ASCEND_VISIBLE_DEVICES")
    mask = runtime_mask or container_mask
    if mask:
        values = [int(v) for v in mask.split(",")]
        require(len(set(values)) == len(values) and set(values).issubset(topology),
                "Scheduler mask does not identify an unambiguous set of logical dies")
    else:
        # Some schedulers isolate device nodes without setting an environment mask.
        values = sorted(topology)
    require(runtime_count == len(values) == 8, "The runtime has not verified exactly eight assigned dies")
    groups = []
    ordered = sorted((topology[ix] for ix in values), key=lambda x: (x["physical_card"], x["chip"]))
    for _, entries in itertools.groupby(ordered, key=lambda x: x["physical_card"]):
        group = list(entries)
        require(len(group) == 2, "A physical card does not have two assigned dies")
        groups.append(group)
    require(len(groups) == 4, "The runtime has not verified four distinct physical cards")
    return groups


def manifest(root):
    result = []
    for f in sorted(root.rglob("*")):
        if f.is_file() and f != root / "MANIFEST.sha256" and not f.name.startswith(".__dpc"):
            digest = hashlib.sha256()
            with f.open("rb") as stream:
                for data in iter(lambda: stream.read(8 << 20), b""):
                    digest.update(data)
            result.append(f"{digest.hexdigest()}  ./{f.relative_to(root).as_posix()}\n")
    (root / "MANIFEST.sha256").write_text("".join(result), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True, type=Path)
    parser.add_argument("--screen", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    release = args.release.resolve(strict=True)
    out = args.out.resolve()
    contract = read_json(release / "experiment_contract.json")
    out.mkdir(mode=0o700)
    started = time.monotonic()
    status = 1
    workers = []
    try:
        gate = screen(args.screen, contract)
        (out / "admission.json").write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
        require(gate["eligible_for_four_card_replication"], "Single-die precision gate was not met")
        topology = subprocess.run(["npu-smi", "info", "-m"], check=True, capture_output=True,
                                  text=True, encoding="utf-8", timeout=15).stdout
        (out / "topology.txt").write_text(topology, encoding="utf-8")
        import torch
        import torch_npu

        groups = visible_allocation(physical_map(topology), torch.npu.device_count())
        seeds = contract["replication"]["seeds"]
        require(len(seeds) == len(groups), "No one-to-one mapping from fixed seeds to physical cards")
        allocation = [{"seed": seed, "used": group[0], "allocated_partner": group[1],
                       "order": "forward" if i % 2 == 0 else "reverse"}
                      for i, (seed, group) in enumerate(zip(seeds, groups))]
        (out / "allocation.json").write_text(json.dumps(allocation, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"four_card_allocation": allocation}), flush=True)
        for item in allocation:
            seed = str(item["seed"])
            env = os.environ.copy()
            env.update(PAIR_DEVICE=str(item["used"]["logical_device"]), RUN_ROOT=str(out / f"seed_{seed}"))
            with (out / f"seed_{seed}.log").open("wb") as log:
                proc = subprocess.Popen(
                    ["bash", str(release / "run_precision_pair.sh"), "replicate", seed, item["order"]],
                    env=env, stdout=log, stderr=subprocess.STDOUT,
                )
            workers.append((seed, proc))
        exits = {seed: proc.wait() for seed, proc in workers}
        status = int(any(exits.values()))
        (out / "worker_exits.json").write_text(json.dumps(exits, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"worker_exits": exits, "elapsed_seconds": time.monotonic() - started}), flush=True)
    finally:
        for _, proc in workers:
            proc.wait()
        (out / "terminal.txt").write_text(f"exit_code={status}\n", encoding="utf-8")
        manifest(out)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
