#!/usr/bin/env python3
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch.profiler import ProfilerActivity, profile, record_function


class LimitedLoader:
    def __init__(self, loader, max_batches, label):
        self.loader = loader
        self.max_batches = max_batches
        self.label = label
        self.wait_seconds = []

    def __len__(self):
        return min(len(self.loader), self.max_batches)

    def __iter__(self):
        iterator = iter(self.loader)
        for _ in range(self.max_batches):
            started = time.perf_counter()
            try:
                with record_function("loader_wait/" + self.label):
                    batch = next(iterator)
            except StopIteration:
                break
            self.wait_seconds.append(time.perf_counter() - started)
            yield batch

    def __getattr__(self, name):
        return getattr(self.loader, name)


def summarize_wait(values):
    if not values:
        return {"count": 0}
    ordered = sorted(values)
    def percentile(p):
        return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * p))]
    return {
        "count": len(values),
        "mean_ms": statistics.mean(values) * 1000,
        "p50_ms": percentile(0.50) * 1000,
        "p95_ms": percentile(0.95) * 1000,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--seed", type=int, default=9930641)
    parser.add_argument("--profile-batches", type=int, default=80)
    parser.add_argument("--trace", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--table", required=True)
    args = parser.parse_args()

    root = Path(args.root).resolve()
    sys.path.insert(0, str(root / "source"))
    import main as author_main

    reference_train = author_main.train
    author_main.evaluate = lambda *unused_args, **unused_kwargs: print("PROFILE_ONLY: test evaluation skipped")

    state = {}
    def profile_train(config, train_loader, val_loader):
        config = dict(config)
        config["epochs"] = 1
        config["seed"] = args.seed
        config["output_path"] = str(root / "bench" / "profile_checkpoints")
        limited_train = LimitedLoader(train_loader, args.profile_batches, "train")
        limited_val = LimitedLoader(val_loader, len(val_loader), "val")
        activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with profile(activities=activities, record_shapes=True, profile_memory=False) as prof:
            reference_train(config, limited_train, limited_val)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        prof.export_chrome_trace(args.trace)
        table = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=35)
        Path(args.table).write_text(table, encoding="utf-8")
        state.update({
            "profile_train_seconds": elapsed,
            "train_loader_wait": summarize_wait(limited_train.wait_seconds),
            "validation_loader_wait": summarize_wait(limited_val.wait_seconds),
            "profile_batches": len(limited_train.wait_seconds),
            "validation_batches": len(limited_val.wait_seconds),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "device": torch.cuda.get_device_name(0),
        })

    author_main.train = profile_train
    config_path = root / "configs" / "baseline_config.yaml"
    import yaml
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["seed"] = args.seed
    state["source_commit"] = "b67b7722c26cc88de622b7c0b1eb5934c7a42832"
    state["seed"] = args.seed
    state["requested_profile_batches"] = args.profile_batches
    state["torch"] = torch.__version__
    state["cuda"] = torch.version.cuda
    state["torch_threads"] = torch.get_num_threads()
    state["deterministic_algorithms"] = True
    state["cudnn_benchmark"] = False
    state["cudnn_allow_tf32"] = torch.backends.cudnn.allow_tf32
    author_main.main(config)
    Path(args.summary).write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    print("NN_PROFILE_SUMMARY=" + json.dumps(state, sort_keys=True))


if __name__ == "__main__":
    main()