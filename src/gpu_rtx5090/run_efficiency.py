#!/usr/bin/env python3
"""Run one isolated PathMNIST-128 ResNet-18 optimization arm."""
import argparse
import contextlib
import hashlib
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="Pinned 2025 reproduction root")
    parser.add_argument("--source", required=True, help="Pinned author source directory")
    parser.add_argument("--optimizer-code", required=True, help="Experiment code directory")
    parser.add_argument("--arm", required=True, choices=["parity", "reference", "cache", "deferred", "combined", "pinned_async", "exact_cache", "exact_combined", "exact_channels_last", "exact_fused", "exact_bf16", "exact_compiled", "exact_native128"])
    parser.add_argument("--seed", type=int, default=9930641)
    parser.add_argument("--target-ce", type=float, default=None,
                        help="Optional reference validation CE; save a time-stamped checkpoint at first crossing")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-epochs", type=int, default=0, help="Optional exploratory cap; 0 retains source early stopping")
    parser.add_argument("--validation-fp32", action="store_true",
                        help="Run validation forward/loss in FP32 for an exact_bf16 training arm")
    parser.add_argument("--batch-size-override", type=int, default=None,
                        help="Exploratory training batch size; leaves the pinned default unchanged when omitted")
    parser.add_argument("--learning-rate-override", type=float, default=None,
                        help="Exploratory optimizer learning rate; leaves the pinned default unchanged when omitted")
    parser.add_argument("--cosine-horizon-epochs", type=int, default=None,
                        help="Exploratory cosine scheduler horizon and epoch cap; default is the pinned config")
    args = parser.parse_args()
    if args.validation_fp32 and args.arm != "exact_bf16":
        parser.error("--validation-fp32 is only valid with --arm exact_bf16")

    root, source, code_dir, out_dir = map(Path, (args.root, args.source, args.optimizer_code, args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    code_hashes = {
        "run_efficiency.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "efficiency_train.py": hashlib.sha256((code_dir / "efficiency_train.py").read_bytes()).hexdigest(),
    }
    os.environ.setdefault("HF_HOME", str(root / "cache" / "huggingface"))
    os.environ.setdefault("TORCH_HOME", str(root / "cache" / "torch"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    sys.path.insert(0, str(source))
    sys.path.insert(0, str(code_dir))

    import yaml
    import torch
    import main as project_main
    import train as source_train
    from efficiency_train import make_optimized_train, run_parity_check

    config = yaml.safe_load((root / "configs" / "baseline_config.yaml").read_text(encoding="utf-8"))
    config["seed"] = int(args.seed)
    config["output_path"] = str(out_dir / "checkpoints")
    config["_efficiency_metrics_path"] = str(out_dir / "epoch_metrics.jsonl")
    if args.batch_size_override is not None:
        if args.batch_size_override < 1:
            parser.error("--batch-size-override must be positive")
        config["batch_size"] = int(args.batch_size_override)
    if args.learning_rate_override is not None:
        if args.learning_rate_override <= 0:
            parser.error("--learning-rate-override must be positive")
        config["learning_rate"] = float(args.learning_rate_override)
    if args.cosine_horizon_epochs is not None:
        if args.cosine_horizon_epochs < 1:
            parser.error("--cosine-horizon-epochs must be positive")
        config["epochs"] = int(args.cosine_horizon_epochs)
    if args.target_ce is not None:
        config["_efficiency_target_ce"] = float(args.target_ce)
    state = {"arm": args.arm, "seed": int(args.seed)}
    class _EmptyTestDataset(torch.utils.data.Dataset):
        def __len__(self):
            return 0

        def __getitem__(self, index):
            raise IndexError("The test split is sealed during optimization runs.")

    dataset_class_name = project_main.INFO[config["dataset"]]["python_class"]
    source_dataset_class = getattr(project_main.medmnist, dataset_class_name)

    def sealed_dataset_factory(split, *dataset_args, **dataset_kwargs):
        if split == "test":
            state["test_split_guard"] = "blocked_before_dataset_construction"
            return _EmptyTestDataset()
        return source_dataset_class(split, *dataset_args, **dataset_kwargs)

    setattr(project_main.medmnist, dataset_class_name, sealed_dataset_factory)
    wall_origin = time.perf_counter()

    if args.arm == "parity":
        def parity_train(_config, train_loader, val_loader):
            state["parity"] = run_parity_check(train_loader, val_loader, torch.device(_config["device"]))
        project_main.train = parity_train
    elif args.arm == "reference":
        project_main.train = source_train.train
    else:
        if args.arm == "pinned_async":
            original_loader = project_main.DataLoader
            def pinned_loader(dataset, *loader_args, **loader_kwargs):
                loader_kwargs["pin_memory"] = True
                return original_loader(dataset, *loader_args, **loader_kwargs)
            project_main.DataLoader = pinned_loader
        project_main.train = make_optimized_train(
            source_train, args.arm, state, wall_origin, max_epochs=args.max_epochs,
            validation_fp32=args.validation_fp32
        )

    # Test evaluation is deliberately skipped during optimization-arm selection.
    project_main.evaluate = lambda *_args, **_kwargs: None
    log_path = out_dir / "stdout.log"
    summary_path = out_dir / "summary.json"

    timing_events = []
    class Tee:
        def __init__(self, *streams):
            self.streams = streams
        def write(self, value):
            for stream in self.streams:
                stream.write(value)
                stream.flush()
            for label, pattern in (
                ("validation_ce", r"^\s*Val Loss:\s*([0-9.eE+-]+)"),
                ("accuracy", r"^\s*ACC:\s*([0-9.eE+-]+)"),
                ("auc", r"^\s*AUC:\s*([0-9.eE+-]+)"),
                ("best_validation_ce", r"^\s*Current best Val Loss:\s*([0-9.eE+-]+)"),
                ("best_epoch", r"^\s*Current best Epoch:\s*([0-9]+)"),
            ):
                match = re.search(pattern, value)
                if match:
                    timing_events.append({"metric": label, "value": float(match.group(1)),
                                          "wall_seconds": time.perf_counter() - wall_origin})
            return len(value)
        def flush(self):
            for stream in self.streams:
                stream.flush()

    try:
        with log_path.open("w", encoding="utf-8", buffering=1) as log_handle:
            with contextlib.redirect_stdout(Tee(sys.stdout, log_handle)):
                project_main.main(config)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
        elapsed = time.perf_counter() - wall_origin
        summary = {
            "status": "completed",
            "arm": args.arm,
            "seed": int(args.seed),
            "wall_seconds_from_before_dataset_setup": elapsed,
            "state": state,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch_version": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "test_evaluation": "not run; validation only for arm selection",
            "test_split_policy": "dataset construction blocked; evaluation disabled",
            "input_transfer": ({"pin_memory": True, "non_blocking": True, "persistent_workers": False}
                               if args.arm == "pinned_async" else
                               {"pin_memory": False, "non_blocking": False, "persistent_workers": False}),
            "memory_format": ("channels_last" if args.arm == "exact_channels_last" else "contiguous"),
            "max_epochs_override": int(args.max_epochs),
            "reference_target_ce": args.target_ce,
            "command_args": sys.argv,
            "working_directory": str(Path.cwd()),
            "effective_training_config": {
                "batch_size": int(config["batch_size"]),
                "learning_rate": float(config["learning_rate"]),
                "cosine_horizon_epochs": int(config["epochs"]),
                "eval_batch_size": int(config.get("batch_size_eval", config.get("eval_batch_size", 256))),
            },
            "log_sha256": hashlib.sha256(log_path.read_bytes()).hexdigest(),
            "experiment_code_sha256": code_hashes,
        }
        summary["source_timing_events"] = timing_events
        checkpoint_dir = out_dir / "checkpoints"
        summary["checkpoint_sha256"] = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(checkpoint_dir.glob("*.pth"))
        }
        metrics_path = Path(config["_efficiency_metrics_path"])
        if metrics_path.exists():
            summary["epoch_metrics_sha256"] = hashlib.sha256(metrics_path.read_bytes()).hexdigest()
        summary["source_git_commit"] = "b67b7722c26cc88de622b7c0b1eb5934c7a42832"
        if args.arm == "reference":
            text = log_path.read_text(encoding="utf-8", errors="replace")
            vals = [float(v) for v in re.findall(r"^\s*Val Loss:\s*([0-9.eE+-]+)", text, re.MULTILINE)]
            accs = [float(v) for v in re.findall(r"^\s*ACC:\s*([0-9.eE+-]+)", text, re.MULTILINE)]
            aucs = [float(v) for v in re.findall(r"^\s*AUC:\s*([0-9.eE+-]+)", text, re.MULTILINE)]
            summary["source_epoch_records"] = [
                {"epoch": i, "validation_ce": vals[i], "accuracy": accs[i] if i < len(accs) else None,
                 "auc": aucs[i] if i < len(aucs) else None}
                for i in range(len(vals))
            ]
            summary["best_validation_ce"] = min(vals) if vals else None
            summary["epochs_completed"] = len(vals)
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print("RUN_SUMMARY", json.dumps(summary, sort_keys=True))
    except BaseException as exc:
        failure = {
            "status": "failed", "arm": args.arm, "seed": int(args.seed),
            "wall_seconds": time.perf_counter() - wall_origin,
            "error": repr(exc), "traceback": traceback.format_exc(),
        }
        summary_path.write_text(json.dumps(failure, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
