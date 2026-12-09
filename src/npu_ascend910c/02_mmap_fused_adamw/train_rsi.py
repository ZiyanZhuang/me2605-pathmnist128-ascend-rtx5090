"""Paired PathMNIST-128 training and TrainBridge profiling on one Ascend die."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import time

from input_cache import MappedArchive, sha


DATA_SHA = "7188079f004943aa2114118010d9be2f7df758ad226a547616dd2c36d9cbdbac"
WEIGHTS_SHA = "80c49dee3da4822c009c5a7fe591e9223c5a2cfcf95a4067ca4dfb5a7b89c612"
TRAIN_SIZE, VAL_SIZE = 89996, 10004
TRAIN_BATCH, VAL_BATCH = 64, 256
WARMUP = 20


def check_sha(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != expected:
        raise ValueError(f"{path.name}: expected {expected}, got {actual}")
    return actual


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "short", "full"), default="smoke")
    parser.add_argument("--arm", choices=("fp32-sync", "fp32-deferred", "bf16-deferred"),
                        default="fp32-sync")
    parser.add_argument("--profile", choices=("wall", "l0", "l1"), default="wall")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--input-layout", choices=("npz", "mmap"), default="npz")
    parser.add_argument("--decoded-dir", type=Path)
    parser.add_argument("--adamw", choices=("standard", "fused"), default="standard")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New run directory")
    parser.add_argument("--seed", type=int, default=9930641)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()
    if args.mode != "smoke" and args.dataset is None:
        parser.error("--dataset is required for real-data modes")
    if args.mode != "smoke" and args.input_layout == "mmap" and args.decoded_dir is None:
        parser.error("--decoded-dir is required for mapped input")
    if args.mode != "short" and args.profile != "wall":
        parser.error("Enable profiling only for the short run")
    if not WARMUP + 20 <= args.steps <= TRAIN_SIZE // TRAIN_BATCH:
        parser.error(f"--steps must be in [{WARMUP + 20}, {TRAIN_SIZE // TRAIN_BATCH}]")
    if not 1 <= args.epochs <= 100:
        parser.error("--epochs must be in [1, 100]")
    return args


def load_split(archive, split, size, np, torch):
    images = archive[f"{split}_images"]
    labels = archive[f"{split}_labels"]
    if images.shape != (size, 128, 128, 3) or images.dtype != np.uint8:
        raise ValueError(f"Unexpected {split} images: {images.shape}, {images.dtype}")
    if labels.shape not in ((size,), (size, 1)) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"Unexpected {split} labels: {labels.shape}, {labels.dtype}")
    labels = labels.reshape(-1).astype(np.int64)
    if labels.min() != 0 or labels.max() != 8:
        raise ValueError(f"Unexpected {split} label range")
    return torch.from_numpy(images), torch.from_numpy(labels)


def profiler_for(args, backend):
    if args.profile == "wall":
        return nullcontext(None)
    settings = {"activities": [backend.ProfilerActivity.NPU]}
    if args.profile == "l1":
        settings["activities"].append(backend.ProfilerActivity.CPU)
        settings.update(
            with_stack=True, record_shapes=True, profile_memory=True,
            experimental_config=backend._ExperimentalConfig(
                profiler_level=backend.ProfilerLevel.Level1,
                aic_metrics=backend.AiCMetrics.PipeUtilization,
            ),
        )
    return backend.profile(
        **settings,
        schedule=backend.schedule(wait=1, warmup=1, active=3, repeat=1, skip_first=WARMUP),
        on_trace_ready=backend.tensorboard_trace_handler(str(args.out / "profiling"), analyse_flag=False),
    )


def main():
    args = parse_args()
    started = time.perf_counter()
    os.environ.setdefault("TASK_QUEUE_ENABLE", "2")
    os.environ.setdefault("CPU_AFFINITY_CONF", "1")
    import numpy as np
    import torch
    import torch_npu
    import timm
    from safetensors.torch import load_file
    from timm.scheduler import CosineLRScheduler

    if not torch.npu.is_available() or not 0 <= args.device < torch.npu.device_count():
        raise RuntimeError("Requested Ascend device is unavailable")
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch.npu.conv.allow_hf32 = False
    torch.npu.matmul.allow_hf32 = False
    bf16 = args.arm == "bf16-deferred"
    if bf16 and not torch.npu.is_bf16_supported():
        raise RuntimeError("BF16 is unavailable on the requested device")
    torch.manual_seed(args.seed)
    torch.npu.manual_seed(args.seed)
    weights_sha = check_sha(args.weights, WEIGHTS_SHA)
    model = timm.create_model("resnet18.a1_in1k", pretrained=False, num_classes=9)
    state = load_file(str(args.weights), device="cpu")
    for key in ("fc.weight", "fc.bias"):
        del state[key]
    missing, unexpected = model.load_state_dict(state, strict=False)
    if set(missing) != {"fc.weight", "fc.bias"} or unexpected:
        raise RuntimeError(f"Checkpoint/model mismatch: {missing=}, {unexpected=}")
    del state
    mean = torch.tensor(model.pretrained_cfg["mean"], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(model.pretrained_cfg["std"], dtype=torch.float32).view(1, 3, 1, 1)
    head = list(model.fc.parameters())
    head_sha = hashlib.sha256(b"".join(param.detach().numpy().tobytes() for param in head)).hexdigest()
    model.to(device)
    settings = dict(lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, amsgrad=False)
    if args.adamw == "fused":
        from torch_npu.optim import NpuFusedAdamW

        optimizer = NpuFusedAdamW(model.parameters(), **settings)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), foreach=False, **settings)
    set_to_none = args.adamw == "standard"
    scheduler = CosineLRScheduler(optimizer, t_initial=100, cycle_limit=1, t_in_epochs=True)
    criterion = torch.nn.CrossEntropyLoss().to(device)
    args.out.mkdir(parents=True, exist_ok=False)
    receipt = {
        "mode": args.mode, "arm": args.arm, "profile": args.profile, "seed": args.seed,
        "device_ordinal": args.device, "device_name": torch.npu.get_device_name(args.device),
        "visible_devices": torch.npu.device_count(), "arch": platform.machine(),
        "torch": torch.__version__, "torch_npu": torch_npu.__version__, "timm": timm.__version__,
        "cpu_threads": torch.get_num_threads(),
        "weights_sha256": weights_sha, "initial_head_sha256": head_sha,
        "hf32": {"convolution": torch.npu.conv.allow_hf32, "matmul": torch.npu.matmul.allow_hf32},
        "input_layout": args.input_layout,
        "optimizer": {"name": type(optimizer).__name__, "lr": 0.0001, "weight_decay": 0.01,
                      "zero_grad_set_to_none": set_to_none,
                      "betas": list(optimizer.param_groups[0]["betas"]), "eps": optimizer.param_groups[0]["eps"]},
        "normalization": {"mean": mean.flatten().tolist(), "std": std.flatten().tolist(),
                          "post_normalization_zero_padding": 48},
        "env": {name: os.environ[name] for name in ("TASK_QUEUE_ENABLE", "CPU_AFFINITY_CONF")},
    }

    def batch_from(split, ids):
        images = split[0][ids].permute(0, 3, 1, 2).contiguous().float().div_(255)
        images.sub_(mean).div_(std)
        images = torch.nn.functional.pad(images, (48, 48, 48, 48))
        return images.to(device), split[1][ids].to(device)

    def update(images, labels):
        optimizer.zero_grad(set_to_none=set_to_none)
        with torch.autocast(device_type="npu", dtype=torch.bfloat16, enabled=bf16):
            logits = model(images)
            if bf16 and logits.dtype != torch.bfloat16:
                raise RuntimeError(f"Expected BF16 logits, got {logits.dtype}")
            loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        if args.arm == "fp32-sync" and not math.isfinite(loss.item()):
            raise RuntimeError("Nonfinite loss")
        return loss.detach()

    def evaluate(split):
        model.eval()
        losses, preds = [], []
        with torch.no_grad():
            for ids in torch.arange(VAL_SIZE).split(VAL_BATCH):
                images, labels = batch_from(split, ids)
                logits = model(images)
                losses.append(criterion(logits, labels))
                preds.append(logits.argmax(1))
        mean_ce = torch.stack(losses).mean().item()
        prediction = torch.cat(preds).cpu()
        conf = torch.bincount(9 * split[1] + prediction, minlength=81).view(9, 9)
        support = conf.sum(1)
        diag = conf.diag()
        if not math.isfinite(mean_ce) or int(conf.sum()) != VAL_SIZE:
            raise RuntimeError("Invalid validation result")
        return {"validation_ce": mean_ce, "accuracy": float(diag.sum()) / VAL_SIZE,
                "macro_f1": (2 * diag / (support + conf.sum(0))).mean().item(),
                "recall": (diag / support).tolist(), "confusion": conf.tolist()}

    if args.mode == "smoke":
        model.train()
        loss_by_batch = {}
        for count in (TRAIN_BATCH, TRAIN_SIZE % TRAIN_BATCH):
            before = model.fc.weight.detach().clone()
            x = torch.rand(count, 3, 224, 224, generator=torch.Generator().manual_seed(args.seed))
            loss = update(x.to(device), (torch.arange(count) % 9).to(device)).item()
            changed = (model.fc.weight.detach() - before).abs().max().item()
            if not math.isfinite(loss) or not math.isfinite(changed) or changed <= 0:
                raise RuntimeError(f"Smoke update failed at batch {count}")
            loss_by_batch[str(count)] = {"loss": loss, "max_head_update": changed}
        receipt["synthetic_updates"] = loss_by_batch
    else:
        if args.input_layout == "mmap":
            mapped = MappedArchive(args.decoded_dir, np)
            receipt["dataset_sha256"] = mapped.receipt["dataset_sha256"]
            receipt["cache_manifest_sha256"] = sha(args.decoded_dir / "CACHE.json")
            source = nullcontext(mapped)
        else:
            receipt["dataset_sha256"] = check_sha(args.dataset, DATA_SHA)
            source = np.load(args.dataset, allow_pickle=False)
        with source as archive:
            train = load_split(archive, "train", TRAIN_SIZE, np, torch)
            val = load_split(archive, "val", VAL_SIZE, np, torch) if args.mode == "full" else None
        receipt["setup_seconds"] = time.perf_counter() - started
        history = []
        epochs = 1 if args.mode == "short" else args.epochs
        for epoch in range(1, epochs + 1):
            model.train()
            order = torch.randperm(TRAIN_SIZE, generator=torch.Generator().manual_seed(args.seed + epoch))
            if args.mode == "short":
                order = order[:args.steps * TRAIN_BATCH]
            batches = order.split(TRAIN_BATCH)
            losses = []
            torch.npu.synchronize()
            start_updates = time.perf_counter()
            start_window = start_updates
            with profiler_for(args, torch_npu.profiler) as profiler:
                for i, ids in enumerate(batches):
                    if args.mode == "short" and i == WARMUP:
                        torch.npu.synchronize()
                        start_window = time.perf_counter()
                    losses.append(update(*batch_from(train, ids)))
                    if profiler is not None:
                        profiler.step()
            torch.npu.synchronize()
            ended = time.perf_counter()
            mean_loss = torch.stack(losses).mean().item()
            if not math.isfinite(mean_loss):
                raise RuntimeError(f"Nonfinite training loss at epoch {epoch}")
            measured_steps = len(batches) - WARMUP if args.mode == "short" else len(batches)
            row = {"epoch": epoch, "train_loss": mean_loss, "lr": optimizer.param_groups[0]["lr"],
                   "updates": len(batches), "examples": len(order), "last_batch": len(batches[-1]),
                   "order_sha256": hashlib.sha256(order.numpy().tobytes()).hexdigest(),
                   "training_loop_seconds": ended - start_updates,
                   "seconds_per_measured_update": (ended - start_window) / measured_steps}
            scheduler.step(epoch=epoch)
            if val is not None:
                before_val = time.perf_counter()
                row.update(evaluate(val), validation_seconds=time.perf_counter() - before_val)
            row["elapsed_since_launch_seconds"] = time.perf_counter() - started
            history.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
        receipt["history"] = history
    receipt["elapsed_seconds"] = time.perf_counter() - started
    receipt["timing_eligible"] = args.profile == "wall" and args.mode != "smoke"
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n",
                                           encoding="utf-8")
    print(json.dumps({"status": "complete", "receipt": str(args.out / "receipt.json")}), flush=True)


if __name__ == "__main__":
    main()
