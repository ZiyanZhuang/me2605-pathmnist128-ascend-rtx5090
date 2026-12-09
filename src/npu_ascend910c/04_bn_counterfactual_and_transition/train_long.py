"""Paired PathMNIST-128 training and TrainBridge profiling on one Ascend die."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import time

from input_cache import MappedArchive, sha
import state_probe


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
    parser.add_argument("--beta2", type=float, choices=(0.999, 0.99), default=0.999)
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--checkpoint-transition", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-sha")
    parser.add_argument("--batch-path", choices=("host", "u8", "resident"), default="host")
    parser.add_argument("--training-edge", type=int, choices=(160, 192, 224), default=224)
    parser.add_argument("--restore-after", type=int, default=0)
    parser.add_argument("--prefetch", action="store_true")
    parser.add_argument("--recipe", choices=("reference", "warmup3", "head-first"), default="reference")
    parser.add_argument("--verify-input", action="store_true")
    parser.add_argument("--save-model", action="store_true")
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
    if args.prefetch and args.batch_path != "host":
        parser.error("Host prefetch requires host preprocessing")
    if args.verify_input and (args.mode != "full" or args.prefetch):
        parser.error("Input verification requires full splits without prefetch")
    if args.save_model and args.mode != "full":
        parser.error("A model can only be saved after full training")
    if args.diagnostics and (args.mode != "full" or args.epochs != 2 or args.prefetch or args.input_layout != "mmap"):
        parser.error("Transition diagnostics require two full epochs on mapped data without host prefetch")
    if (args.checkpoint_transition or args.resume) and not args.diagnostics:
        parser.error("Transition checkpoints belong to the diagnostic replay")
    if bool(args.resume) != bool(args.resume_sha) or (args.resume and args.checkpoint_transition):
        parser.error("Cold replay binds a single input checkpoint and its hash")
    if not 0 <= args.restore_after < args.epochs or (args.restore_after and args.training_edge == 224):
        parser.error("Restore epoch must precede the final epoch of a reduced-edge run")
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


def prefetch_host(batches, prepare):
    ids = iter(batches)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(prepare, next(ids))
        for next_ids in ids:
            prepared = future.result()
            future = pool.submit(prepare, next_ids)
            yield prepared
        yield future.result()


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
    params = model.parameters()
    if args.recipe == "head-first":
        params = [{"params": [p for name, p in model.named_parameters() if not name.startswith("fc.")]},
                  {"params": list(model.fc.parameters())}]
    settings = dict(lr=1e-4, betas=(0.9, args.beta2), eps=1e-8, weight_decay=0.01, amsgrad=False)
    if args.adamw == "fused":
        from torch_npu.optim import NpuFusedAdamW

        optimizer = NpuFusedAdamW(params, **settings)
    else:
        optimizer = torch.optim.AdamW(params, foreach=False, **settings)
    set_to_none = args.adamw == "standard"
    warmup = {"warmup_t": 3, "warmup_lr_init": 2e-5} if args.recipe == "warmup3" else {}
    scheduler = CosineLRScheduler(optimizer, t_initial=100, cycle_limit=1, t_in_epochs=True, **warmup)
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
        "batch_path": args.batch_path, "prefetch": args.prefetch, "recipe": args.recipe,
        "diagnostics": args.diagnostics,
        "training_edge": args.training_edge, "restore_after_epoch": args.restore_after, "evaluation_edge": 224,
        "optimizer": {"name": type(optimizer).__name__, "lr": 0.0001, "weight_decay": 0.01,
                      "zero_grad_set_to_none": set_to_none,
                      "betas": list(optimizer.param_groups[0]["betas"]), "eps": optimizer.param_groups[0]["eps"]},
        "normalization": {"mean": mean.flatten().tolist(), "std": std.flatten().tolist(),
                          "post_normalization_zero_padding": 48},
        "env": {name: os.environ[name] for name in ("TASK_QUEUE_ENABLE", "CPU_AFFINITY_CONF")},
    }

    def normalize(raw, center, scale, edge):
        images = raw.permute(0, 3, 1, 2).contiguous().float().div_(255)
        images.sub_(center).div_(scale)
        border = (edge - 128) // 2
        return torch.nn.functional.pad(images, (border,) * 4)

    def host_batch(split, ids, edge=224):
        return normalize(split[0][ids], mean, std, edge), split[1][ids]

    def on_device(batch):
        return tuple(value.to(device) for value in batch)

    if args.batch_path == "host":
        def batch_from(split, ids, edge=224):
            return on_device(host_batch(split, ids, edge))
    else:
        npu_mean, npu_std = mean.to(device), std.to(device)

        def batch_from(split, ids, edge=224):
            if args.batch_path == "resident":
                index = ids.to(device)
                raw, labels = (values.index_select(0, index) for values in split)
            else:
                raw, labels = on_device((split[0][ids], split[1][ids]))
            return normalize(raw, npu_mean, npu_std, edge), labels

    if args.diagnostics:
        named_parameters = dict(model.named_parameters())
        sampled_parameters = {name: named_parameters[name] for name in state_probe.LAYERS}

    def update(images, labels, tap=None):
        optimizer.zero_grad(set_to_none=set_to_none)
        with torch.autocast(device_type="npu", dtype=torch.bfloat16, enabled=bf16):
            logits = model(images)
            if bf16 and logits.dtype != torch.bfloat16:
                raise RuntimeError(f"Expected BF16 logits, got {logits.dtype}")
            loss = criterion(logits, labels)
        loss.backward()
        if tap is not None:
            before = state_probe.update_before(sampled_parameters, optimizer)
        optimizer.step()
        if tap is not None:
            tap["layers"] = state_probe.update_after(sampled_parameters, before, optimizer)
        if args.arm == "fp32-sync" and not math.isfinite(loss.item()):
            raise RuntimeError("Nonfinite loss")
        return loss.detach()

    def evaluate(split):
        model.eval()
        losses, batch_sizes, preds = [], [], []
        with torch.no_grad():
            for ids in torch.arange(VAL_SIZE).split(VAL_BATCH):
                images, labels = batch_from(split, ids)
                logits = model(images)
                losses.append(criterion(logits, labels))
                batch_sizes.append(labels.numel())
                preds.append(logits.argmax(1))
        loss_tensor = torch.stack(losses)
        legacy_ce = loss_tensor.mean().item()
        batch_means = loss_tensor.cpu().tolist()
        sample_count = sum(batch_sizes)
        mean_ce = math.fsum(ce * size for ce, size in zip(batch_means, batch_sizes)) / sample_count
        prediction = torch.cat(preds).cpu()
        conf = torch.bincount(9 * split[1].cpu() + prediction, minlength=81).view(9, 9)
        support = conf.sum(1)
        diag = conf.diag()
        if (not math.isfinite(mean_ce) or not math.isfinite(legacy_ce) or
                sample_count != VAL_SIZE or int(conf.sum()) != VAL_SIZE):
            raise RuntimeError("Invalid validation result")
        return {"validation_ce": mean_ce, "accuracy": float(diag.sum()) / VAL_SIZE,
                "validation_ce_legacy_batch_mean": legacy_ce,
                "validation_ce_batch_means": batch_means, "validation_ce_batch_sizes": batch_sizes,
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
        if args.batch_path == "resident":
            host_train, host_val = train, val
            train = on_device(train)
            val = on_device(val) if val is not None else None
            if not args.verify_input:
                del host_train, host_val
        torch.npu.synchronize()
        if args.verify_input:
            difference = {}
            source_splits = (host_train, host_val) if args.batch_path == "resident" else (train, val)
            for name, original, staged, size, count in (
                ("train", source_splits[0], train, TRAIN_SIZE, TRAIN_BATCH),
                ("validation", source_splits[1], val, VAL_SIZE, VAL_BATCH),
            ):
                indices = torch.randperm(size, generator=torch.Generator().manual_seed(args.seed))
                for batch in (indices[:count], indices[-(size % count):]):
                    ref, ref_y = host_batch(original, batch)
                    got, got_y = batch_from(staged, batch)
                    torch.testing.assert_close(got_y.cpu(), ref_y, rtol=0, atol=0)
                    got = got.cpu()
                    torch.testing.assert_close(got, ref, rtol=0, atol=2e-6)
                    difference[f"{name}_{len(batch)}"] = (got - ref).abs().max().item()
                    if name == "train" and args.training_edge != 224:
                        margin = (224 - args.training_edge) // 2
                        reduced, reduced_y = batch_from(staged, batch, args.training_edge)
                        torch.testing.assert_close(reduced_y.cpu(), ref_y, rtol=0, atol=0)
                        expected = got[:, :, margin:-margin, margin:-margin]
                        torch.testing.assert_close(reduced.cpu(), expected, rtol=0, atol=0)
                        difference[f"train_center_{len(batch)}"] = 0.0
            receipt["input_verification_max_abs"] = difference
        receipt["setup_seconds"] = time.perf_counter() - started
        first_epoch = 1
        if args.diagnostics:
            context = {key: receipt[key] for key in (
                "seed", "mode", "weights_sha256", "dataset_sha256", "cache_manifest_sha256",
                "initial_head_sha256", "training_edge", "restore_after_epoch",
                "optimizer", "normalization", "batch_path", "recipe", "arm")}
            diagnostics = []
            receipt["transition_diagnostics"] = diagnostics
            calibration_ids = torch.randperm(
                TRAIN_SIZE, generator=torch.Generator().manual_seed(args.seed + 90000)
            )[:state_probe.CALIBRATION_BATCHES * TRAIN_BATCH]
            receipt["calibration_samples"] = len(calibration_ids)
            receipt["calibration_ids_sha256"] = hashlib.sha256(calibration_ids.numpy().tobytes()).hexdigest()
            if args.resume:
                check_sha(args.resume, args.resume_sha)
                payload = torch.load(args.resume, map_location="cpu", weights_only=True)
                if payload["epoch"] != 1 or payload["context"] != context:
                    raise RuntimeError("Transition checkpoint belongs to a different training configuration")
                receipt["restored_digests"] = state_probe.restore(payload, model, optimizer, scheduler, device, torch)
                receipt["loaded_checkpoint_sha256"] = args.resume_sha
                first_epoch = 2
                del payload
        history = []
        epochs = 1 if args.mode == "short" else args.epochs
        for epoch in range(first_epoch, epochs + 1):
            model.train()
            edge = 224 if args.restore_after and epoch > args.restore_after else args.training_edge
            scheduler.step(epoch - 1)
            if args.recipe == "head-first" and epoch <= 2:
                multipliers = (0.5, 2.0) if epoch == 1 else (0.75, 1.5)
                for group, factor in zip(optimizer.param_groups, multipliers):
                    group["lr"] *= factor
            order = torch.randperm(TRAIN_SIZE, generator=torch.Generator().manual_seed(args.seed + epoch))
            if args.mode == "short":
                order = order[:args.steps * TRAIN_BATCH]
            batches = order.split(TRAIN_BATCH)
            losses = []
            taps = []
            torch.npu.synchronize()
            start_updates = time.perf_counter()
            start_window = start_updates
            with profiler_for(args, torch_npu.profiler) as profiler:
                prepared = prefetch_host(batches, lambda ids: host_batch(train, ids, edge)) if args.prefetch else batches
                for i, batch in enumerate(prepared):
                    if args.mode == "short" and i == WARMUP:
                        torch.npu.synchronize()
                        start_window = time.perf_counter()
                    inputs = on_device(batch) if args.prefetch else batch_from(train, batch, edge)
                    tap = None
                    if args.diagnostics and (i in state_probe.STEPS or i >= len(batches) - 2):
                        tap = {"update_in_epoch": i + 1, "batch_size": int(inputs[1].numel()),
                               "ids_sha256": hashlib.sha256(batch.numpy().tobytes()).hexdigest()}
                        taps.append(tap)
                    loss = update(*inputs, tap=tap)
                    losses.append(loss)
                    if tap is not None:
                        tap["loss"] = loss.item()
                    if profiler is not None:
                        profiler.step()
            torch.npu.synchronize()
            ended = time.perf_counter()
            mean_loss = torch.stack(losses).mean().item()
            if not math.isfinite(mean_loss):
                raise RuntimeError(f"Nonfinite training loss at epoch {epoch}")
            measured_steps = len(batches) - WARMUP if args.mode == "short" else len(batches)
            row = {"epoch": epoch, "train_loss": mean_loss, "lr": optimizer.param_groups[0]["lr"],
                   "training_edge": edge,
                   "group_lrs": [g["lr"] for g in optimizer.param_groups],
                   "updates": len(batches), "examples": len(order), "last_batch": len(batches[-1]),
                   "order_sha256": hashlib.sha256(order.numpy().tobytes()).hexdigest(),
                   "training_loop_seconds": ended - start_updates,
                   "seconds_per_measured_update": (ended - start_window) / measured_steps}
            if val is not None:
                before_val = time.perf_counter()
                row.update(evaluate(val), validation_seconds=time.perf_counter() - before_val)
            row["elapsed_since_launch_seconds"] = time.perf_counter() - started
            history.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
            if args.diagnostics:
                before_probe = state_probe.fingerprint(dict(model.state_dict()), torch)
                calibration = (batch_from(train, ids, 224)[0] for ids in calibration_ids.split(TRAIN_BATCH))
                with state_probe.calibrated_batchnorm(model, calibration, torch) as changes:
                    calibrated = evaluate(val)
                if before_probe != state_probe.fingerprint(dict(model.state_dict()), torch):
                    raise RuntimeError("BN diagnostics changed persistent model state")
                diagnostics.append({"epoch": epoch, "training_edge": edge, "update_probes": taps,
                                    "native_model_sha256": before_probe, "bn_layer_changes": changes,
                                    "validation_with_calibrated_bn": calibrated})
                if epoch == 1 and args.checkpoint_transition:
                    tensors = state_probe.capture(model, optimizer, scheduler, device, torch)
                    hashed = state_probe.digests(tensors, torch)
                    destination = args.out / "transition.pt"
                    pending = destination.with_suffix(".pt.pending")
                    torch.save({"epoch": epoch, "context": context, "state": tensors, "digests": hashed}, pending)
                    pending.rename(destination)
                    receipt["saved_transition_digests"] = hashed
                    receipt["transition_checkpoint_sha256"] = sha(destination)
                    receipt["transition_checkpoint"] = {"sha256": sha(destination), "digests": hashed,
                                                        "epoch": epoch, "path": destination.name}
                    del tensors
        receipt["history"] = history
    receipt["peak_npu_allocated_bytes"] = torch.npu.max_memory_allocated(device)
    receipt["peak_npu_reserved_bytes"] = torch.npu.max_memory_reserved(device)
    if args.save_model:
        before_save = time.perf_counter()
        temporary = args.out / "model.pt.pending"
        torch.save({name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}, temporary)
        temporary.rename(args.out / "model.pt")
        receipt["model_sha256"] = sha(args.out / "model.pt")
        receipt["model_save_seconds"] = time.perf_counter() - before_save
    receipt["elapsed_seconds"] = time.perf_counter() - started
    receipt["timing_eligible"] = (args.profile == "wall" and args.mode != "smoke" and not args.verify_input
                                  and not args.diagnostics)
    pending = args.out / "receipt.json.pending"
    pending.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.rename(args.out / "receipt.json")
    print(json.dumps({"status": "complete", "receipt": str(args.out / "receipt.json")}), flush=True)


if __name__ == "__main__":
    main()
