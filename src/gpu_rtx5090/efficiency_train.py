import json
import math
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import timm
import torchvision.transforms as transforms
from torch import nn
from timm.optim import AdamW
from timm.scheduler import CosineLRScheduler
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


class IndexDataset(Dataset):
    def __init__(self, length):
        self.length = int(length)

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        return int(index)


def _normalizer_and_pad(dataset):
    items = getattr(dataset.transform, "transforms", [])
    normalizer = next((item for item in items if isinstance(item, transforms.Normalize)), None)
    padder = next((item for item in items if isinstance(item, transforms.Pad)), None)
    if normalizer is None or padder is None:
        raise ValueError("Expected the pinned ToTensor -> Normalize -> Pad transform.")
    left, top, right, bottom = padder.padding
    pad = (left, right, top, bottom)
    return tuple(normalizer.mean), tuple(normalizer.std), pad


def _gpu_transform(raw_nhwc, indices, mean, std, pad):
    selected = raw_nhwc.index_select(0, indices)
    images = selected.permute(0, 3, 1, 2).contiguous().to(dtype=torch.float32)
    images.div_(255.0)
    images.sub_(mean).div_(std)
    return F.pad(images, pad, mode="constant", value=0.0)


def _cached_images(cache, indices, mean, std, pad, exact, channels_last, preserve_native=False):
    if exact:
        images = cache.index_select(0, indices)
        if not preserve_native:
            images = F.pad(images, pad, mode="constant", value=0.0)
    else:
        images = _gpu_transform(cache, indices, mean, std, pad)
    if channels_last:
        images = images.contiguous(memory_format=torch.channels_last)
    return images


def _manual_index_batches(loader, device):
    # DataLoader iterator consumes one base seed before iterating its batch sampler.
    # The pinned transform has no random augmentation, so worker seeding is unnecessary
    # once the same base-seed draw and batch sampler are preserved.
    if loader.generator is not None:
        torch.empty((), dtype=torch.int64).random_(generator=loader.generator)
    for batch in loader.batch_sampler:
        yield torch.as_tensor(batch, dtype=torch.long, device=device)


def check_cache_parity(train_loader, val_loader, device, sample_count=16, order_batches=8):
    results = {"device": torch.cuda.get_device_name(0), "pixel_checks": {}, "sample_order_checks": {}}
    for name, loader in (("train", train_loader), ("validation", val_loader)):
        dataset = loader.dataset
        raw = np.asarray(dataset.imgs)
        if raw.dtype != np.uint8 or raw.ndim != 4 or raw.shape[-1] != 3:
            raise ValueError(f"{name} images must be uint8 NHWC RGB; got {raw.dtype} {raw.shape}")
        mean, std, pad = _normalizer_and_pad(dataset)
        indices = np.linspace(0, len(dataset) - 1, num=min(sample_count, len(dataset)), dtype=np.int64)
        cpu_images, cpu_labels = zip(*(dataset[int(i)] for i in indices))
        cpu_batch = torch.stack(cpu_images)
        gpu_raw = torch.as_tensor(np.ascontiguousarray(raw[indices]), device=device)
        mean_t = torch.tensor(mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        std_t = torch.tensor(std, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        gpu_batch = _gpu_transform(gpu_raw, torch.arange(len(indices), device=device), mean_t, std_t, pad)
        reference = cpu_batch.to(device)
        delta = (gpu_batch - reference).abs()
        max_abs = float(delta.max().item())
        mean_abs = float(delta.mean().item())
        labels_cpu = torch.as_tensor(np.asarray(cpu_labels), dtype=torch.long).reshape(-1)
        labels_raw = torch.as_tensor(np.asarray(dataset.labels)[indices], dtype=torch.long).reshape(-1)
        if not torch.equal(labels_cpu, labels_raw):
            raise AssertionError(f"{name} raw labels do not match MedMNIST __getitem__ labels.")
        if not torch.allclose(gpu_batch, reference, rtol=0.0, atol=1e-6):
            raise AssertionError(f"{name} GPU transform parity failed: max_abs={max_abs}")
        results["pixel_checks"][name] = {
            "samples": int(len(indices)),
            "shape": list(gpu_batch.shape),
            "dtype": str(gpu_batch.dtype),
            "max_abs_difference": max_abs,
            "mean_abs_difference": mean_abs,
            "label_parity": True,
        }

        # Verify direct batch-sampler iteration matches a normal DataLoader iterator.
        initial_state = loader.generator.get_state() if loader.generator is not None else None
        is_shuffle = type(loader.sampler).__name__ == "RandomSampler"
        g_ref = torch.Generator()
        g_opt = torch.Generator()
        if initial_state is not None:
            g_ref.set_state(initial_state)
            g_opt.set_state(initial_state)
        ref_loader = torch.utils.data.DataLoader(
            IndexDataset(len(dataset)),
            batch_size=loader.batch_size,
            shuffle=is_shuffle,
            num_workers=0,
            generator=g_ref if initial_state is not None else None,
            drop_last=loader.drop_last,
        )
        opt_loader = torch.utils.data.DataLoader(
            IndexDataset(len(dataset)),
            batch_size=loader.batch_size,
            shuffle=is_shuffle,
            num_workers=0,
            generator=g_opt if initial_state is not None else None,
            drop_last=loader.drop_last,
        )
        ref_iter = iter(ref_loader)
        if opt_loader.generator is not None:
            torch.empty((), dtype=torch.int64).random_(generator=opt_loader.generator)
        manual_iter = iter(opt_loader.batch_sampler)
        order_equal = True
        compared = 0
        for _ in range(order_batches):
            try:
                ref_ids = next(ref_iter)
                opt_ids = torch.as_tensor(next(manual_iter), dtype=torch.long)
            except StopIteration:
                break
            compared += 1
            if not torch.equal(ref_ids, opt_ids):
                order_equal = False
                break
        if not order_equal:
            raise AssertionError(f"{name} cached sampler order differs from DataLoader order.")
        results["sample_order_checks"][name] = {
            "batches_compared": compared,
            "shuffle": bool(is_shuffle),
            "order_equal": True,
        }
    return results


def _prepare_cache(dataset, device):
    raw = np.asarray(dataset.imgs)
    labels = np.asarray(dataset.labels)
    if raw.dtype != np.uint8 or raw.ndim != 4 or raw.shape[-1] != 3:
        raise ValueError(f"Expected uint8 NHWC RGB dataset; got {raw.dtype} {raw.shape}")
    if len(raw) != len(labels):
        raise ValueError("Image and label counts differ.")
    raw_t = torch.from_numpy(np.ascontiguousarray(raw)).to(device=device)
    labels_t = torch.from_numpy(np.ascontiguousarray(labels)).to(device=device, dtype=torch.long)
    return raw_t, labels_t


def _prepare_exact_cache(dataset, device, batch_size=256, num_workers=4):
    """Cache the exact CPU-transformed 128x128 pixels, omitting only zero padding."""
    _, _, pad = _normalizer_and_pad(dataset)
    left, right, top, bottom = pad
    height, width = np.asarray(dataset.imgs).shape[1:3]
    cache = torch.empty((len(dataset), 3, height, width), dtype=torch.float32, device=device)
    labels = torch.as_tensor(np.ascontiguousarray(np.asarray(dataset.labels)), dtype=torch.long, device=device)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    offset = 0
    started = time.perf_counter()
    with torch.no_grad():
        for padded_images, _ in loader:
            cropped = padded_images[:, :, top:padded_images.shape[2] - bottom,
                                    left:padded_images.shape[3] - right].contiguous()
            count = int(cropped.shape[0])
            cache[offset:offset + count].copy_(cropped.to(device))
            offset += count
    if offset != len(dataset):
        raise RuntimeError(f"Exact cache built {offset} images for dataset length {len(dataset)}")

    sample_ids = sorted(set((0, len(dataset) // 2, len(dataset) - 1)))
    cpu_reference = torch.stack([
        dataset[i][0][:, top:top + height, left:left + width] for i in sample_ids
    ]).to(device)
    cached = cache.index_select(0, torch.as_tensor(sample_ids, device=device))
    if not torch.equal(cpu_reference, cached):
        max_abs = float((cpu_reference - cached).abs().max().item())
        raise AssertionError(f"Exact transformed-cache parity failed: max_abs={max_abs}")
    return cache, labels, {
        "images": int(offset),
        "cache_bytes": int(cache.numel() * cache.element_size()),
        "label_bytes": int(labels.numel() * labels.element_size()),
        "cpu_transform_parity": "bitwise_equal_on_first_middle_last_samples",
        "cache_build_seconds": time.perf_counter() - started,
    }


def _loss_total(losses):
    if not losses:
        return 0.0
    return float(torch.stack(losses).to(torch.float64).sum().item())


def make_optimized_train(train_module, arm, state, wall_origin, max_epochs=0,
                         validation_fp32=False):
    if arm not in {"reference_clone", "cache", "deferred", "combined", "pinned_async",
                   "exact_cache", "exact_combined", "exact_channels_last",
                   "exact_fused", "exact_bf16", "exact_compiled", "exact_native128"}:
        raise ValueError(f"Unsupported optimized arm: {arm}")
    use_cache = arm in {"cache", "combined", "exact_cache", "exact_combined",
                        "exact_channels_last", "exact_fused", "exact_bf16", "exact_compiled", "exact_native128"}
    use_exact_cache = arm in {"exact_cache", "exact_combined", "exact_channels_last",
                              "exact_fused", "exact_bf16", "exact_compiled", "exact_native128"}
    use_channels_last = arm == "exact_channels_last"
    use_fused_adamw = arm == "exact_fused"
    use_bf16 = arm == "exact_bf16"
    use_validation_bf16 = use_bf16 and not validation_fp32
    use_compiled_model = arm == "exact_compiled"
    use_native_resolution = arm == "exact_native128"
    defer_readback = arm in {"deferred", "combined", "exact_combined", "exact_channels_last",
                             "exact_fused", "exact_bf16", "exact_compiled", "exact_native128"}
    non_blocking = arm == "pinned_async"
    state["fused_adamw"] = use_fused_adamw
    state["autocast_dtype"] = "bfloat16" if use_bf16 else "float32"
    state["validation_autocast_dtype"] = "bfloat16" if use_validation_bf16 else "float32"
    state["torch_compile_mode"] = "reduce-overhead" if use_compiled_model else None
    state["input_canvas"] = 128 if use_native_resolution else 224

    def train(config, train_loader, val_loader):
        started = time.perf_counter()
        device = torch.device(config["device"])
        torch.cuda.reset_peak_memory_stats()

        model = timm.create_model(
            config["architecture"], pretrained=True, num_classes=config["num_classes"]
        )
        if config["training_procedure"] == "linearProbing":
            for param in model.parameters():
                param.requires_grad = False
            for param in model.get_classifier().parameters():
                param.requires_grad = True
        elif config["training_procedure"] != "endToEnd":
            raise ValueError("This efficiency runner supports endToEnd and linearProbing only.")
        model = (model.to(device, memory_format=torch.channels_last) if use_channels_last
                 else model.to(device))
        forward_model = (torch.compile(model, mode="reduce-overhead") if use_compiled_model
                         else model)

        optimizer = (AdamW(model.parameters(), lr=config["learning_rate"], fused=True)
                     if use_fused_adamw else
                     AdamW(model.parameters(), lr=config["learning_rate"]))
        first_group = optimizer.param_groups[0]
        state["optimizer_config"] = {
            "name": type(optimizer).__name__,
            "fused": bool(use_fused_adamw),
            "learning_rate_initial": float(first_group["lr"]),
            "weight_decay": float(first_group["weight_decay"]),
            "betas": [float(value) for value in first_group["betas"]],
            "eps": float(first_group["eps"]),
        }
        scheduler = CosineLRScheduler(
            optimizer, t_initial=config["epochs"], cycle_limit=1, t_in_epochs=True
        )
        criterion = nn.CrossEntropyLoss().to(device)
        prediction = nn.Softmax(dim=1)

        best_loss, best_epoch = math.inf, 0
        best_model = deepcopy(model)
        epochs_no_improve = 0
        n_epochs_stop = 5

        train_cache = val_cache = train_labels = val_labels = None
        train_cache_meta = val_cache_meta = None
        train_mean = train_std = val_mean = val_std = None
        train_pad = val_pad = None
        cache_started = time.perf_counter()
        if use_cache:
            if use_exact_cache:
                train_cache, train_labels, train_cache_meta = _prepare_exact_cache(train_loader.dataset, device)
                val_cache, val_labels, val_cache_meta = _prepare_exact_cache(val_loader.dataset, device)
            else:
                train_cache, train_labels = _prepare_cache(train_loader.dataset, device)
                val_cache, val_labels = _prepare_cache(val_loader.dataset, device)
            train_mean_values, train_std_values, train_pad = _normalizer_and_pad(train_loader.dataset)
            val_mean_values, val_std_values, val_pad = _normalizer_and_pad(val_loader.dataset)
            train_mean = torch.tensor(train_mean_values, dtype=torch.float32, device=device).view(1, 3, 1, 1)
            train_std = torch.tensor(train_std_values, dtype=torch.float32, device=device).view(1, 3, 1, 1)
            val_mean = torch.tensor(val_mean_values, dtype=torch.float32, device=device).view(1, 3, 1, 1)
            val_std = torch.tensor(val_std_values, dtype=torch.float32, device=device).view(1, 3, 1, 1)
            torch.cuda.synchronize(device)
        cache_seconds = time.perf_counter() - cache_started
        cache_bytes = (int(train_cache.numel() * train_cache.element_size() +
                            val_cache.numel() * val_cache.element_size()) if use_cache else 0)

        metrics_path = Path(config["_efficiency_metrics_path"])
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text("", encoding="utf-8")
        epoch_records = []
        epochs_to_run = int(config["epochs"])
        if max_epochs > 0:
            epochs_to_run = min(epochs_to_run, int(max_epochs))
        target_ce = config.get("_efficiency_target_ce")
        output = Path(config["output_path"])
        save_name = output / (
            f"{config['dataset']}_{config['img_size']}_{config['training_procedure']}_"
            f"{config['architecture']}_s{config['seed']}"
        )
        state["target_crossing"] = None

        for epoch in range(epochs_to_run):
            epoch_started = time.perf_counter()
            model.train()
            train_loss = 0.0
            train_loss_tensors = []
            if use_cache:
                train_batches = (
                    (
                        _cached_images(train_cache, idx, train_mean, train_std, train_pad,
                                       use_exact_cache, use_channels_last, use_native_resolution),
                        train_labels.index_select(0, idx),
                    )
                    for idx in _manual_index_batches(train_loader, device)
                )
            else:
                train_batches = iter(train_loader)

            for images, labels in tqdm(train_batches, total=len(train_loader), desc="Train"):
                if not use_cache:
                    images = images.to(device, non_blocking=non_blocking)
                    if use_channels_last:
                        images = images.contiguous(memory_format=torch.channels_last)
                    if config["task"] == "multi-label, binary-class":
                        labels = labels.to(device=device, dtype=torch.float32, non_blocking=non_blocking)
                    else:
                        labels = torch.squeeze(labels, 1).long().to(device, non_blocking=non_blocking)
                else:
                    if config["task"] == "multi-label, binary-class":
                        labels = labels.to(torch.float32)
                    else:
                        labels = torch.squeeze(labels, 1).long()

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    outputs = forward_model(images)
                    loss = criterion(outputs, labels)
                if defer_readback:
                    train_loss_tensors.append(loss.detach())
                else:
                    train_loss += loss.item()
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

            if defer_readback:
                train_loss = _loss_total(train_loss_tensors)
            train_loss /= len(train_loader)
            scheduler.step(epoch=epoch)

            model.eval()
            val_loss = 0.0
            val_loss_tensors = []
            y_true = torch.tensor([], device=device)
            y_pred = torch.tensor([], device=device)
            if use_cache:
                val_batches = (
                    (
                        _cached_images(val_cache, idx, val_mean, val_std, val_pad,
                                       use_exact_cache, use_channels_last, use_native_resolution),
                        val_labels.index_select(0, idx),
                    )
                    for idx in _manual_index_batches(val_loader, device)
                )
            else:
                val_batches = iter(val_loader)

            with torch.no_grad():
                for images, labels in tqdm(val_batches, total=len(val_loader), desc="Validate"):
                    if not use_cache:
                        images = images.to(device, non_blocking=non_blocking)
                        if use_channels_last:
                            images = images.contiguous(memory_format=torch.channels_last)
                    if config["task"] == "multi-label, binary-class":
                        labels = labels.to(device=device, dtype=torch.float32, non_blocking=non_blocking)
                    else:
                        labels = torch.squeeze(labels, 1).long().to(device, non_blocking=non_blocking)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_validation_bf16):
                        outputs = forward_model(images)
                        loss = criterion(outputs, labels)
                    if defer_readback:
                        val_loss_tensors.append(loss.detach())
                    else:
                        val_loss += loss.item()
                    outputs = prediction(outputs.float() if use_bf16 else outputs)
                    labels = labels.float().resize_(len(labels), 1)
                    y_true = torch.cat((y_true, deepcopy(labels)), 0)
                    y_pred = torch.cat((y_pred, deepcopy(outputs)), 0)

            if defer_readback:
                val_loss = _loss_total(val_loss_tensors)
            val_loss /= len(val_loader)
            acc = train_module.get_ACC(y_true.cpu().numpy(), y_pred.cpu().numpy(), config["task"])
            auc = train_module.get_AUC(y_true.cpu().numpy(), y_pred.cpu().numpy(), config["task"])

            print(f"Train Loss: {train_loss}")
            print(f"Val Loss: {val_loss}")
            print(f"ACC: {acc}")
            print(f"AUC: {auc}")

            if val_loss < best_loss:
                best_loss = val_loss
                best_epoch = epoch
                best_model = deepcopy(model)
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if torch.cuda.is_available():
                torch.cuda.synchronize(device)
            record = {
                "arm": arm,
                "seed": int(config["seed"]),
                "epoch": epoch,
                "train_loss": float(train_loss),
                "validation_ce": float(val_loss),
                "accuracy": float(acc),
                "auc": float(auc),
                "best_validation_ce": float(best_loss),
                "best_epoch": int(best_epoch),
                "epoch_seconds": time.perf_counter() - epoch_started,
                "wall_elapsed_seconds": time.perf_counter() - wall_origin,
                "cache_build_seconds": float(cache_seconds),
                "cache_bytes": cache_bytes,
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            }
            if target_ce is not None and state["target_crossing"] is None and val_loss <= float(target_ce):
                output.mkdir(parents=True, exist_ok=True)
                target_path = Path(str(save_name) + "_target.pth")
                target_save_started = time.perf_counter()
                torch.save(model.state_dict(), target_path)
                torch.cuda.synchronize(device)
                target_wall = time.perf_counter() - wall_origin
                target_save_seconds = time.perf_counter() - target_save_started
                record["wall_elapsed_seconds"] = target_wall
                record["target_checkpoint_save_seconds"] = target_save_seconds
                state["target_crossing"] = {
                    "epoch": int(epoch),
                    "validation_ce": float(val_loss),
                    "wall_seconds_including_checkpoint_save": target_wall,
                    "checkpoint_path": str(target_path),
                }
            epoch_records.append(record)
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
            state["epochs"] = epoch_records
            state["cache_build_seconds"] = float(cache_seconds)
            state["cache_bytes"] = cache_bytes
            if use_exact_cache:
                state["exact_cache_metadata"] = {
                    "train": train_cache_meta,
                    "validation": val_cache_meta,
                }
            state["peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated(device))
            state["best_validation_ce"] = float(best_loss)
            state["best_epoch"] = int(best_epoch)

            print(f"Current best Val Loss: {best_loss}")
            print(f"Current best Epoch: {best_epoch}")
            print(f"Epoch seconds: {record['epoch_seconds']:.6f}")
            print(f"Wall elapsed seconds: {record['wall_elapsed_seconds']:.6f}")

            if epochs_no_improve == n_epochs_stop:
                print("Early stopping!")
                break

        output.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), str(save_name) + "_final.pth")
        torch.save(best_model.state_dict(), str(save_name) + "_best.pth")
        state["train_function_seconds"] = time.perf_counter() - started
        state["cache_build_seconds"] = float(cache_seconds)
        state["peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated(device))
        return None

    return train


def run_parity_check(train_loader, val_loader, device):
    return check_cache_parity(train_loader, val_loader, device)
