"""Diagnostic-only statistics and portable transition checkpoint readback."""

from contextlib import contextmanager
import hashlib
import math


LAYERS = ("conv1.weight", "layer1.0.conv1.weight", "layer2.0.conv1.weight",
          "layer3.0.conv1.weight", "layer4.0.conv1.weight", "fc.weight")
CALIBRATION_BATCHES = 32
STEPS = {0, 7, 31, 127, 511}


def cpu_tree(obj, torch):
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu", copy=True).contiguous()
    if isinstance(obj, dict):
        return {key: cpu_tree(value, torch) for key, value in obj.items()}
    if isinstance(obj, (tuple, list)):
        return type(obj)(cpu_tree(value, torch) for value in obj)
    return obj


def fingerprint(obj, torch):
    digest = hashlib.sha256()

    def visit(value):
        digest.update(type(value).__name__.encode() + b"\0")
        if isinstance(value, torch.Tensor):
            cpu = value.detach().cpu().contiguous()
            digest.update(repr((str(cpu.dtype), tuple(cpu.shape))).encode() + b"\0")
            digest.update(cpu.numpy().tobytes())
        elif isinstance(value, dict):
            for key in sorted(value, key=str):
                visit(key)
                visit(value[key])
        elif isinstance(value, (tuple, list)):
            digest.update(str(len(value)).encode() + b"\0")
            for item in value:
                visit(item)
        else:
            digest.update(repr(value).encode() + b"\0")

    visit(obj)
    return digest.hexdigest()


def capture(model, optimizer, scheduler, device, torch):
    return {"model": cpu_tree(dict(model.state_dict()), torch),
            "optimizer": cpu_tree(optimizer.state_dict(), torch),
            "scheduler": scheduler.state_dict(),
            "cpu_rng": torch.get_rng_state(),
            "npu_rng": torch.npu.get_rng_state(device)}


def digests(state, torch):
    return {key: fingerprint(value, torch) for key, value in state.items()}


def restore(payload, model, optimizer, scheduler, device, torch):
    state = payload["state"]
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["cpu_rng"])
    torch.npu.set_rng_state(state["npu_rng"], device)
    result = digests(capture(model, optimizer, scheduler, device, torch), torch)
    if result != payload["digests"]:
        raise RuntimeError("Cold-loaded model, optimizer, scheduler or RNG differs from checkpoint")
    return result


@contextmanager
def calibrated_batchnorm(model, images, torch, blend=1.0, scope="all"):
    layers = [(name, layer) for name, layer in model.named_modules()
              if isinstance(layer, torch.nn.BatchNorm2d) and layer.track_running_stats]
    if scope == "stem":
        layers = [(name, layer) for name, layer in layers if name == "bn1"]
    if not layers:
        raise RuntimeError("No tracked BatchNorm2d layers")
    original = [(layer.running_mean.clone(), layer.running_var.clone(), layer.num_batches_tracked.clone(),
                 layer.momentum, layer.training) for _, layer in layers]
    changes = {}
    try:
        with torch.no_grad():
            for _, layer in layers:
                layer.reset_running_stats()
                layer.momentum = None
                layer.train()
            for batch in images:
                model(batch)
            for (name, layer), (mean, var, _, momentum, _) in zip(layers, original):
                mean_delta = (layer.running_mean - mean) / (var + layer.eps).sqrt()
                var_delta = ((layer.running_var + layer.eps) / (var + layer.eps)).log()
                changes[name] = {"standardized_mean_rms": mean_delta.square().mean().sqrt().item(),
                                 "log_variance_ratio_rms": var_delta.square().mean().sqrt().item(),
                                 "native_momentum": momentum}
                if blend < 1:
                    variance = var + layer.eps
                    fraction = (0.1 / mean_delta.abs().clamp_min(1e-12)).clamp_max(blend)
                    delta = layer.running_mean - mean
                    pooled = var.lerp(layer.running_var, fraction) + fraction * (1 - fraction) * delta.square()
                    pooled = pooled.clamp(0.8 * variance - layer.eps, 1.25 * variance - layer.eps).clamp_min(0)
                    layer.running_mean.copy_(mean + fraction * delta)
                    layer.running_var.copy_(pooled)
                    changes[name]["mean_effective_weight"] = fraction.mean().item()
                layer.eval()
        yield changes
    finally:
        with torch.no_grad():
            for (_, layer), (mean, var, count, momentum, training) in zip(layers, original):
                layer.running_mean.copy_(mean)
                layer.running_var.copy_(var)
                layer.num_batches_tracked.copy_(count)
                layer.momentum = momentum
                layer.train(training)


def update_before(parameters, optimizer):
    beta2 = optimizer.param_groups[0]["betas"][1]
    result = {}
    for name, parameter in parameters.items():
        state = optimizer.state.get(parameter, {})
        step = int(state.get("step", 0))
        second_rms = (state["exp_avg_sq"].mean().sqrt().item() /
                      math.sqrt(1 - beta2 ** step)) if step else None
        result[name] = (parameter.detach().clone(), step, second_rms,
                        parameter.grad.detach().square().mean().sqrt().item())
    return result


def update_after(parameters, before, optimizer):
    lr = optimizer.param_groups[0]["lr"]
    decay = optimizer.param_groups[0]["weight_decay"]
    result = {}
    for name, parameter in parameters.items():
        old, step, moment, gradient = before[name]
        weight_norm = max(old.norm().item(), 1e-12)
        updated = parameter.detach()
        result[name] = {"step_before": step, "gradient_rms": gradient,
                        "sqrt_bias_corrected_v_mean_before": moment,
                        "relative_update_norm": (updated - old).norm().item() / weight_norm,
                        "relative_update_norm_excluding_weight_decay":
                            (updated - old.mul(1 - lr * decay)).norm().item() / weight_norm}
    return result
