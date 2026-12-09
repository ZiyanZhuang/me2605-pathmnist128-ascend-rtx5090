"""Measure true pre-clip FP32 gradient norms and apply a causal transition window."""

from math import ceil, isclose, isfinite
from statistics import median

CALIBRATION = 32
WINDOW_END = 256
QUANTILES = {"q90": .90, "q70": .70}
EPSILON = 1e-6
PROOF_STEPS = (33, 64, 128, 256)


def quantile(values, q):
    return sorted(values)[ceil(len(values) * q) - 1]


def sample_step(epoch, step, updates):
    return ((epoch == 2 and step <= WINDOW_END) or (epoch == 1 and step > updates - 32)
            or step % 64 == 0 or step == updates)


def eligible_step(epoch, step):
    return epoch == 2 and CALIBRATION < step <= WINDOW_END


def total_norm(gradients, torch):
    return torch.linalg.vector_norm(torch.stack(torch._foreach_norm(gradients, 2.0)), ord=2)


def verify_trace(row, policy):
    epoch, updates = row["epoch"], row["updates"]
    trace = row["train/grad_norm"]
    if policy == "off":
        if trace is not None:
            raise ValueError("Uninstrumented control has gradient telemetry")
        return None
    samples = trace["samples"]
    steps, norms, scales = zip(*samples)
    if list(steps) != [i for i in range(1, updates + 1) if sample_step(epoch, i, updates)]:
        raise ValueError("The observed gradient steps differ from the frozen schedule")
    if not all(isfinite(v) and v >= 0 for v in norms):
        raise ValueError("Invalid pre-clip gradient norm")
    thresholds = {key: quantile(norms[:CALIBRATION], q) for key, q in QUANTILES.items()} if epoch == 2 else {}
    if trace["calibrated_thresholds"] != thresholds:
        raise ValueError("The causal threshold differs from the pre-intervention prefix")
    eligible = [eligible_step(epoch, i) and policy in QUANTILES for i in steps]
    expected = [min(1., thresholds[policy] / (x + EPSILON)) if use else 1.0 for use, x in zip(eligible, norms)]
    if not all(0 < c <= 1.0 and isclose(c, e, rel_tol=2e-6) for c, e in zip(scales, expected)):
        raise ValueError("Recorded clipping coefficient differs from its policy")
    summary = {"sample_count": len(norms), "p50": median(norms), "p95_nearest": quantile(norms, .95), "max": max(norms),
               "eligible_steps": sum(eligible), "clipped_steps": sum(c < 1 for c in scales)}
    if summary != trace["summary"]:
        raise ValueError("Gradient summary differs")
    return summary


class GradTrace:
    def __init__(self, model, policy, verify, torch, defer_calibration=False):
        self.parameters = tuple(p for p in model.parameters() if p.requires_grad)
        self.policy, self.verify, self.torch = policy, verify, torch
        self.defer_calibration = defer_calibration

    def start(self, epoch, updates):
        self.epoch, self.updates = epoch, updates
        self.steps, self.norms, self.scales, self.proofs = [], [], [], []
        self.thresholds = {}
        self.active_proof = False

    def after_backward(self, step):
        if self.policy == "off" or not sample_step(self.epoch, step, self.updates):
            return
        torch = self.torch
        gradients = [p.grad.detach() for p in self.parameters if p.grad is not None]
        if len(gradients) != len(self.parameters) or any(g.dtype != torch.float32 for g in gradients):
            raise RuntimeError("Gradient coverage or reduction precision differs")
        norm = total_norm(gradients, torch)
        self.steps.append(step)
        self.norms.append(norm)
        if self.epoch == 2 and step == CALIBRATION and not self.defer_calibration:
            values = torch.stack(self.norms).cpu().tolist()
            if any(not isfinite(v) or v < 0 for v in values):
                raise RuntimeError("Invalid pre-clip calibration norms")
            self.thresholds = {key: quantile(values, q) for key, q in QUANTILES.items()}
            if not all(v > 0 for v in self.thresholds.values()):
                raise RuntimeError("No positive clipping threshold in the calibration prefix")
        scale = None
        if eligible_step(self.epoch, step) and self.policy in QUANTILES:
            scale = (self.thresholds[self.policy] / (norm + EPSILON)).clamp(max=1.0)
            torch._foreach_mul_(gradients, scale)
            if self.verify:
                active = not self.active_proof and scale.item() < 1.0
                if step in PROOF_STEPS or active:
                    self.proofs.append((step, norm, scale, total_norm(gradients, torch)))
                self.active_proof = self.active_proof or active
        self.scales.append(scale)

    def finish(self):
        if not self.steps:
            return None
        torch = self.torch
        values = torch.stack(self.norms).cpu().tolist()
        if self.defer_calibration and self.epoch == 2:
            self.thresholds = {key: quantile(values[:CALIBRATION], q) for key,q in QUANTILES.items()}
            if not all(v > 0 for v in self.thresholds.values()):
                raise RuntimeError("No positive clipping threshold in the calibration prefix")
        applied = [s for s in self.scales if s is not None]
        applied = iter(torch.stack(applied).cpu().tolist() if applied else [])
        scales = [1.0 if s is None else next(applied) for s in self.scales]
        if any(not isfinite(x) or x < 0 for x in values) or any(not 0 < x <= 1 for x in scales):
            raise RuntimeError("Nonfinite or invalid gradient norm telemetry")
        proofs = []
        for step, pre, scale, post in self.proofs:
            raw, coef, observed = torch.stack((pre, scale, post)).cpu().tolist()
            if not isclose(observed, raw*coef, rel_tol=3e-5, abs_tol=2e-6):
                raise RuntimeError("Device clipping is inconsistent with the recorded coefficient")
            proofs.append({"step": step, "raw": raw, "coefficient": coef, "observed_post": observed})
        exposed = sum(eligible_step(self.epoch, step) for step in self.steps) if self.policy in QUANTILES else 0
        return {"summary": {"sample_count": len(values), "p50": median(values), "p95_nearest": quantile(values, .95),
                            "max": max(values), "eligible_steps": exposed, "clipped_steps": sum(c < 1 for c in scales)},
                "calibrated_thresholds": self.thresholds,
                "samples": [[s, x, c] for s, x, c in zip(self.steps, values, scales)], "post_proofs": proofs}
