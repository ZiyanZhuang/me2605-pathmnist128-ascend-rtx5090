"""Controlled learning-rate, first-moment and timing interventions at E2."""

from math import isclose, isfinite, sqrt

from grad_norm import total_norm

BLOCK = 32
WINDOW = 256
FEEDBACK = ("shadow", "rms32", "rms64")
LR_POLICIES = ("none", "ramp55", "hold80", *FEEDBACK)
MOMENT_POLICIES = ("native", "half", "project")


def multiplier(policy, step, levels):
    if step > WINDOW or policy in ("none", "shadow"):
        return 1.
    if policy == "ramp55":
        return .55 + .45 * ((step - 1) // BLOCK) / (WINDOW // BLOCK - 1)
    if policy == "hold80":
        return .8 if step <= 128 else 1.
    if not levels:
        return 1.
    anchor = levels[0]
    current = levels[-1]
    if policy == "rms64" and len(levels) >= 2:
        current = sqrt((current**2 + levels[-2]**2) / 2)
    return max(.65, min(1., sqrt(anchor / max(current, 1e-12))))


def verify_controls(row, spec):
    amount = row["transition_control"]
    policy, moment = spec["lr_policy"], spec["first_moment"]
    if row["epoch"] != 2 or policy == "none" and moment == "native":
        if amount is not None:
            raise ValueError("Unexpected transition intervention")
        return
    levels, schedule = amount["block_rms"], amount["learning_rate"]
    if policy in FEEDBACK:
        expected_levels = amount["source_preclip_norms"]
        if len(levels) != 7 or len(expected_levels) != 224:
            raise ValueError("Causal controller read count differs")
        for start, value in enumerate(levels):
            window = expected_levels[start*BLOCK:(start+1)*BLOCK]
            expected = sqrt(sum(x*x for x in window)/len(window))
            if not isclose(value, expected, rel_tol=3e-6):
                raise ValueError("Recorded block RMS differs from actual past gradients")
        if [x[1] for x in row["train/grad_norm"]["samples"][:224]] != expected_levels:
            raise ValueError("Controller source is not the logged pre-clip gradient")
    elif levels or amount["source_preclip_norms"]:
        raise ValueError("Unexpected host readback")
    expected_steps = list(range(1,257,32)) + [257] if policy != "none" else []
    if [i[0] for i in schedule] != expected_steps:
        raise ValueError("Learning-rate block boundaries differ")
    for step, factor, value in schedule:
        estimate = multiplier(policy, step, levels[:(step-1)//BLOCK])
        if not (isclose(factor, estimate, abs_tol=1e-12) and
                isclose(value, amount["nominal_lr"] * factor, rel_tol=1e-12)):
            raise ValueError("Learning rate differs from sealed schedule")
    meter = amount["moment"]
    if moment == "native":
        if meter is not None:
            raise ValueError("Native first moment was modified")
    elif not meter or meter["policy"] != moment or meter["parameters"] != 62 or meter["step"] != 1:
        raise ValueError("First-moment intervention missing")
    elif moment == "half":
        if not isclose(meter["post_l2"], .5 * meter["pre_l2"], rel_tol=3e-6):
            raise ValueError("First-moment scaling proof differs")
    elif meter["max_relative_opposing_dot_after"] > 1e-5 or not 0 <= meter["negative_tensors"] <= 62:
        raise ValueError("First-moment projection proof differs")


class TransitionControl:
    def __init__(self, model, lr_policy, first_moment, torch):
        self.parameters = tuple(p for p in model.parameters() if p.requires_grad)
        self.lr_policy, self.moment_policy, self.torch = lr_policy, first_moment, torch
        self.active = False

    def begin_epoch(self, epoch, optimizer):
        self.active = epoch == 2 and (self.lr_policy != "none" or self.moment_policy != "native")
        self.nominal = [g["lr"] for g in optimizer.param_groups]
        self.levels, self.source, self.events = [], [], []
        self.moment = None

    def before_step(self, step, optimizer):
        if not self.active:
            return
        if self.lr_policy != "none" and step <= WINDOW + 1 and (step-1) % BLOCK == 0:
            factor = multiplier(self.lr_policy, step, self.levels)
            for g, lr in zip(optimizer.param_groups, self.nominal):
                g["lr"] = lr * factor
            self.events.append([step, factor, self.nominal[0]*factor])
        if step == 1 and self.moment_policy != "native":
            self.moment = self.adjust_moment(optimizer)

    def after_step(self, step, gradient_trace):
        if not self.active or self.lr_policy not in FEEDBACK or step % BLOCK != 0 or step > WINDOW-BLOCK:
            return
        torch = self.torch
        values = torch.stack(gradient_trace.norms[-BLOCK:]).cpu().tolist()
        if len(values) != BLOCK or any(not isfinite(x) or x < 0 for x in values):
            raise RuntimeError("Invalid causal block RMS inputs")
        self.source.extend(values)
        self.levels.append(sqrt(sum(x*x for x in values)/BLOCK))

    def adjust_moment(self, optimizer):
        torch = self.torch
        moments = [optimizer.state[p]["exp_avg"] for p in self.parameters]
        result = {"policy": self.moment_policy, "parameters": len(moments), "step": 1}
        if self.moment_policy == "half":
            pre = total_norm(moments, torch)
            torch._foreach_mul_(moments, .5)
            post = total_norm(moments, torch)
            result["pre_l2"], result["post_l2"] = torch.stack((pre, post)).cpu().tolist()
            return result
        checks = []
        for p, moment in zip(self.parameters, moments):
            gradient = p.grad.detach()
            dot = (moment * gradient).sum()
            squared = gradient.square().sum()
            normalizer = ((moment.square().sum() * squared).sqrt()).clamp(min=1e-20)
            scale = (dot / squared.clamp(min=1e-20)).clamp(max=0)
            moment.sub_(gradient * scale)
            after = (moment * gradient).sum()
            checks.append(torch.stack((dot / normalizer, after / normalizer)))
        rows = torch.stack(checks).cpu().tolist()
        result["negative_tensors"] = sum(x < 0 for x,_ in rows)
        result["most_opposing_dot_before"] = min(x for x,_ in rows)
        result["max_relative_opposing_dot_after"] = max(max(0.,-y) for _,y in rows)
        if not all(isfinite(u) and isfinite(v) for u,v in rows):
            raise RuntimeError("Invalid first-moment projection statistics")
        return result

    def receipt(self):
        if not self.active:
            return None
        return {"nominal_lr": self.nominal[0], "learning_rate": self.events, "moment": self.moment,
                "block_rms":self.levels, "source_preclip_norms":self.source}


def component_events(torch):
    return [torch.npu.Event(enable_timing=True) for _ in range(5)]


def read_components(events):
    names = ("input", "forward_loss", "backward", "optimizer")
    return [{**{k:a.elapsed_time(b) for k,a,b in zip(names, group, group[1:])},
             "whole":group[0].elapsed_time(group[-1])} for group in events]
