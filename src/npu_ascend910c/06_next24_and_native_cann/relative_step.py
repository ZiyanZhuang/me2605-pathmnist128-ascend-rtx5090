"""Transition measurements and bounded learning-rate control on the fused AdamW path."""

from math import ceil, isfinite
from statistics import median

from state_probe import LAYERS

POLICIES = ("off", "shadow", "adaptive", "static", "direction-probe", "direction-project", "preset-early", "preset-late")
BLOCK, END = 32, 256
SAMPLED = tuple(name for name in LAYERS if not name.startswith("fc."))
FLOOR, TARGET = .75, 1.15


def q90(samples):
    return sorted(samples)[ceil(.9*len(samples))-1]


def multiplier(nominal_over_anchor):
    return min(1., max(FLOOR, TARGET/nominal_over_anchor)) if nominal_over_anchor > 0 else 1.


class RelativeStep:
    def __init__(self, model, torch, policy, static):
        self.torch = torch
        self.policy = policy
        self.static = static
        named = dict(model.named_parameters())
        self.params = tuple((name,named[name]) for name in LAYERS) if policy != "off" else ()
        self.reset(0)

    def reset(self, epoch):
        self.epoch = epoch
        self.current = .85 if epoch == 2 and self.policy == "preset-early" else 1.
        self.anchor = None
        self.block_rows = []
        self.blocks = []
        self.last = None
        self.direction = None

    def step(self, optimizer, step):
        if self.epoch != 2 or self.policy == "off" or step > END:
            optimizer.step()
            return
        if self.policy.startswith("direction-"):
            if step == 1:
                self.project(optimizer)
            optimizer.step()
            return
        if len(optimizer.param_groups) != 1:
            raise ValueError("Relative-step controller requires a single frozen parameter group")
        group, scale = optimizer.param_groups[0], self.current
        lr, decay = group["lr"], group["weight_decay"]
        if (step-1) % BLOCK == 0:
            self.blocks.append({"first_step":step,"factor":scale,"lr":lr*scale,
                                "weight_decay":decay/scale,"nominal_lr":lr,"nominal_decay":decay})
        previous = [p.detach().clone() for _,p in self.params] if step % 8 == 0 else None
        group["lr"],group["weight_decay"] = lr*scale,decay/scale
        try:
            optimizer.step()
        finally:
            group["lr"],group["weight_decay"] = lr,decay
        if previous is not None:
            ratios = []
            for (_,p),old in zip(self.params,previous):
                delta = p.detach()-old.mul(1-lr*decay)
                ratios.append(delta.norm()/old.norm().clamp(min=1e-12))
            self.block_rows.append(self.torch.stack(ratios))
        if step % BLOCK != 0:
            return
        actual = self.torch.stack(self.block_rows).detach().cpu().tolist()
        if not all(isfinite(x) and x >= 0 for row in actual for x in row):
            raise ValueError("Nonfinite measured relative update")
        self.block_rows = []
        measured = [[r/scale for r in row] for row in actual]
        if self.anchor is None:
            self.anchor = [median(column) for column in zip(*measured)]
        valid = all(a > 0 for a in self.anchor[:len(SAMPLED)])
        tail = q90([x/a for row in measured for x,a in zip(row[:len(SAMPLED)],self.anchor) if a > 0]) if valid else 0.
        self.blocks[-1].update(actual=actual,nominal_relative=measured,ratio_q90=tail,valid_anchor=valid)
        if self.policy == "adaptive" and valid:
            self.current = multiplier(tail)
        elif self.policy == "static" and step < END:
            self.current = self.static[step//BLOCK]
        elif self.policy in ("preset-early","preset-late"):
            self.current = .85 if self.policy == "preset-late" and step == BLOCK else 1.

    def project(self, optimizer):
        torch = self.torch
        beta1,beta2 = optimizer.param_groups[0]["betas"]
        eps = optimizer.param_groups[0]["eps"]
        values = []
        with torch.no_grad():
            for name,p in self.params:
                if name not in SAMPLED:
                    continue
                state = optimizer.state[p]
                g,m,v = p.grad.detach(),state["exp_avg"],state["exp_avg_sq"]
                t = int(state["step"])+1
                a = g/((v*beta2+(1-beta2)*g.square()).div(1-beta2**t).sqrt()+eps)
                combined = beta1*m+(1-beta1)*g
                projection = (a*combined).sum()
                norms = (a.norm()*combined.norm()).clamp(min=1e-20)
                before = projection/norms
                if self.policy == "direction-project":
                    correction = (projection/beta1).clamp(max=0)/a.square().sum().clamp(min=1e-30)
                    m.sub_(correction*a)
                after_combined = beta1*m+(1-beta1)*g
                after = (a*after_combined).sum()/(a.norm()*after_combined.norm()).clamp(min=1e-20)
                values.append(torch.stack((before,after)))
        self.direction = dict(zip(SAMPLED, torch.stack(values).detach().cpu().tolist()))

    def receipt(self):
        if self.epoch != 2 or self.policy == "off":
            return None
        return {"policy":self.policy,"layers":LAYERS,"anchor":self.anchor,
                "blocks":self.blocks,"direction":self.direction}

