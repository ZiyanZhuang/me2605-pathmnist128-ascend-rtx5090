"""Prespecified, isolated interventions for the geometry transition."""

from math import expm1, log1p


GEOMETRY_RATIOS = {"stem": 7.86945144, "layer1": 8.59146898, "layer2": 5.87630027,
                    "layer3": 4.72545702, "layer4": 6.72323420, "fc": 4.42671259}


def tail_momentum(native, count, full=64):
    return -expm1(log1p(-native) * count / full)


def residual_scale(policy, epoch):
    if policy == "none" or epoch not in (2, 3):
        return 1.0
    first = {"deep75": .75, "deep90": .90, "all90": .90}[policy]
    return first if epoch == 2 else (1 + first) / 2


def transport_factor(policy, name):
    if policy == "iso125":
        return 1.25
    group = name.split(".", 1)[0]
    group = "stem" if group == "conv1" else group
    exponent = .125 if policy == "stage125" else .25
    return GEOMETRY_RATIOS[group] ** exponent


class Interventions:
    def __init__(self, model, args, torch):
        self.model, self.args, self.torch = model, args, torch
        self.norms = [(module, module.momentum) for module in model.modules()
                      if isinstance(module, torch.nn.BatchNorm2d)] if args.bn_training != "native" else []
        self.alpha = 1.0
        self.hooks = []
        if args.residual != "none":
            container = model if args.residual == "all90" else model.layer4
            self.hooks = [block.bn2.register_forward_hook(self.scale_residual) for block in container.modules()
                          if block.__class__.__name__ == "BasicBlock"]
            expected = 8 if args.residual == "all90" else 2
            if len(self.hooks) != expected:
                raise ValueError(f"Wrong residual topology: {len(self.hooks)} blocks")

    def scale_residual(self, module, inputs, output):
        if self.alpha != 1.0:
            return output.mul(self.alpha)

    def begin_epoch(self, epoch, optimizer):
        self.alpha = residual_scale(self.args.residual, epoch)
        slow = self.args.bn_training in {"slow", "tail_slow"}
        self.momentum = .05 if epoch >= 2 and slow else .1
        self.tail = epoch >= 2 and self.args.bn_training in {"tail", "tail_slow"}
        for bn, _ in self.norms:
            bn.momentum = self.momentum
        factors = {}
        if epoch == 2 and self.args.transport != "none":
            with self.torch.no_grad():
                for name, param in self.model.named_parameters():
                    if param.ndim >= 2:
                        factor = transport_factor(self.args.transport, name)
                        optimizer.state[param]["exp_avg_sq"].mul_(factor)
                        factors[name] = factor
            if not factors:
                raise ValueError("Moment transport found no eligible tensor")
        return {"residual_scale": self.alpha, "residual_blocks": len(self.hooks),
                "bn_full_momentum": self.momentum, "bn_tail_momentum": tail_momentum(self.momentum,12) if self.tail else self.momentum,
                "transport_factors": factors}

    def before_tail(self):
        if self.tail:
            for bn, _ in self.norms:
                bn.momentum = tail_momentum(self.momentum, 12)
