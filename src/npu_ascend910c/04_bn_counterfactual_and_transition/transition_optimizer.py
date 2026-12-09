"""Apply a finite beta2 window on the installed combined-tensor AdamW path."""

from math import sqrt

from torch_npu.optim import NpuFusedAdamW

from transition_rules import second_moment


class WindowAdamW(NpuFusedAdamW):
    def set_window(self, window):
        self.moment_window = window

    def _group_step(self, group_index):
        if self.moment_window == 0:
            return super()._group_step(group_index)

        group = self.param_groups[group_index]
        if group["amsgrad"]:
            raise ValueError("Window AdamW has no AMSGrad contract")
        beta1 = group["betas"][0]
        lr = group["lr"]
        for parameter in group["params"]:
            if parameter.grad is not None:
                self.state[parameter]["step"] += 1

        for params, grads, state in zip(self.combined_params_indexed_by_group[group_index],
                                        self.combined_grads_indexed_by_group[group_index],
                                        self.combined_param_states_indexed_by_group[group_index]):
            if params is None or grads is None:
                continue
            state["step"] += 1
            step = state["step"]
            beta2, mass = second_moment(step, self.moment_window)
            m, v = state["exp_avg"], state["exp_avg_sq"]
            params.mul_(1 - lr * group["weight_decay"])
            m.mul_(beta1).add_(grads, alpha=1 - beta1)
            v.mul_(beta2).addcmul_(grads, grads, value=1 - beta2)
            denominator = (v.sqrt() / sqrt(mass)).add_(group["eps"])
            params.addcdiv_(m, denominator, value=-lr / (1 - beta1 ** step))
