"""Validate product correction and compare a target-NPU update with a scalar calculation."""

import json
from math import isclose, prod, sqrt
from pathlib import Path
import sys

from transition_rules import BASE_BETA, SHORT_BETA, SWITCH_STEP, second_moment


def scalar_check():
    summaries = []
    for window in (0, 32, 128, 512):
        mass = 0.0
        binned = []
        for step in range(1, 8 * SWITCH_STEP + 1):
            beta, analytic = second_moment(step, window)
            expected = SHORT_BETA if SWITCH_STEP < step <= SWITCH_STEP + window else BASE_BETA
            assert beta == expected
            mass = expected * mass + 1 - expected
            assert isclose(mass, analytic, rel_tol=3e-12, abs_tol=2e-14)
            if step in {SWITCH_STEP, SWITCH_STEP + 1, SWITCH_STEP + window, SWITCH_STEP + window + 1, 2 * SWITCH_STEP}:
                binned.append({"step": step, "beta": beta, "mass": analytic,
                               "incorrect_fixed_beta_mass": 1 - beta ** step})
        summaries.append({"window": window, "boundary_values": binned, "old_state_weight_at_window_end": SHORT_BETA ** window,
                          "baseline_old_state_weight": BASE_BETA ** window})
    return summaries


def npu_check():
    import torch
    import torch_npu

    from state_probe import calibrated_batchnorm, fingerprint
    from transition_optimizer import WindowAdamW

    torch.npu.set_device(0)
    device = "npu:0"
    lr, wd, eps, beta1 = .01, .01, 1e-8, .9
    comparisons = []
    for window, step in ((0, 1408), (128, 1408), (128, 1535), (128, 1536)):
        parameter = torch.nn.Parameter(torch.tensor([.75, -.5], device=device))
        optimizer = WindowAdamW([parameter], lr=lr, weight_decay=wd, eps=eps)
        optimizer.set_window(window)
        initial_m, initial_v, gradients = [.2, -.1], [.15, .05], [.4, -.25]
        optimizer.state[parameter].update(step=step - 1, exp_avg=torch.tensor(initial_m, device=device),
                                          exp_avg_sq=torch.tensor(initial_v, device=device))
        parameter.grad = torch.tensor(gradients, device=device)
        beta2, mass = second_moment(step, window)
        direct_product = prod(SHORT_BETA if SWITCH_STEP < t <= SWITCH_STEP + window else BASE_BETA
                              for t in range(1, step + 1))
        assert isclose(mass, 1 - direct_product, abs_tol=1e-13)
        m = [beta1 * x + (1 - beta1) * g for x, g in zip(initial_m, gradients)]
        v = [beta2 * x + (1 - beta2) * g * g for x, g in zip(initial_v, gradients)]
        expected = [p * (1 - lr * wd) - lr / (1 - beta1 ** step) * i / (sqrt(j / mass) + eps)
                    for p, i, j in zip([.75, -.5], m, v)]
        optimizer.step()
        actual = parameter.detach().cpu().tolist()
        error = max(abs(a - b) for a, b in zip(actual, expected))
        assert error < 2e-7 and optimizer.state[parameter]["step"] == step
        comparisons.append({"step": step, "window": window, "expected": expected, "actual": actual, "max_abs": error})

    model = torch.nn.Sequential(torch.nn.BatchNorm2d(2)).to(device).eval()
    before = fingerprint(model.state_dict(), torch)
    x = torch.arange(32, dtype=torch.float32, device=device).reshape(4, 2, 2, 2)
    with calibrated_batchnorm(model, [x, x * .5], torch, blend=.5) as changes:
        current = model[0]
        mean_shift = current.running_mean.abs().max().item()
        variance = current.running_var.cpu().tolist()
        assert mean_shift <= .10001 and all(.7999 <= v <= 1.25001 for v in variance)
    assert before == fingerprint(model.state_dict(), torch)
    return {"optimizer": comparisons, "bn": {"mean_shift": mean_shift, "variance": variance,
                                                "restored": True, "changes": changes},
            "torch": torch.__version__, "torch_npu": torch_npu.__version__}


if __name__ == "__main__":
    result = {"scalar": scalar_check()}
    if "--npu" in sys.argv[2:]:
        result["npu"] = npu_check()
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
