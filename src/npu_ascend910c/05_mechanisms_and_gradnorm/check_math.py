"""Check deterministic quantities used to specify the engineering treatments."""

import json
from math import exp, fsum, isclose, log
from pathlib import Path
from statistics import pvariance
import sys

from mechanisms import GEOMETRY_RATIOS, residual_scale, tail_momentum


def calculation():
    transport = []
    for layer, ratio in GEOMETRY_RATIOS.items():
        scales = [.125, .25]
        entry = {"layer": layer, "new_over_old": ratio, "raw_second_moment_scales": [ratio ** p for p in scales],
                 "normalized_step_scales_at_fixed_m": [ratio ** (-p/2) for p in scales],
                 "static_abs_bias_relative_to_unadjusted": [(ratio-ratio**p)/(ratio-1) for p in scales]}
        if not all(0 < v < 1 for v in entry["static_abs_bias_relative_to_unadjusted"]):
            raise ArithmeticError("Transport violates the static bias example")
        transport.append(entry)
    tail = tail_momentum(.1, 12)
    if not isclose((1-tail)**64, .9**12, rel_tol=1e-14):
        raise ArithmeticError("Sample-time EMA differs")
    logits = [-.7,.1,.2,.7,-.2,.4,-.5,.3,.2]
    h = .001
    def ce(scale):
        return log(fsum(exp(scale*z) for z in logits)) - scale * logits[0]
    hessian = (ce(h) + ce(-h) - 2*ce(0))/(h*h)
    if not isclose(hessian, pvariance(logits), rel_tol=1e-6):
        raise ArithmeticError("Softmax CE curvature differs")
    residuals = {policy: [residual_scale(policy,e) for e in range(1,6)] for policy in ("none","deep75","deep90","all90")}
    if not all(r[3:] == [1.,1.] for r in residuals.values()):
        raise ArithmeticError("Residual scale did not return to native")
    return {"transport": transport, "bn": {"m64": .1, "m12": tail, "tail_multiplier": tail/.1},
            "head": {"numerical_ce_hessian":hessian,"analytic_centered_logit_variance":pvariance(logits),
                     "half_scale_initial_feature_gradient_coefficient": .5,"half_scale_local_quadratic_cost": .25},
            "residual_schedule": residuals}


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(calculation(),indent=2)+"\n",encoding="utf-8")
