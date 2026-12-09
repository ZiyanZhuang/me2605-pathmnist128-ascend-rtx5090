"""Check the clipping algebra and construct one-step Adam counterexamples."""

from math import isclose, sqrt
from pathlib import Path
import sys

from run_transition import save


def moments(m, v, gradient, scale):
    clipped = scale * gradient
    return .9 * m + .1 * clipped, .999 * v + .001 * clipped**2


def step(m, v):
    t = 1408
    return (m / (1-.9**t)) / (sqrt(v / (1-.999**t)) + 1e-8)


def main(path):
    checks = []
    established_m, established_v = 1-.9**1407, 1-.999**1407
    for gradient in (1.0, 3.0, 10.0, -3.0, -10.0):
        m, v = moments(established_m, established_v, gradient, 1.0)
        g = 2.0 / max(2.0, abs(gradient))
        cm, cv = moments(established_m, established_v, gradient, g)
        assert isclose(v-cv, .001*(1-g*g)*gradient**2, rel_tol=1e-12, abs_tol=1e-14)
        assert abs(g*gradient) <= 2
        checks.append({"gradient": gradient, "coefficient": g, "unclipped_preconditioned_step": step(m, v),
                       "clipped_preconditioned_step": step(cm, cv), "second_moment_increment_removed": v-cv})
    assert abs(checks[-1]["clipped_preconditioned_step"]) > abs(checks[-1]["unclipped_preconditioned_step"])
    save(path, {"scope": "scalar illustrative simulation with preserved moments after 1,407 updates of +1",
                "checks": checks, "counterexample": "Clipping a gradient opposing the inherited first moment can increase the next Adam step magnitude."})


if __name__ == "__main__":
    main(Path(sys.argv[1]))
