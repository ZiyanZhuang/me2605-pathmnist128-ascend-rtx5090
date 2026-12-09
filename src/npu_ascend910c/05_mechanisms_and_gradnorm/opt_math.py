"""Hand-recomputable controls and a numerical orthogonal-projection check."""

import math
from pathlib import Path
from random import Random
import sys

from run_transition import save
from transition_control import multiplier


def main(path):
    levels = [2.0,4.0,5.0,1.5,3.5,2.0,2.2]
    times = [33,65,97,129,161,193,225,257]
    bank = Random(20261206)
    max_opposition, projected = 0., 0
    for _ in range(256):
        m = [bank.gauss(0,1) for _ in range(32)]
        g = [bank.gauss(0,1) for _ in range(32)]
        dot = math.fsum(x*y for x,y in zip(m,g))
        gg = math.fsum(y*y for y in g)
        coefficient = min(0.,dot/gg)
        fixed = [x-coefficient*y for x,y in zip(m,g)]
        measured = math.fsum(x*y for x,y in zip(fixed,g))
        assert math.isclose(measured,max(0.,dot),abs_tol=1e-12)
        max_opposition = max(max_opposition,-measured)
        projected += coefficient < 0
    schedules = {tag:[multiplier(tag,i,[]) for i in range(1,257)] for tag in ("ramp55","hold80")}
    area = {tag:math.fsum(row) for tag,row in schedules.items()}
    assert math.isclose(area["ramp55"],198.4) and math.isclose(area["hold80"],230.4)
    assert math.isclose(multiplier("rms32",65,levels[:2]),math.sqrt(.5))
    assert multiplier("rms32",257,levels) == 1.
    save(path,{"nominal_step_exposure":256,"window_lr_exposure":area,"illustrative_rms_input":levels,
        "causal_examples":{tag:{i:multiplier(tag,i,levels[:(i-1)//32]) for i in times}
                           for tag in ("rms32","rms64","shadow")},
        "vectors_checked":256,"projection_cases":projected,"largest_remaining_opposing_dot":max_opposition,
        "scope":"deterministic method algebra and timing controls, not a convergence estimate"})


if __name__ == "__main__":
    main(Path(sys.argv[1]))
