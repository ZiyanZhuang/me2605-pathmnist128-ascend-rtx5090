"""Verify the closed-form AdamW second-moment response to a gradient-scale step."""

import csv
import json
from math import isclose, log, sqrt
from pathlib import Path
import sys


def run(output):
    output.mkdir(exist_ok=True)
    rows, summary = [], []
    for beta in (0.999, 0.99):
        summary.append({"beta2": beta, "half_life_updates": log(.5) / log(beta),
                        "old_weight_after_1407_updates": beta ** 1407})
        for new_square in (0.25, 4.0):
            v = 1.0
            for k in range(1408):
                closed = new_square + (1 - new_square) * beta ** k
                assert isclose(v, closed, rel_tol=2e-13, abs_tol=1e-14)
                rows.append({"beta2": beta, "new_squared_gradient_level": new_square, "post_switch_updates": k,
                             "v_recurrence": v, "v_closed_form": closed,
                             "fixed_m_step_relative_to_new_equilibrium": sqrt(new_square / v)})
                v = beta * v + (1 - beta) * new_square
    with (output / "MOMENT_RESPONSE.csv").open("w", newline="", encoding="utf-8") as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (output / "SIMULATION.json").write_text(json.dumps({
        "assumptions": "Stationary pre-switch moment v=1. Deterministic squared-gradient step. Fixed numerator "
                       "for the step-size illustration. No claims about observed training.",
        "scenarios": [0.25, 4.0], "checked_updates_per_scenario": 1407, "time_constants": summary
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
