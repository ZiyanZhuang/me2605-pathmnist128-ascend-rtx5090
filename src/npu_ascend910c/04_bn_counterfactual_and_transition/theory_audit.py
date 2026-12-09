"""Compute moment-noise tradeoffs and reproduce the preceding round's motivating observations."""

from collections import defaultdict
import csv
from hashlib import sha256
import json
from math import fsum, isclose, sqrt
from pathlib import Path
from random import Random
from statistics import median
import sys

from transition_rules import BASE_BETA, SHORT_BETA, SWITCH_STEP, second_moment


def moment_curves():
    output = []
    for window in (0, 32, 128, 512):
        sum_squares = 0.0
        for step in range(1, 2 * SWITCH_STEP + 1):
            beta, mass = second_moment(step, window)
            sum_squares = beta ** 2 * sum_squares + (1 - beta) ** 2
            if step < SWITCH_STEP:
                continue
            elapsed = step - SWITCH_STEP
            short_steps = min(elapsed, window)
            retention = SHORT_BETA ** short_steps * BASE_BETA ** (elapsed - short_steps)
            old_mass = 1 - BASE_BETA ** SWITCH_STEP
            old_weight = retention * old_mass / mass
            assert 0.0 < old_weight <= 1.0
            output.append({"window": window, "elapsed_updates": elapsed, "beta2": beta, "bias_mass": mass,
                           "old_normalized_weight": old_weight, "effective_samples": mass ** 2 / sum_squares,
                           "squared_gradient_noise_multiplier": sum_squares / mass ** 2})
    return output


def target(rows, cut):
    return next((b for a, b in zip(rows, rows[1:]) if all(float(r["macro_f1"]) >= cut and float(r["ce"]) <= .07
                                                        for r in (a,b))), None)


def previous_evidence(path):
    files = ["ALL_EPOCHS.csv", "BN_COUNTERFACTUAL.csv", "COLD_REPLAY.csv", "MOMENT_PROBES.csv"]
    records = {}
    for name in files:
        with (path / name).open(encoding="utf-8", newline="") as stream:
            records[name] = list(csv.DictReader(stream))
    groups = defaultdict(list)
    for r in records["ALL_EPOCHS.csv"]:
        groups[(r["seed"],r["arm"])].append(r)
    require_cohort = {str(i) for i in range(2026121011, 2026121015)}
    assert set(s for s,_ in groups) == require_cohort
    assert len(groups) == 16 and all(len(v) == 8 for v in groups.values())
    prior_threshold = []
    for cut in (.9849, .985, .9851):
        for arm in "ABCD":
            rows = [r for (s,a),r in sorted(groups.items()) if a == arm]
            hits = [target(r,cut) for r in rows]
            count_e34 = sum(target(r[2:4],cut) is not None for r in rows)
            prior_threshold.append({"threshold": cut, "arm": arm, "e34": count_e34,
                                    "first_epochs": [int(r["epoch"]) if r else None for r in hits]})
    bn = []
    for arm in "ABCD":
        for epoch in (1,2):
            rows = [r for r in records["BN_COUNTERFACTUAL.csv"] if r["arm"] == arm and r["epoch"] == str(epoch)]
            bn.append({"arm": arm, "epoch": epoch, "median_ce_change": median(float(r["ce_change"]) for r in rows),
                       "median_f1_change": median(float(r["f1_change"]) for r in rows),
                       "ce_increased": sum(float(r["ce_change"]) > 0 for r in rows)})
    probes = {(r["seed"],r["arm"],r["layer"],r["update"]): r for r in records["MOMENT_PROBES.csv"] if r["epoch"] == "2"}
    tail = []
    for arm in "ABCD":
        for layer in ("conv1.weight","fc.weight"):
            ratios = [float(probes[s,arm,layer,"1407"]["gradient_rms"]) /
                      float(probes[s,arm,layer,"1406"]["gradient_rms"]) for s in sorted(require_cohort)]
            tail.append({"arm": arm, "layer": layer, "tail_over_previous_full_rms": ratios, "median": median(ratios)})
    return {"source_sha256": {name: sha256((path / name).read_bytes()).hexdigest() for name in files},
            "threshold_sensitivity": prior_threshold, "bn": bn, "tail": tail,
            "replay_end_tolerance_passes": sum(r["epoch2_quality_within_tolerance"] == "True" for r in records["COLD_REPLAY.csv"]),
            "replay_bitwise_passes": sum(r["epoch2_exact_model_digest"] == "True" for r in records["COLD_REPLAY.csv"])}


def estimator_risk(curves):
    """Compare predicted and simulated squared estimation error at post-switch step 128."""
    boundary = {r["window"]:r for r in curves if r["elapsed_updates"] == 128 and r["window"] in (0,32,128)}
    end = SWITCH_STEP + 128
    weights = {}
    crossings = []
    for window,stats in boundary.items():
        remain = 1.0
        reverse = []
        for step in range(end,0,-1):
            beta,_ = second_moment(step,window)
            reverse.append(remain*(1-beta)/stats["bias_mass"])
            remain *= beta
        weights[window] = list(reversed(reverse))
        assert isclose(fsum(weights[window]),1.0,abs_tol=1e-12)
        if window:
            b = boundary[0]
            crossover = sqrt((1/stats["effective_samples"] - 1/b["effective_samples"])/
                             (b["old_normalized_weight"]**2 - stats["old_normalized_weight"]**2))
            crossings.append({"window":window,"idealized_rms_crossover":crossover})
    rng = Random(2026120501)
    count = 4096
    noises = {w:[] for w in weights}
    for _ in range(count):
        signs = [1 if b == "1" else -1 for b in f"{rng.getrandbits(end):0{end}b}"]
        for window,w in weights.items():
            noises[window].append(fsum(a*b for a,b in zip(w,signs)))
    rows = []
    for signal in (.04,.08,.12,.30):
        for window,stats in boundary.items():
            bias = signal * stats["old_normalized_weight"]
            predicted = bias**2 + 1/stats["effective_samples"]
            observed = fsum((bias+noise)**2 for noise in noises[window])/count
            assert isclose(observed,predicted,rel_tol=.08)
            rows.append({"shift_over_noise_sd":signal,"window":window,"predicted_mse":predicted,"simulated_mse":observed})
    return {"replicates":count,"illustration":"Independent bounded squared-gradient observations; post-shift mean 2, variance 1.",
            "crossings":crossings,"risk_at_update_128":rows}


def main(prior, output):
    output.mkdir(parents=True, exist_ok=True)
    curves = moment_curves()
    example = {"prior_mean": 0, "new_mean": 2, "both_variances": 1, "weight": .125}
    example["mixture_mean"] = .25
    example["mixture_variance_unbounded"] = 1 + .125 * .875 * 4
    assert isclose(example["mixture_variance_unbounded"], 1.4375)
    summary = {"pretransition_and_window_boundaries": [r for r in curves if r["elapsed_updates"] in (0,32,128,512,1407)],
               "bn_mixture_example": example, "previous": previous_evidence(prior), "illustrative_risk": estimator_risk(curves)}
    with (output / "MOMENT_CURVES.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(curves[0]))
        writer.writeheader()
        writer.writerows(curves)
    (output / "THEORY_PRIOR_AUDIT.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
