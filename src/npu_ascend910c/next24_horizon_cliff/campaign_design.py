"""Frozen arm definitions, comparison rules and follow-up choices."""

from collections import defaultdict
from statistics import median


BASE = {"transport": "none", "bn_training": "native", "head_scale": 1.0, "residual": "none",
        "moment_window": 0, "bn_policy": "none", "grad_policy": "off",
        "lr_policy":"none", "first_moment":"native",
        "system_policy":"none", "relative_policy":"off", "relative_static":"none", "data_policy":"original", "geometry_policy":"none"}
PRIOR = {**BASE, "moment_window": 128, "bn_policy": "bounded"}
FAMILIES = {
    "moment": {"prediction": "A one-time v rescale trades bias against variance without lowering the EMA effective sample size.",
               "interpretation": "Measure CE and time after perturbing only second moments. A valid cold start and favorable error model do not establish efficacy.",
               "variants": ({**BASE,"transport":"iso125"}, {**BASE,"transport":"stage250"},
                            {**BASE,"moment_window":128}), "fallback": {**BASE,"transport":"stage125"}},
    "normalization": {"prediction": "Retention per sample predicts m(12)=1-(1-m64)^(12/64). A low-pass EMA can reduce evaluation drift.",
                      "interpretation": "EMA settings affect running validation buffers. They do not change the formula for training-mode activations.",
                      "variants": ({**BASE,"bn_training":"tail"}, {**BASE,"bn_training":"slow"},
                                   {**BASE,"bn_training":"tail_slow"}), "fallback": {**BASE,"bn_training":"tail"}},
    "initialization": {"prediction": "Softmax CE curvature at uniform logits equals logit variance; rescaling a seeded head gates backbone gradients initially.",
                       "interpretation": "The head changes E1, so every arm starts fresh with the same pre-intervention head draw.",
                       "variants": ({**BASE,"head_scale":.5}, {**BASE,"head_scale":.75}, {**BASE,"head_scale":1.5}),
                       "fallback": {**BASE,"head_scale":.75}},
    "residual": {"prediction": "For s(x)+aF(x), the residual Jacobian term scales by a. A short ramp may limit the transition perturbation.",
                 "interpretation": "Earlier evaluations include the ramp. At E4 and later every residual scale equals one.",
                 "variants": ({**BASE,"residual":"deep75"}, {**BASE,"residual":"deep90"}, {**BASE,"residual":"all90"}),
                 "fallback": {**BASE,"residual":"deep90"}},
}
ORDERS = {2:("AB","BA","AB","BA"), 3:("ABC","BCA","CAB","CBA"),
          4:("ABDC","BCAD","CDBA","DACB")}


def qualifies(summary):
    usable = (summary["pairs"] == 4 and summary["terminal_passes"] == 4 and summary["full_speedup"] >= .99 and
              summary["e34_passes"] >= summary["baseline_e34_passes"])
    target = usable and summary["target_pairs"] == 4 and summary["target_speedup"] >= 1.02 and summary["faster_pairs"] >= 3
    ce = usable and summary["ce_delta"] <= -.002 and summary["lower_ce_pairs"] >= 3
    return {"time": target, "quality": ce}


def rank(s):
    gate = qualifies(s)
    return (gate["time"], gate["quality"], s["pairs"],s["terminal_passes"],s["e34_passes"],
            s["target_speedup"] or 0, -(s["ce_delta"] or 0), s["full_speedup"] or 0)


def selected(block, exclude=("A",)):
    rows = {arm:s for arm,s in block["contrasts"].items() if arm not in exclude and s["pairs"] == 4 and
            block["arms"][arm] != BASE}
    return max(rows,key=lambda arm: rank(rows[arm])) if rows else None


def families():
    for name, item in FAMILIES.items():
        yield name, (BASE,*item["variants"]), item["prediction"], item["interpretation"]


def confirm(name, screen):
    item = FAMILIES[name]
    candidate = selected(screen) if screen else None
    champion = screen["arms"][candidate] if candidate else item["fallback"]
    alternative = next(spec for spec in (item["fallback"],*item["variants"]) if spec != champion)
    return (BASE, BASE, champion, alternative), item["prediction"], (
        "Repeat a leading candidate on independent seeds and measure two baseline replays. " + item["interpretation"])


def compose(screen_and_confirm):
    parts = []
    for screen, confirmation in screen_and_confirm:
        if not screen or not confirmation:
            continue
        candidate = selected(confirmation, ("A","B"))
        if candidate is None:
            continue
        base = confirmation["arms"][candidate]
        repeated = [(tag,s) for tag,s in screen["contrasts"].items() if screen["arms"][tag] == base and s["pairs"] == 4]
        if repeated and any(qualifies(confirmation["contrasts"][candidate]).values()) and any(qualifies(repeated[0][1]).values()):
            parts.append(base)
    if not parts:
        return PRIOR
    result = BASE.copy()
    for part in parts:
        for key in BASE:
            if part[key] != BASE[key]:
                result[key] = part[key]
    return result


def evidence_rank(rounds):
    observations = defaultdict(list)
    for block in rounds:
        if block["epochs"] < 8:
            continue
        for arm, spec in block["arms"].items():
            if spec != BASE and block["contrasts"][arm]["pairs"] == 4:
                key = tuple(sorted(spec.items()))
                observations[key].append(block["contrasts"][arm])
    proven = []
    for key, rows in observations.items():
        times = sum(qualifies(r)["time"] for r in rows)
        quality = sum(qualifies(r)["quality"] for r in rows)
        safe = sum(r["terminal_passes"] == 4 for r in rows)
        proven.append({"spec": dict(key), "cohorts": len(rows), "time_gates": times, "quality_gates": quality,
                       "safe_cohorts":safe,"minimum_terminal_passes":min(r["terminal_passes"] for r in rows),
                       "median_cohort_speedup":median(r["target_speedup"] or 0 for r in rows),
                       "median_cohort_ce_delta":median(r["ce_delta"] for r in rows)})
    return sorted(proven,key=lambda r:(r["time_gates"] >= 2 and r["cohorts"] == r["safe_cohorts"],
                                       r["quality_gates"] >= 2 and r["cohorts"] == r["safe_cohorts"],
                                       r["time_gates"]+r["quality_gates"],r["safe_cohorts"]/r["cohorts"],
                                       r["minimum_terminal_passes"],r["median_cohort_speedup"],-r["median_cohort_ce_delta"]),reverse=True)
