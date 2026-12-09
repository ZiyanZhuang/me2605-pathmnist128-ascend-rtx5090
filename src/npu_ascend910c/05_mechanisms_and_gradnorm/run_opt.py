"""Run a preregistered adaptive eight-hour campaign on four physical cards."""

from collections import defaultdict
import os
from pathlib import Path
from statistics import median
import sys

from analyze_precision import read_json, require
from campaign_design import qualifies
from input_cache import sha
from run_campaign import Campaign, MONITOR, Q70, factorial, main, relative_to
from run_transition import save

SHADOW = {**MONITOR, "lr_policy":"shadow"}
OLD_COMBO = {**Q70, "residual":"deep75"}
FAMILIES = {
    "learning_rate": (MONITOR, {**MONITOR,"lr_policy":"ramp55"}, {**MONITOR,"lr_policy":"hold80"}),
    "first_moment": (MONITOR, {**MONITOR,"first_moment":"half"}, {**MONITOR,"first_moment":"project"}),
    "feedback": (MONITOR, SHADOW, {**MONITOR,"lr_policy":"rms32"}, {**MONITOR,"lr_policy":"rms64"}),
}
PREDICTIONS = {
    "learning_rate": "Less step-size exposure during the first 256 post-switch updates may suppress overshoot.",
    "first_moment": "Discounting the old first moment may limit inherited direction errors after geometry changes.",
    "feedback": "Past-block gradient RMS can reduce the next block's step size when its scale exceeds the initial block.",
}
CRITIQUES = {
    "learning_rate": "A gentler transition can delay initial progress. Check observed target times as well as terminal quality.",
    "first_moment": "The first new mini-batch is noisy. Discounting or projecting momentum can remove useful history.",
    "feedback": "A shadow controller measures the same extra transfers. The gradient proxy may lag or mistake useful updates for instability.",
}


def score(result, arm):
    plain = result["contrasts"][arm]
    shadow_arm = next((tag for tag,spec in result["arms"].items() if spec == SHADOW), None)
    if shadow_arm and result["arms"][arm]["lr_policy"] in ("rms32","rms64"):
        shadow = relative_to(result["seed_runs"],shadow_arm,arm)
        matched = [plain,shadow]
    else:
        matched = [plain]
    gates = {kind:all(qualifies(x)[kind] for x in matched) for kind in ("time","quality")}
    same_reference = [tag for tag,spec in result["arms"].items() if tag != "A" and spec == result["arms"]["A"]]
    noise = result["contrasts"][same_reference[0]]["median_abs_target_difference"] if same_reference else None
    if noise is not None and gates["time"]:
        gates["time"] = all((x["seconds_saved"] or 0) > noise for x in matched)
    return {"metrics":matched,"gates":gates,"repeat_noise_seconds":noise}


def rank_screen(result):
    rows = {}
    for arm,spec in result["arms"].items():
        if spec != MONITOR and spec != SHADOW:
            evidence = score(result,arm)
            matched = evidence["metrics"]
            rows[arm] = {"spec":spec,"evidence":evidence}
    def key(arm):
        value = rows[arm]["evidence"]
        rows_ = value["metrics"]
        return (value["gates"]["time"],value["gates"]["quality"],min(x["terminal_passes"] for x in rows_),
                -max(x["ce_delta"] if x["ce_delta"] is not None else 1 for x in rows_),
                min(x["target_speedup"] or 0 for x in rows_))
    winner = max(rows,key=key)
    return {"followup":rows[winner]["spec"],"chosen_arm":winner,"candidates":rows}


def ranked_evidence(rounds):
    rows = defaultdict(list)
    for result in rounds:
        if result["epochs"] < 8:
            continue
        for arm,spec in result["arms"].items():
            if spec not in (MONITOR,SHADOW,OLD_COMBO):
                rows[tuple(sorted(spec.items()))].append((result["epochs"],score(result,arm)))
    output = []
    for spec,observations in rows.items():
        records = [x for _,x in observations]
        gates = {kind:sum(x["gates"][kind] for x in records) for kind in ("time","quality")}
        safe = sum(all(m["terminal_passes"] == m["e8_quality_passes"] == 4 and
                       (epochs < 24 or m["e24_quality_passes"] == 4)
                       for m in record["metrics"]) for epochs,record in observations)
        primary = [x["metrics"][0] for x in records]
        output.append({"spec":dict(spec),"cohorts":len(records),"safe_cohorts":safe,"gate_cohorts":gates,
                       "median_target_speedup":median(x["target_speedup"] or 0 for x in primary),
                       "median_ce_delta":median(x["ce_delta"] if x["ce_delta"] is not None else 1 for x in primary),
                       "long_cohorts":sum(ep >= 24 for ep,_ in observations)})
    return sorted(output,key=lambda z:(z["safe_cohorts"] == z["cohorts"],
        z["gate_cohorts"]["time"]>=2, z["gate_cohorts"]["quality"]>=2,
        sum(z["gate_cohorts"].values()),z["safe_cohorts"]/z["cohorts"],-z["median_ce_delta"],
        z["median_target_speedup"]),reverse=True)


def promotion(rounds):
    records = ranked_evidence(rounds)
    return {"ranked":records,"completed_rounds":len(rounds),
            **{f"promoted_{kind}":[r["spec"] for r in records if r["gate_cohorts"][kind] >= 2 and
                r["safe_cohorts"] == r["cohorts"] and r["long_cohorts"]] for kind in ("time","quality")},
            "test_split_used":False}


def cross(base, factor_a, factor_b):
    return (base, {**base,**factor_a}, {**base,**factor_b}, {**base,**factor_a,**factor_b})


class Optimization(Campaign):
    budget_seconds = 28800
    seed_base = 2026122600

    def paired_wave(self, name, specs, epochs, prediction, critique, crossed=False):
        result = self.wave(name,specs,epochs,prediction,critique)
        verified = {a:score(result,a) for a in result["arms"] if a != "A"}
        snapshot = {"round":name,"scores":verified}
        if crossed:
            snapshot["factorial"] = factorial(result["seed_runs"])
        folder = self.root/f"{len(self.completed):02d}_{name}"
        save(folder/"INTERPRETATION.json",snapshot)
        self.note("round_interpreted",round=folder.name,
                  scores={k:{g:v[g] for g in ("gates","repeat_noise_seconds")} for k,v in verified.items()})
        return result

    def execute(self):
        proof = Path(os.environ["OPT_PREFLIGHT_RECEIPT"]).resolve()
        require(read_json(proof)["qualified"],"Optimization preflight is incomplete")
        (self.root/"OPT_PREFLIGHT.json").write_bytes(proof.read_bytes())
        prior = Path(os.environ["REPLICATION_EVIDENCE"]).resolve()
        rep = read_json(prior/"REPLICATION.json")
        require(read_json(prior/"TERMINAL.json")["status"]=="complete" and
                len(rep["epochs"]["24"]["seeds"]) == 4,"Independent replication is incomplete")
        save(self.root/"HANDOFF.json",{"replication_path":str(prior),"replication_receipt_sha256":sha(prior/"REPLICATION.json"),
             "replication_manifest_sha256":sha(prior/"MANIFEST.sha256"),"durable_quality_signal":rep["durable_quality_signal"]})
        decisions = {}
        for family,specs in FAMILIES.items():
            outcome = self.paired_wave(f"{family}_screen",specs,8,PREDICTIONS[family],CRITIQUES[family])
            decisions[family] = rank_screen(outcome)
            save(self.root/"FOLLOWUP.json",decisions)
        for family,decision in decisions.items():
            reference = SHADOW if family=="feedback" else MONITOR
            self.paired_wave(f"{family}_confirm",(MONITOR,reference,decision["followup"]),8,
                            PREDICTIONS[family],CRITIQUES[family] + " Reference branches bound the timing interpretation.")
        lr = decisions["learning_rate"]["followup"]["lr_policy"]
        moment = decisions["first_moment"]["followup"]["first_moment"]
        fb = decisions["feedback"]["followup"]["lr_policy"]
        self.paired_wave("lr_moment_factorial",cross(MONITOR,{"lr_policy":lr},{"first_moment":moment}),8,
                         "Changing step size and momentum may act on complementary terms.",
                         "Use the signed interaction rather than comparing the combined arm with reference alone.",True)
        if rep["durable_quality_signal"]:
            cross_specs = cross(MONITOR,{"residual":"deep75","grad_policy":"q70"},{"lr_policy":lr})
            self.paired_wave("replicated_combo_factorial",cross_specs,8,
                             "Conditional replication supports testing complementarity with early learning rate.",
                             "Recheck quality relative to the simpler baseline and both constituent arms.",True)
        else:
            self.paired_wave("adaptive_moment_factorial",cross(SHADOW,{"lr_policy":fb},{"first_moment":moment}),8,
                             "Lagged step-size control and first-moment transport may interact.",
                             "Use the shadow transfer cadence in every arm and inspect adverse paired effects.",True)
        index = 1
        while True:
            ranked = ranked_evidence(self.completed)
            chosen,rival = (r["spec"] for r in ranked[:2])
            available = self.remaining()-240
            seconds = self.seconds_per_epoch()
            cap = (16,24,32,40)[(index-1) % 4]
            specs = (MONITOR,MONITOR,chosen) if index % 3 == 1 else (MONITOR,chosen,rival)
            epochs = min(cap,int(available // (seconds*len(specs))))
            if epochs < 8:
                specs = (MONITOR,chosen)
                epochs = min(8,int(available // (seconds*2)))
            if epochs < 2:
                break
            self.paired_wave(f"durability_{index:02}",specs,epochs,
                            "A durable candidate maintains quality after transition controls return to the reference.",
                            "Preserve E8, E24 where available, and terminal paired quality. Short rounds are diagnostics.")
            index += 1
        save(self.root/"SELECTION.json",promotion(self.completed))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Optimization)
