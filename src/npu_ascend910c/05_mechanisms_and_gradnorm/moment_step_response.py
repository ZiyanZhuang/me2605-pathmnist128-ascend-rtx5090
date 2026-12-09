"""Compare AdamW effective updates under an idealized coherent gradient step."""

import csv
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import median
import sys

from mechanisms import GEOMETRY_RATIOS
from transition_rules import BASE_BETA, SHORT_BETA, SWITCH_STEP, second_moment


def response(layer, ratio, name, scale, window):
    beta1 = .9
    new_gradient = sqrt(ratio)
    m_initial = 1 - beta1 ** SWITCH_STEP
    mass_initial = 1 - BASE_BETA ** SWITCH_STEP
    v_initial = mass_initial * scale
    m, v = m_initial, v_initial
    rows = []
    for j in range(1, 2 * SWITCH_STEP + 1):
        t = SWITCH_STEP+j
        beta2, mass = second_moment(t,window)
        m = beta1*m + (1-beta1)*new_gradient
        v = beta2*v + (1-beta2)*ratio
        closed_m = new_gradient + (m_initial-new_gradient)*beta1**j
        short = min(j,window)
        retention = SHORT_BETA**short * BASE_BETA**(j-short)
        closed_v = ratio+(v_initial-ratio)*retention
        if not (isclose(closed_m,m,rel_tol=2e-13) and isclose(closed_v,v,rel_tol=2e-13)):
            raise ArithmeticError("Closed form differs from the recurrence")
        denominator = sqrt(v/mass) + 1e-8
        ratio_to_equilibrium = (m/(1-beta1**t)/denominator) / (new_gradient/(new_gradient+1e-8))
        rows.append({"layer":layer,"recipe":name,"post_step":j,"update_relative_to_equilibrium":ratio_to_equilibrium})
    return rows


def main(folder):
    folder.mkdir(parents=True,exist_ok=True)
    probes, detailed = [], []
    for layer, ratio in GEOMETRY_RATIOS.items():
        for name, scale, window in (("base",1,0),("uniform125",1.25,0),("layer125",ratio**.125,0),
                                    ("layer250",ratio**.25,0),("short128",1,128)):
            trace = response(layer,ratio,name,scale,window)
            detailed.extend(r for r in trace if r["post_step"] in (1,8,16,32,64,128,256,512,1407,2814))
            peak=max(trace[:1407],key=lambda r:r["update_relative_to_equilibrium"])
            probes.append({"layer":layer,"observed_squared_gradient_ratio":ratio,"recipe":name,
                           "first_update_ratio":trace[0]["update_relative_to_equilibrium"],
                           "first_epoch_peak_update_ratio":peak["update_relative_to_equilibrium"],"peak_step":peak["post_step"]})
    summary = []
    for name in ("base","uniform125","layer125","layer250","short128"):
        group = [r for r in probes if r["recipe"] == name]
        summary.append({"recipe":name,"median_first_update_ratio":median(r["first_update_ratio"] for r in group),
                        "median_peak_update_ratio":median(r["first_epoch_peak_update_ratio"] for r in group),
                        "median_peak_step":median(r["peak_step"] for r in group)})
    (folder/"MOMENT_STEP_RESPONSE.json").write_text(json.dumps({"kind":"idealized coherent gradient step; scalar analytic validation",
        "assumptions":"Old gradient fixed to one for 1407 updates. New gradient equals square root of each empirical ratio. No coordinate noise or direction changes. Weight decay excluded.",
        "summary":summary,"layers":probes},indent=2,allow_nan=False)+"\n",encoding="utf-8")
    with (folder/"MOMENT_STEP_RESPONSE.csv").open("w",encoding="utf-8",newline="") as stream:
        w = csv.DictWriter(stream,fieldnames=list(detailed[0]))
        w.writeheader()
        w.writerows(detailed)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
