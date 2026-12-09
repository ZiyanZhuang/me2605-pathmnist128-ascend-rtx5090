"""Audit the frozen-weight paired gradients and compute a plug-in moment risk."""

import argparse
from collections import Counter
import json
from math import fsum, isfinite, sqrt
from pathlib import Path
from statistics import mean, median, variance

from analyze_precision import read_json, require
from audit_transition import digest, verify_manifest, write_csv
from run_precision_replication import physical_map
from run_transition import SECOND
from state_probe import LAYERS
from transition_rules import SWITCH_STEP, second_moment


def weights(window):
    end = SWITCH_STEP + 128
    normalization = second_moment(end,window)[1]
    future = 1.0
    old, new = [], []
    for t in range(end,0,-1):
        beta,_ = second_moment(t,window)
        population = old if t <= SWITCH_STEP else new
        population.append(future*(1-beta)/normalization)
        future *= beta
    return fsum(old), fsum(w*w for w in old), fsum(w*w for w in new)


def main(raw, main_study, release, output):
    count = verify_manifest(raw)
    verify_manifest(release,"GRADIENT_RELEASE.sha256",False)
    require(digest(raw/"GRADIENT_RELEASE.sha256") == digest(release/"GRADIENT_RELEASE.sha256") and
            digest(main_study/"MANIFEST.sha256") == (release/"INPUT_MANIFEST_SHA256.txt").read_text().strip(), "Wrong input or probe release")
    require((raw/"terminal.txt").read_text().strip() == "exit_code=0" and
            read_json(raw/"COMPLETION.json") == {"seed_count":4,"batch_pairs":64,"test_split_used":False}, "Missing gradient completion")
    exits = read_json(raw/"worker_exits.json")
    require([r["seed"] for r in exits] == list(SECOND) and all(r["exit_code"] == 0 for r in exits), "Missing gradient worker")
    allocation = read_json(raw/"allocation.json")
    topology = physical_map((raw/"topology.txt").read_text(encoding="utf-8"))
    require([r["seed"] for r in allocation] == list(SECOND) and len({r["die"]["physical_card"] for r in allocation}) == 4 and
            all(topology[r["die"]["logical_device"]] == r["die"] for r in allocation), "Wrong physical gradient pairing")
    moments = {n:weights(n) for n in (0,32,128)}
    rows = []
    for seed in SECOND:
        parent = read_json(main_study/f"followup/seed_{seed}/parent/receipt.json")
        data = read_json(raw/f"seed_{seed}.json")
        require(data["seed"] == seed and data["checkpoint_sha256"] == parent["transition_checkpoint_sha256"] and
                data["model_sha256"] == parent["saved_transition_digests"]["model"] and data["state_restored"] and
                data["optimizer_updates"] == 0 and data["dataset_sha256"] == parent["dataset_sha256"] and
                not data["test_split_used"] and (data["device_name"],data["visible_devices"]) == ("Ascend910_9382",1), "Probe binding differs")
        batches = data["batches"]
        require([p["batch"] for p in batches] == list(range(1,17)) and len({p["ids_sha256"] for p in batches}) == 16 and
                all(p["size"] == 64 and p["order"] == ([160,224] if (seed+p["batch"]-1)%2 else [224,160]) and
                    set(p["views"]) == {"160","224"} for p in batches), "Wrong gradient sample geometry or order")
        for layer in LAYERS:
            old, new = ([p["views"][edge]["mean_squared_gradient"][layer] for p in batches] for edge in ("160","224"))
            require(all(isfinite(x) and x >= 0 for x in old+new), "Nonfinite gradient measurement")
            m0,m1,v0,v1 = mean(old),mean(new),variance(old),variance(new)
            require(m0 > 0 and v1 > 0, "Cannot express measured gradient shift on the risk scale")
            risks = {n:(w*(m1-m0))**2 + a*v0 + b*v1 for n,(w,a,b) in moments.items()}
            rows.append({"seed":seed,"layer":layer,"mean_160":m0,"mean_224":m1,"variance_160":v0,"variance_224":v1,
                         "geometry_mean_ratio":m1/m0,"shift_over_new_sd":(m1-m0)/sqrt(v1),
                         "variance_ratio":v1/v0 if v0 else None,"risk_32_over_default":risks[32]/risks[0],
                         "risk_128_over_default":risks[128]/risks[0],"minimum_estimated_risk_window":min(risks,key=risks.get)})
    require(len(rows) == 24, "Wrong layer coverage")
    summary = []
    for layer in LAYERS:
        values = [r for r in rows if r["layer"] == layer]
        picks = Counter(r["minimum_estimated_risk_window"] for r in values)
        summary.append({"layer":layer,"median_mean_ratio":median(r["geometry_mean_ratio"] for r in values),
                        "median_signed_shift_sd":median(r["shift_over_new_sd"] for r in values),
                        "median_risk_32_ratio":median(r["risk_32_over_default"] for r in values),
                        "median_risk_128_ratio":median(r["risk_128_over_default"] for r in values),
                        "lowest_estimated_risk_counts":{str(n):picks[n] for n in (0,32,128)}})
    output.mkdir(parents=True,exist_ok=True)
    write_csv(output/"GRADIENT_RISK.csv",rows)
    (output/"GRADIENT_ANALYSIS.json").write_text(json.dumps({"verified_entries":count,"batch_pairs":64,"rows":rows,
                                                             "layers":summary},indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"verified_entries":count,"batch_pairs":64,"layers":summary}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("raw","main_study","release","output"):
        ap.add_argument(key,type=Path)
    args = ap.parse_args()
    main(args.raw,args.main_study,args.release,args.output)
