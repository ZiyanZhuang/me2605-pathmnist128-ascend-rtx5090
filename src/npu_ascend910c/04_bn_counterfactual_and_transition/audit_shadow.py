"""Verify fixed-weight shadow comparisons without changing their original receipts."""

import argparse
import json
from pathlib import Path
from statistics import median

from analyze_precision import read_json, require
from audit_transition import digest, own_epoch, verify_manifest, write_csv
from run_precision_replication import physical_map
from run_transition import SECOND


def main(raw, main_study, release, output):
    count = verify_manifest(raw)
    verify_manifest(release,"SHADOW_RELEASE.sha256",False)
    expected = (release/"INPUT_MANIFEST_SHA256.txt").read_text().strip()
    require(digest(main_study/"MANIFEST.sha256") == expected and
            digest(raw/"SHADOW_RELEASE.sha256") == digest(release/"SHADOW_RELEASE.sha256"), "Wrong input or shadow release")
    require((raw/"terminal.txt").read_text().strip() == "exit_code=0", "Shadow worker failed")
    exits = read_json(raw/"worker_exits.json")
    allocation = read_json(raw/"allocation.json")
    devices = physical_map((raw/"topology.txt").read_text(encoding="utf-8"))
    require([item["seed"] for item in allocation] == list(SECOND) and
            len({item["die"]["physical_card"] for item in allocation}) == 4 and
            all(devices[item["die"]["logical_device"]] == item["die"] for item in allocation), "Wrong shadow allocation")
    require([r["seed"] for r in exits] == list(SECOND) and all(r["exit_code"] == 0 for r in exits), "Missing shadow seeds")
    pairs = []
    for seed in SECOND:
        parent = read_json(main_study/f"followup/seed_{seed}/parent/receipt.json")
        source = read_json(raw/f"seed_{seed}/receipt.json")
        require(source["seed"] == seed and source["loaded_checkpoint_sha256"] == parent["transition_checkpoint_sha256"] and
                source["restored_digests"] == parent["saved_transition_digests"] and not source["timing_eligible"] and
                source["calibration_samples"] == 1024 and
                all(source[k] == parent[k] for k in ("dataset_sha256","cache_manifest_sha256","weights_sha256","optimizer")),
                "Fixed-weight experiment binding differs")
        shadows = source["bn_shadow"]
        require([r["epoch"] for r in shadows] == list(range(1,5)) and
                [r["epoch"] for r in source["history"]] == list(range(2,5)), "Missing shadow epochs")
        require(shadows[0]["native_model_sha256"] == parent["saved_transition_digests"]["model"], "E1 weights differ")
        for snapshot in shadows:
            epoch = snapshot["epoch"]
            archived = snapshot["native_snapshot"]
            if epoch > 1:
                require(archived["path"] == f"native_e{epoch}.pt" and
                        digest(raw/f"seed_{seed}"/archived["path"]) == archived["sha256"], "Shadow snapshot hash differs")
            else:
                require(archived is None, "E1 model should use the common parent")
            expected_variants = {"bounded_all","bounded_stem"} | ({"abrupt_all"} if epoch == 1 else set())
            require(snapshot["all_variants_restored"] and set(snapshot["variants"]) == expected_variants, "Shadow variant failed")
            native = own_epoch(snapshot["native"])
            for treatment,t in snapshot["variants"].items():
                adjusted = own_epoch(t["validation"])
                require(len(t["changes"]) == (1 if treatment == "bounded_stem" else 20), "BN scope differs")
                pairs.append({"seed":seed,"epoch":epoch,"treatment":treatment,"model_sha256":snapshot["native_model_sha256"],
                              "native_ce":native["ce"],"treated_ce":adjusted["ce"],"ce_change":adjusted["ce"]-native["ce"],
                              "legacy_ce_change":adjusted["legacy_ce"]-native["legacy_ce"],
                              "native_f1":native["macro_f1"],"treated_f1":adjusted["macro_f1"],
                              "f1_change":adjusted["macro_f1"]-native["macro_f1"],
                              "minimum_recall_change":adjusted["min_recall"]-native["min_recall"],
                              "calibration_seconds":t["calibration_seconds"]})
    require(len(pairs) == 36, "Wrong shadow contrast count")
    groups = []
    for epoch in range(1,5):
        for treatment in ("bounded_all","bounded_stem","abrupt_all"):
            rows = [r for r in pairs if r["epoch"] == epoch and r["treatment"] == treatment]
            if rows:
                groups.append({"epoch":epoch,"treatment":treatment,"median_ce_change":median(r["ce_change"] for r in rows),
                               "median_f1_change":median(r["f1_change"] for r in rows),
                               "ce_improved":sum(r["ce_change"] < 0 for r in rows),
                               "median_calibration_seconds":median(r["calibration_seconds"] for r in rows)})
    consecutive = {}
    for variant in ("native","bounded_all","bounded_stem"):
        passed = []
        for seed in SECOND:
            treatment = "bounded_all" if variant == "native" else variant
            fields = ("native_f1","native_ce") if variant == "native" else ("treated_f1","treated_ce")
            epochs = [r for r in pairs if r["seed"] == seed and r["treatment"] == treatment and r["epoch"] in (3,4)]
            if len(epochs) == 2 and all(r[fields[0]] >= .985 and r[fields[1]] <= .07 for r in epochs):
                passed.append(seed)
        consecutive[variant] = passed
    output.mkdir(parents=True,exist_ok=True)
    write_csv(output/"SHADOW_PAIRS.csv",pairs)
    (output/"SHADOW_ANALYSIS.json").write_text(json.dumps({"verified_entries":count,"groups":groups,"pairs":pairs,
                                                          "e3_e4_passed_seeds":consecutive},indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"verified_entries":count,"pairs":len(pairs),"groups":groups,"e3_e4_passed_seeds":consecutive}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("raw","main_study","release","output"):
        parser.add_argument(label,type=Path)
    args=parser.parse_args()
    main(args.raw,args.main_study,args.release,args.output)
