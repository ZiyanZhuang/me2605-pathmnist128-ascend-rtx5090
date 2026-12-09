"""Independently recompute the backend-native screen from original worker receipts."""
import argparse
import json
from math import isclose
from pathlib import Path
from statistics import median

from analyze_locked_geometry import read

POLICIES = ("ascend-internal", "ascend-blocked-input")


def replay(probes, checkpoint, tag, batch, updates):
    exit_receipt = read(probes / f"{tag}.exit.json")
    if exit_receipt["exit_code"]:
        return exit_receipt["exit_code"], None
    raw = read(probes / tag / "receipt.json")
    epoch, = raw["history"]
    if (raw["loaded_checkpoint_sha256"] != checkpoint or raw["timing_eligible"]
            or raw["visible_devices"] != 1
            or (epoch["epoch"], epoch["training_edge"], epoch["last_batch"], epoch["updates"])
            != (2, 224, batch, updates)):
        raise ValueError(f"Native diagnostic receipt changed its checkpoint or measurement boundary: {tag}")
    return 0, raw


def diagnostics(a, b, policy, batch):
    x, y = (raw["history"][0]["update_probes"][0] for raw in (a, b))
    if [len(v) for v in x["logits"]] != [len(v) for v in y["logits"]]:
        raise ValueError("Native probe arrays have different shapes")
    delta = max(abs(f-g) for xs, ys in zip(x["logits"], y["logits"]) for f, g in zip(xs, ys))
    tolerance = .05 + .01*max(abs(f) for row in x["logits"] for f in row)
    return {
        "batch": batch,
        "matched_state": a["restored_digests"] == b["restored_digests"],
        "same_image": x["input_sha256"] == y["input_sha256"],
        "same_ids": x["ids_sha256"] == y["ids_sha256"],
        "actual_format": y["input_npu_format"],
        "format_correct": policy != "ascend-blocked-input" or y["input_npu_format"] == 3,
        "max_logit_difference": delta, "max_logit_tolerance": tolerance,
        "loss_difference": abs(x["loss"] - y["loss"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    recorded = read(args.raw / "NATIVE_FORMAT_PROOF.json")
    parent = args.raw / "01_native_parent_control"
    stage = read(parent / "RESULT.json")
    by_seed = {row["seed"]: row for row in recorded["records"]}
    seeds = read(parent / "PLAN.json")["allocation"]
    if len(seeds) != 4 or len({row["die"]["physical_card"] for row in seeds}) != 4:
        raise ValueError("Native screen did not bind to four physical cards")
    out = []
    for setup in seeds:
        ident = setup["seed"]
        subdir = f"seed_{ident}"
        checkpoint = read(parent / stage["attempt"] / subdir / "parent/receipt.json")["transition_checkpoint_sha256"]
        probes = args.raw / "native_layout_probe" / subdir
        captures = {}
        for key in ("none", *POLICIES):
            captures[key] = {
                "wall": replay(probes, checkpoint, f"224_b64_wall_{key}_wall", 64, 128),
                "64": replay(probes, checkpoint, f"224_b64_taps_{key}_proof", 64, 48),
                "12": replay(probes, checkpoint, f"224_b12_taps_{key}_proof", 12, 48),
            }
        for policy in POLICIES:
            base, branch = captures["none"], captures[policy]
            expected = by_seed[ident]["candidates"][policy]
            exits = [value[0] for group in (base, branch) for value in group.values()]
            route = {"seed": ident, "physical_card": setup["die"]["physical_card"], "policy": policy,
                     "input_check": False, "exits": exits}
            if not any(exits):
                row0, row1 = (r["wall"][1]["history"][0] for r in (base, branch))
                ratio = row0["seconds_per_measured_update"] / row1["seconds_per_measured_update"]
                details = [diagnostics(base[str(n)][1], branch[str(n)][1], policy, n) for n in (64, 12)]
                checks = ("matched_state", "same_image", "same_ids", "format_correct")
                qualified = all(all(d[k] for k in checks) and d["loss_difference"] <= .005
                                and d["max_logit_difference"] <= d["max_logit_tolerance"] for d in details)
                route.update(input_check=qualified, timing_ratio=ratio, details=details)
                if not isclose(ratio, expected["timing_ratio"], rel_tol=1e-12) or details != expected["details"]:
                    raise ValueError(f"Native check or time differs for {ident} and {policy}")
            if route["input_check"] != expected["input_check"]:
                raise ValueError(f"Native validity differs for {ident} and {policy}")
            out.append(route)
    accepted = {}
    for policy in POLICIES:
        group = [row for row in out if row["policy"] == policy]
        if len(group) == 4 and all(row["input_check"] for row in group):
            ratios = [row["timing_ratio"] for row in group]
            if median(ratios) >= 1.05 and sum(r > 1 for r in ratios) >= 3:
                accepted[policy] = median(ratios)
    if accepted != recorded["qualified"]:
        raise ValueError("Native short-run verdict differs")
    args.output.write_text(json.dumps({"records": out, "qualified": accepted}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"paths": len(out), "qualified": accepted}))


if __name__ == "__main__":
    main()
