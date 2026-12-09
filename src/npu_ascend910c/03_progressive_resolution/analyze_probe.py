"""Read all input-geometry qualification runs and determine four-card admission."""

import argparse
import json
from pathlib import Path

from analyze_precision import read_json, require, validate_manifest, validated_metrics
from input_cache import DATA_SHA, sha

ARMS = {"A": (224, 0), "B": (160, 0), "C": (192, 0), "D": (160, 4)}
SPLIT = {"validation_samples": 10004, "validation_classes": 9}


def summarize(root):
    validate_manifest(root)
    exits = {int(key): int(value) for key, value in (
        line.split("\t") for line in (root / "exits.tsv").read_text().splitlines())}
    require(set(exits) == {224, 160, 192} and exits[224] == 0, "Incomplete reference probe")
    reference = read_json(root / "edge_224" / "receipt.json")
    left = reference["history"][0]
    rows = {}
    admitted = []
    for arm in "ABC":
        edge, _ = ARMS[arm]
        if exits[edge]:
            rows[arm] = {"exit_code": exits[edge]}
            continue
        data = read_json(root / f"edge_{edge}" / "receipt.json")
        entry, = data["history"]
        require((data["dataset_sha256"], data["seed"], data["training_edge"], data["evaluation_edge"],
                 data["visible_devices"], data["mode"], entry["training_edge"]) ==
                (DATA_SHA, 2026120800, edge, 224, 1, "full", edge), "Probe binding differs")
        for fixed in ("initial_head_sha256", "optimizer", "weights_sha256", "normalization",
                      "cache_manifest_sha256", "recipe", "env", "batch_path"):
            require(data[fixed] == reference[fixed], f"{arm}: paired {fixed} differs")
        require((entry["updates"], entry["examples"], entry["last_batch"], entry["order_sha256"]) ==
                (1407, 89996, 12, left["order_sha256"]), "Probe update count or sample order differs")
        parity = data["input_verification_max_abs"]
        names = {"train_64", "train_12", "validation_256", "validation_20"}
        if edge != 224:
            names.update(("train_center_64", "train_center_12"))
        require(set(parity) == names and max(parity.values()) <= 2e-6, "Probe numerical checks differ")
        validation = validated_metrics(entry, SPLIT)
        speedup = left["training_loop_seconds"] / entry["training_loop_seconds"]
        rows[arm] = {"edge": edge, "loop_seconds": entry["training_loop_seconds"],
                     "validation_seconds": entry["validation_seconds"], "loop_speedup": speedup,
                     "epochs": 1, "macro_f1": validation["macro_f1"], "ce": validation["ce"],
                     "peak_npu_allocated_bytes": data["peak_npu_allocated_bytes"]}
        if arm != "A" and speedup >= 1.10:
            admitted.append(arm)
    if "B" in admitted:
        admitted.append("D")
    return {"arms": rows, "promoted_to_confirmation": admitted,
            "probe_manifest_sha256": sha(root / "MANIFEST.sha256")}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("probe", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    args.out.write_text(json.dumps(summarize(args.probe), indent=2, allow_nan=False) + "\n", encoding="utf-8")
