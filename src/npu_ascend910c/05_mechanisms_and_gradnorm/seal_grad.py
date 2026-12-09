"""Verify the copied NPU preflight and bind the four-card release."""

from math import isclose
from pathlib import Path

from analyze_precision import read_json, require
from grad_norm import verify_trace
from input_cache import DATA_SHA, sha
from run_transition import save, validated_epoch

ROOT = Path(__file__).resolve().parent
SOURCE = ("train_long.py", "grad_norm.py", "input_cache.py", "state_probe.py", "transition_optimizer.py",
          "transition_rules.py", "run_transition.py", "run_precision_replication.py", "analyze_precision.py",
          "cache_pinned.json", "mechanisms.py", "campaign_design.py", "run_campaign.py", "launch_confirm.sh",
          "grad_preflight.sh", "CONTRACT.md", "check_grad_math.py", "GRAD_MATH.json", "GRAD_PREFLIGHT.sha256")


def manifest(root, file, *, complete=False):
    paths = set()
    for line in file.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        p = (root / name).resolve()
        require(p.is_relative_to(root.resolve()) and p not in paths and sha(p) == expected, f"File differs: {name}")
        paths.add(p)
    require(paths, "Empty manifest")
    if complete:
        require(paths == {f.resolve() for f in root.rglob("*") if f.is_file()} - {file.resolve()}, "Manifest coverage differs")
    return len(paths)


def write_hashes(path, files):
    path.write_bytes("".join(f"{sha(ROOT / name)}  {name}\n" for name in files).encode("ascii"))


def prove(pilot):
    files = manifest(pilot, pilot / "MANIFEST.sha256", complete=True)
    source = manifest(ROOT, pilot / "TRAINER.sha256")
    require((pilot / "terminal.txt").read_text().strip() == "exit_code=0", "NPU proof incomplete")
    parent = read_json(pilot / "prior_parent_receipt.json")
    receipts = {tag: read_json(pilot / tag / "receipt.json") for tag in ("monitor","q70")}
    evidence = {}
    for tag, raw in receipts.items():
        require(raw["device_name"] == "Ascend910_9382" and raw["visible_devices"] == 1 and
                raw["dataset_sha256"] == DATA_SHA and raw["seed"] == parent["seed"] and
                raw["loaded_checkpoint_sha256"] == parent["transition_checkpoint_sha256"] and
                raw["restored_digests"] == parent["saved_transition_digests"] and
                raw["timing_eligible"] == (tag == "monitor"), "Proof device or cold state differs")
        row, = raw["history"]
        require(row["epoch"] == 2 and row["training_edge"] == 224 and row["order_sha256"] ==
                receipts["monitor"]["history"][0]["order_sha256"], "Proof work differs")
        summary = verify_trace(row, tag)
        evidence[tag] = {"summary": summary, "thresholds": row["train/grad_norm"]["calibrated_thresholds"],
                         "proofs": row["train/grad_norm"]["post_proofs"], "validation": validated_epoch(row,0),
                         "checkpoint_sha256": raw["loaded_checkpoint_sha256"]}
    proofs = evidence["q70"]["proofs"]
    require({33,64,128,256}.issubset(x["step"] for x in proofs) and
            any(x["coefficient"] < 1 for x in proofs) and
            all(isclose(x["observed_post"],x["raw"]*x["coefficient"],rel_tol=3e-5,abs_tol=2e-6)
                for x in proofs), "No verified active clipping in the genuine proof")
    return {"source_manifest_sha256": sha(pilot / "MANIFEST.sha256"), "files_verified": files,
            "trainer_files_bound": source, "e2_receipts": evidence, "scope": "single-die engineering proof"}


if __name__ == "__main__":
    pilot = ROOT / "evidence/preflight_02"
    save(ROOT / "GRAD_PREFLIGHT.json", prove(pilot))
    write_hashes(ROOT / "GRAD_PREFLIGHT.sha256", ("GRAD_PREFLIGHT.json","evidence/preflight_02/MANIFEST.sha256"))
    write_hashes(ROOT / "RELEASE.sha256", SOURCE)
    print(f"{sha(ROOT/'RELEASE.sha256')}  RELEASE.sha256")
