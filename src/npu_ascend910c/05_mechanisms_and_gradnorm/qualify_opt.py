"""Check real NPU intervention semantics on an assigned die before the timed campaign."""

from math import isclose, isfinite
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

from analyze_precision import read_json, require
from grad_norm import verify_trace
from input_cache import DATA_SHA, sha
from run_opt import Optimization, main as campaign_main
from run_precision_replication import physical_map, visible_allocation
from run_transition import save, validated_epoch
from transition_control import verify_controls

ROOT = Path(__file__).resolve().parent


def verify_manifest(root, path, complete=False):
    seen = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        expected,name = line.split("  ",1)
        actual = (root/name).resolve()
        require(actual.is_relative_to(root.resolve()) and actual not in seen and sha(actual)==expected,
                f"Checksum differs for {name}")
        seen.add(actual)
    if complete:
        require(seen == {p.resolve() for p in root.rglob("*") if p.is_file() and not p.name.startswith(".__dpc")}
                - {path.resolve()},f"Manifest coverage differs in {root.name}")
    return len(seen)


def prove(path):
    terminal = path/"terminal.txt"
    require(terminal.read_text().strip()=="exit_code=0","Optimization preflight did not finish")
    files = verify_manifest(path,path/"MANIFEST.sha256",True)
    bound = verify_manifest(ROOT,path/"TRAINER.sha256")
    profile = {}
    for edge in (160,224):
        raw = read_json(path/f"component_{edge}/receipt.json")
        row, = raw["history"]
        entries = row["component_timing_ms"]
        require(not raw["timing_eligible"] and raw["dataset_sha256"]==DATA_SHA and
                raw["device_name"]=="Ascend910_9382" and raw["visible_devices"]==1 and
                (row["training_edge"],row["updates"],row["examples"],len(entries))==(edge,84,5376,16),
                "Preflight component workload differs")
        keys = ("input","forward_loss","backward","optimizer")
        for values in entries:
            require(all(isfinite(x) and x >= 0 for x in values.values()) and values["whole"]>0 and
                    isclose(sum(values[k] for k in keys),values["whole"],abs_tol=.02),"NPU events do not reconcile")
        profile[edge] = {"medians_ms":{k:median(r[k] for r in entries) for k in (*keys,"whole")},
                         "fractions_of_pooled_device_span":{k:sum(r[k] for r in entries)/sum(r["whole"] for r in entries)
                                                           for k in keys},
                         "profiled_steps":len(entries),"scope":"short warmed NPU event spans; not deployment timing"}
    previous = read_json(path/"parent_receipt.json")
    verified = {}
    for name,lr,moment in (("ramp_half","ramp55","half"),("rms32_project","rms32","project"),("rms64","rms64","native")):
        raw = read_json(path/name/"receipt.json")
        row, = raw["history"]
        require(raw["dataset_sha256"]==DATA_SHA and raw["device_name"]=="Ascend910_9382" and raw["visible_devices"]==1 and
                raw["loaded_checkpoint_sha256"]==previous["transition_checkpoint_sha256"] and
                raw["restored_digests"]==previous["saved_transition_digests"] and
                raw["campaign"]["lr_policy"]==lr and raw["campaign"]["first_moment"]==moment and
                (row["epoch"],row["training_edge"])==(2,224),"Intervention did not use the expected cold branch")
        verify_trace(row,"monitor")
        verify_controls(row,raw["campaign"])
        control = row["transition_control"]
        verified[name] = {"learning_rate":control["learning_rate"],"moment":control["moment"],
                          "block_rms": control["block_rms"],"validation":validated_epoch(row,0)}
    return {"qualified":True,"source_manifest_sha256":sha(path/"MANIFEST.sha256"),"files_verified":files,
            "bound_training_files":bound,"component_profiles":profile,"interventions":verified,
            "scope":"one assigned die; timing-isolated engineering qualification"}


def launcher(out):
    import torch
    import torch_npu

    topology = subprocess.run(["npu-smi","info","-m"],text=True,capture_output=True,check=True).stdout
    groups = visible_allocation(physical_map(topology),torch.npu.device_count())
    preflight = out.with_name(out.name+"_preflight")
    require(not preflight.exists(),"Optimization proof directory already exists")
    subprocess.run(["bash",str(ROOT/"opt_preflight.sh"),str(preflight),str(groups[0][0]["logical_device"])],check=True,
                   timeout=1700)
    admission = prove(preflight)
    receipt = out.with_name(out.name+"_admission.json")
    save(receipt,{**admission,"assigned_cards":groups})
    os.environ["OPT_PREFLIGHT_RECEIPT"] = str(receipt)
    campaign_main(out,Optimization)


if __name__ == "__main__":
    launcher(Path(sys.argv[1]).resolve())
