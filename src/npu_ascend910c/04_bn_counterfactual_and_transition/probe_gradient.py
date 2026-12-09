"""Measure paired layer-level gradient shifts at fixed E1 weights on Ascend."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess
import sys

from analyze_precision import read_json, require
from input_cache import MappedArchive, sha
from run_precision_replication import manifest, physical_map, visible_allocation
from run_transition import SECOND, save
from state_probe import LAYERS, fingerprint
from train_long import TRAIN_BATCH, TRAIN_SIZE, load_split

HERE = Path(__file__).resolve().parent


def worker(out, source, seed):
    import numpy as np
    import timm
    import torch
    import torch_npu

    torch.npu.set_device(0)
    device = "npu:0"
    torch.npu.conv.allow_hf32 = False
    torch.npu.matmul.allow_hf32 = False
    parent = read_json(source/"receipt.json")
    checkpoint = source/"transition.pt"
    expected = parent["transition_checkpoint_sha256"]
    require(sha(checkpoint) == expected, "Wrong parent checkpoint")
    payload = torch.load(checkpoint,map_location="cpu",weights_only=True)
    require(payload["epoch"] == 1 and payload["context"]["seed"] == seed, "Wrong parent E1 seed")
    model = timm.create_model("resnet18.a1_in1k",pretrained=False,num_classes=9)
    model.load_state_dict(payload["state"]["model"],strict=True)
    expected_model = parent["saved_transition_digests"]["model"]
    model.to(device).train()
    require(fingerprint(dict(model.state_dict()),torch) == expected_model, "Parent model digest differs")
    torch.set_rng_state(payload["state"]["cpu_rng"])
    torch.npu.set_rng_state(payload["state"]["npu_rng"],device)
    del payload
    data = MappedArchive(Path(os.environ["DECODED_DIR"]),np)
    require(data.receipt["dataset_sha256"] == parent["dataset_sha256"], "Gradient data differs")
    images,labels = (t.to(device) for t in load_split(data,"train",TRAIN_SIZE,np,torch))
    mean = torch.tensor(parent["normalization"]["mean"],dtype=torch.float32,device=device).view(1,3,1,1)
    std = torch.tensor(parent["normalization"]["std"],dtype=torch.float32,device=device).view(1,3,1,1)
    ids = torch.randperm(TRAIN_SIZE,generator=torch.Generator().manual_seed(seed+120000))[:16*TRAIN_BATCH]
    chosen = dict(model.named_parameters())
    buffers = [(b,b.clone()) for b in model.buffers()]
    records = []
    loss = torch.nn.CrossEntropyLoss()
    try:
        for index,batch in enumerate(ids.split(TRAIN_BATCH)):
            index_on_device = batch.to(device)
            x = images.index_select(0,index_on_device).permute(0,3,1,2).contiguous().float().div_(255)
            x = (x-mean)/std
            y = labels.index_select(0,index_on_device)
            order = (160,224) if (seed+index)%2 else (224,160)
            rng = torch.npu.get_rng_state(device)
            views = {}
            for edge in order:
                torch.npu.set_rng_state(rng,device)
                model.zero_grad(set_to_none=True)
                pad = (edge-128)//2
                padded = torch.nn.functional.pad(x,(pad,pad,pad,pad))
                with torch.autocast(device_type="npu",dtype=torch.bfloat16):
                    logits = model(padded)
                    require(logits.dtype == torch.bfloat16, "Gradient probe precision differs")
                    value = loss(logits,y)
                value.backward()
                squared = {name:chosen[name].grad.detach().square().mean().item() for name in LAYERS}
                views[str(edge)] = {"training_ce":value.item(),"mean_squared_gradient":squared}
            records.append({"batch":index+1,"size":TRAIN_BATCH,"order":order,
                            "ids_sha256":hashlib.sha256(batch.numpy().tobytes()).hexdigest(),"views":views})
    finally:
        with torch.no_grad():
            for live,original in buffers:
                live.copy_(original)
        model.zero_grad(set_to_none=True)
    require(fingerprint(dict(model.state_dict()),torch) == expected_model, "Gradient probe changed the model state")
    save(out,{"seed":seed,"device_name":torch.npu.get_device_name(0),"visible_devices":torch.npu.device_count(),
              "checkpoint_sha256":expected,"model_sha256":expected_model,"dataset_sha256":parent["dataset_sha256"],
              "state_restored":True,"optimizer_updates":0,"batches":records,"test_split_used":False})


def run_seed(out, original, item):
    seed,die = item["seed"],item["die"]
    env = os.environ.copy()
    env.update(ASCEND_RT_VISIBLE_DEVICES=str(die["logical_device"]),TASK_QUEUE_ENABLE="2",
               OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4")
    source = original/f"followup/seed_{seed}/parent"
    cmd = [sys.executable,"-S","-B","-u",str(Path(__file__).resolve()),str(out/f"seed_{seed}.json"),str(source),str(seed)]
    with (out/f"seed_{seed}.log").open("wb") as log:
        try:
            result = subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=400).returncode
        except subprocess.TimeoutExpired:
            result = 124
    return {"seed":seed,"exit_code":result}


def main(out, original):
    import torch
    import torch_npu

    out.mkdir(mode=0o700)
    code = 1
    try:
        topology = subprocess.run(["npu-smi","info","-m"],text=True,capture_output=True,check=True).stdout
        (out/"topology.txt").write_text(topology,encoding="utf-8")
        groups = visible_allocation(physical_map(topology),torch.npu.device_count())
        allocation = [{"seed":s,"die":g[0],"partner":g[1]} for s,g in zip(SECOND,groups)]
        save(out/"allocation.json",allocation)
        (out/"GRADIENT_RELEASE.sha256").write_bytes((HERE/"GRADIENT_RELEASE.sha256").read_bytes())
        with ThreadPoolExecutor(max_workers=4) as pool:
            tasks = [pool.submit(run_seed,out,original,item) for item in allocation]
            exits = [task.result() for task in tasks]
        save(out/"worker_exits.json",exits)
        require(all(e["exit_code"] == 0 for e in exits),"Gradient worker failed")
        save(out/"COMPLETION.json",{"seed_count":4,"batch_pairs":64,"test_split_used":False})
        code = 0
    finally:
        (out/"terminal.txt").write_text(f"exit_code={code}\n",encoding="utf-8")
        manifest(out)
    return code


if __name__ == "__main__":
    first,second = Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve()
    if len(sys.argv) == 4:
        worker(first,second,int(sys.argv[3]))
    else:
        raise SystemExit(main(first,second))
