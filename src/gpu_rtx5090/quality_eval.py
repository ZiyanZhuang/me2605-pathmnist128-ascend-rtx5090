#!/usr/bin/env python3
"""One-time held-out test comparison after validation-based method selection."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset-root", default=None,
                         help="MedMNIST directory holding the pinned pathmnist_128.npz archive")
    parser.add_argument("--reference-checkpoint", required=True)
    parser.add_argument("--candidate-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    root, source = Path(args.root), Path(args.source)
    sys.path.insert(0, str(source))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import numpy as np
    import torch
    import timm
    import yaml
    import medmnist
    from medmnist import INFO
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score, roc_auc_score
    from torch.utils.data import DataLoader
    from torchvision import transforms

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.dataset_root:
        config["data_path"] = args.dataset_root
    info = INFO[config["dataset"]]
    archive_path = Path(config["data_path"]) / f"{config['dataset']}_{config['img_size']}.npz"
    dataset_hash = sha256(archive_path)
    expected_dataset_hash = "7188079f004943aa2114118010d9be2f7df758ad226a547616dd2c36d9cbdbac"
    if dataset_hash != expected_dataset_hash:
        raise ValueError(f"Pinned PathMNIST archive hash mismatch: {dataset_hash}")
    classes = list(range(len(info["label"])))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model_meta = timm.create_model(config["architecture"], pretrained=False,
                                   num_classes=len(classes))
    mean, std = model_meta.default_cfg["mean"], model_meta.default_cfg["std"]
    total_padding = max(0, 224 - int(config["img_size"]))
    left = top = total_padding // 2
    right = bottom = total_padding - left
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
        transforms.Pad((left, top, right, bottom), fill=0, padding_mode="constant"),
    ])
    dataset_cls = getattr(medmnist, info["python_class"])
    test_dataset = dataset_cls(split="test", transform=transform, download=False,
                               as_rgb=True, size=config["img_size"], root=config["data_path"])
    loader = DataLoader(test_dataset, batch_size=int(config["batch_size_eval"]),
                        shuffle=False, num_workers=4)
    device = torch.device(config["device"])
    model = model_meta.to(device).eval()
    model.requires_grad_(False)
    records = []

    for label, checkpoint_path in (("reference", args.reference_checkpoint),
                                   ("candidate", args.candidate_checkpoint)):
        started = time.perf_counter()
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        y_true, y_prob = [], []
        with torch.inference_mode():
            for images, labels in loader:
                logits = model(images.to(device))
                y_prob.append(logits.softmax(dim=1).cpu().numpy())
                y_true.append(torch.squeeze(labels, 1).cpu().numpy())
        truth = np.concatenate(y_true).astype(np.int64)
        probability = np.concatenate(y_prob)
        predicted = probability.argmax(axis=1)
        confusion = confusion_matrix(truth, predicted, labels=classes)
        counts = confusion.sum(axis=1)
        recalls = np.divide(np.diag(confusion), counts,
                            out=np.zeros_like(counts, dtype=np.float64), where=counts != 0)
        record = {
            "label": label,
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256(checkpoint_path),
            "test_samples": int(len(truth)),
            "accuracy": float(accuracy_score(truth, predicted)),
            "macro_f1": float(f1_score(truth, predicted, labels=classes, average="macro",
                                       zero_division=0)),
            "auc_macro_ovr": float(roc_auc_score(truth, probability, labels=classes,
                                                multi_class="ovr", average="macro")),
            "class_counts": counts.astype(int).tolist(),
            "class_recalls": recalls.tolist(),
            "confusion_matrix": confusion.astype(int).tolist(),
            "inference_seconds": time.perf_counter() - started,
        }
        records.append(record)

    result = {
        "status": "completed",
        "test_used_for_arm_selection": False,
        "dataset": config["dataset"],
        "resolution": config["img_size"],
        "architecture": config["architecture"],
        "dataset_archive": str(archive_path),
        "dataset_sha256": dataset_hash,
        "class_names": [info["label"][str(i)] for i in classes],
        "records": records,
        "delta_candidate_minus_reference": {
            "accuracy_percentage_points": 100 * (records[1]["accuracy"] - records[0]["accuracy"]),
            "macro_f1_percentage_points": 100 * (records[1]["macro_f1"] - records[0]["macro_f1"]),
        },
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                                  encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
