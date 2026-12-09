#!/usr/bin/env python3
import argparse
import hashlib
import json
from pathlib import Path
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("--output")
    args = parser.parse_args()
    ref = torch.load(args.reference, map_location="cpu", weights_only=True)
    cand = torch.load(args.candidate, map_location="cpu", weights_only=True)
    if ref.keys() != cand.keys():
        raise ValueError("State-dict keys differ")
    differences = [float((ref[k] - cand[k]).abs().max()) for k in ref]
    identical = all(torch.equal(ref[k], cand[k]) for k in ref)
    def sha256(path):
        digest = hashlib.sha256()
        with open(path, "rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    result = {
        "reference": str(Path(args.reference)),
        "candidate": str(Path(args.candidate)),
        "reference_sha256": sha256(args.reference),
        "candidate_sha256": sha256(args.candidate),
        "tensors": len(differences),
        "all_tensor_values_equal": identical,
        "max_abs_difference": max(differences, default=0.0),
    }
    rendered = json.dumps(result, indent=2, sort_keys=True)
    print(rendered)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
