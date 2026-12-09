"""Build and verify a train/validation NPY cache from the frozen archive."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from zipfile import ZipFile

DATA_SHA = "7188079f004943aa2114118010d9be2f7df758ad226a547616dd2c36d9cbdbac"
KEYS = ("train_images", "train_labels", "val_images", "val_labels")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build(archive_path, destination):
    started = time.perf_counter()
    if sha(archive_path) != DATA_SHA:
        raise ValueError("Input archive does not match the locked SHA-256")
    destination.mkdir(mode=0o700)
    files = {}
    with ZipFile(archive_path) as archive:
        for key in KEYS:
            member = key + ".npy"
            digest = hashlib.sha256()
            with archive.open(member) as source, (destination / member).open("xb") as out:
                for chunk in iter(lambda: source.read(8 << 20), b""):
                    out.write(chunk)
                    digest.update(chunk)
                out.flush()
                os.fsync(out.fileno())
            size = (destination / member).stat().st_size
            if size != archive.getinfo(member).file_size:
                raise RuntimeError(f"Incomplete extract: {member}")
            files[key] = {"sha256": digest.hexdigest(), "bytes": size}
    receipt = {"dataset_sha256": DATA_SHA, "members": files,
               "build_seconds": time.perf_counter() - started}
    pending = destination / "CACHE.json.pending"
    pending.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    pending.rename(destination / "CACHE.json")
    print(json.dumps(receipt), flush=True)


class MappedArchive:
    def __init__(self, root, numpy):
        self.root = root
        self.numpy = numpy
        self.receipt = json.loads((root / "CACHE.json").read_text(encoding="utf-8"))
        if self.receipt["dataset_sha256"] != DATA_SHA or set(self.receipt["members"]) != set(KEYS):
            raise ValueError("Cache manifest does not match the locked train/validation input")

    def __getitem__(self, key):
        expected = self.receipt["members"][key]
        path = self.root / f"{key}.npy"
        if path.stat().st_size != expected["bytes"] or sha(path) != expected["sha256"]:
            raise ValueError(f"Cache member checksum mismatch: {key}")
        # Copy-on-write maps preserve the file while supporting torch.from_numpy.
        return self.numpy.load(path, mmap_mode="c", allow_pickle=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    build(args.archive, args.destination)
