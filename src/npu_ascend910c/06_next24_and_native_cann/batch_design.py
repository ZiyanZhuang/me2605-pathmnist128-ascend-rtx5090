"""Repartition the training permutation while preserving its exact sample support."""

from ast import literal_eval
from collections import Counter
from hashlib import sha256
from math import fsum
from pathlib import Path
from random import Random


def read_locked_labels(path, expected, size):
    blob = Path(path).read_bytes()
    if sha256(blob).hexdigest() != expected or blob[:8] != b"\x93NUMPY\x01\x00":
        raise ValueError("Label checksum or format differs from the frozen input")
    length = int.from_bytes(blob[8:10],"little")
    header = literal_eval(blob[10:10+length].decode("ascii"))
    labels = blob[10+length:]
    if header["descr"] != "|u1" or header["shape"] not in ((size,), (size,1)) or len(labels) != size or set(labels) != set(range(9)):
        raise ValueError("Unexpected label population")
    return labels


def proportional_order(order, labels, seed):
    """Sort independently shuffled per-class queues on fractional population rank."""
    queues = [[] for _ in range(9)]
    for i in order:
        queues[labels[i]].append(i)
    random = Random(seed)
    scored = []
    for queue in queues:
        phase = random.random()
        size = len(queue)
        scored.extend(((rank+phase)/size, index) for rank,index in enumerate(queue))
    scored.sort()
    return [index for _,index in scored]


def batch_telemetry(order, labels, full=64):
    n = len(order)
    counts = Counter(labels)
    p = [counts[c]/len(labels) for c in range(9)]
    by_batch, tail = [], None
    for start in range(0,n,full):
        sample = order[start:start+full]
        c = Counter(labels[i] for i in sample)
        delta = fsum((c[label]/len(sample)-p[label])**2 for label in range(9))
        if len(sample) == full:
            by_batch.append(delta)
        else:
            tail = {"size":len(sample),"counts":[c[i] for i in range(9)],"l2_frequency_error":delta}
    expected_full = (1-fsum(x*x for x in p))*(len(labels)-full)/(full*(len(labels)-1))
    return {"full_batches":len(by_batch),"mean_full_frequency_error":fsum(by_batch)/len(by_batch),
            "maximum_full_frequency_error":max(by_batch),"expected_random_full_frequency_error":expected_full,
            "tail":tail}
