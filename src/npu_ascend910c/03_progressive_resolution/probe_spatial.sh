#!/usr/bin/env bash
set -eo pipefail

release=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
base=$(dirname -- "$release")
runtime="$base/ascend_pathmnist_runtime_v1"
out=${1:?Provide a new qualification result directory}
export DATASET="$base/ascend_pathmnist_inputs_v1/pathmnist_128.npz"
export DECODED_DIR="$base/ascend_pathmnist_inputs_v1/decoded_trainval_v1"
export WEIGHTS="$base/ascend_pathmnist_smoke_20261202_103408Z/resnet18_a1_in1k.safetensors"
cd -- "$release"
sha256sum -c RELEASE.sha256
cmp "$DECODED_DIR/CACHE.json" cache_pinned.json
npu-smi info | grep 'No running processes found in NPU 0' >/dev/null
source ${ASCEND_WORKSPACE:-/path/to/ascend_workspace}
export PYTHONNOUSERSITE=1 ASCEND_RT_VISIBLE_DEVICES=1 TASK_QUEUE_ENABLE=2
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$runtime/site:$ASCEND_HOME_PATH/python/site-packages:$ASCEND_HOME_PATH/opp/built-in/op_impl/ai_core/tbe"
mkdir -m 700 -- "$out"
npu-smi info -m > "$out/topology.txt"
cp -- RELEASE.sha256 "$out/RELEASE.sha256"
status=1
trap 'echo "exit_code=$status" > "$out/terminal.txt"; (cd "$out"; find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum) > "$out/MANIFEST.sha256"' EXIT

for edge in 224 160 192; do
    code=0
    cmd=(python3 -S -B -u "$release/train_long.py" --arm bf16-deferred --adamw fused
         --input-layout mmap --batch-path resident --decoded-dir "$DECODED_DIR" --dataset "$DATASET"
         --weights "$WEIGHTS" --seed 2026120800 --out "$out/edge_$edge"
         --training-edge "$edge" --mode full --epochs 1 --verify-input)
    timeout 240s "${cmd[@]}" > "$out/edge_$edge.log" 2>&1 || code=$?
    printf '%s\t%s\n' "$edge" "$code" | tee -a "$out/exits.tsv"
    if [[ "$edge" == 224 && "$code" != 0 ]]; then
        tail -n 12 "$out/edge_$edge.log"
        exit 1
    fi
done
status=0
