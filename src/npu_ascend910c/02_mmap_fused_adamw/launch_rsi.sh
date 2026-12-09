#!/usr/bin/env bash
set -eo pipefail

release=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
base=$(dirname -- "$release")
runtime="$base/ascend_pathmnist_runtime_v1"
out=${1:?Provide a fresh four-card attempt directory}
export DATASET="$base/ascend_pathmnist_inputs_v1/pathmnist_128.npz"
export DECODED_DIR="$base/ascend_pathmnist_inputs_v1/decoded_trainval_v1"
export WEIGHTS="$base/ascend_pathmnist_smoke_20261202_103408Z/resnet18_a1_in1k.safetensors"

cd -- "$release"
sha256sum -c RELEASE.sha256
sha256sum -c PREFLIGHT.sha256
test "$(sha256sum train_rsi.py | cut -d' ' -f1)" = "$(cat preflight_02/TRAINER.sha256)"
(cd -- "$runtime" && sha256sum -c VALIDATED.sha256)
test -s "$base/ascend_pathmnist_inputs_v1/DATASET.receipt.json"
source ${ASCEND_WORKSPACE:-/path/to/ascend_workspace}
export PYTHONNOUSERSITE=1
export PYTHONPATH="$runtime/site:$ASCEND_HOME_PATH/python/site-packages:$ASCEND_HOME_PATH/opp/built-in/op_impl/ai_core/tbe"
python3 -S -B - "$runtime/RUNTIME.json" <<'PY'
import json
import platform
import sys
import sysconfig

with open(sys.argv[1], encoding="utf-8") as stream:
    expected = json.load(stream)
actual = (platform.machine(), sysconfig.get_config_var("SOABI"))
if actual != (expected["architecture"], expected["soabi"]):
    raise SystemExit("Worker Python ABI differs from the validated runtime")
print("Worker Python ABI:", *actual, flush=True)
PY
exec python3 -S -B -u "$release/run_rsi.py" "$out"
