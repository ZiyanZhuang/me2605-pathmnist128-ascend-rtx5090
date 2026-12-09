#!/usr/bin/env bash
set -eo pipefail

release=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
data=${DATASET:?Provide the verified archive path}
weights=${WEIGHTS:?Provide the verified model weights path}
run_root=${RUN_ROOT:?Provide a fresh run directory}
ordinal=${PAIR_DEVICE:?Provide an assigned logical device before masking}
phase=${1:?Use screen, profiles or replicate}
seed=${2:-9930641}
order=${3:-forward}
export ASCEND_RT_VISIBLE_DEVICES="$ordinal"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
source "${CANN_ENV:?Provide the course CANN set_env.sh}"
export PYTHONPATH="${PAIR_DEPS:?Provide the personal Python dependencies}${PYTHONPATH:+:$PYTHONPATH}"
cd "$release"
sha256sum -c --quiet RELEASE.sha256
mkdir -m 700 -- "$run_root"
printf 'phase=%s\nseed=%s\nrequested_device=%s\norder=%s\n' \
    "$phase" "$seed" "$ordinal" "$order" > "$run_root/launch.txt"
npu-smi info -l > "$run_root/topology.txt"
printf 'tag\texit_code\n' > "$run_root/exits.tsv"

failure=0
run_arm() {
    local tag=$1 arm=$2 mode=$3 profile=$4 status=0
    shift 4
    printf 'Starting %s\n' "$tag"
    timeout 1200s python3 -u train_short.py --mode "$mode" --arm "$arm" --profile "$profile" \
        --weights "$weights" --dataset "$data" --seed "$seed" --out "$run_root/$tag" "$@" \
        > "$run_root/$tag.log" 2>&1 || status=$?
    printf '%s\t%s\n' "$tag" "$status" >> "$run_root/exits.tsv"
    printf 'Finished %s with status %s\n' "$tag" "$status"
    if (( status != 0 )); then
        tail -n 18 "$run_root/$tag.log"
        failure=1
    fi
}

screen_timing() {
    run_arm timing_1_fp32 fp32-deferred short wall --steps 80
    run_arm timing_1_bf16 bf16-deferred short wall --steps 80
    run_arm timing_2_bf16 bf16-deferred short wall --steps 80
    run_arm timing_2_fp32 fp32-deferred short wall --steps 80
}

quality_pair() {
    if [[ "$order" == reverse ]]; then
        run_arm quality_bf16 bf16-deferred full wall --epochs 2
        run_arm quality_fp32 fp32-deferred full wall --epochs 2
    else
        run_arm quality_fp32 fp32-deferred full wall --epochs 2
        run_arm quality_bf16 bf16-deferred full wall --epochs 2
    fi
}

case "$phase" in
    screen) screen_timing; quality_pair ;;
    profiles)
        run_arm base_l0 fp32-deferred short l0 --steps 80
        run_arm base_l1 fp32-deferred short l1 --steps 80
        ;;
    replicate) quality_pair ;;
    *) echo "Unsupported phase: $phase" >&2; exit 2 ;;
esac

printf 'exit_code=%s\n' "$failure" > "$run_root/terminal.txt"
(
    cd -- "$run_root"
    find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 -r sha256sum
) > "$run_root/MANIFEST.sha256"
exit "$failure"
