#!/usr/bin/env bash

set -uo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir"

runs="${RUNS:-1}"
steps="${STEPS:-100}"
measure_energy="${MEASURE_ENERGY:-0}"
if [[ ! "$runs" =~ ^[1-9][0-9]*$ ]]; then
    printf 'RUNS must be a positive integer.\n' >&2
    exit 2
fi
if [[ ! "$steps" =~ ^[1-9][0-9]*$ ]]; then
    printf 'STEPS must be a positive integer.\n' >&2
    exit 2
fi
if [[ "$measure_energy" != 0 && "$measure_energy" != 1 ]]; then
    printf 'MEASURE_ENERGY must be 0 or 1.\n' >&2
    exit 2
fi
if [[ "$measure_energy" == 1 ]]; then
    if ! command -v sudo >/dev/null 2>&1; then
        printf 'sudo is required when MEASURE_ENERGY=1.\n' >&2
        exit 2
    fi
    sudo -v || exit 2
fi

sizes=(256 512 1024 2048 4096 8192)
datatypes=(fp32 fp16)
devices=(cpu gpu npu)
failures=0

for size in "${sizes[@]}"; do
    for datatype in "${datatypes[@]}"; do
        model_file="$script_dir/nbody${size}_model_${datatype}.xml"
        if [[ ! -f "$model_file" ]]; then
            printf '\n[SKIP] Missing N-Body model: %s\n' "$model_file"
            continue
        fi
        for device in "${devices[@]}"; do
            printf '\n[INFO] Running %s N-Body %s (%s steps, %s runs)\n' \
                "$device" "$size" "$steps" "$runs"
            if [[ "$measure_energy" == 1 ]] && ! sudo -v; then
                printf '[ERROR] Could not refresh sudo authorization for RAPL reads.\n' >&2
                failures=$((failures + 1))
                continue
            fi
            if ! python3 "$script_dir/executeOpenVINO.py" \
                "$size" "$steps" "$runs" "$datatype" "$device"; then
                printf '[ERROR] Failed: %s %s %s\n' "$device" "$size" "$datatype" >&2
                failures=$((failures + 1))
            fi
        done
    done
done

if (( failures > 0 )); then
    printf '\n[ERROR] %d N-Body run(s) failed.\n' "$failures" >&2
    exit 1
fi

printf '\n+++ All N-Body runs completed +++\n'
