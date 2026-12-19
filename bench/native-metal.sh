#!/usr/bin/env bash
# Serial runs on an otherwise idle Metal device. Accepts both the 1.21.1 and later binaries.
set -euo pipefail

if [[ $# != 4 ]]; then
    printf 'Usage: %s BIN MODEL HPLE OUT_DIR\n' "$0" >&2
    exit 2
fi
bin=$1 model=$2 hple=$3 out=$4
fixture=$(dirname "$0")/nano-seed42.csv
mkdir -p "$out"
"$bin" --version | tee "$out/version.log"
"$bin" info | tee "$out/info.log"
for n in 64 256; do
    ids=$(cut -d, -f1-"$n" "$fixture")
    for bits in 16 8 6; do
        # Stage profiling has separate replays; never include them in decode timing.
        set --
        if [[ $n == 64 ]]; then set -- --profile; fi
        "$bin" bench --model "$model" --hple "$hple" --prompt-ids "$ids" \
            --decode-tokens 64 --warmup 1 --runs 3 --lm-head-bits "$bits" "$@" \
            | tee "$out/b1-$n-$bits.log"
    done
done
for n in 32 64; do
    ids=$(cut -d, -f1-"$n" "$fixture")
    for bits in 16 8; do
        "$bin" bench --model "$model" --hple "$hple" --batch-size 4 --prompt-ids "$ids" \
            --decode-tokens "$n" --warmup 1 --runs 3 --lm-head-bits "$bits" \
            | tee "$out/b4-$n-$bits.log"
    done
done
