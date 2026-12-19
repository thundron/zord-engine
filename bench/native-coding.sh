#!/usr/bin/env bash
# Keep the fixture's terminal newline; command substitution would drop it.
set -euo pipefail

if [[ $# != 5 && $# != 6 ]]; then
    printf 'Usage: %s BIN MODEL HPLE TOKENIZER OUT_DIR [ORACLE_JSONL]\n' "$0" >&2
    exit 2
fi
bin=$1 model=$2 hple=$3 tokenizer=$4 out=$5 oracle=${6-}
IFS= read -r -d '' prompt < "$(dirname "$0")/nano-coding-prompt.txt" || :
mkdir -p "$out"
for mode in greedy sam tree; do
    set --
    if [[ $mode != greedy ]]; then set -- --speculative "$mode"; fi
    "$bin" run --model "$model" --hple "$hple" --tokenizer "$tokenizer" \
        --prompt "$prompt" --ignore-eos --print-ids --max-tokens 64 "$@" > "$out/$mode.json"
    if [[ -n "$oracle" ]]; then
        jq -es --slurpfile got "$out/$mode.json" \
            'map(select(has("upstream"))) | length == 1 and .[0].match and (.[0].upstream | length) == 64 and .[0].upstream == $got[0]' "$oracle" >/dev/null
        printf '%s: 64/64 exact vs pinned v1.20.0 upstream\n' "$mode"
    fi
    "$bin" bench --model "$model" --hple "$hple" --tokenizer "$tokenizer" \
        --prompt "$prompt" --decode-tokens 64 --warmup 1 --runs 3 "$@" | tee "$out/$mode.log"
done
