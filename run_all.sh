#!/usr/bin/env bash
# Score every CSV in LOGDIR against the baseline; write everything to ONE file,
# each log under its own header.   Usage: ./run_all.sh [analyzer options]

LOGDIR="${LOGDIR:-$HOME/aimlog/log_data_anonymized}"                  # logs to score
BASEDIR="${BASEDIR:-$HOME/aimlog/baseline_data/Instagib_Anonymized/}" # legitimate-only logs
OUT="${OUT:-$HOME/aimlog/aimlog_results/Anonymized/aimlog_results_$(date +%Y%m%d_%H%M).txt}"

HERE="$(cd "$(dirname "$0")" && pwd)"
mapfile -t BASELINE < <(find "$BASEDIR" -name '*.csv' | sort)
[ "${#BASELINE[@]}" -eq 0 ] && { echo "no baseline CSVs in $BASEDIR"; exit 1; }

{
  echo "run: $(date)"
  echo "analyzer sha256: $(sha256sum "$HERE/aimlog_analyze.py" | cut -d' ' -f1)"
  echo "baseline files: ${#BASELINE[@]}"
  echo "extra options: $*"
  echo
  while IFS= read -r f; do
    echo "=================================================================="
    echo "LOG: ${f#"$PWD"/}"
    echo "=================================================================="
    python3 "$HERE/aimlog_analyze.py" score "$f" --baseline "${BASELINE[@]}" "$@" 2>&1
    echo
  done < <(find "$LOGDIR" -maxdepth 1 -name '*.csv' | sort)
} > "$OUT"

echo "saved to $OUT"
