#!/usr/bin/env bash
#
# synthetic.sh -- the synthetic suite behind six of the article's numbers (Methods, Testing on
# synthetic data).
#
# The suite keeps the analysis panel as it is (every vignette's place, time, sub-swath, pass,
# platform and wind) and replaces the expert verdicts with positives drawn from known rates; each
# replicate then runs the stages' own estimator and tests. Positives are drawn clustered by datatake
# pass and cell-month, as the archive's are, with the effects in
# analysis/seasonal/synthetic/clustering.json. It reads the panel and the band cycles of a finished
# run of reproduce.sh, so run that first:
#
#     bash synthetic.sh runs/<stamp>_reproduce
#
# Then, into a new folder runs/<stamp>_synthetic/:
#   real_excess        the archive's own excess of positive pairs within a pass
#   null_c             no cycle: how often the robust test calls one anyway
#   reallike_c         the reproduce run's band cycles planted: the test's power at the archive's cycle
#   cycle_c, mdac_<a>  a cycle of amplitude a: power per band, for the minimum detectable amplitude
# and the registry builder's six rows from them, set against the published values.
#
# The nine cases are separate processes, SYNTH_JOBS at a time (default 3). Each has a fixed seed.
# Every step is timed under /usr/bin/time -l; steps.tsv holds each step's exit status, seconds and
# peak resident memory, and a last row the run's wall-clock seconds.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "$HERE/paths.sh"
cd "$REPO_ROOT"

RUN="${1:-}"
VENV="${ISW_VENV:-$VENV}"
JOBS="${SYNTH_JOBS:-3}"
CLUSTERING=analysis/seasonal/synthetic/clustering.json
CASES=(cycle_c null_c mdac_1.0 mdac_0.75 reallike_c mdac_0.5 mdac_0.3 mdac_0.2 mdac_0.1)

# --- Pre-flight: a finished reproduce run, the clustering, the environments ---
[ -n "$RUN" ] || { echo "usage: bash synthetic.sh runs/<stamp>_reproduce" >&2; exit 1; }
RUN="${RUN%/}"
missing=0
need() { [ -e "$1" ] || { echo "missing: $1 ($2)" >&2; missing=1; }; }
need "$RUN/panel/analysis_panel.csv.gz" "the panel of a reproduce.sh run"
need "$RUN/robust/band_cycle.csv" "the band cycles of a reproduce.sh run"
need "$RUN/reproduced_values.csv" "a reproduce.sh run that reached the registry"
need "$CLUSTERING" "the calibrated clustering"
need "$VENV/bin/python" "the analysis environment, see README"
need /usr/bin/time "measures each step"
command -v julia > /dev/null || { echo "missing: julia" >&2; missing=1; }
[ "$missing" -eq 0 ] || exit 1

R="runs/$(date -u +%Y%m%dT%H%M%SZ)_synthetic"
mkdir -p "$R"
printf 'step\texit\tseconds\tpeak_rss_bytes\n' > "$R/steps.tsv"
echo "run folder: $R; panel and band cycles from $RUN"
T0=$(date +%s)

# step <name> <command...>: run under /usr/bin/time -l, a line in steps.tsv, the output in $R/log_<name>.txt.
step() {
    local name="$1" t0 e rss
    shift
    t0=$(date +%s)
    set +e
    /usr/bin/time -l -o "$R/time_$name.txt" "$@" > "$R/log_$name.txt" 2>&1
    e=$?
    set -e
    rss=$(awk '/maximum resident set size/ {print $1}' "$R/time_$name.txt" 2>/dev/null || true)
    printf '%s\t%s\t%s\t%s\n' "$name" "$e" "$(( $(date +%s) - t0 ))" "${rss:-NA}" >> "$R/steps.tsv"
    printf '%-34s exit %s  %6ss  peak %s GB\n' "$name" "$e" "$(( $(date +%s) - t0 ))" \
        "$(awk -v b="${rss:-0}" 'BEGIN {printf "%.2f", b / 1e9}')"
    if [ "$e" -ne 0 ]; then
        echo "step $name failed (exit $e); see $R/log_$name.txt" >&2
        exit "$e"
    fi
}

# shellcheck source=/dev/null
source "$VENV/bin/activate"
export JULIA_PKG_OFFLINE=true

step run_suite_selftest python analysis/seasonal/synthetic/run_suite.py --selftest
step suite_summary_selftest python analysis/seasonal/synthetic/suite_summary.py --selftest

# The first step on the panel writes the run's manifest (the panel's hash); the cases find it there.
step real_excess python analysis/seasonal/synthetic/run_suite.py --panel-run "$RUN" --out "$R" --real-excess

for c in "${CASES[@]}"; do
    while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 20; done
    extra=()
    [ "$c" = reallike_c ] && extra=(--profile "$RUN/robust/band_cycle.csv")
    step "case_$c" python analysis/seasonal/synthetic/run_suite.py --panel-run "$RUN" --out "$R" --case "$c" \
        --clustering "$CLUSTERING" "${extra[@]+"${extra[@]}"}" &
done
wait
failed=$(awk -F'\t' 'NR > 1 && $2 != 0 {print $1}' "$R/steps.tsv")
[ -z "$failed" ] || { echo "failed: $failed" >&2; exit 1; }

step summarize python analysis/seasonal/synthetic/run_suite.py --out "$R" --summarize
step suite_summary python analysis/seasonal/synthetic/suite_summary.py --runs "$R" --out "$R/suite_summary.csv"

# --- The registry's values, with the suite's six rows, and the comparison ---
step build_paper_values julia analysis/paper_values/julia/build_paper_values.jl \
    --reproduce "$R/reproduced_values.csv" --seasonal-run "$RUN" --suite-summary "$R/suite_summary.csv"
step compare_values python analysis/release/compare_values.py analysis/release/published_values.csv \
    "$R/reproduced_values.csv" "$R/comparison.csv"

printf 'total_wall\t0\t%s\tNA\n' "$(( $(date +%s) - T0 ))" >> "$R/steps.tsv"
grep -E '^(claim_id|pair_excess_within_pass|synthetic_)' "$R/log_compare_values.txt" || true
tail -1 "$R/log_compare_values.txt"
awk -F'\t' '$1 == "total_wall" {w = $3} NR > 1 && $1 != "total_wall" {s += $3; if ($4 != "NA" && $4 + 0 > m) m = $4 + 0}
            END {printf "\n%.2f h of steps, %.2f h wall clock, largest peak %.2f GB; per step in %s\n", s / 3600, w / 3600, m / 1e9, FILENAME}' \
    "$R/steps.tsv"
