#!/usr/bin/env bash
#
# reproduce.sh -- rebuild the paper's numbers and figures from the deposited tables.
#
# The deposit holds every analyzed vignette with the fields the analysis read. A loader writes them
# back as the files the stages read, and the stages then run unchanged, in the order of the pipeline
# that produced the article, minus the steps whose inputs are not deposited (the acquisition-rate and
# latency units, the wind and rain joins), the climate states (their two NOAA indices are not in the deposit),
# and the variant runner. It ends with the registry's values, recomputed by the registry builder from
# these outputs, set against the published ones. The synthetic suite runs apart, on this run's
# panel: synthetic.sh.
#
#     bash reproduce.sh [deposit folder]     (default: deposit/)
#
# Every step is timed under /usr/bin/time -l; runs/<stamp>_reproduce/steps.tsv holds each step's exit
# status, seconds and peak resident memory, and log_<step>.txt its output.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "$HERE/paths.sh"
cd "$REPO_ROOT"

DEPOSIT="${1:-$REPO_ROOT/deposit}"
VENV="${ISW_VENV:-$VENV}"
MLD_VENV="${ISW_MLD_VENV:-$MLD_VENV}"

# --- Pre-flight: the deposited tables, the public inputs, the environments ---
missing=0
need() { [ -e "$1" ] || { echo "missing: $1 ($2)" >&2; missing=1; }; }
need "$DEPOSIT/vignettes.csv.gz" "the vignette table, from the restricted Zenodo record on request, see README"
need "$DEPOSIT/literature_study_regions.csv" "the literature table, from the open Zenodo record, see README"
need "$DATA_DIR/external/World_Seas_IHO_v3/World_Seas_IHO_v3.shp" "World Seas IHO v3, see README"
need "$MLD_DATA_DIR/armor3d_mld_rep_201707_202505.nc" "ARMOR3D reprocessed MLD, see README"
need "$MLD_DATA_DIR/armor3d_mld_nrt_202408_202609.nc" "ARMOR3D near-real-time MLD, see README"
need "$MLD_DATA_DIR/dbm2023/mld_dr003_ref10m_v2023.nc" "de Boyer Montegut MLD climatology, see README"
need "$MLD_DATA_DIR/SHA256SUMS" "checksums of the three MLD files, see README"
need "$VENV/bin/python" "the analysis environment, see README"
need "$MLD_VENV/bin/python" "the MLD sampler environment, see README"
need /usr/bin/time "measures each step"
command -v julia > /dev/null || { echo "missing: julia" >&2; missing=1; }
[ "$missing" -eq 0 ] || exit 1

R="runs/$(date -u +%Y%m%dT%H%M%SZ)_reproduce"
mkdir -p "$R"
printf 'step\texit\tseconds\tpeak_rss_bytes\n' > "$R/steps.tsv"
echo "run folder: $R"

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
# the Julia environments are instantiated once at install; a rebuild never downloads
export JULIA_PKG_OFFLINE=true

# --- The public inputs hold the article's data. Checked by their arrays, coordinates and records, so a
# fresh download of the same field passes (analysis/release/input_data.tsv) ---
step check_inputs_selftest python analysis/release/check_inputs.py --selftest
step check_inputs_mld "$MLD_VENV/bin/python" analysis/release/check_inputs.py mld
step check_inputs_maps python analysis/release/check_inputs.py maps

# --- The deposit, as the files the stages read ---
step deposit_inputs_selftest python analysis/release/deposit_inputs.py --selftest
step deposit_inputs python analysis/release/deposit_inputs.py --deposit "$DEPOSIT"

# --- Literature coverage (Julia) ---
step literature_coverage julia --project=analysis/literature_coverage/julia \
    analysis/literature_coverage/julia/literature_coverage.jl --workbook "$LIT_COVERAGE"

# --- Coverage and reach, acquisition geometry, the WV envelope ---
step compute_reach python analysis/coverage/compute_reach.py
step acquisition_geometry_selftest python analysis/acquisition_geometry/acquisition_geometry.py --selftest
step acquisition_geometry python analysis/acquisition_geometry/acquisition_geometry.py --sweep
step build_envelope_selftest python analysis/wv_scope/build_envelope.py --selftest
step build_envelope python analysis/wv_scope/build_envelope.py

# --- Map figures: Fig. 1 and Supplementary Figs. 1, 2 and 7 ---
step plot_coverage_stepchange python figures/python/plot_coverage_stepchange.py --clean "$CLEAN_EXPORT" \
    --literature "$LIT_COVERAGE"
step plot_validated_positives python figures/python/plot_validated_positives.py --clean "$CLEAN_EXPORT"
step plot_wv_envelope python figures/python/plot_wv_envelope.py --literature "$LIT_COVERAGE"
step plot_acquisition_geometry python figures/python/plot_acquisition_geometry.py

# --- Mixed-layer depth per vignette, in its own environment (netCDF-4) ---
step sample_mld_selftest "$MLD_VENV/bin/python" analysis/mld/sample_mld.py --selftest
step sample_mld "$MLD_VENV/bin/python" analysis/mld/sample_mld.py

# --- The seasonal stages, every self-test first, into $R ---
step selftest_variants python analysis/seasonal/variants.py --selftest
step selftest_detectability python analysis/seasonal/detectability.py --selftest
step selftest_occurrence python analysis/seasonal/occurrence.py --selftest
step selftest_robust python analysis/seasonal/robust.py --selftest
step selftest_sensitivity python analysis/seasonal/sensitivity.py --selftest
step selftest_centers python analysis/seasonal/centers.py --selftest
step selftest_timing python analysis/seasonal/timing.py --selftest
step selftest_rain python analysis/seasonal/rain.py --selftest
step selftest_build_panel python analysis/seasonal/build_panel.py --selftest
step selftest_compare_mld python analysis/mld/compare_mld.py --selftest
step selftest_timing_map python analysis/seasonal/timing_map.py --selftest
step selftest_hotspot_map python figures/python/plot_hotspot_map.py --selftest
step selftest_figures julia --project=analysis/seasonal/julia analysis/seasonal/julia/seasonal_figures.jl --selftest
step selftest_detectability_figure julia --project=analysis/seasonal/julia \
    analysis/seasonal/julia/detectability_figure.jl --selftest

step panel python analysis/seasonal/build_panel.py --run-dir "$R"
# every later number rests on the panel, so a row that differs from the deposit's flag stops the run
step panel_check python analysis/release/deposit_inputs.py --deposit "$DEPOSIT" --check-panel "$R"
python -c "import sys; sys.path.insert(0, 'analysis/seasonal'); import common as c; c.write_manifest('$R', ['data/derived/metadata_wind.csv.gz', 'data/derived/metadata_mld.csv.gz', 'data/derived/metadata_rain.csv.gz'])"

step detectability python analysis/seasonal/detectability.py --run-dir "$R"
step occurrence python analysis/seasonal/occurrence.py --run-dir "$R"
step centers python analysis/seasonal/centers.py --run-dir "$R"
step robust python analysis/seasonal/robust.py --run-dir "$R"
step sensitivity python analysis/seasonal/sensitivity.py --run-dir "$R"
step timing python analysis/seasonal/timing.py --run-dir "$R"
step rain python analysis/seasonal/rain.py --run-dir "$R"
step mld python analysis/mld/compare_mld.py --run-dir "$R"
step figures julia --project=analysis/seasonal/julia analysis/seasonal/julia/seasonal_figures.jl --run-dir "$R"
step detectability_figure julia --project=analysis/seasonal/julia analysis/seasonal/julia/detectability_figure.jl --run-dir "$R"
step timing_map python analysis/seasonal/timing_map.py --run-dir "$R"
step hotspot_map python figures/python/plot_hotspot_map.py --run-dir "$R"

# --- The classifier's review over the archive (Methods) ---
step archive_review_summary_selftest python analysis/classifier_metrics/archive_review_summary.py --selftest
step archive_review_summary python analysis/classifier_metrics/archive_review_summary.py

# --- The registry's values from these outputs, and the comparison ---
step build_paper_values_selftest julia analysis/paper_values/julia/build_paper_values.jl --selftest
step build_paper_values julia analysis/paper_values/julia/build_paper_values.jl \
    --reproduce "$R/reproduced_values.csv" --seasonal-run "$R"
step compare_values_selftest python analysis/release/compare_values.py --selftest
step compare_values python analysis/release/compare_values.py analysis/release/published_values.csv \
    "$R/reproduced_values.csv" "$R/comparison.csv"

cat "$R/log_compare_values.txt"
awk -F'\t' 'NR > 1 {s += $3; if ($4 != "NA" && $4 + 0 > m) m = $4 + 0}
            END {printf "\n%d steps, %.2f h, largest peak %.2f GB; per step in %s\n", NR - 1, s / 3600, m / 1e9, FILENAME}' \
    "$R/steps.tsv"
