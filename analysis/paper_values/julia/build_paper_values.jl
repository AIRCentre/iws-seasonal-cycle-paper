#!/usr/bin/env julia
# Build paper_values.csv, the registry of the paper's numeric claims.
#
# This script aggregates: every domain number is computed by one producer
# (the acquisition unit, the literature-coverage unit, the two map
# figures), each of which writes a summary/sidecar carrying its input's SHA-256.
# This script reads those, cross-checks the hashes against the current canonical
# inputs, and only then writes the registry. A producer whose summary was computed
# against a superseded input is stale, and the build aborts on it. Pending and
# external rows are carried verbatim.
#
# The report_as column carries the exact string the manuscript prints for each row it quotes,
# derived from the value here so the two cannot drift apart. The block above the rendering
# helpers says why it is derived.
#
# paper_values.csv is regenerated wholesale here; do not hand-edit it. Run:
#     julia analysis/paper_values/julia/build_paper_values.jl
#
# Uses only the standard library (SHA, Printf, Dates, TOML); no project env needed.
#
# The seasonal rows come from the seasonal run named in
# analysis/paper_values/seasonal_run.txt, or from --seasonal-run runs/<stamp>_<label>.

using SHA
using Dates
using Printf
using TOML

const REPO_ROOT = normpath(joinpath(@__DIR__, "..", "..", ".."))

# The image set is frozen at the export of 13 November 2026 and the seasonal run is final, so no row
# grows with the data: provisional rows are written as established.
# Set to false if the image set is ever reopened.
const IMAGE_SET_FROZEN = true

const EXPORT   = joinpath(REPO_ROOT, "data", "metadata_validated.csv.gz")
const LIT_FILE = joinpath(REPO_ROOT, "data", "ISW_literature_spatial_coverage.xlsx")
const CLEAN    = joinpath(REPO_ROOT, "data", "derived", "metadata_clean.csv.gz")
const CLEAN_PROV = joinpath(REPO_ROOT, "data", "derived", "metadata_clean.provenance.csv")
const WIND_OSW  = joinpath(REPO_ROOT, "data", "osw_wind.csv.gz")
const WIND      = joinpath(REPO_ROOT, "data", "derived", "metadata_wind.csv.gz")
const WIND_PROV = joinpath(REPO_ROOT, "data", "derived", "metadata_wind.provenance.csv")
# The rain join: its provenance carries the clean input and the output content sha.
const RAIN_PROV = joinpath(REPO_ROOT, "data", "derived", "metadata_rain.provenance.csv")

const ACQ_DIR = joinpath(REPO_ROOT, "analysis", "acquisition_rate", "julia", "output")
const ACQ_END = joinpath(ACQ_DIR, "summary_end_metadata_validated.csv")
const ACQ_LAT = joinpath(ACQ_DIR, "latency_summary_metadata_validated.csv")
const LIT_SUM = joinpath(REPO_ROOT, "analysis", "literature_coverage", "julia",
                         "output", "literature_coverage_summary.csv")
const COV_SIDE = joinpath(REPO_ROOT, "figures", "python", "isw_coverage_stepchange.stats.csv")
const POS_SIDE = joinpath(REPO_ROOT, "figures", "python", "isw_validated_positives.stats.csv")
const REACH_SIDE = joinpath(REPO_ROOT, "analysis", "coverage", "output", "reach_summary.csv")
const ACQGEO_SIDE = joinpath(REPO_ROOT, "analysis", "acquisition_geometry", "output", "acq_geometry_summary.csv")
const ENV_SIDE = joinpath(REPO_ROOT, "analysis", "wv_scope", "output", "wv_envelope_r2.stats.csv")
const WIND_CAUSES_SIDE = joinpath(REPO_ROOT, "analysis", "wind", "output", "wind_missing_summary.csv")
const REVIEW_SIDE = joinpath(REPO_ROOT, "analysis", "classifier_metrics", "output", "archive_review_summary.csv")
# The sequential estimator of d on the synthetic wind case: the stored suite output named in
# SYNTH_POINTER, summarized by its producer. The suite itself is off the rebuild path.
const SYNTH_POINTER = joinpath(REPO_ROOT, "analysis", "paper_values", "synthetic_run.txt")
const SEQ_D_SIDE = joinpath(REPO_ROOT, "analysis", "seasonal", "synthetic", "output", "seq_d_summary.csv")
# The clustered suite on the final panel: its own pointer, listing the suite runs one
# per line, and its own producer. Separate from SYNTH_POINTER, so synthetic_seq_d_min/max are untouched.
const SUITE_POINTER = joinpath(REPO_ROOT, "analysis", "paper_values", "synthetic_suite_runs.txt")
const SUITE_SIDE = joinpath(REPO_ROOT, "analysis", "seasonal", "synthetic", "output", "suite_summary.csv")
const SUITE_SCRIPT = "analysis/seasonal/synthetic/suite_summary.py"
const SUITE_FILES = ("null", "summary", "reallike", "excess")
const WIND_DONE = joinpath(REPO_ROOT, "data", "wind", "_done.tsv")
const WORLD_SEAS = joinpath(REPO_ROOT, "data", "external", "World_Seas_IHO_v3", "World_Seas_IHO_v3.shp")
const EXCLUDE_CFG = joinpath(REPO_ROOT, "data", "external", "open_ocean_exclude.txt")

const OUT = joinpath(REPO_ROOT, "paper_values.csv")

# Seasonal stages. The run the registry reads; see seasonal_rows.
const SEASONAL_POINTER = joinpath(REPO_ROOT, "analysis", "paper_values", "seasonal_run.txt")
const SEASONAL_CONFIG = joinpath(REPO_ROOT, "analysis", "seasonal", "config.toml")
const PANEL_SCRIPT = "analysis/seasonal/build_panel.py"
const CENTERS_SCRIPT = "analysis/seasonal/centers.py"
const ROBUST_SCRIPT = "analysis/seasonal/robust.py"
const RAIN_SCRIPT = "analysis/seasonal/rain.py"
const RAIN_DERIVED_REL = "data/derived/metadata_rain.csv.gz"
const DET_SCRIPT = "analysis/seasonal/detectability.py"
const SENS_SCRIPT = "analysis/seasonal/sensitivity.py"
const MLD_SCRIPT = "analysis/mld/compare_mld.py"
# The MLD join: content-hashed like the other derived tables; its provenance carries the clean input.
const MLD_DERIVED = joinpath(REPO_ROOT, "data", "derived", "metadata_mld.csv.gz")
const MLD_PROV = joinpath(REPO_ROOT, "data", "derived", "metadata_mld.provenance.csv")
# The seasonal-result ids name the bands: tag => the band as the stages label it, south to north.
const SEASONAL_BANDS = [("s60_45", "-60to-45"), ("s45_30", "-45to-30"), ("s30_15", "-30to-15"), ("s15_0", "-15to0"),
                        ("n0_15", "0to15"), ("n15_30", "15to30"), ("n30_45", "30to45"), ("n45_60", "45to60")]
const WIND_DERIVED_REL = "data/derived/metadata_wind.csv.gz"
const CENTER_RULES = ["annual_mean_corrected", "4d"]
const RULE_TAG = Dict("annual_mean_corrected" => "amc", "4d" => "4d")
const RULE_NAME = Dict("annual_mean_corrected" => "the annual-mean corrected-occurrence rule",
                       "4d" => "the reviewed-set rule (4d)")
# Alpha for the center cycles after Holm's adjustment: 0.10, matching the gate's 90th percentile.
const CENTER_CYCLE_ALPHA = 0.10
const RULE_RATE_UNIT = Dict("annual_mean_corrected" => "positives per effective acquisition",
                            "4d" => "positives per reviewed vignette")
const RULE_RATE_DESC = Dict("annual_mean_corrected" => "confirmed positives over effective acquisitions, every cell tested",
                            "4d" => "confirmed positives over reviewed vignettes, every cell tested")

# Human-readable source labels (script <- input file).
const EXP_REL = "data/metadata_validated.csv.gz"
const LIT_REL = "data/ISW_literature_spatial_coverage.xlsx"
const ACQ_SCRIPT = "analysis/acquisition_rate/julia/daily_acquisition_rate.jl"
const LAT_SCRIPT = "analysis/acquisition_rate/julia/acquisition_to_storage_latency.jl"
const LIT_SCRIPT = "analysis/literature_coverage/julia/literature_coverage.jl"
const COV_SCRIPT = "figures/python/plot_coverage_stepchange.py"
const POS_SCRIPT = "figures/python/plot_validated_positives.py"
const REACH_SCRIPT = "analysis/coverage/compute_reach.py"
const ACQGEO_SCRIPT = "analysis/acquisition_geometry/acquisition_geometry.py"
const ENV_SCRIPT = "analysis/wv_scope/build_envelope.py"
const CLEAN_REL = "data/derived/metadata_clean.csv.gz"
const WIND_SCRIPT = "analysis/wind/join_wind.py"
const WIND_CAUSES_SCRIPT = "analysis/wind/wind_missing_causes.py"
const REVIEW_SCRIPT = "analysis/classifier_metrics/archive_review_summary.py"
const CLIMATE_SCRIPT = "analysis/seasonal/climate.py"
const SEQ_D_SCRIPT = "analysis/seasonal/synthetic/seq_d_summary.py"
const WIND_REL = "data/osw_wind.csv.gz"
# The harvested share of the CDSE wave-mode catalogue: a census of the catalogue's wave-mode listing, one row
# per day (the ids listed, those the export holds, those rejected), against the export. The share's producer
# reads the census table and the gate re-hashes it, as it does the export. The table is not in the deposit,
# so the shares are among the values not reproduced from it (NOT_REPRODUCED, below).
const HARVEST_SCRIPT = "analysis/harvest_share/harvest_cdse_share.py"
const HARVEST_SIDE = joinpath(REPO_ROOT, "analysis", "harvest_share", "output", "harvest_cdse_share_summary.csv")
const CENSUS_REL = "data/cdse_wv_census.tsv"
const CENSUS = joinpath(REPO_ROOT, CENSUS_REL)

# --reproduce <file>: the values again, from a chain run on the deposited tables instead of the canonical
# inputs. The producers below read what the deposit does not hold (the export's storage times and full
# harvest, the Level-2 match and its pull lists, the synthetic suite's stored runs), so they do not run:
# their sidecars read through NotRun, their checks have nothing to compare and are left out, and their
# rows are not written. Only claim_id and value go to <file>; paper_values.csv is not touched. The climate stage
# reads the RONI and DMI as retrieved for the article, which are public inputs and not deposited; a later download
# adds months and revises the latest, so the stage does not run and its rows are not written either.
const REPRODUCE = "--reproduce" in ARGS
const NOT_REPRODUCED = (ACQ_SCRIPT, LAT_SCRIPT, WIND_SCRIPT, WIND_CAUSES_SCRIPT, SEQ_D_SCRIPT, SUITE_SCRIPT,
                        HARVEST_SCRIPT, CLIMATE_SCRIPT)
# --suite-summary <file>, with --reproduce: the summary of a rerun of the synthetic suite (synthetic.sh), so
# that the suite's six rows are written too. The sequential-estimator rows stay out: their case ran on an
# earlier panel.
const SUITE_GIVEN = REPRODUCE && "--suite-summary" in ARGS
function suite_summary_arg()
    i = findfirst(==("--suite-summary"), ARGS)
    i < length(ARGS) || error("--suite-summary needs a file")
    isfile(ARGS[i + 1]) || error("suite summary missing: $(ARGS[i + 1])")
    ARGS[i + 1]
end

# Any key the sidecar lacks reads "NaN", so the rows of a producer that did not run still build.
struct NotRun
    d::Dict{String,String}
end
NotRun() = NotRun(Dict{String,String}())
Base.getindex(n::NotRun, k) = get(n.d, k, "NaN")
Base.get(n::NotRun, k, default) = get(n.d, k, "NaN")


sha256_of(path) = open(io -> bytes2hex(SHA.sha256(io)), path)

# Content hash of a gzip file. The clean archive's gzip container carries a
# write-time mtime and is not byte-reproducible, so the audit keys on the
# decompressed bytes, not the container. Matches Python's sha256_of_gz_content.
gz_content_sha256(path) = split(read(pipeline(`gzip -dc $path`, `shasum -a 256`), String))[1]


function read_kv(path)
    isfile(path) || error("missing producer output: $path\n" *
                          "run its producer on the canonical inputs first.")
    d = Dict{String,String}()
    first = true
    for line in eachline(path)
        if first
            first = false
            continue
        end
        isempty(strip(line)) && continue
        idx = findfirst(==(','), line)
        idx === nothing && continue
        d[strip(line[1:idx-1])] = strip(line[idx+1:end])
    end
    return d
end


kmint(s) = string(Int(round(parse(Float64, s))))   # "4.447311e6" -> "4447311"


# --- Reported forms ------------------------------------------------------------------
#
# report_as is the exact string the paper prints for a row, so a text can be checked against the registry.
#
# Every form is derived from the value. A fixed string would go stale the moment the archive
# grows, which is the drift this column exists to catch. Some forms are words: an order of magnitude
# written out, a bound, a small integer spelled out. The derivation picks the wording too, so a value that moves changes the phrase.
#
# "about" is the approximation adjective throughout. Percentages go to
# the nearest whole per cent; the registry keeps the decimals the prose drops, so a rounding
# can always be checked against them.

const SMALL_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven",
                     "eight", "nine", "ten"]

# 355254236 -> "355,254,236". Printf has no locale-free digit grouping.
function grouped(s)
    d = string(s)
    neg = startswith(d, "-")
    neg && (d = d[2:end])
    n = length(d)
    io = IOBuffer()
    for (i, c) in enumerate(d)
        print(io, c)
        rest = n - i
        rest > 0 && rest % 3 == 0 && print(io, ',')
    end
    return (neg ? "-" : "") * String(take!(io))
end

about_pct(s) = "about " * string(round(Int, parse(Float64, s))) * "%"

# A bound, for a value close enough to a boundary that a rounded form would flip on a rebuild.
over_pct(s) = "more than " * string(floor(Int, parse(Float64, s))) * "%"

dp1(s) = @sprintf("%.1f", parse(Float64, s))

# A ratio below 1 quoted as the whole-percent reduction it implies: 0.8497 -> "about 15%" ("positives were
# about 15% less common"). A ratio of 1 or more, or not above 0, is no reduction, and
# the sentence quoting it would need rewording, so it refuses.
function about_reduction_pct(s)
    r = parse(Float64, s)
    0 < r < 1 || error("about_reduction_pct: ratio $s is not between 0 and 1; the sentence quoting it as a " *
                       "reduction needs rewording")
    return "about " * string(round(Int, 100 * (1 - r))) * "%"
end
dp2(s) = @sprintf("%.2f", parse(Float64, s))
# A coordinate to one decimal with its hemisphere: "-7.158" -> "7.2° S"; one that rounds to 0.0 takes none.
function degrees(s, (pos, neg))
    x = round(parse(Float64, s), digits = 1)
    x == 0 && return "0.0°"
    return @sprintf("%.1f° %s", abs(x), x > 0 ? pos : neg)
end
# Two decimals, half away from zero on the decimal as stored: "0.175" -> "0.18", where %.2f of the binary double
# 0.17499... gives "0.17" (the MDA pair, "0.18" and "0.43"). Plain decimals only.
function dp2_half_up(s)
    m = match(r"^(-?)(\d+)(?:\.(\d+))?$", s)
    m === nothing && error("dp2_half_up: $s is not a plain decimal")
    frac = something(m[3], "")
    r = parse(BigInt, m[2] * frac) // big(10)^length(frac)
    q = round(r * 100, RoundNearestTiesAway)
    return m[1] * @sprintf("%d.%02d", div(q, 100), rem(q, 100))
end
# A stored fraction as a whole percentage: "1.0" -> "100%", "0.98" -> "98%"; outside [0, 1] refuses.
function pct0(s)
    x = parse(Float64, s)
    0 <= x <= 1 || error("pct0: $s is not a fraction")
    return string(round(Int, 100x)) * "%"
end

# A share as Methods quotes it: one decimal at 1% and above, two below, so 55.5519 ->
# "55.6%" and 0.8179 -> "0.82%". A share that two decimals would print as 0.00% refuses: it needs a form of
# its own, as wind_misplaced_pct has.
function share_pct(s)
    v = parse(Float64, s)
    v >= 1 && return dp1(s) * "%"
    f = dp2(s)
    f == "0.00" && error("share_pct: $s prints as 0.00%; give the row its own form")
    return f * "%"
end

# A harvested share: share_pct, except that a share under 100 that would print as 100.0% refuses, since it would
# read as complete. 99.3275 -> "99.3%"; 100.0 -> "100.0%"; 99.96 refuses.
function harvest_share_pct(s)
    f = share_pct(s)
    f == "100.0%" && parse(Float64, s) < 100 && error("harvest share $s would print as 100.0%")
    return f
end

# The one share below 0.005%, to three decimals: 0.0037 -> "0.004%". It refuses a value
# that two decimals can carry, which then belongs to share_pct, and one that three decimals print as 0.000%.
function small_share_pct(s)
    v = parse(Float64, s)
    v >= 0.005 && error("small_share_pct: $s is not below 0.005%; use share_pct")
    f = @sprintf("%.3f", v)
    f == "0.000" && error("small_share_pct: $s prints as 0.000%")
    return f * "%"
end

# A negative number as the manuscript prints it, with the minus sign U+2212 in place of the hyphen-minus: "-0.91" ->
# "−0.91". Applied to every report_as as it is written. A hyphen inside a token (a date, "2017-01-07", or the model
# version, "20260721-01") is not a sign and stays.
const MINUS = "\u2212"
minus_sign(s) = replace(s, r"(?<![\w.])-(?=[0-9.])" => MINUS)

# Small integers are spelled out; above ten the digits come back grouped.
spell(s) = (n = parse(Int, s); 0 <= n <= 10 ? SMALL_WORDS[n + 1] : grouped(s))

# A harmonic's phase as the month it names. robust.py fits months m = 1..12 (January = 1) and folds the phase
# of the maximum into (0, 12]; the nearest whole month names it, 12 and a phase under 0.5 being December:
# 7.88 -> "August", 1.88 -> "February". A phase outside (0, 12] is another convention, and refuses.
const MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
                     "October", "November", "December"]
function month_name(s)
    p = parse(Float64, s)
    0 < p <= 12 || error("month_name: phase $s is outside (0, 12], the convention of robust.py")
    return MONTH_NAMES[mod1(round(Int, p), 12)]
end

# A p-value as quoted: below 0.001 the bound, else two significant figures, rounded before the decimals are
# chosen so a value that rounds up a decade keeps two figures (0.00996 -> "p = 0.010", not "0.0100").
function p_form(s)
    p = parse(Float64, s)
    0 < p <= 1 || error("p_form: $s is not a p-value in (0, 1]")
    p < 0.001 && return "p < 0.001"
    r = round(p, sigdigits = 2)
    return "p = " * @sprintf("%.*f", 1 - floor(Int, log10(r)), r)
end

# A p-value quoted after "p ≤" (Results, the largest band Holm p): the number alone, two
# significant figures as p_form. Below 0.001 the sentence would need its own wording, so it refuses.
function p_bound(s)
    f = p_form(s)
    startswith(f, "p = ") || error("p_bound: $s is below 0.001; \"p ≤ X\" would print the bound twice")
    return f[5:end]
end

# Holm's step-down adjustment over all m tests, returned in input order: the i-th smallest p times (m - i + 1),
# made monotone (each at least the one before it in that order) and capped at 1.
function holm_adjust(ps::Vector{Float64})
    all(p -> 0 < p <= 1, ps) || error("holm_adjust: p outside (0, 1] in $ps")
    m = length(ps)
    adj = similar(ps)
    run = 0.0
    for (i, j) in enumerate(sortperm(ps))
        run = max(run, min(1.0, (m - i + 1) * ps[j]))
        adj[j] = run
    end
    return adj
end

# A value quoted in digits that must be whole: "3.0" -> "3"; "3.5" refuses.
whole(s) = (x = parse(Float64, s); isinteger(x) || error("whole: $s is not a whole number"); string(Int(x)))

function median_of(xs)
    v = sort(collect(Float64, xs))
    n = length(v)
    n > 0 || error("median_of: no values")
    return isodd(n) ? v[(n + 1) ÷ 2] : (v[n ÷ 2] + v[n ÷ 2 + 1]) / 2
end

# A year-month as the prose names it: "2017-09" -> "September 2017". Anything but YYYY-MM refuses.
function month_year(s)
    m = match(r"^(\d{4})-(\d{2})$", s)
    m === nothing && error("month_year: `$s` is not YYYY-MM")
    k = parse(Int, m[2])
    1 <= k <= 12 || error("month_year: month $k in `$s`")
    return MONTH_NAMES[k] * " " * m[1]
end

about_millions(s, unit) =
    "about " * string(round(Int, parse(Float64, s) / 1e6)) * " million " * unit

# Bounds for the Abstract's headline counts (outside Methods, Results
# and captions, optimise for reading). Rounded down, and one below an exact multiple, so
# "more than" is true as the archive grows and never false at a round number.
more_than_millions(s) = "more than " * string(div(parse(Int, s) - 1, 1_000_000)) * " million"
more_than_thousands(s) = "more than " * grouped(div(parse(Int, s) - 1, 1000) * 1000)

function order_words(s, scale, word)
    n = round(Int, parse(Float64, s) / scale)
    1 <= n <= 10 || error("order_words: $s over $scale rounds to $n, outside the one-to-ten " *
                          "range this phrasing covers. The call site needs rewording.")
    return "of order " * SMALL_WORDS[n + 1] * " " * word
end


# A producer key that must be present and non-empty. Blank means the producer ran but could
# not measure the quantity. That is a legitimate state for the latency window on a
# backfill export, so it gets its own message.
function need(d, key, producer)
    v = get(d, key, "")
    if isempty(v)
        error("producer output has no value for `$key`.\n" *
              "  producer: $producer\n" *
              "  The producer ran against the current input but could not measure this.\n" *
              "  For the latency window this means the export holds no acquisition in the\n" *
              "  current-configuration window, or no sensing day in it has yet aged six hours\n" *
              "  past its end. Fetch a fresher export and re-run; the floor is available from\n" *
              "  any export, the median and the within-6-h share are not.")
    end
    return v
end


function csvfield(s)
    s = string(s)
    (occursin(',', s) || occursin('"', s)) ? "\"" * replace(s, "\"" => "\"\"") * "\"" : s
end


# --- Seasonal rows ----------------------------------------------------------------------------------
#
# The seasonal stages write into a run folder under runs/, never to a fixed path, so the registry
# reads the run named in SEASONAL_POINTER, or the one given as --seasonal-run <dir>. The gate checks
# the chain from each seasonal sidecar back to the canonical wind join: the panel's recorded wind
# input against the current derived wind table; each stage's recorded panel, d and centers inputs
# against the files in the run; and each stage's config against the current config. Every center
# count and rate under both rules is registered.

function seasonal_run_dir()
    i = findfirst(==("--seasonal-run"), ARGS)
    rel = if i === nothing
        isfile(SEASONAL_POINTER) || error("seasonal run pointer missing: $SEASONAL_POINTER\n" *
                                          "write the run folder (runs/<stamp>_<label>) into it, or pass --seasonal-run <dir>.")
        String(strip(read(SEASONAL_POINTER, String)))
    else
        i < length(ARGS) || error("--seasonal-run needs a run folder")
        ARGS[i + 1]
    end
    dir = normpath(isabspath(rel) ? rel : joinpath(REPO_ROOT, rel))
    isdir(dir) || error("seasonal run folder missing: $dir")
    return dir, relpath(dir, REPO_ROOT)
end

# A plain table with a header row and no quoted fields, as the centers stage writes it.
function read_table(path)
    isfile(path) || error("missing producer output: $path\nrun its stage on the seasonal run first.")
    lines = [l for l in eachline(path) if !isempty(strip(l))]
    head = String.(split(lines[1], ','))
    out = Dict{String,String}[]
    for l in lines[2:end]
        f = String.(split(l, ','))
        length(f) == length(head) || error("$path: a row has $(length(f)) fields, the header $(length(head))")
        push!(out, Dict(zip(head, f)))
    end
    return out
end

function req(d, key, producer)
    v = get(d, key, "")
    isempty(v) && error("producer output has no value for `$key`.\n  producer: $producer\n" *
                        "  Re-run the stage on the seasonal run the registry reads ($SEASONAL_POINTER).")
    return v
end

intval(s) = string(round(Int, parse(Float64, s)))   # "1.0" -> "1"

# Vignettes without ECMWF wind, by cause, each a share of the clean vignettes (one definition).
# The producer refuses unless its parts sum to the join's count; checked again here.
# Four causes: no_value merges the imagette absent from a pulled product and the
# fill value; the producer keeps both parts, and the builder checks they sum to no_value.
const WIND_CAUSES = [
    ("no_product", "wind_no_product_pct", "their datatake has no OSW product in the cached CDSE catalogue"),
    ("no_value", "wind_no_value_pct", "the OSW product holds no wind value for the vignette"),
    ("aux_corrupt", "wind_corrupt_pct", "the ECMWF speed is the corrupted auxiliary field of IPF 003.51 (April-May 2022)"),
    ("misplaced", "wind_misplaced_pct", "the OSW geolocation is another imagette's, more than 50 km away (IPF 003.90 to 003.92)"),
]

function wind_cause_rows(w, n_clean, wprov)
    p = WIND_CAUSES_SCRIPT
    string(round(Int, n_clean)) == req(w, "n_clean", p) ||
        error("wind causes counted $(w["n_clean"]) clean vignettes, the join $(round(Int, n_clean))")
    want = round(Int, n_clean) - parse(Int, wprov["n_with_ecmwf"])
    parse(Int, req(w, "n_without_ecmwf", p)) == want || error("wind causes: $(w["n_without_ecmwf"]) without ECMWF, the join $want")
    req(w, "n_listed_not_pulled", p) == "0" || error("wind causes: vignettes in listed, unpulled datatakes")
    parts = sum(parse(Int, req(w, "n_$k", p)) for (k, _, _) in WIND_CAUSES)
    parts == want || error("wind causes: the parts sum to $parts, not $want")
    nv = parse(Int, req(w, "n_imagette_absent", p)) + parse(Int, req(w, "n_fill", p))
    parse(Int, req(w, "n_no_value", p)) == nv ||
        error("wind causes: no_value is $(w["n_no_value"]), imagette absent + fill $nv")
    detail = Dict("no_value" => " ($(w["n_imagette_absent"]) whose pulled product has no row for the imagette, " *
                                "$(w["n_fill"]) with a fill value for the ECMWF speed)")
    src = "$p <- $WIND_DERIVED_REL + data/wind/_done.tsv + data/wind/catalogue/"
    h = "sha256:" * req(w, "input_wind_sha256", p)
    [(id, string(round(parse(Float64, req(w, "pct_$k", p)), digits=4)), "%",
      "Share of clean vignettes (n=$(round(Int, n_clean))) without an ECMWF wind speed because $what: " *
      "$(w["n_$k"]) vignettes, $(w["positives_$k"]) of them confirmed positives" * get(detail, k, ""),
      src, h, "provisional")
     for (k, id, what) in WIND_CAUSES]
end

# The classifier and its review over the clean archive, for the Methods.
function review_rows(r, clean_h)
    p = REVIEW_SCRIPT
    src = "$p <- $EXP_REL + $CLEAN_REL"
    pct(k) = string(round(parse(Float64, req(r, k, p)), digits=4))
    sw(w) = ("confirmed_share_$w", pct("confirmed_share_$w"), "%",
             "Model positives in $(uppercase(w)) verified positive, over all model positives in $(uppercase(w)) " *
             "(n=$(r["model_positives_$w"]); reviewed $(r["reviewed_$w"])), clean archive", src, clean_h, "provisional")
    # The unclassified count: Methods says "every classified vignette" and
    # states how many clean vignettes carry no model score. Classified and unclassified must make up the
    # clean archive the producer read.
    n_cl, n_un, n_all = (parse(Int, req(r, k, p)) for k in ("n_classified", "n_unclassified", "n_clean"))
    n_cl + n_un == n_all || error("$p: $n_cl classified + $n_un unclassified, not the $n_all clean vignettes")
    Any[
        ("model_version", req(r, "model_version", p), "model version",
         "The one model version that classified every classified clean vignette ($(r["n_classified"]) classified, " *
         "$(r["n_unclassified"]) not yet)", src, clean_h, "provisional"),
        ("clean_vignettes_unclassified", req(r, "n_unclassified", p), "vignettes",
         "Clean vignettes without a model score (no model version), of $(r["n_clean"]); none expert-reviewed " *
         "($(r["reviewed_unclassified"]) reviewed)", src, clean_h, "provisional"),
        sw("wv1"), sw("wv2"),
        ("model_positives_reviewed_pct", pct("model_positives_reviewed_pct"), "%",
         "Model positives reviewed by an expert, over all model positives (n=$(r["model_positives"])), clean archive",
         src, clean_h, "provisional"),
        # The same model positives: those with an inconclusive verdict, and the confirmed share of the conclusive
        # verdicts (verified positive or negative). Per sub-swath in the producer's table, not registered.
        ("model_positives_inconclusive_pct", pct("model_positives_inconclusive_pct"), "%",
         "Model positives with an inconclusive verdict, over all model positives (n=$(r["model_positives"]); " *
         "inconclusive $(req(r, "model_positives_inconclusive", p))), clean archive", src, clean_h, "provisional"),
        ("model_positives_confirmed_of_conclusive_pct", pct("model_positives_confirmed_of_conclusive_pct"), "%",
         "Model positives verified positive, over the model positives with a conclusive verdict, verified positive " *
         "or negative (n=$(req(r, "model_positives_conclusive", p))), clean archive", src, clean_h, "provisional"),
        ("reviewed_below_threshold", req(r, "reviewed_below_threshold", p), "vignettes",
         "Reviewed vignettes the model scored below its threshold, clean archive; " *
         "$(r["confirmed_below_threshold"]) of them verified positive", src, clean_h, "provisional"),
    ]
end

# The harvested share of the CDSE wave-mode catalogue, over the export's span, over the seasonal panel's
# span, and over the panel's kept months alone, each quoted with the census timestamp. Days CDSE lists data,
# never calendar days. The gate has checked the producer's export, census, run and halves; its span is checked
# against the acquisition summary's here, and the panel months and their count against the halves the gate reads.
function harvest_share_rows(h, acq, first_kept, last_kept, n_kept)
    p = HARVEST_SCRIPT
    REPRODUCE || (req(h, "span_start", p), req(h, "span_end", p)) == (acq["first_day"], acq["last_day"]) ||
        error("harvest share span $(h["span_start"])..$(h["span_end"]), the export $(acq["first_day"])..$(acq["last_day"])")
    REPRODUCE || (req(h, "panel_first_month", p), req(h, "panel_last_month", p)) == (first_kept, last_kept) ||
        error("harvest share panel $(h["panel_first_month"])..$(h["panel_last_month"]), the run's $first_kept..$last_kept")
    REPRODUCE || req(h, "panel_kept_months", p) == n_kept ||
        error("harvest share over $(h["panel_kept_months"]) kept months, the run keeps $n_kept")
    src = "$p <- $EXP_REL + $CENSUS_REL"
    hash = "sha256:" * req(h, "input_census_sha256", p)
    stamp = "census listed $(req(h, "census_listed_first_utc", p)) to $(req(h, "census_listed_last_utc", p))"
    what(k, span) = "Share of the CDSE wave-mode catalogue the export holds, $span: listed ids held over listed ids " *
        "minus rejects ($(h["$(k)_held"]) of $(h["$(k)_denominator"])), on the $(h["$(k)_cdse_days"]) days CDSE " *
        "lists data, not calendar days; on $(h["$(k)_gap_days"]) gap days rejects are not known and taken as none, " *
        "so the share is a lower bound; $stamp"
    r4(k) = string(round(parse(Float64, req(h, k, p)), digits=4))
    Any[
        ("harvest_cdse_share_pct", r4("span_share_pct"), "%",
         what("span", "$(h["span_start"]) to $(h["span_end"])"), src, hash, "provisional"),
        ("harvest_cdse_share_panel_pct", r4("panel_span_share_pct"), "%",
         what("panel_span", "over the seasonal panel's span, $(h["panel_first_month"]) to $(h["panel_last_month"])"),
         src, hash, "provisional"),
        ("harvest_cdse_share_panel_kept_pct", r4("panel_kept_months_share_pct"), "%",
         what("panel_kept_months", "over the seasonal panel's kept months only, the $(h["panel_kept_months"]) " *
              "year-months from $(h["panel_first_month"]) to $(h["panel_last_month"]) that the baseline completeness " *
              "rule keeps"), src, hash, "provisional"),
    ]
end

# The seasonal panel's first and last month: the first and last year-month the baseline completeness rule
# keeps, from the panel stage's halves.csv in the run. Its months and kept months must be the provenance's.
function panel_span_months(sdir, pprov)
    t = read_table(joinpath(sdir, "panel", "halves.csv"))
    string(length(t)) == req(pprov, "n_months", PANEL_SCRIPT) ||
        error("panel/halves.csv holds $(length(t)) year-months, the provenance $(pprov["n_months"])")
    all(r["keep"] in ("True", "False") for r in t) || error("panel/halves.csv: keep is not True or False")
    kept = sort([r["ym"][1:4] * "-" * r["ym"][5:6] for r in t if r["keep"] == "True"])
    string(length(kept)) == req(pprov, "months_kept_baseline", PANEL_SCRIPT) ||
        error("panel/halves.csv keeps $(length(kept)) year-months, the provenance $(pprov["months_kept_baseline"])")
    return first(kept), last(kept)
end

function panel_span_rows(first_kept, last_kept, srel, pprov, panel_h)
    src = "$PANEL_SCRIPT <- $WIND_DERIVED_REL (via $srel/panel/halves.csv)"
    n = "$(pprov["months_kept_baseline"]) of $(pprov["n_months"])"
    Any[
        ("panel_first_month", first_kept, "year-month",
         "First year-month of the seasonal panel: the first the baseline completeness rule keeps ($n year-months kept)",
         src, panel_h, "provisional"),
        ("panel_last_month", last_kept, "year-month",
         "Last year-month of the seasonal panel: the last the baseline completeness rule keeps ($n year-months kept)",
         src, panel_h, "provisional"),
    ]
end

# d estimated in sequence (one pass) rather than jointly, on the synthetic wind case. The values
# are the producer's; the gate has already checked its input against the run the pointer names.
function seq_d_rows(s, srun, in_h)
    p = SEQ_D_SCRIPT
    src = "$p <- $srun/$(req(s, "input_file", p))"
    h = "sha256:" * in_h
    what = "the true value, d estimated in sequence (one pass) rather than jointly, on the synthetic " *
           "wind case ($(req(s, "replicates", p)) replicates; bins $(req(s, "bins", p)) m/s, both regions " *
           "and sub-swaths, $(req(s, "n_cells", p)) region-subswath-bins); jointly $(dp2(s["joint_min"])) to $(dp2(s["joint_max"]))"
    r4(k) = string(round(parse(Float64, req(s, k, p)), digits=4))
    Any[
        ("synthetic_seq_d_min", r4("seq_min"), "ratio", "Lowest mean ratio of estimated d to " * what, src, h, "provisional"),
        ("synthetic_seq_d_max", r4("seq_max"), "ratio", "Highest mean ratio of estimated d to " * what, src, h, "provisional"),
    ]
end

# The clustered suite on the final panel: the gate has already held each suite run
# to this panel and to the current config, parsed, and each file to the one the producer read. 90th percentile.
function suite_rows(s)
    p = SUITE_SCRIPT
    src(k) = "$p <- $(req(s, "$(k)_run", p))/$(req(s, "$(k)_file", p))"
    h(k) = "sha256:" * req(s, "$(k)_sha256", p)
    r4(k) = string(round(parse(Float64, req(s, k, p)), digits=4))
    cl = "positives clustered by datatake pass and cell-month (sigma_datatake $(req(s, "sigma_datatake", p)))"
    gate = "the composite robust test as the gate forms it (rotation null with Holm at the 90th percentile, a north " *
           "and a south extratropical band in antiphase)"
    Any[
        ("pair_excess_within_pass", r4("real_excess"), "ratio",
         "The archive's pairs of confirmed positives within a datatake's pass through a 5-degree cell, over the pairs " *
         "its cell-year-month rates predict under independent draws; final panel, $(req(s, "excess_positives", p)) " *
         "positives over $(req(s, "excess_passes", p)) passes", src("excess"), h("excess"), "provisional"),
        ("synthetic_null_robust", req(s, "null_robust", p), "replicates",
         "Replicates of the clustered no-cycle case (null_c) in which $gate called a robust cycle, of " *
         "synthetic_null_replicates; $cl; final panel", src("null"), h("null"), "provisional"),
        ("synthetic_null_replicates", req(s, "null_replicates", p), "replicates",
         "Replicates of the clustered no-cycle case (null_c); final panel", src("null"), h("null"), "provisional"),
        ("synthetic_power_p90", r4("reallike_power"), "fraction of replicates",
         "Share of the replicates of the real-like case (reallike_c: the final run's band cycles planted; " *
         "$(req(s, "reallike_replicates", p)) replicates, $(req(s, "reallike_robust", p)) called) in which $gate " *
         "called a robust cycle; $cl; final panel", src("reallike"), h("reallike"), "provisional"),
        ("synthetic_mda_min", r4("mda_min"), "fraction of the band mean",
         "Lowest minimum detectable annual amplitude over the $(req(s, "mda_bands", p)) bands ($(req(s, "mda_min_band", p))), " *
         "the amplitude at which power first reaches $(req(s, "mda_power", p)), interpolated over the clustered " *
         "amplitude cases; rotation null with Holm, 90th percentile; final panel", src("summary"), h("summary"), "provisional"),
        ("synthetic_mda_max", r4("mda_max"), "fraction of the band mean",
         "Highest minimum detectable annual amplitude over the $(req(s, "mda_bands", p)) bands ($(req(s, "mda_max_band", p))), " *
         "the amplitude at which power first reaches $(req(s, "mda_power", p)), interpolated over the clustered " *
         "amplitude cases; rotation null with Holm, 90th percentile; final panel", src("summary"), h("summary"), "provisional"),
    ]
end

# The config a suite run read, parsed, against the current one (a comment-only change passes). The manifest
# records the config's path, its sha256 and the commit; the text is taken from that commit and must hash to the
# recorded sha256, or the run's config cannot be recovered and the check fails.
function suite_config_check(man, current)
    git = replace(String(man["git"]), "+dirty" => "")
    text = try
        read(`git -C $REPO_ROOT show $(git):$(man["config"])`, String)
    catch
        return "unrecoverable (no $(man["config"]) at $git)"
    end
    bytes2hex(SHA.sha256(text)) == man["config_sha256"] ||
        return "unrecoverable ($(man["config"]) at $git does not hash to $(man["config_sha256"]))"
    return TOML.parse(text) == current ? "equal" : "differs"
end

# The rain test over every month IMERG Final covers: rain controlled as wind is, against
# the primary, on the same panel vignettes. The values are the rain stage's, from its provenance; the gate has
# checked its config, panel and rain join. "any" is the primary threshold, rain_mean > 0.
function rain_rows(nprov, srel, panel_h, rain_year)
    # the claim id names the year; a config that moved the 2024 test to another year refuses here
    rain_year == 2024 || error("config [rain] year is $rain_year; rain_2024_bands_fail_any names 2024")
    p = RAIN_SCRIPT
    src = "$p <- $srel/panel/analysis_panel.csv.gz + $RAIN_DERIVED_REL"
    st = "provisional"
    first, last = split(req(nprov, "full_months", p), ':')
    ym(s) = s[1:4] * "-" * s[5:6]
    n = req(nprov, "full_vignettes", p)
    span = "panel vignettes of $(ym(first)) to $(ym(last)) (n=$n)"
    bands_pass(tag, key, what) = ("rain_full_bands_pass_$tag", req(nprov, "full_bands_pass_$key", p),
                     "bands", "Latitude bands (of $(req(nprov, "full_bands_$key", p))) whose cycle with rain " *
                     "controlled as wind is, at $what, keeps the primary's amplitude within its 90% interval and its month of " *
                     "maximum within 1.5 months, $span", src, panel_h, st)
    Any[
        ("rain_full_first_month", ym(first), "year-month", "First month of the rain test: the first month IMERG Final V07 covers",
         src, panel_h, st),
        ("rain_full_last_month", ym(last), "year-month", "Last month of the rain test: the last month IMERG Final V07 covers",
         src, panel_h, st),
        ("rain_full_panel_months", req(nprov, "full_panel_months", p), "year-months",
         "Panel year-months in the rain test's span", src, panel_h, st),
        ("rain_full_vignettes", n, "vignettes", "Panel vignettes in the rain test's span, every one with an IMERG value",
         src, panel_h, st),
        ("rain_full_positives", req(nprov, "full_positives", p), "confirmed positives",
         "Confirmed positives among the $span", src, panel_h, st),
        ("rain_full_without_rain", req(nprov, "full_without_rain", p), "vignettes",
         "Panel vignettes in the rain test's span without an IMERG value (refused if any)", src, panel_h, st),
        ("rain_full_rainy_any_pct",
         string(round(100.0 * parse(Float64, req(nprov, "full_rainy_0mm", p)) / parse(Float64, n), digits=4)), "%",
         "Share of the $span with any rain in the 35 km, 30 min IMERG mean ($(nprov["full_rainy_0mm"]) vignettes)",
         src, panel_h, st),
        bands_pass("any", "0mm", "any rain (the primary threshold)"),
        bands_pass("1mm", "1mm", "1 mm/h"), bands_pass("3mm", "3mm", "3 mm/h"), bands_pass("10mm", "10mm", "10 mm/h"),
        ("rain_full_max_amplitude_change_any", string(round(parse(Float64, req(nprov, "full_max_amplitude_change_0mm", p)), digits=4)),
         "annual amplitude", "Largest absolute change in a band's annual amplitude with rain controlled at any rain, " *
         "against the primary (band $(req(nprov, "full_max_amplitude_change_band_0mm", p))), $span", src, panel_h, st),
        ("rain_full_max_phase_change_any_months", string(round(parse(Float64, req(nprov, "full_max_phase_change_0mm", p)), digits=4)),
         "months", "Largest change in a band's month of maximum with rain controlled at any rain, against the primary " *
         "(band $(req(nprov, "full_max_phase_change_band_0mm", p))), $span", src, panel_h, st),
        ("rain_rainy_dry_held_ratio_any", string(round(parse(Float64, req(nprov, "full_held_ratio_0mm", p)), digits=4)), "ratio",
         "Observed-over-expected positives in rainy against dry vignettes at any rain, with place, calendar month and " *
         "wind held (rain-class fit), $span", src, panel_h, st),
        # 2024, from the provenance: the bands the 2024 test ran on, less those passing
        ("rain_2024_bands_fail_any",
         string(parse(Int, req(nprov, "bands_0mm", p)) - parse(Int, req(nprov, "bands_pass_0mm", p))), "bands",
         "Latitude bands (of $(nprov["bands_0mm"])) whose 2024 cycle, with the rainy vignettes removed at any rain, " *
         "fails: annual amplitude change beyond the band's 90% half-width across years, or month of maximum moved " *
         "more than 1.5 months (2024 vignettes, $(req(nprov, "platforms", p)) only, n=$(req(nprov, "vignettes_year", p)))",
         "$p <- $srel/panel/analysis_panel.csv.gz + $srel/robust/band_harmonic.csv + $RAIN_DERIVED_REL", panel_h, st),
    ]
end

# The wind-corrected mid-latitude ratio (Discussion): the
# northern mid-latitude band's corrected occurrence over its southern mirror's, each the mean of the band's
# cycle in robust/band_harmonic.csv. The gate holds that file to the one the rain stage read.
function midlat_rows(sdir, srel, panel_h)
    t = read_table(joinpath(sdir, "robust", "band_harmonic.csv"))
    m(b) = (r = [x for x in t if x["band"] == b]; length(r) == 1 || error("band_harmonic.csv holds $(length(r)) rows for $b");
            parse(Float64, only(r)["mean"]))
    n, s = m("30to45"), m("-45to-30")
    s > 0 || error("band -45to-30 has mean $s; the ratio is undefined")
    Any[("midlat_occurrence_ratio_n30_45_s45_30", string(round(n / s, digits=4)), "ratio",
         "Wind-corrected occurrence in the 30to45 band over the -45to-30 band, each the mean of the band's cycle " *
         "(positives per effective acquisition; $(round(n, sigdigits=4)) against $(round(s, sigdigits=4)))",
         "$ROBUST_SCRIPT <- $srel/panel/analysis_panel.csv.gz", panel_h, "provisional")]
end

# South of the bands: what would be in the panel but for its latitude, counted by the panel stage in
# the usable months after quality control. The claim ids name 60 S, so another southern edge refuses.
function south_rows(pprov, south_edge, panel_h)
    south_edge == -60 || error("config [bands] edges start at $south_edge; south_of_s60_* name 60 S")
    src = "$PANEL_SCRIPT <- $WIND_DERIVED_REL"
    Any[("south_of_s60_vignettes", req(pprov, "n_south_of_edges", PANEL_SCRIPT), "vignettes",
         "Vignettes south of 60 S in the panel's usable months after quality control: counted, left out of the cycle",
         src, panel_h, "provisional"),
        ("south_of_s60_positives", req(pprov, "pos_south_of_edges", PANEL_SCRIPT), "confirmed positives",
         "Confirmed positives among south_of_s60_vignettes", src, panel_h, "provisional")]
end

# --- Seasonal results ----------------------------------------------------------------------------------------
#
# The numbers Results and Discussion cite from the final run's result tables. Each row carries the SHA-256 of the
# file it is read from, and comes only from the run the pointer names. Each table must hold every configured band
# once, or once per year or check, and the gate holds the stages that wrote them to this run's panel, d, centers
# and config (main).

# verdicts.json is the one JSON a row reads, and the build keeps to the standard library: objects, arrays,
# strings with the JSON escapes, numbers, true, false, null. Anything else refuses.
const JSON_ESC = Dict('"' => '"', '\\' => '\\', '/' => '/', 'b' => '\b', 'f' => '\f', 'n' => '\n', 'r' => '\r',
                      't' => '\t')
function parse_json(text::AbstractString)
    b = codeunits(String(text))
    n = length(b)
    i = Ref(1)
    ch() = i[] <= n ? Char(b[i[]]) : '\0'
    ws() = while i[] <= n && b[i[]] in (0x20, 0x09, 0x0a, 0x0d); i[] += 1; end
    function expect(c)
        ch() == c || error("parse_json: expected '$c' at byte $(i[]), found '$(ch())'")
        i[] += 1
    end
    function str()
        expect('"')
        io = IOBuffer()
        while true
            i[] <= n || error("parse_json: unterminated string")
            c = b[i[]]
            if c == UInt8('"')
                i[] += 1
                return String(take!(io))
            elseif c == UInt8('\\')
                i[] + 1 <= n || error("parse_json: unterminated escape")
                e = Char(b[i[] + 1])
                if e == 'u'
                    print(io, Char(parse(UInt16, String(b[i[] + 2:i[] + 5]); base = 16)))
                    i[] += 6
                else
                    haskey(JSON_ESC, e) || error("parse_json: bad escape \\$e")
                    print(io, JSON_ESC[e])
                    i[] += 2
                end
            else
                write(io, c)
                i[] += 1
            end
        end
    end
    function val()
        ws()
        c = ch()
        if c == '{'
            i[] += 1
            d = Dict{String,Any}()
            ws()
            if ch() == '}'
                i[] += 1
                return d
            end
            while true
                ws(); k = str(); ws(); expect(':'); d[k] = val(); ws()
                if ch() == ','
                    i[] += 1
                else
                    expect('}')
                    return d
                end
            end
        elseif c == '['
            i[] += 1
            a = Any[]
            ws()
            if ch() == ']'
                i[] += 1
                return a
            end
            while true
                push!(a, val()); ws()
                if ch() == ','
                    i[] += 1
                else
                    expect(']')
                    return a
                end
            end
        elseif c == '"'
            return str()
        end
        for (lit, v) in (("true", true), ("false", false), ("null", nothing))
            m = length(lit)
            if i[] + m - 1 <= n && String(b[i[]:i[] + m - 1]) == lit
                i[] += m
                return v
            end
        end
        j = i[]
        while i[] <= n && Char(b[i[]]) in "+-0123456789.eE"
            i[] += 1
        end
        j < i[] || error("parse_json: unexpected '$c' at byte $j")
        return parse(Float64, String(b[j:i[] - 1]))
    end
    v = val()
    ws()
    i[] > n || error("parse_json: trailing text at byte $(i[])")
    return v
end

# The wind range where d peaks, over the detectability curves (region x sub-swath). t: detectability.csv rows.
# Bin k covers [k w, (k + 1) w) m/s; a bin merged into a lower one (merged_into) widens the bin it joined; the top
# bin, winds of pool_from_ms and above, has no upper edge, so a peak there refuses. Returns the lowest lower edge,
# the highest upper edge, and each curve's peak as text.
function peak_wind_span(t, width, top)
    ib(s) = round(Int, parse(Float64, s))
    ms(x) = isinteger(x) ? string(Int(x)) : string(x)
    curves = Dict{Tuple{String,String},Vector{Dict{String,String}}}()
    for r in t
        push!(get!(curves, (r["region"], r["subswath"]), Dict{String,String}[]), r)
    end
    lo, hi, notes = Inf, -Inf, String[]
    for c in sort(collect(keys(curves)))
        rs = curves[c]
        sort([ib(r["wind_bin"]) for r in rs]) == collect(0:top) ||
            error("detectability curve $(c[1]) $(c[2]) does not hold each bin 0 to $top once")
        recv = [r for r in rs if ib(r["merged_into"]) == ib(r["wind_bin"])]
        best = recv[argmax([parse(Float64, r["d"]) for r in recv])]
        span = [ib(r["wind_bin"]) for r in rs if ib(r["merged_into"]) == ib(best["wind_bin"])]
        maximum(span) < top || error("d peaks in the pooled top bin of curve $(c[1]) $(c[2]), which has no upper edge")
        l, u = minimum(span) * width, (maximum(span) + 1) * width
        lo, hi = min(lo, l), max(hi, u)
        push!(notes, "$(c[1]) $(c[2]) $(ms(l)) to $(ms(u)) m/s (d $(dp2(best["d"])))")
    end
    return lo, hi, notes
end

function seasonal_result_rows(sdir, srel, cfg, pprov, dprov, cprov, det_path, panel_h)
    ptr = REPRODUCE ? normpath(srel) : normpath(String(strip(read(SEASONAL_POINTER, String))))
    normpath(srel) == ptr ||
        error("seasonal results: reading $srel, but $SEASONAL_POINTER names $ptr; these rows come from that run only")
    edges = Int.(cfg["bands"]["edges"])
    labels = ["$(edges[k])to$(edges[k + 1])" for k in 1:length(edges) - 1]
    labels == last.(SEASONAL_BANDS) ||
        error("config [bands] edges give $(join(labels, ", ")); the claim ids name $(join(last.(SEASONAL_BANDS), ", "))")
    bands, nb, st = Set(labels), length(labels), "provisional"
    out(parts...) = (p = joinpath(sdir, parts...);
                     isfile(p) || error("missing seasonal output: $p\nrun its stage on $srel first."); p)
    hsh(p) = "sha256:" * sha256_of(p)
    src(script, p) = "$script: $(relpath(p, REPO_ROOT))"
    flag(s) = s == "True" ? true : s == "False" ? false : error("not True or False: `$s`")
    function per_band(t, p)
        length(t) == nb && Set(r["band"] for r in t) == bands ||
            error("$p: $(length(t)) rows, not each of the $nb bands once")
        return Dict(r["band"] => r for r in t)
    end
    function band_grid(t, p, other)
        ks = Set(r[other] for r in t)
        length(t) == nb * length(ks) == length(Set((r["band"], r[other]) for r in t)) &&
            Set(r["band"] for r in t) == bands ||
            error("$p: $(length(t)) rows, not each of the $nb bands once per $other")
        return length(ks)
    end
    rc = cfg["robust"]
    holds_rule = "amplitude interval at $(rc["holds_level"]) excluding zero, month of maximum within " *
                 "$(rc["phase_tolerance_months"]) months of the full cycle's"
    rows = Any[]

    # Verdicts: the bands each test passes at the 90th and 95th percentiles, and the antiphase gaps.
    vp = out("robust", "verdicts.json")
    verd = get(parse_json(read(vp, String)), "verdicts", nothing)
    verd isa Dict || error("$vp holds no verdicts")
    function listed(pct, key)
        x = get(get(verd, pct, Dict()), key, nothing)
        x isa Vector || error("$vp has no verdicts.$pct.$key")
        allunique(x) && all(v -> v isa String && v in bands, x) ||
            error("$vp: verdicts.$pct.$key is $x, not distinct configured bands")
        return String.(x)
    end
    vs, vh = src(ROBUST_SCRIPT, vp), hsh(vp)
    for (id, pct, key, what) in (("seasonal_bands_significant_p90", "90", "glm_significant", "significant in the GLM test"),
                                 ("seasonal_bands_significant_p95", "95", "glm_significant", "significant in the GLM test"),
                                 ("seasonal_bands_shuffle_pass", "90", "shuffle_pass", "passes the shuffle test"))
        x = listed(pct, key)
        push!(rows, (id, string(length(x)), "bands",
                     "Latitude bands (of $nb) whose annual cycle is $what at the $(pct)th-percentile verdict " *
                     "(verdicts $pct, $key): $(join(x, ", "))", vs, vh, st))
    end
    gaps = get(get(verd, "90", Dict()), "glm_antiphase_gaps", nothing)
    gaps isa Vector && !isempty(gaps) && all(g -> g isa Float64 && isfinite(g), gaps) ||
        error("$vp: verdicts.90.glm_antiphase_gaps is not a list of finite month gaps")
    sig90 = listed("90", "glm_significant")
    nn = count(in(sig90), rc["north_extratropical_bands"])
    ns = count(in(sig90), rc["south_extratropical_bands"])
    length(gaps) == nn * ns ||
        error("$vp: $(length(gaps)) antiphase gaps at 90, not $nn significant northern x $ns southern extratropical bands")
    gapwhat = "gap between the months of maximum of a significant northern and a significant southern extratropical " *
              "band at the 90th-percentile verdict, over the $(length(gaps)) pairs ($nn x $ns; glm_antiphase_gaps)"
    push!(rows, ("seasonal_antiphase_gap_min_months", string(minimum(gaps)), "months", "Smallest " * gapwhat, vs, vh, st))
    push!(rows, ("seasonal_antiphase_gap_max_months", string(maximum(gaps)), "months", "Largest " * gapwhat, vs, vh, st))

    # Band harmonics: month of maximum and amplitude relative to the band mean.
    bp = out("robust", "band_harmonic.csv")
    bh = per_band(read_table(bp), bp)
    bs, bhh = src(ROBUST_SCRIPT, bp), hsh(bp)
    for (tag, band) in SEASONAL_BANDS
        r = bh[band]
        push!(rows, ("seasonal_peak_month_$tag", r["phase"], "month (phase; January = 1)",
                     "Month of maximum of band $band's annual harmonic: its phase in months, January = 1, folded into " *
                     "(0, 12], quoted as the nearest calendar month; 90% half-width $(dp2(r["phase_half"])) months",
                     bs, bhh, st))
        push!(rows, ("seasonal_amplitude_$tag", r["amplitude"], "ratio to band mean",
                     "Amplitude of band $band's annual harmonic relative to the band's mean occurrence; 90% " *
                     "half-width $(dp2(r["amplitude_half"]))", bs, bhh, st))
    end

    # Consistency: each July-to-June year's cycle against the mean of the others. robust.py writes r exactly when
    # the year has consistency_min_months months; any other blank is a broken table.
    cp = out("robust", "band_consistency.csv")
    ct = read_table(cp)
    nyears = band_grid(ct, cp, "jj_year")
    minm = rc["consistency_min_months"]
    rs = Float64[]
    for r in ct
        enough = parse(Int, r["n_months"]) >= minm
        isempty(r["r"]) == !enough ||
            error("$cp: band $(r["band"]) year $(r["jj_year"]) has $(r["n_months"]) months and r `$(r["r"])`; " *
                  "robust.py writes r exactly when a year has at least $minm months")
        enough && push!(rs, parse(Float64, r["r"]))
    end
    push!(rows, ("seasonal_consistency_r_median", string(median_of(rs)), "r",
                 "Median correlation of a July-to-June year's band cycle with the mean of the other years, over the " *
                 "$(length(rs)) band-years with at least $minm months (of $(length(ct)): $nb bands x $nyears years; " *
                 "the other $(length(ct) - length(rs)) have too few months for an r)", src(ROBUST_SCRIPT, cp), hsh(cp), st))

    # Year left out.
    yp = out("robust", "band_year_left_out.csv")
    yt = read_table(yp)
    nleft = band_grid(yt, yp, "left_out")
    ys, yh = src(ROBUST_SCRIPT, yp), hsh(yp)
    push!(rows, ("seasonal_year_left_out_total", string(length(yt)), "band cycles",
                 "Band cycles refitted with one July-to-June year left out: $nb bands x $nleft years", ys, yh, st))
    push!(rows, ("seasonal_year_left_out_holding", string(count(r -> flag(r["holds"]), yt)), "band cycles",
                 "Of seasonal_year_left_out_total, the cycles that hold against the full one ($holds_rule)", ys, yh, st))

    # Sensitivity checks, and the one that fails.
    hp = out("sensitivity", "holds.csv")
    ht = read_table(hp)
    ntests = band_grid(ht, hp, "test")
    fails = [r for r in ht if !flag(r["holds"])]
    hs, hh = src(SENS_SCRIPT, hp), hsh(hp)
    push!(rows, ("seasonal_holds_checks_total", string(length(ht)), "checks",
                 "Sensitivity checks of the band cycle: $ntests subsets or variants ($(join(sort(unique(r["test"] for r in ht)), ", "))) " *
                 "x $nb bands", hs, hh, st))
    push!(rows, ("seasonal_holds_checks_passed", string(length(ht) - length(fails)), "checks",
                 "Of seasonal_holds_checks_total, the checks on which the cycle holds ($holds_rule)", hs, hh, st))
    length(fails) == 1 ||
        error("$hp: $(length(fails)) checks fail; seasonal_holds_fail_phase_gap_months names exactly one")
    f = only(fails)
    push!(rows, ("seasonal_holds_fail_phase_gap_months", f["phase_gap_to_baseline"], "months",
                 "Move in the month of maximum, against the full cycle, in the one failing sensitivity check: " *
                 "$(f["test"]), band $(f["band"])", hs, hh, st))

    # Misses added back.
    mp = out("sensitivity", "misses.csv")
    mt = per_band(read_table(mp), mp)
    ms_, mh = src(SENS_SCRIPT, mp), hsh(mp)
    failing = [b for b in labels if !flag(mt[b]["passes"])]
    push!(rows, ("seasonal_misses_bands_pass", string(nb - length(failing)), "bands",
                 "Latitude bands (of $nb) whose cycle passes with the estimated misses added back ([misses] criterion " *
                 "$(cfg["misses"]["criterion"])); failing: $(isempty(failing) ? "none" : join(failing, ", "))", ms_, mh, st))
    push!(rows, ("seasonal_misses_ratio_s60_45", mt["-60to-45"]["amplitude_ratio"], "ratio",
                 "Annual amplitude of band -60to-45 with the estimated misses added back, over its amplitude without them",
                 ms_, mh, st))

    # MLD: the band cycles against ARMOR3D reprocessed MLD.
    lp = out("mld", "mld_comparison.csv")
    lt = per_band([r for r in read_table(lp) if r["field"] == "mld_rep_m" && r["unit"] == "band"], lp)
    ls, lh = src(MLD_SCRIPT, lp), hsh(lp)
    rr = [(b, parse(Float64, lt[b]["r"])) for b in labels]
    lg = [(b, abs(parse(Float64, lt[b]["lag"]))) for b in labels]
    strong, weak = rr[argmin(last.(rr))], rr[argmin(abs.(last.(rr)))]
    lmin, lmax = lg[argmin(last.(lg))], lg[argmax(last.(lg))]
    mldwhat = "of a band's occurrence cycle with its ARMOR3D reprocessed MLD cycle (mld_rep_m), over the $nb bands"
    lagwhat = "|lag| between the maxima of a band's occurrence and ARMOR3D reprocessed MLD cycles (occurrence maximum " *
              "minus MLD maximum, from the fitted annual harmonics, wrapped to (-6, 6]), over the $nb bands"
    push!(rows, ("mld_rep_r_band_strongest", lt[strong[1]]["r"], "r", "Most negative correlation $mldwhat: band $(strong[1])",
                 ls, lh, st))
    push!(rows, ("mld_rep_r_band_weakest", lt[weak[1]]["r"], "r", "Correlation closest to zero $mldwhat: band $(weak[1])",
                 ls, lh, st))
    push!(rows, ("mld_rep_lag_abs_band_min_months", string(lmin[2]), "months", "Smallest $lagwhat: band $(lmin[1])", ls, lh, st))
    push!(rows, ("mld_rep_lag_abs_band_max_months", string(lmax[2]), "months", "Largest $lagwhat: band $(lmax[1])", ls, lh, st))

    # Detectability: where d peaks. The curves must account for every panel positive.
    kc = cfg["detectability"]
    kc["curves"] == "region_subswath" || error("config [detectability] curves is $(kc["curves"]), not region_subswath")
    dt = read_table(det_path)
    pos = req(pprov, "pos_panel", PANEL_SCRIPT)
    req(dprov, "O_total", DET_SCRIPT) == pos || error("detectability O_total $(dprov["O_total"]), panel positives $pos")
    round(Int, sum(parse(Float64, r["O"]) for r in dt)) == parse(Int, pos) ||
        error("detectability.csv: O sums to $(sum(parse(Float64, r["O"]) for r in dt)), not the panel's $pos positives")
    width = Float64(kc["wind_bin_width"])
    top = floor(Int, kc["pool_from_ms"] / width)
    lo, hi, notes = peak_wind_span(dt, width, top)
    binwhat = "over the $(length(notes)) detectability curves (region x sub-swath). Wind bin k covers k x $width to " *
              "(k + 1) x $width m/s ([detectability] wind_bin_width); winds of $(kc["pool_from_ms"]) m/s and above share " *
              "the top bin; a bin merged into a lower one (merged_into) widens it. Peaks: $(join(notes, "; "))"
    ds, dh = src(DET_SCRIPT, det_path), hsh(det_path)
    push!(rows, ("detectability_peak_wind_min_ms", string(lo), "m/s", "Lowest lower edge of the wind bins where d peaks, " * binwhat,
                 ds, dh, st))
    push!(rows, ("detectability_peak_wind_max_ms", string(hi), "m/s", "Highest upper edge of the wind bins where d peaks, " * binwhat,
                 ds, dh, st))

    # The centers' share of the positives in the panel they are drawn from.
    panel_rel = "$srel/panel/analysis_panel.csv.gz"
    inc = req(cprov, "positives_in_centers_annual_mean_corrected", CENTERS_SCRIPT)
    push!(rows, ("panel_confirmed_positives", pos, "confirmed positives",
                 "Confirmed positives in the analysis panel ($(req(pprov, "n_panel", PANEL_SCRIPT)) vignettes): the base " *
                 "the centers are drawn from, and detectability's O_total", "$PANEL_SCRIPT <- $WIND_DERIVED_REL", panel_h, st))
    push!(rows, ("centers_amc_positives_share_pct", string(100 * parse(Float64, inc) / parse(Float64, pos)), "%",
                 "Share of the panel's confirmed positives (panel_confirmed_positives, $pos) in the centers under the " *
                 "annual-mean corrected-occurrence rule (centers_amc_positives, $inc)", "$CENTERS_SCRIPT <- $panel_rel",
                 panel_h, st))
    return rows
end

# The annual cycle per detection center under the primary rule, from the pointer's run only:
# robust/center_annual_mean_corrected_harmonic_tests.csv, one row per center, the unfitted ones blank.
function center_harmonic_rows(sdir, srel, cprov, rprov)
    rule, tag = "annual_mean_corrected", RULE_TAG["annual_mean_corrected"]
    ptr = REPRODUCE ? normpath(srel) : normpath(String(strip(read(SEASONAL_POINTER, String))))
    normpath(srel) == ptr ||
        error("center harmonics: reading $srel, but $SEASONAL_POINTER names $ptr; these rows come from that run only")
    p = joinpath(sdir, "robust", "center_$(rule)_harmonic_tests.csv")
    isfile(p) || error("missing seasonal output: $p\nrun the robust stage on $srel first.")
    t = read_table(p)
    centers = Dict(round(Int, parse(Float64, r["center"])) => r
                   for r in read_table(joinpath(sdir, "centers", "centers_$rule.csv")))
    num(r) = round(Int, parse(Float64, r["center_$rule"]))
    nums = sort([num(r) for r in t])
    n_centers = parse(Int, req(cprov, "centers_$rule", CENTERS_SCRIPT))
    nums == sort(collect(keys(centers))) && length(nums) == n_centers ||
        error("$p: centers $nums, not the $n_centers centers of centers_$rule.csv once each")
    fitted = [r for r in t if !isempty(r["phase"])]
    n_fit = parse(Int, req(rprov, "center_$(rule)_with_harmonic", ROBUST_SCRIPT))
    length(fitted) == n_fit || error("$p: $(length(fitted)) centers with a phase, robust records $n_fit with a harmonic")
    for r in t
        if isempty(r["phase"])
            isempty(r["amplitude"]) || error("$p: center $(num(r)) has an amplitude but no phase")
            continue
        end
        ph, a, sp = parse(Float64, r["phase"]), parse(Float64, r["amplitude"]), parse(Float64, r["shuffle_p"])
        0 < ph <= 12 || error("$p: center $(num(r)) phase $ph outside (0, 12]")
        isfinite(a) || error("$p: center $(num(r)) amplitude $a")
        isfinite(sp) && r["shuffle_null_undefined"] == "0" ||
            error("$p: center $(num(r)) has p `$(r["shuffle_p"])` with $(r["shuffle_null_undefined"]) undefined null draws")
    end
    src, h, st = "$ROBUST_SCRIPT: $(relpath(p, REPO_ROOT))", "sha256:" * sha256_of(p), "provisional"
    rows = Any[]
    fitted = sort(fitted, by = num)
    m_fit = length(fitted)
    holm = holm_adjust([parse(Float64, r["shuffle_p"]) for r in fitted])
    for (r, ph) in zip(fitted, holm)
        n = num(r)
        c = centers[n]
        k = @sprintf("center_%s_%02d", tag, n)
        what = @sprintf("center %d under %s (positive-weighted centroid %.1f, %.1f lat, lon; %s years at fewest per month)",
                        n, RULE_NAME[rule], parse(Float64, c["centroid_lat"]), parse(Float64, c["centroid_lon"]), r["min_years"])
        unquoted = ph >= CENTER_CYCLE_ALPHA ?
            "; not quoted as a month: no credible evidence of an annual cycle (Holm-adjusted p $(round(ph, sigdigits = 2)) " *
            "across the $m_fit fitted centers, at or above alpha $(@sprintf("%.2f", CENTER_CYCLE_ALPHA)))" : ""
        push!(rows, ("$(k)_peak_month", r["phase"], "month (phase; January = 1)",
                     "Month of maximum of the annual harmonic of $what: its phase in months, January = 1, folded into " *
                     "(0, 12], quoted as the nearest calendar month; 90% half-width $(dp2(r["phase_half"])) months$unquoted",
                     src, h, st))
        push!(rows, ("$(k)_amplitude", r["amplitude"], "ratio to center mean",
                     "Amplitude of the annual harmonic of $what, relative to its mean occurrence; 90% half-width " *
                     "$(dp2(r["amplitude_half"]))", src, h, st))
        push!(rows, ("$(k)_cycle_p", r["shuffle_p"], "p",
                     "Shuffle-test p of the annual cycle of $what: one-sided, the observed amplitude against " *
                     "months shuffled within each year, the observed counted as one draw", src, h, st))
        push!(rows, ("$(k)_cycle_p_holm", string(ph), "p",
                     "Shuffle-test p of the annual cycle of $what, Holm's step-down adjustment across all $m_fit centers " *
                     "with a fitted harmonic (capped at 1, monotone); alpha $(@sprintf("%.2f", CENTER_CYCLE_ALPHA)). Adjusted by " *
                     "build_paper_values.jl (holm_adjust) from the robust stage's shuffle_p", src, h, st))
    end
    return rows
end

# The band tests' p values and statistics: per band the rotation test's Wald statistic,
# its raw p and its Holm-adjusted p, and the shuffle comparison's p; and the largest Holm-adjusted p, which Results
# quotes. robust.py writes all of them in band_tests.csv; the Holm column is checked against holm_adjust of the raw p.
function band_test_rows(sdir, srel, cfg)
    ptr = REPRODUCE ? normpath(srel) : normpath(String(strip(read(SEASONAL_POINTER, String))))
    normpath(srel) == ptr ||
        error("band tests: reading $srel, but $SEASONAL_POINTER names $ptr; these rows come from that run only")
    p = joinpath(sdir, "robust", "band_tests.csv")
    isfile(p) || error("missing seasonal output: $p\nrun the robust stage on $srel first.")
    t = read_table(p)
    bands = last.(SEASONAL_BANDS)
    length(t) == length(bands) && Set(r["band"] for r in t) == Set(bands) ||
        error("$p: $(length(t)) rows, not each of the $(length(bands)) bands once")
    by = Dict(r["band"] => r for r in t)
    f(b, k) = (x = parse(Float64, by[b][k]); isfinite(x) || error("$p: band $b $k is `$(by[b][k])`"); x)
    for b in bands
        0 < f(b, "glm_p") <= 1 && 0 < f(b, "shuffle_p") <= 1 && 0 < f(b, "glm_p_holm") <= 1 ||
            error("$p: band $b has a p outside (0, 1]")
        by[b]["shuffle_null_undefined"] == "0" || error("$p: band $b has undefined shuffle draws")
    end
    adj = holm_adjust([f(b, "glm_p") for b in bands])
    for (b, a) in zip(bands, adj)
        isapprox(a, f(b, "glm_p_holm"); rtol = 1e-9) ||
            error("$p: band $b glm_p_holm $(f(b, "glm_p_holm")) is not Holm's adjustment of glm_p ($a)")
    end
    rc = cfg["robust"]
    draws, alpha = rc["null_draws"], 1 - rc["percentile"] / 100
    src, h, st = "$ROBUST_SCRIPT: $(relpath(p, REPO_ROOT))", "sha256:" * sha256_of(p), "provisional"
    rows = Any[]
    for (tag, b) in SEASONAL_BANDS
        m = @sprintf("the Poisson model of band %s (year effects, trend, annual and semiannual harmonics, cell effects)", b)
        push!(rows, ("seasonal_band_glm_wald_$tag", by[b]["glm_wald"], "Wald statistic",
                     "Wald statistic of the annual harmonic in $m", src, h, st))
        push!(rows, ("seasonal_band_glm_p_$tag", by[b]["glm_p"], "p",
                     "Rotation-test p of the annual cycle of band $b: the Wald statistic of $m against $draws draws " *
                     "rotating each year's months, one-sided, the observed counted as one draw; before adjustment", src, h, st))
        push!(rows, ("seasonal_band_glm_p_holm_$tag", by[b]["glm_p_holm"], "p",
                     "Rotation-test p of the annual cycle of band $b, Holm's step-down adjustment across the " *
                     "$(length(bands)) bands (robust.py; checked here against holm_adjust); alpha $(@sprintf("%.2f", alpha))",
                     src, h, st))
        push!(rows, ("seasonal_band_shuffle_p_$tag", by[b]["shuffle_p"], "p",
                     "Shuffle-comparison p of the annual cycle of band $b: the observed amplitude against $draws draws " *
                     "shuffling months within each July-to-June year, one-sided, the observed counted as one draw; " *
                     "not adjusted", src, h, st))
    end
    top = maximum(b -> f(b, "glm_p_holm"), bands)
    at = [b for b in bands if f(b, "glm_p_holm") == top]
    push!(rows, ("seasonal_band_glm_p_holm_max", by[first(at)]["glm_p_holm"], "p",
                 "Largest Holm-adjusted rotation-test p over the $(length(bands)) bands (band$(length(at) > 1 ? "s" : "") " *
                 "$(join(at, " and ")))", src, h, st))
    return rows
end

# Each hotspot's positive-weighted centroid (the Supplementary Table of p values gives it), from
# the centers stage's table, quoted to one decimal with its hemisphere.
function center_centroid_rows(sdir, srel, cprov)
    rule, tag = "annual_mean_corrected", RULE_TAG["annual_mean_corrected"]
    p = joinpath(sdir, "centers", "centers_$rule.csv")
    t = read_table(p)
    length(t) == parse(Int, req(cprov, "centers_$rule", CENTERS_SCRIPT)) ||
        error("$p: $(length(t)) centers, centers.py records $(req(cprov, "centers_$rule", CENTERS_SCRIPT))")
    src, h, st = "$CENTERS_SCRIPT: $(relpath(p, REPO_ROOT))", "sha256:" * sha256_of(p), "provisional"
    rows = Any[]
    for r in sort(t, by = r -> parse(Float64, r["center"]))
        n = round(Int, parse(Float64, r["center"]))
        k = @sprintf("center_%s_%02d", tag, n)
        push!(rows, ("$(k)_centroid_lat", r["centroid_lat"], "degrees north",
                     "Latitude of the positive-weighted centroid of center $n under $(RULE_NAME[rule])", src, h, st))
        push!(rows, ("$(k)_centroid_lon", r["centroid_lon"], "degrees east",
                     "Longitude of the positive-weighted centroid of center $n under $(RULE_NAME[rule])", src, h, st))
    end
    return rows
end

# The timing map's cells (its legend gives "X of X cells pass"): those tabulated at the
# baseline minimum of positives and those mapped, their annual term passing the false-discovery-rate control.
# Counted from timing/cell_timing.csv and checked against the stage's provenance; the gate checks the stage's
# panel, detectability and config.
function timing_rows(sdir, srel, tprov, cfg)
    m = cfg["timing"]["min_positives"]
    p = joinpath(sdir, "timing", "cell_timing.csv")
    isfile(p) || error("missing seasonal output: $p\nrun the timing stage on $srel first.")
    t = read_table(p)
    flag(s) = s == "True" ? true : s == "False" ? false : error("$p: not True or False: `$s`")
    nt = count(r -> flag(r["tabulated_min$m"]), t)
    nm = count(r -> flag(r["mapped_min$m"]), t)
    any(r -> flag(r["mapped_min$m"]) && !flag(r["tabulated_min$m"]), t) && error("$p: a mapped cell is not tabulated")
    string(nt) == req(tprov, "tabulated_min$m", "analysis/seasonal/timing.py") &&
        string(nm) == req(tprov, "mapped_min$m", "analysis/seasonal/timing.py") ||
        error("$p: $nt tabulated and $nm mapped at $m, the provenance records " *
              "$(tprov["tabulated_min$m"]) and $(tprov["mapped_min$m"])")
    src, h, st = "analysis/seasonal/timing.py: $(relpath(p, REPO_ROOT))", "sha256:" * sha256_of(p), "provisional"
    Any[
        ("timing_cells_tabulated", string(nt), "H3 r2 cells",
         "H3 resolution-2 cells with at least $m confirmed positives, whose annual harmonic of corrected occurrence " *
         "is fitted and tabulated", src, h, st),
        ("timing_cells_mapped", string(nm), "H3 r2 cells",
         "Of timing_cells_tabulated, the cells whose annual term passes Benjamini-Hochberg at q <= " *
         "$(cfg["timing"]["fdr_alpha"]) and which the timing map colors", src, h, st),
    ]
end

# The ENSO and IOD description by hotspot: description, with no
# test. The cycle's year-months by ENSO state and by IOD phase, from the stage's provenance; per hotspot and state,
# from its tables: the hotspot's year-months in the state, those with a relative occurrence (their calendar month's
# mean at the hotspot above zero, from three years or more), and the mean relative occurrence, each year-month's
# rate over the hotspot's mean for its calendar month, so that a state whose months fall in one season is not read
# as the season. The month counts are checked against the labels and the hotspots' year-months the stage read; the
# relative occurrence is registered where at least one year-month has one. Supplementary Tables 4 and 5 print these
# rows: the relative occurrence by report_as, the month counts as registered.
const ENSO_STATES = [("el_nino", "El Niño"), ("la_nina", "La Niña"), ("neutral", "ENSO-neutral")]
const IOD_PHASES = [("positive", "positive IOD"), ("negative", "negative IOD"), ("neutral", "IOD-neutral")]
function climate_rows(sdir, srel, clprov, months_kept, cprov, cfg)
    REPRODUCE && return Any[]
    rule, tag = "annual_mean_corrected", RULE_TAG["annual_mean_corrected"]
    p = CLIMATE_SCRIPT
    ptr = REPRODUCE ? normpath(srel) : normpath(String(strip(read(SEASONAL_POINTER, String))))
    normpath(srel) == ptr || error("climate: reading $srel, but $SEASONAL_POINTER names $ptr; these rows come from that run only")
    req(clprov, "rule", p) == rule || error("climate stage ran on the $(clprov["rule"]) hotspots, not $rule")
    req(clprov, "year_months", p) == months_kept ||
        error("climate stage labeled $(clprov["year_months"]) year-months, the cycle keeps $months_kept")
    k = cfg["climate"]
    cdir = joinpath(sdir, "climate")
    pv = joinpath(cdir, "climate.provenance.csv")
    src_p, h_p, st = "$p: $(relpath(pv, REPO_ROOT))", "sha256:" * sha256_of(pv), "provisional"
    sgn(inc) = inc ? ("at or above", "at or below") : ("above", "below")
    between(inc, x) = inc ? "strictly between -$x and +$x °C" : "from -$x to +$x °C"
    enso_def = Dict("el_nino" => "the RONI $(sgn(k["enso_inclusive"])[1]) +$(k["enso_threshold_c"]) °C",
                    "la_nina" => "the RONI $(sgn(k["enso_inclusive"])[2]) -$(k["enso_threshold_c"]) °C",
                    "neutral" => "the RONI $(between(k["enso_inclusive"], k["enso_threshold_c"]))", "no_value" => "no RONI value in $(k["roni_file"])")
    iod_def = Dict("positive" => "the DMI $(sgn(k["iod_inclusive"])[1]) +$(k["iod_threshold_c"]) °C",
                   "negative" => "the DMI $(sgn(k["iod_inclusive"])[2]) -$(k["iod_threshold_c"]) °C",
                   "neutral" => "the DMI $(between(k["iod_inclusive"], k["iod_threshold_c"]))", "no_value" => "no DMI value in $(k["dmi_file"])")
    rows = Any[]
    for (index, defs, names) in (("enso", enso_def, ["el_nino", "la_nina", "neutral", "no_value"]),
                                 ("iod", iod_def, ["positive", "negative", "neutral", "no_value"]))
        n = Dict(s => parse(Int, req(clprov, "$(index)_$s", p)) for s in names)
        sum(values(n)) == parse(Int, months_kept) ||
            error("climate: the $index states sum to $(sum(values(n))), not the $months_kept year-months of the cycle")
        for s in names
            push!(rows, ("climate_months_$(index)_$s", string(n[s]), "year-months",
                         "Year-months of the cycle (of $months_kept kept) with $(defs[s]); per month, labeled by the " *
                         "climate stage", src_p, h_p, st))
        end
    end
    # The labels and each hotspot's year-months: the month counts per state are recounted from them.
    labels = Dict(r["ym"] => r for r in read_table(joinpath(cdir, "labels_by_ym.csv")))
    length(labels) == parse(Int, months_kept) || error("climate: labels_by_ym.csv holds $(length(labels)) year-months")
    yms = Dict{Int,Vector{String}}()
    for r in read_table(joinpath(sdir, "robust", "center_$(rule)_year_month.csv"))
        ym = @sprintf("%d%02d", round(Int, parse(Float64, r["cal_year"])), round(Int, parse(Float64, r["cal_month"])))
        haskey(labels, ym) || error("climate: hotspot year-month $ym has no label")
        push!(get!(yms, round(Int, parse(Float64, r["center_$rule"])), String[]), ym)
    end
    n_centers = parse(Int, req(cprov, "centers_$rule", CENTERS_SCRIPT))
    req(clprov, "centers", p) == string(n_centers) || error("climate: $(clprov["centers"]) hotspots, centers.py $n_centers")
    io_ids = sort(parse.(Int, split(req(clprov, "indian_ocean_center_ids", p))))
    length(io_ids) == parse(Int, req(clprov, "indian_ocean_centers", p)) || error("climate: Indian Ocean hotspot ids and count disagree")
    push!(rows, ("climate_indian_ocean_hotspots", string(length(io_ids)), "hotspots",
                 "Hotspots with most of their cells in the Indian Ocean seas of IHO World Seas v3 " *
                 "($(join(k["indian_ocean_seas"], ", "))), at which the IOD phases are described: hotspots " *
                 "$(join(io_ids, ", "))", src_p, h_p, st))
    for (index, file, states, ids) in (("enso", "enso_by_center.csv", ENSO_STATES, collect(1:n_centers)),
                                       ("iod", "iod_by_center.csv", IOD_PHASES, io_ids))
        f = joinpath(cdir, file)
        t = read_table(f)
        src, h = "$p: $(relpath(f, REPO_ROOT))", "sha256:" * sha256_of(f)
        got = Dict((round(Int, parse(Float64, r["center"])), r["state"]) => r for r in t)
        sort(unique(first.(collect(keys(got))))) == ids || error("$f: hotspots $(sort(unique(first.(collect(keys(got)))))), not $ids")
        all(s -> s in first.(states), last.(collect(keys(got)))) || error("$f: a state outside $(first.(states))")
        for c in ids
            haskey(yms, c) || error("climate: hotspot $c has no year-months")
            kk = @sprintf("center_%s_%02d_%s", tag, c, index)
            for (s, name) in states
                want = count(ym -> labels[ym][index] == s, yms[c])
                r = get(got, (c, s), nothing)
                nm = r === nothing ? 0 : parse(Int, r["n_months"])
                nm == want || error("$f: hotspot $c, $s: $nm year-months, the labels give $want")
                nr = r === nothing ? 0 : parse(Int, r["n_relative"])
                rel = r === nothing ? "" : r["mean_relative"]
                (nr == 0) == isempty(rel) || error("$f: hotspot $c, $s: $nr year-months with a relative value, mean `$rel`")
                what = "hotspot $c in $name months (of its $(length(yms[c])) year-months in the cycle)"
                push!(rows, ("$(kk)_$(s)_months", string(nm), "year-months", "Year-months of $what", src, h, st))
                push!(rows, ("$(kk)_$(s)_months_relative", string(nr), "year-months",
                             "Of the year-months of $what, those with a relative occurrence: their calendar month's " *
                             "mean at the hotspot is above zero, from three years or more", src, h, st))
                nr == 0 && continue
                push!(rows, ("$(kk)_$(s)_relative", rel, "ratio to calendar-month mean",
                             "Mean relative occurrence of $what: each year-month's wind-corrected rate over the " *
                             "hotspot's mean for its calendar month, averaged over the $nr year-months with one; " *
                             "description, no test", src, h, st))
            end
        end
    end
    return rows
end

function seasonal_rows(sdir, srel, pprov, cprov, rprov, panel_h, baseline)
    panel_rel = "$srel/panel/analysis_panel.csv.gz"
    src_p = "$PANEL_SCRIPT <- $WIND_DERIVED_REL"
    src_c = "$CENTERS_SCRIPT <- $panel_rel"
    src_r = "$ROBUST_SCRIPT <- $panel_rel"
    st = "provisional"
    n_span = req(pprov, "n_span", PANEL_SCRIPT)
    pol = req(pprov, "dropped_polarisation", PANEL_SCRIPT)
    nrcs = req(pprov, "dropped_nrcs_floor", PANEL_SCRIPT)
    qc_pct = string(round(100.0 * (parse(Float64, pol) + parse(Float64, nrcs)) / parse(Float64, n_span), digits=4))
    rows = Any[
        ("azimuth_check_pairs", req(pprov, "datatake_pairs", PANEL_SCRIPT), "pairs",
         "Consecutive vignette pairs within a datatake on which the pass direction from local solar time is checked against the direction of latitude change",
         src_p, panel_h, st),
        ("azimuth_check_disagree", req(pprov, "datatake_disagree", PANEL_SCRIPT), "pairs",
         "Of azimuth_check_pairs, the pairs whose latitude change disagrees with the pass direction from local solar time",
         src_p, panel_h, st),
        ("months_total", req(pprov, "n_months", PANEL_SCRIPT), "year-months",
         "Year-months in the panel's span, from the first month of the clean archive to October 2026",
         src_p, panel_h, st),
        ("months_kept", req(pprov, "months_kept_baseline", PANEL_SCRIPT), "year-months",
         "Year-months that enter the cycle: each half holds at least 10 usable days (baseline completeness rule)",
         src_p, panel_h, st),
        ("qc_dropped_pct", qc_pct, "%",
         "Share of the clean vignettes in the span (n=$n_span) removed by quality control: HH polarisation ($pol), then mean NRCS below the -22 dB floor ($nrcs)",
         src_p, panel_h, st),
        ("qc_dropped_positives", string(parse(Int, req(pprov, "pos_dropped_polarisation", PANEL_SCRIPT)) +
                                        parse(Int, req(pprov, "pos_dropped_nrcs_floor", PANEL_SCRIPT))), "confirmed positives",
         "Confirmed positives among the vignettes quality control removes: HH polarisation ($(pprov["pos_dropped_polarisation"])), then mean NRCS below -22 dB ($(pprov["pos_dropped_nrcs_floor"]))",
         src_p, panel_h, st),
        ("years_per_month_band_min", req(rprov, "band_years_per_month_min", ROBUST_SCRIPT), "years",
         "Fewest July-to-June years behind a calendar month of a 15-degree band, over every band and month kept (months under three years are left out)",
         src_r, panel_h, st),
        ("years_per_month_band_max", req(rprov, "band_years_per_month_max", ROBUST_SCRIPT), "years",
         "Most July-to-June years behind a calendar month of a 15-degree band",
         src_r, panel_h, st),
        ("center_months_excluded", req(rprov, "center_$(baseline)_group_months_below_min_years", ROBUST_SCRIPT), "center-months",
         "Center calendar months under the baseline rule ($baseline) holding fewer than three years, left out of the center cycles",
         src_r, panel_h, st),
        ("centers_cells_tested", req(cprov, "cells", CENTERS_SCRIPT), "H3 r2 cells",
         "H3 resolution-2 cells holding at least one panel vignette: the family each centers rule tests",
         src_c, panel_h, st),
    ]
    for rule in CENTER_RULES
        tag = RULE_TAG[rule]
        name = RULE_NAME[rule] * (rule == baseline ? ", the baseline" : ", reported beside the baseline")
        push!(rows, ("centers_$(tag)_count", req(cprov, "centers_$rule", CENTERS_SCRIPT), "centers",
                     "Detection centers under $name: connected groups of elevated H3 r2 cells", src_c, panel_h, st))
        push!(rows, ("centers_$(tag)_cells_elevated", req(cprov, "cells_elevated_$rule", CENTERS_SCRIPT), "H3 r2 cells",
                     "Cells elevated under $name (one-sided test, Benjamini-Hochberg q at most 0.05)", src_c, panel_h, st))
        push!(rows, ("centers_$(tag)_positives", req(cprov, "positives_in_centers_$rule", CENTERS_SCRIPT), "confirmed positives",
                     "Confirmed positives in the panel vignettes of the centers under $name", src_c, panel_h, st))
        push!(rows, ("centers_$(tag)_global_rate", req(cprov, "p0_$rule", CENTERS_SCRIPT), RULE_RATE_UNIT[rule],
                     "Global rate each cell is tested against under $name: " * RULE_RATE_DESC[rule], src_c, panel_h, st))
        for r in read_table(joinpath(sdir, "centers", "centers_$rule.csv"))
            n = round(Int, parse(Float64, r["center"]))
            k = @sprintf("center_%s_%02d", tag, n)
            what = @sprintf("center %d under %s (positive-weighted centroid %.1f, %.1f lat, lon)", n, RULE_NAME[rule],
                            parse(Float64, r["centroid_lat"]), parse(Float64, r["centroid_lon"]))
            push!(rows, ("$(k)_cells", intval(r["n_cells"]), "H3 r2 cells", "Elevated H3 r2 cells in $what", src_c, panel_h, st))
            push!(rows, ("$(k)_positives", intval(r["positives"]), "confirmed positives", "Confirmed positives in $what", src_c, panel_h, st))
            push!(rows, ("$(k)_validated", intval(r["validated"]), "vignettes", "Expert-reviewed vignettes in $what", src_c, panel_h, st))
            push!(rows, ("$(k)_vignettes", intval(r["vignettes"]), "vignettes", "Panel vignettes (acquisitions) in $what", src_c, panel_h, st))
            push!(rows, ("$(k)_effective", r["effective"], "effective acquisitions",
                         "Effective acquisitions, the sum of d(U10) over the acquisitions, in $what", src_c, panel_h, st))
            push!(rows, ("$(k)_corrected_rate", r["corrected_rate"], "positives per effective acquisition",
                         "Wind-corrected occurrence pooled over the span, positives over effective acquisitions, in $what", src_c, panel_h, st))
            if rule == "4d"
                push!(rows, ("$(k)_reviewed_rate", string(parse(Float64, r["positives"]) / parse(Float64, r["validated"])),
                             "positives per reviewed vignette",
                             "Apparent occurrence over the reviewed set, positives over reviewed vignettes (the 4d rule's own rate), in $what",
                             src_c, panel_h, st))
            end
        end
    end
    return rows
end


function main()
    # Current canonical-input hashes.
    isfile(EXPORT) || error("canonical export missing: $EXPORT")
    isfile(LIT_FILE) || error("canonical literature workbook missing: $LIT_FILE")
    isfile(CLEAN) || error("derived clean table missing: $CLEAN\n" *
                           "run analysis/release/deposit_inputs.py first (reproduce.sh does).")
    export_sha = sha256_of(EXPORT)
    lit_sha = sha256_of(LIT_FILE)
    clean_sha = gz_content_sha256(CLEAN)
    REPRODUCE || isfile(WIND_OSW) || error("canonical wind missing: $WIND_OSW\n" *
                              "it is not in the deposit; run with --reproduce.")
    isfile(WIND) || error("derived wind table missing: $WIND\n" *
                          "run analysis/release/deposit_inputs.py first (reproduce.sh does).")
    wind_osw_sha = REPRODUCE ? "NaN" : sha256_of(WIND_OSW)
    wind_sha = gz_content_sha256(WIND)
    isfile(WORLD_SEAS) || error("World Seas shapefile missing: $WORLD_SEAS (unzip data/external/World_Seas_IHO_v3.zip; see README.md, Data)")
    isfile(EXCLUDE_CFG) || error("open-ocean exclude config missing: $EXCLUDE_CFG")
    world_seas_sha = sha256_of(WORLD_SEAS)
    exclude_sha = sha256_of(EXCLUDE_CFG)

    acq = REPRODUCE ? NotRun() : read_kv(ACQ_END)
    lat = REPRODUCE ? NotRun() : read_kv(ACQ_LAT)
    lits = read_kv(LIT_SUM)
    cov = read_kv(COV_SIDE)
    pos = read_kv(POS_SIDE)
    prov = read_kv(CLEAN_PROV)
    reach = read_kv(REACH_SIDE)
    acqgeo = read_kv(ACQGEO_SIDE)
    env = read_kv(ENV_SIDE)
    wprov = REPRODUCE ? NotRun(read_kv(WIND_PROV)) : read_kv(WIND_PROV)
    wcause = REPRODUCE ? NotRun() : read_kv(WIND_CAUSES_SIDE)
    revs = read_kv(REVIEW_SIDE)
    hshare = REPRODUCE ? NotRun() : read_kv(HARVEST_SIDE)
    REPRODUCE || isfile(CENSUS) || error("CDSE census table missing: $CENSUS\nthe harvested shares need it; it is not in the deposit, and --reproduce does not read it")
    census_sha = REPRODUCE ? "NaN" : sha256_of(CENSUS)
    REPRODUCE || isfile(WIND_DONE) || error("list of pulled OSW products missing: $WIND_DONE")
    REPRODUCE || isfile(SYNTH_POINTER) || error("synthetic run pointer missing: $SYNTH_POINTER")
    synth_rel = REPRODUCE ? "NaN" : String(strip(read(SYNTH_POINTER, String)))
    seqd = REPRODUCE ? NotRun() : read_kv(SEQ_D_SIDE)
    seq_in = joinpath(REPO_ROOT, synth_rel, req(seqd, "input_file", SEQ_D_SCRIPT))
    REPRODUCE || isfile(seq_in) || error("stored synthetic output missing: $seq_in")
    seq_in_sha = REPRODUCE ? "NaN" : sha256_of(seq_in)
    done_sha = REPRODUCE ? "NaN" : sha256_of(WIND_DONE)
    # The clustered suite: the runs the pointer lists, the producer's summary, and each run's manifest.
    REPRODUCE || isfile(SUITE_POINTER) || error("synthetic suite pointer missing: $SUITE_POINTER")
    suite_runs = REPRODUCE ? String[] : [String(strip(l)) for l in eachline(SUITE_POINTER) if !isempty(strip(l))]
    suite = SUITE_GIVEN ? read_kv(suite_summary_arg()) : REPRODUCE ? NotRun() : read_kv(SUITE_SIDE)
    suite_mans = Dict{String,Any}()
    for r in suite_runs
        mp = joinpath(REPO_ROOT, r, "manifest.json")
        isfile(mp) || error("suite run manifest missing: $mp")
        suite_mans[r] = parse_json(read(mp, String))
    end
    suite_file_sha(k) = (f = joinpath(REPO_ROOT, get(suite, "$(k)_run", "?"), get(suite, "$(k)_file", "?"));
                         isfile(f) ? sha256_of(f) : "(missing: $f)")

    # Seasonal sidecars: the run named in the pointer, or --seasonal-run.
    sdir, srel = seasonal_run_dir()
    isfile(SEASONAL_CONFIG) || error("seasonal config missing: $SEASONAL_CONFIG")
    scfg_sha = sha256_of(SEASONAL_CONFIG)
    baseline = TOML.parsefile(SEASONAL_CONFIG)["centers"]["rule"]
    rain_year = TOML.parsefile(SEASONAL_CONFIG)["rain"]["year"]
    south_edge = first(TOML.parsefile(SEASONAL_CONFIG)["bands"]["edges"])
    scfg = TOML.parsefile(SEASONAL_CONFIG)
    baseline in CENTER_RULES || error("config [centers] rule `$baseline` is not one the registry knows: " *
                                      join(CENTER_RULES, ", "))
    panel_path = joinpath(sdir, "panel", "analysis_panel.csv.gz")
    det_path = joinpath(sdir, "detectability", "detectability.csv")
    vc_path = joinpath(sdir, "centers", "vignette_center.csv.gz")
    for p in (panel_path, det_path, vc_path)
        isfile(p) || error("missing seasonal output: $p\nrun its stage on $srel first.")
    end
    pprov = read_kv(joinpath(sdir, "panel", "analysis_panel.provenance.csv"))
    dprov = read_kv(joinpath(sdir, "detectability", "detectability.provenance.csv"))
    cprov = read_kv(joinpath(sdir, "centers", "centers.provenance.csv"))
    rprov = read_kv(joinpath(sdir, "robust", "robust.provenance.csv"))
    nprov = read_kv(joinpath(sdir, "rain", "rain.provenance.csv"))
    tprov = read_kv(joinpath(sdir, "timing", "timing.provenance.csv"))
    # The climate stage: its provenance, the RONI and DMI files the config names, and the run's files it read.
    # With --reproduce it does not run (NOT_REPRODUCED): its checks are left out and its rows not written.
    clprov = REPRODUCE ? NotRun() : read_kv(joinpath(sdir, "climate", "climate.provenance.csv"))
    roni_path = joinpath(REPO_ROOT, "data", "external", scfg["climate"]["roni_file"])
    dmi_path = joinpath(REPO_ROOT, "data", "external", scfg["climate"]["dmi_file"])
    for p in (roni_path, dmi_path)
        REPRODUCE || isfile(p) || error("climate index missing: $p (named in $SEASONAL_CONFIG)")
    end
    cl_in = REPRODUCE ? Dict(k => "NaN" for k in ("roni", "dmi", "ym", "cycle", "cells")) :
            Dict("roni" => sha256_of(roni_path), "dmi" => sha256_of(dmi_path),
                 "ym" => sha256_of(joinpath(sdir, "robust", "center_$(baseline)_year_month.csv")),
                 "cycle" => sha256_of(joinpath(sdir, "robust", "center_$(baseline)_cycle.csv")),
                 "cells" => sha256_of(joinpath(sdir, "centers", "cells.csv")))
    rjprov = read_kv(RAIN_PROV)
    panel_sha = gz_content_sha256(panel_path)
    det_sha = sha256_of(det_path)
    vc_sha = gz_content_sha256(vc_path)
    bh_path = joinpath(sdir, "robust", "band_harmonic.csv")
    isfile(bh_path) || error("missing seasonal output: $bh_path\nrun the robust stage on $srel first.")
    bh_sha = sha256_of(bh_path)
    # The sensitivity and MLD-comparison stages, and the MLD join they lean on.
    sprov = read_kv(joinpath(sdir, "sensitivity", "sensitivity.provenance.csv"))
    mprov = read_kv(joinpath(sdir, "mld", "mld.provenance.csv"))
    mjprov = read_kv(MLD_PROV)
    isfile(MLD_DERIVED) || error("derived MLD table missing: $MLD_DERIVED\nrun analysis/mld/sample_mld.py.")
    mld_sha = gz_content_sha256(MLD_DERIVED)
    bc_path = joinpath(sdir, "robust", "band_cycle.csv")
    isfile(bc_path) || error("missing seasonal output: $bc_path\nrun the robust stage on $srel first.")
    bc_sha = sha256_of(bc_path)
    halves_sha = sha256_of(joinpath(sdir, "panel", "halves.csv"))
    first_kept, last_kept = panel_span_months(sdir, pprov)

    # The suite's gate rows: the runs the producer read are the runs the pointer lists; every file it read is
    # unchanged; every run's panel is this seasonal run's panel; every run's config, parsed, is the current one.
    suite_checks = REPRODUCE ? Any[] : Any[("synthetic suite (runs listed)",
                        join([get(suite, "run_$i", "") for i in 1:parse(Int, get(suite, "n_runs", "0"))], " "),
                        join(suite_runs, " "))]
    for k in SUITE_FILES
        push!(suite_checks, ("synthetic suite ($k file)", get(suite, "$(k)_sha256", ""), suite_file_sha(k)))
    end
    for (i, r) in enumerate(suite_runs)
        m = suite_mans[r]
        push!(suite_checks, ("synthetic suite run $i (manifest)", get(suite, "run_$(i)_manifest_sha256", ""),
                             sha256_of(joinpath(REPO_ROOT, r, "manifest.json"))))
        ph = collect(values(m["inputs"]))
        push!(suite_checks, ("synthetic suite run $i (panel)", length(ph) == 1 ? String(only(ph)) : "($(length(ph)) inputs)",
                             panel_sha))
        push!(suite_checks, ("synthetic suite run $i (config, parsed)", suite_config_check(m, scfg), "equal"))
    end

    # --- Audit gate: every producer must have run against the current inputs ---
    checks = [
        ("acquisition rate summary",       get(acq, "input_sha256", ""),             export_sha),
        ("latency summary",                get(lat, "input_sha256", ""),             export_sha),
        ("clean table (from raw export)",  get(prov, "input_export_sha256", ""),     export_sha),
        ("clean table (on disk)",          get(prov, "output_clean_sha256", ""),     clean_sha),
        ("coverage figure (clean)",        get(cov, "input_clean_sha256", ""),       clean_sha),
        ("validated-positives (clean)",    get(pos, "input_clean_sha256", ""),       clean_sha),
        ("coverage figure (literature)",   get(cov, "input_literature_sha256", ""),  lit_sha),
        ("literature-coverage summary",    get(lits, "input_sha256", ""),            lit_sha),
        ("reach producer (clean)",         get(reach, "input_clean_sha256", ""),      clean_sha),
        ("reach producer (literature)",    get(reach, "input_literature_sha256", ""), lit_sha),
        ("reach producer (World Seas)",    get(reach, "input_world_seas_sha256", ""), world_seas_sha),
        ("reach producer (exclude cfg)",   get(reach, "input_exclude_sha256", ""),    exclude_sha),
        ("acquisition-geometry (clean)",   get(acqgeo, "input_clean_sha256", ""),     clean_sha),
        ("wv envelope (clean)",            get(env, "input_clean_sha256", ""),        clean_sha),
        ("wv envelope (literature)",       get(env, "input_literature_sha256", ""),   lit_sha),
        ("wind join (clean)",              get(wprov, "input_clean_sha256", ""),      clean_sha),
        ("wind join (OSW wind)",           get(wprov, "input_wind_sha256", ""),       wind_osw_sha),
        ("wind join (on disk)",            get(wprov, "output_wind_sha256", ""),      wind_sha),
        ("wind causes (wind join)",        get(wcause, "input_wind_sha256", ""),      wind_sha),
        ("wind causes (pulled products)",  get(wcause, "input_done_sha256", ""),      done_sha),
        ("archive review (export)",        get(revs, "input_export_sha256", ""),      export_sha),
        ("archive review (clean)",         get(revs, "input_clean_sha256", ""),       clean_sha),
        ("harvest share (export)",         get(hshare, "input_export_sha256", ""),    export_sha),
        ("harvest share (census)",         get(hshare, "input_census_sha256", ""),    census_sha),
        ("harvest share (seasonal run)",   get(hshare, "input_seasonal_run", ""),     REPRODUCE ? "NaN" : srel),
        ("harvest share (panel halves)",   get(hshare, "input_halves_sha256", ""),    REPRODUCE ? "NaN" : halves_sha),
        ("sequential d (suite run)",       get(seqd, "input_run", ""),                synth_rel),
        ("sequential d (suite output)",    get(seqd, "input_sha256", ""),             seq_in_sha),
        ("seasonal panel (wind join)",     get(pprov, "input_wind_sha256", ""),       wind_sha),
        ("seasonal panel (config)",        get(pprov, "config_sha256", ""),           scfg_sha),
        ("detectability (panel)",          get(dprov, "input_panel_sha256", ""),      panel_sha),
        ("detectability (config)",         get(dprov, "config_sha256", ""),           scfg_sha),
        ("centers (panel)",                get(cprov, "input_panel_sha256", ""),      panel_sha),
        ("centers (detectability)",        get(cprov, "input_detectability_sha256", ""), det_sha),
        ("centers (config)",               get(cprov, "config_sha256", ""),           scfg_sha),
        ("robust (panel)",                 get(rprov, "input_panel_sha256", ""),      panel_sha),
        ("robust (detectability)",         get(rprov, "input_detectability_sha256", ""), det_sha),
        ("robust (centers)",               get(rprov, "input_centers_sha256", ""),    vc_sha),
        ("robust (config)",                get(rprov, "config_sha256", ""),           scfg_sha),
        ("rain (config)",                  get(nprov, "config_sha256", ""),           scfg_sha),
        ("rain (panel)",                   get(nprov, "input_panel_sha256", ""),      panel_sha),
        ("rain (rain join)",               get(nprov, "rain_output_sha256", ""),      get(rjprov, "output_rain_sha256", "(none)")),
        ("rain join (clean)",              get(rjprov, "input_clean_sha256", ""),     clean_sha),
        ("band harmonic (as rain read it)", get(nprov, "input_band_harmonic_sha256", ""), bh_sha),
        ("sensitivity (panel)",            get(sprov, "input_panel_sha256", ""),      panel_sha),
        ("sensitivity (detectability)",    get(sprov, "input_detectability_sha256", ""), det_sha),
        ("sensitivity (config)",           get(sprov, "config_sha256", ""),           scfg_sha),
        ("mld comparison (panel)",         get(mprov, "input_panel_sha256", ""),      panel_sha),
        ("mld comparison (centers)",       get(mprov, "input_centers_sha256", ""),    vc_sha),
        ("mld comparison (band cycle)",    get(mprov, "input_band_cycle_sha256", ""), bc_sha),
        ("mld comparison (config)",        get(mprov, "config_sha256", ""),           scfg_sha),
        ("mld comparison (MLD join)",      get(mprov, "input_mld_sha256", ""),        mld_sha),
        ("MLD join (on disk)",             get(mjprov, "output_mld_sha256", ""),      mld_sha),
        ("MLD join (clean)",               get(mjprov, "input_clean_sha256", ""),     clean_sha),
        ("timing (panel)",                 get(tprov, "input_panel_sha256", ""),      panel_sha),
        ("timing (detectability)",         get(tprov, "input_detectability_sha256", ""), det_sha),
        ("timing (config)",                get(tprov, "config_sha256", ""),           scfg_sha),
        ("climate (config)",               get(clprov, "config_sha256", ""),          scfg_sha),
        ("climate (center year-months)",   get(clprov, "input_center_year_month_sha256", ""), cl_in["ym"]),
        ("climate (center cycles)",        get(clprov, "input_center_cycle_sha256", ""), cl_in["cycle"]),
        ("climate (cells)",                get(clprov, "input_cells_sha256", ""),     cl_in["cells"]),
        ("climate (RONI)",                 get(clprov, "input_roni_sha256", ""),      cl_in["roni"]),
        ("climate (DMI)",                  get(clprov, "input_dmi_sha256", ""),       cl_in["dmi"]),
        ("climate (World Seas)",           get(clprov, "input_world_seas_sha256", ""), world_seas_sha),
        suite_checks...,
    ]
    REPRODUCE && filter!(c -> c[2] != "NaN" && c[3] != "NaN", checks)
    stale = [(n, g, w) for (n, g, w) in checks if g != w]
    if !isempty(stale)
        println("ABORT: producer output(s) were computed against a different input than the")
        println("current canonical file. Re-run the stale producer(s), then rebuild:")
        for (n, g, w) in stale
            println("  $n")
            println("    recorded: $(isempty(g) ? "(none)" : g)")
            println("    current : $w")
        end
        exit(1)
    end
    println("audit: all $(length(checks)) producer/provenance hashes match the current canonical inputs.")

    today = string(Date(now(UTC)))
    exp_h = "sha256:" * export_sha
    lit_h = "sha256:" * lit_sha
    clean_h = "sha256:" * clean_sha
    ws_h = "sha256:" * world_seas_sha
    oo_area = parse(Float64, reach["open_ocean_area_km2"])
    foot_pct = string(round(100.0 * parse(Float64, pos["footprint_union_km2"]) / oo_area, digits=4))
    lit_pct  = string(round(100.0 * parse(Float64, lits["studied_union_km2"]) / oo_area, digits=4))
    wind_h = "sha256:" * wind_osw_sha
    w_clean = parse(Float64, wprov["n_clean"])
    wind_match_pct = string(round(100.0 * parse(Float64, wprov["n_matched"]) /
                                  parse(Float64, wprov["n_in_pulled_months"]), digits=4))
    wind_ecmwf_missing_pct = string(round(100.0 * (w_clean - parse(Float64, wprov["n_with_ecmwf"])) /
                                          w_clean, digits=4))
    # Regions outside the envelope: the three classes must cover the producer's regions, and
    # those must be the literature summary's study regions, or the count is of another workbook.
    env_outside = req(env, "lit_regions_outside_full", ENV_SCRIPT)
    env_classes = sum(parse(Int, req(env, "lit_regions_$(k)_full", ENV_SCRIPT)) for k in ("outside", "partial", "inside"))
    env_classes == parse(Int, req(env, "lit_regions_total", ENV_SCRIPT)) ||
        error("envelope: outside + partial + inside = $env_classes, not the $(env["lit_regions_total"]) regions it read")
    env["lit_regions_total"] == lits["study_regions"] ||
        error("envelope read $(env["lit_regions_total"]) regions, the literature summary $(lits["study_regions"])")
    # Kurekin et al. 2020 (paper 152) has two boxes; another number is another workbook.
    req(env, "paper152_boxes", ENV_SCRIPT) == "2" ||
        error("envelope: paper 152 has $(env["paper152_boxes"]) boxes, two expected")
    kurekin_pos = req(env, "paper152_positives", ENV_SCRIPT)

    # Each row: (id, value, unit, description, source, hash, status)
    rows = [
        ("wv_vignettes_harvested", acq["unique_vignettes"], "vignettes",
         "WV vignettes in the current harvested export (deduplicated on esa_id)",
         "$ACQ_SCRIPT <- $EXP_REL", exp_h, "provisional"),
        ("wv_harvested_span_start", acq["first_day"], "date",
         "Earliest sensing day in the current harvested export",
         "$ACQ_SCRIPT <- $EXP_REL", exp_h, "provisional"),
        ("wv_harvested_span_end", acq["last_day"], "date",
         "Latest sensing day in the current harvested export",
         "$ACQ_SCRIPT <- $EXP_REL", exp_h, "provisional"),
        # The Abstract's span in years: wv_harvested_span_start and _end, same provenance.
        ("wv_harvested_span_years_abstract", "$(acq["first_day"]) to $(acq["last_day"])", "dates",
         "Abstract display form of wv_harvested_span_start and wv_harvested_span_end, in years (same values and provenance)",
         "$ACQ_SCRIPT <- $EXP_REL", exp_h, "provisional"),
        ("wv_active_days", acq["active_days"], "days",
         "Days carrying data in the current harvested export",
         "$ACQ_SCRIPT <- $EXP_REL", exp_h, "provisional"),
        ("wv_active_day_median_rate", acq["active_day_median"], "vignettes/day",
         "Median daily WV vignette rate over active days; IQR $(acq["active_day_iqr_low"]) to $(acq["active_day_iqr_high"])",
         "$ACQ_SCRIPT <- $EXP_REL", exp_h, "provisional"),
        # Latency: the floor is over the whole export, the distribution over the current
        # configuration only, and any figure quoted from here carries its window. The maximum is censored and is never registered.
        ("iws_acq_to_storage_latency_min_h", need(lat, "floor_all_h", LAT_SCRIPT), "hours",
         "Fastest observed acquisition-to-storage latency, over every vignette in the export (n=$(lat["n_all"])); a record, so it takes the largest sample available and can only fall",
         "$LAT_SCRIPT <- $EXP_REL", exp_h, "provisional"),
        ("iws_acq_to_storage_latency_median_h", need(lat, "median_h", LAT_SCRIPT), "hours",
         "Median acquisition-to-storage latency in the current service configuration: sensing $(lat["since_acquisition"]) to $(lat["window_6h_last_day"]), whole completed sensing days (n=$(lat["n_window_6h"])); IQR $(lat["iqr_low_h"]) to $(lat["iqr_high_h"])",
         "$LAT_SCRIPT <- $EXP_REL", exp_h, "provisional"),
        ("iws_latency_within_6h_pct", need(lat, "within_6h_pct", LAT_SCRIPT), "%",
         "Share of held WV imagery in the catalogue within 6 h of sensing, current configuration: sensing $(lat["since_acquisition"]) to $(lat["window_6h_last_day"]), whole completed sensing days (n=$(lat["n_window_6h"])). Denominator is the imagery the service holds; the capture fraction against ESA's published archive is unmeasured",
         "$LAT_SCRIPT <- $EXP_REL", exp_h, "provisional"),

        ("lit_study_regions", lits["study_regions"], "regions",
         "Geolocated prior ISW study regions (multi-region papers decomposed into disjoint boxes)",
         "$LIT_SCRIPT <- $LIT_REL", lit_h, "provisional"),
        ("lit_papers", lits["papers"], "papers",
         "Distinct prior ISW papers with a recoverable study footprint",
         "$LIT_SCRIPT <- $LIT_REL", lit_h, "provisional"),
        ("scs_literature_share_by_region_pct", lits["scs_share_by_region_pct"], "%",
         "Share of prior ISW study regions in the South China Sea (ocean basin contains 'South China Sea')",
         "$LIT_SCRIPT <- $LIT_REL", lit_h, "provisional"),
        ("scs_literature_share_by_paper_pct", lits["scs_share_by_paper_pct"], "%",
         "Share of prior ISW papers with any South China Sea study region",
         "$LIT_SCRIPT <- $LIT_REL", lit_h, "provisional"),
        ("scs_literature_share_by_area_pct", lits["scs_share_by_area_pct"], "%",
         "Share of prior studied ocean area (bounding-box union) lying in the South China Sea",
         "$LIT_SCRIPT <- $LIT_REL", lit_h, "provisional"),
        ("literature_studied_union_km2", kmint(lits["studied_union_km2"]), "km2",
         "Total prior studied ocean area (cos-weighted union of study-region bounding boxes)",
         "$LIT_SCRIPT <- $LIT_REL", lit_h, "provisional"),
        ("literature_studied_pct_ocean", lit_pct, "%",
         "Prior systematic ISW ocean coverage: prior studied area as a fraction of the open ocean (World Seas IHO v3 minus marginal/enclosed seas; generous bounding-box union, so an upper bound on what was ever studied)",
         "$LIT_SCRIPT union / $REACH_SCRIPT open-ocean area", lit_h, "provisional"),

        ("iws_vignettes_analysed", cov["n_vignettes"], "vignettes",
         "Ocean WV vignettes analysed in the coverage figure (after on-land filter)",
         "$COV_SCRIPT <- $EXP_REL", exp_h, "provisional"),
        ("iws_vignettes_analysed_abstract", cov["n_vignettes"], "vignettes",
         "Abstract display bound of iws_vignettes_analysed (same value and provenance)",
         "$COV_SCRIPT <- $EXP_REL", exp_h, "provisional"),
        ("iws_footprint_union_km2", kmint(pos["footprint_union_km2"]), "km2",
         "Ocean area imaged by the WV archive (union of $(pos["footprint_km"]) km nominal footprints)",
         "$POS_SCRIPT <- $EXP_REL", exp_h, "provisional"),
        ("iws_footprint_pct_ocean", foot_pct, "%",
         "WV-imaged ocean area as a fraction of the open ocean (World Seas IHO v3 minus marginal/enclosed seas; footprint union)",
         "$POS_SCRIPT union / $REACH_SCRIPT open-ocean area", exp_h, "provisional"),
        ("open_ocean_area_km2", kmint(reach["open_ocean_area_km2"]), "km2",
         "Open-ocean area denominator (World Seas IHO v3 minus marginal/enclosed seas; cos-weighted grid integration); denominator for the imaged-area percentages",
         "$REACH_SCRIPT <- World Seas IHO v3", ws_h, "provisional"),
        ("iws_reach_h3_r2_pct", reach["iws_reach_h3_r2_pct"], "%",
         "WV observational reach: open-ocean H3 r2 cells the WV footprints touch, as a fraction of open-ocean cells (extent->cells; denominator = World Seas IHO v3 minus marginal/enclosed seas)",
         "$REACH_SCRIPT <- $CLEAN_REL + World Seas IHO v3", clean_h, "provisional"),
        ("iws_reach_h3_r3_pct", reach["iws_reach_h3_r3_pct"], "%",
         "WV observational reach at H3 r3 (resolution sensitivity; r2 is the working baseline)",
         "$REACH_SCRIPT <- $CLEAN_REL + World Seas IHO v3", clean_h, "provisional"),
        ("iws_reach_h3_r2_cells_touched", reach["iws_reach_h3_r2_cells_touched"], "cells",
         "Open-ocean H3 r2 cells touched by the WV footprints",
         "$REACH_SCRIPT <- $CLEAN_REL + World Seas IHO v3", clean_h, "provisional"),
        ("iws_reach_h3_r3_cells_touched", reach["iws_reach_h3_r3_cells_touched"], "cells",
         "Open-ocean H3 r3 cells touched by the WV footprints",
         "$REACH_SCRIPT <- $CLEAN_REL + World Seas IHO v3", clean_h, "provisional"),
        ("reach_h3_r2_ocean_cells_total", reach["iws_reach_h3_r2_ocean_cells_total"], "cells",
         "Open-ocean denominator: H3 r2 cells in open ocean (World Seas IHO v3 minus marginal/enclosed seas); shared by both reach layers",
         "$REACH_SCRIPT <- World Seas IHO v3", ws_h, "provisional"),
        ("reach_h3_r3_ocean_cells_total", reach["iws_reach_h3_r3_ocean_cells_total"], "cells",
         "Open-ocean denominator: H3 r3 cells in open ocean; shared by both reach layers",
         "$REACH_SCRIPT <- World Seas IHO v3", ws_h, "provisional"),
        ("lit_reach_h3_r2_pct", reach["lit_reach_h3_r2_pct"], "%",
         "Literature observational reach: open-ocean H3 r2 cells the prior study-region boxes touch, as a fraction of open-ocean cells (same denominator and extent->cells rule as WV)",
         "$REACH_SCRIPT <- $LIT_REL + World Seas IHO v3", lit_h, "provisional"),
        ("lit_reach_h3_r3_pct", reach["lit_reach_h3_r3_pct"], "%",
         "Literature observational reach at H3 r3 (resolution sensitivity)",
         "$REACH_SCRIPT <- $LIT_REL + World Seas IHO v3", lit_h, "provisional"),
        ("lit_reach_h3_r2_cells_touched", reach["lit_reach_h3_r2_cells_touched"], "cells",
         "Open-ocean H3 r2 cells touched by the prior study-region boxes",
         "$REACH_SCRIPT <- $LIT_REL + World Seas IHO v3", lit_h, "provisional"),
        ("lit_reach_h3_r3_cells_touched", reach["lit_reach_h3_r3_cells_touched"], "cells",
         "Open-ocean H3 r3 cells touched by the prior study-region boxes",
         "$REACH_SCRIPT <- $LIT_REL + World Seas IHO v3", lit_h, "provisional"),
        ("lit_regions_out_of_scope", reach["lit_regions_out_of_scope"], "regions",
         "Prior study regions lying entirely outside the open-ocean denominator (enclosed and marginal seas; reported beside the comparison)",
         "$REACH_SCRIPT <- $LIT_REL + World Seas IHO v3", lit_h, "provisional"),

        # Envelope denominator: the share of the ocean wave mode can observe that prior work
        # examined. The producer's 2024-basis figures are a sensitivity and stay out; WV reach
        # against the envelope is 100% by construction and is never registered.
        ("lit_reach_wv_envelope_r2_pct", env["lit_reach_envelope_full_pct"], "%",
         "Like-for-like literature reach: open-ocean H3 r2 cells the prior study-region boxes touch, as a fraction of the cells the WV acquisition envelope reaches (denominator is the archive's own occupied-cell envelope, not the geographic open ocean)",
         "$ENV_SCRIPT <- $LIT_REL + $CLEAN_REL", lit_h, "provisional"),
        ("lit_reach_wv_envelope_r2_cells_touched", env["lit_reach_envelope_full_cells"], "cells",
         "H3 r2 cells inside the WV acquisition envelope that the prior study-region boxes touch",
         "$ENV_SCRIPT <- $LIT_REL + $CLEAN_REL", lit_h, "provisional"),
        ("wv_envelope_r2_cells_total", env["denom_envelope_full_cells"], "cells",
         "WV acquisition envelope: H3 r2 cells the archive's footprints occupy; denominator for the like-for-like literature reach only, the WV layer's own reach against it being 100% by construction",
         "$ENV_SCRIPT <- $CLEAN_REL", clean_h, "provisional"),
        ("lit_regions_outside_wv_envelope_r2", env_outside, "regions",
         "Prior study regions none of whose H3 r2 cells lies in the full-archive WV acquisition envelope, of " *
         "$(env["lit_regions_total"]) ($(env["lit_regions_partial_full"]) partly and $(env["lit_regions_inside_full"]) wholly inside)",
         "$ENV_SCRIPT <- $LIT_REL + $CLEAN_REL", lit_h, "provisional"),
        ("kurekin_boxes_confirmed_positives", kurekin_pos, "confirmed positives",
         "Confirmed positives among the clean vignettes whose centroid lies in either study-region box of Kurekin " *
         "et al. 2020 (corpus paper 152: the UK shelf and Hatton-Rockall; bounds inclusive), over the archive's span; " *
         "$(env["paper152_vignettes"]) vignettes, $(env["paper152_reviewed"]) reviewed",
         "$ENV_SCRIPT <- $LIT_REL + $CLEAN_REL", clean_h, "provisional"),

        ("iws_confirmed_positives", pos["n_positive"], "vignettes",
         "Human-confirmed-positive ISW detections (verdict verified_positive, ocean only)",
         "$POS_SCRIPT <- $EXP_REL", exp_h, "provisional"),
        ("iws_confirmed_positives_abstract", pos["n_positive"], "vignettes",
         "Abstract display bound of iws_confirmed_positives (same value and provenance)",
         "$POS_SCRIPT <- $EXP_REL", exp_h, "provisional"),
        ("iws_validated_vignettes", pos["n_validated"], "vignettes",
         "Human-validated WV vignettes (ocean only)",
         "$POS_SCRIPT <- $EXP_REL", exp_h, "provisional"),

        ("acq_n_spots", acqgeo["acq_n_spots"], "spots",
         "Recovered WV acquisition spots at the declared 0.1 deg grid-snap (eight-connected occupied cells merged); the n behind every spacing statistic below",
         "$ACQGEO_SCRIPT <- $CLEAN_REL", clean_h, "provisional"),
        ("acq_spot_nn_spacing_median_km", acqgeo["acq_spot_nn_spacing_median_km"], "km",
         "Effective WV acquisition field: median nearest-neighbour great-circle spacing between recovered acquisition spots (0.1 deg grid-snap), against the mission's nominal 100 km single-track along-orbit spacing",
         "$ACQGEO_SCRIPT <- $CLEAN_REL", clean_h, "provisional"),
        # Both are quoted in Methods, so each has its own row.
        ("acq_spot_nn_spacing_p05_km", acqgeo["acq_spot_nn_spacing_p05_km"], "km",
         "5th-percentile nearest-neighbour spacing between recovered WV acquisition spots (0.1 deg grid-snap)",
         "$ACQGEO_SCRIPT <- $CLEAN_REL", clean_h, "provisional"),
        ("acq_spot_nn_spacing_p95_km", acqgeo["acq_spot_nn_spacing_p95_km"], "km",
         "95th-percentile nearest-neighbour spacing between recovered WV acquisition spots (0.1 deg grid-snap)",
         "$ACQGEO_SCRIPT <- $CLEAN_REL", clean_h, "provisional"),
        ("acq_within_spot_p95_radius_km", acqgeo["acq_within_spot_p95_radius_km"], "km",
         "WV positional repeatability: median over recovered spots of the 95th-percentile member radius about the spot centre (sub-kilometre)",
         "$ACQGEO_SCRIPT <- $CLEAN_REL", clean_h, "provisional"),
        ("acq_spot_frac_neighbour_within_50km", acqgeo["acq_spot_frac_neighbour_within_50km"], "fraction",
         "Fraction of recovered WV acquisition spots with another spot within 50 km (0.1 deg grid-snap)",
         "$ACQGEO_SCRIPT <- $CLEAN_REL", clean_h, "provisional"),

        ("wind_osw_matched_pct", wind_match_pct, "%",
         "Share of clean vignettes in the pulled months with a Sentinel-1 Level-2 OSW row (matched on esa_id)",
         "$WIND_SCRIPT <- $WIND_REL + $CLEAN_REL", wind_h, "provisional"),
        ("wind_ecmwf_missing_pct", wind_ecmwf_missing_pct, "%",
         "Share of clean vignettes with no ECMWF wind speed after the join; the four cause rows below " *
         "(wind_no_product_pct, wind_no_value_pct, wind_corrupt_pct, wind_misplaced_pct) sum to it",
         "$WIND_SCRIPT <- $WIND_REL + $CLEAN_REL", wind_h, "provisional"),
        (REPRODUCE ? Any[] : wind_cause_rows(wcause, w_clean, wprov))...,
        review_rows(revs, clean_h)...,
        (REPRODUCE ? Any[] : seq_d_rows(seqd, synth_rel, seq_in_sha))...,
        (REPRODUCE && !SUITE_GIVEN ? Any[] : suite_rows(suite))...,
        ("wind_osw_aux_corrupt_rows", wprov["n_osw_aux_corrupt"], "OSW rows",
         "OSW rows whose ECMWF speed lies outside 0-60 m/s, all IPF 003.51 (April-May 2022); their winds, directions, wave age and wind-sea height set missing",
         "$WIND_SCRIPT <- $WIND_REL", wind_h, "provisional"),
        ("wind_osw_misplaced_vignettes", wprov["n_osw_misplaced"], "vignettes",
         "Matched vignettes whose OSW position lies more than $(wprov["max_offset_km_enforced"]) km from our centroid (IPF 003.90 to 003.92); OSW values set missing",
         "$WIND_SCRIPT <- $WIND_REL + $CLEAN_REL", wind_h, "provisional"),
        ("wind_osw_offset_median_km", wprov["offset_km_median"], "km",
         "Median distance from the OSW position to our centroid, matched vignettes kept",
         "$WIND_SCRIPT <- $WIND_REL + $CLEAN_REL", wind_h, "provisional"),

        # External: carried verbatim from a source, with no producer. Values quoted from a cited
        # reference stay in the text with their citation.
        ("wv_archive_start_year", "2014", "year",
         "Sentinel-1 WV archive start (S1A launch 2014-04-03); full archive predates the harvested subset",
         "ESA", "", "established"),
    ]
    rows = vcat(Any[r for r in rows],
                harvest_share_rows(hshare, acq, first_kept, last_kept, req(pprov, "months_kept_baseline", PANEL_SCRIPT)),
                seasonal_rows(sdir, srel, pprov, cprov, rprov, "sha256:" * panel_sha, baseline),
                panel_span_rows(first_kept, last_kept, srel, pprov, "sha256:" * panel_sha),
                rain_rows(nprov, srel, "sha256:" * panel_sha, rain_year),
                midlat_rows(sdir, srel, "sha256:" * panel_sha),
                south_rows(pprov, south_edge, "sha256:" * panel_sha),
                seasonal_result_rows(sdir, srel, scfg, pprov, dprov, cprov, det_path, "sha256:" * panel_sha),
                center_harmonic_rows(sdir, srel, cprov, rprov),
                band_test_rows(sdir, srel, scfg),
                center_centroid_rows(sdir, srel, cprov),
                timing_rows(sdir, srel, tprov, scfg),
                climate_rows(sdir, srel, clprov, req(pprov, "months_kept_baseline", PANEL_SCRIPT), cprov, scfg))
    rowval(id) = only(r[2] for r in rows if r[1] == id)

    if REPRODUCE
        i = findfirst(==("--reproduce"), ARGS)
        i < length(ARGS) || error("--reproduce needs an output file")
        skip = SUITE_GIVEN ? [s for s in NOT_REPRODUCED if s != SUITE_SCRIPT] : collect(NOT_REPRODUCED)
        kept = [r for r in rows if !isempty(r[6]) && !any(startswith(r[5], s) for s in skip)]
        nan = [r[1] for r in kept if occursin("NaN", string(r[2]))]
        isempty(nan) || println("WARNING: rows of producers that ran hold NaN: ", join(nan, ", "))
        open(ARGS[i + 1], "w") do f
            println(f, "claim_id,value")
            for r in kept
                println(f, join(csvfield.((r[1], r[2])), ","))
            end
        end
        println("wrote $(ARGS[i + 1])  ($(length(kept)) rows; $(length(rows) - length(kept)) left out: " *
                "producers that did not run, and the external row)")
        return
    end

    # The reported form for every row the manuscript quotes. A row absent from here is not
    # quoted anywhere and gets an empty field. The orphan check catches a claim_id misspelled
    # in this table, which would otherwise fail silently and leave the row unrendered.
    report = Dict{String,String}(
        "wv_vignettes_harvested"              => grouped(acq["unique_vignettes"]),
        "wv_harvested_span_start"             => acq["first_day"],
        "wv_harvested_span_end"               => acq["last_day"],
        # "from 2017 to 2026" (Abstract): the years of the two dates, which must parse as ISO days
        "wv_harvested_span_years_abstract"    => "$(year(Date(acq["first_day"]))) to $(year(Date(acq["last_day"])))",
        # "three unclassified vignettes" (Methods): spelled, as small counts are
        "clean_vignettes_unclassified"        => spell(revs["n_unclassified"]),
        "wv_active_day_median_rate"          => order_words(acq["active_day_median"], 1000, "thousand"),
        "iws_acq_to_storage_latency_min_h"    => dp1(need(lat, "floor_all_h", LAT_SCRIPT)) * " h",
        "iws_acq_to_storage_latency_median_h" => dp1(need(lat, "median_h", LAT_SCRIPT)) * " h",
        "lit_papers"                          => lits["papers"],
        "lit_study_regions"                   => lits["study_regions"],
        "iws_vignettes_analysed"              => grouped(cov["n_vignettes"]),
        "iws_footprint_union_km2"             => about_millions(pos["footprint_union_km2"], "km²"),
        "open_ocean_area_km2"                 => grouped(kmint(reach["open_ocean_area_km2"])) * " km²",
        "iws_reach_h3_r2_pct"                 => over_pct(reach["iws_reach_h3_r2_pct"]),
        "lit_reach_h3_r2_pct"                 => about_pct(reach["lit_reach_h3_r2_pct"]),
        "lit_regions_out_of_scope"            => spell(reach["lit_regions_out_of_scope"]),
        "lit_reach_wv_envelope_r2_pct"        => about_pct(env["lit_reach_envelope_full_pct"]),
        "lit_regions_outside_wv_envelope_r2"  => spell(env_outside),
        # "(422 of 3,912 cells)", Supplementary envelope figure legend
        "lit_reach_wv_envelope_r2_cells_touched" => grouped(string(env["lit_reach_envelope_full_cells"])),
        "wv_envelope_r2_cells_total"          => grouped(string(env["denom_envelope_full_cells"])),
        # "holds one confirmed positive in nine years" (Results)
        "kurekin_boxes_confirmed_positives"   => spell(kurekin_pos),
        "south_of_s60_vignettes"              => grouped(rowval("south_of_s60_vignettes")),
        "south_of_s60_positives"              => spell(rowval("south_of_s60_positives")),
        "iws_confirmed_positives"             => grouped(pos["n_positive"]),
        "iws_confirmed_positives_abstract"    => more_than_thousands(pos["n_positive"]),
        "iws_vignettes_analysed_abstract"     => more_than_millions(cov["n_vignettes"]),
        "iws_validated_vignettes"             => grouped(pos["n_validated"]),
        "acq_n_spots"                         => grouped(acqgeo["acq_n_spots"]),
        "acq_spot_nn_spacing_median_km"       => dp2(acqgeo["acq_spot_nn_spacing_median_km"]) * " km",
        # Quoted as a pair, "16.1 to 48.3 km", so the unit hangs off the second one only.
        "acq_spot_nn_spacing_p05_km"          => dp1(acqgeo["acq_spot_nn_spacing_p05_km"]),
        "acq_spot_nn_spacing_p95_km"          => dp1(acqgeo["acq_spot_nn_spacing_p95_km"]),
        "acq_within_spot_p95_radius_km"       => dp2(acqgeo["acq_within_spot_p95_radius_km"]) * " km",
        # Stored as a fraction and quoted as a percentage.
        "acq_spot_frac_neighbour_within_50km" =>
            dp1(string(100 * parse(Float64, acqgeo["acq_spot_frac_neighbour_within_50km"]))) * "%",
        "wv_archive_start_year"               => "2014",
        "wind_ecmwf_missing_pct"              => dp2(wind_ecmwf_missing_pct) * "%",
        # Quoted as a pair, "0.90 to 1.58" (Methods, Testing on synthetic data).
        "synthetic_seq_d_min"                 => dp2(seqd["seq_min"]),
        "synthetic_seq_d_max"                 => dp2(seqd["seq_max"]),
        # "positives were about 15% less common in rainy vignettes"
        "rain_rainy_dry_held_ratio_any"       => about_reduction_pct(rowval("rain_rainy_dry_held_ratio_any")),
        "midlat_occurrence_ratio_n30_45_s45_30" => dp1(rowval("midlat_occurrence_ratio_n30_45_s45_30")),
        # Counts in digits, grouped over 999; the years per month spelled, as a
        # pair ("eight to ten years"); the OSW match share as a bound, close enough to 100 that a rounding would
        # read as complete.
        "centers_amc_count"                   => grouped(rowval("centers_amc_count")),
        "centers_amc_cells_elevated"          => grouped(rowval("centers_amc_cells_elevated")),
        "center_months_excluded"              => grouped(rowval("center_months_excluded")),
        "years_per_month_band_min"            => spell(rowval("years_per_month_band_min")),
        "years_per_month_band_max"            => spell(rowval("years_per_month_band_max")),
        "wind_osw_matched_pct"                => over_pct(wind_match_pct),
    )
    # Methods rows given exact forms: the model version as recorded, counts grouped above
    # 999, shares by share_pct, the misplaced share to three decimals (two print 0.00%), the OSW offset with its
    # unit, which the text therefore does not write after the number.
    report["model_version"] = rowval("model_version")
    for id in ("azimuth_check_disagree", "azimuth_check_pairs", "reviewed_below_threshold", "qc_dropped_positives",
               "months_kept", "months_total", "rain_full_vignettes")
        report[id] = grouped(rowval(id))
    end
    for id in ("confirmed_share_wv1", "confirmed_share_wv2", "model_positives_reviewed_pct", "qc_dropped_pct",
               "wind_no_product_pct", "wind_no_value_pct", "wind_corrupt_pct", "model_positives_inconclusive_pct",
               "model_positives_confirmed_of_conclusive_pct")
        report[id] = share_pct(rowval(id))
    end
    report["wind_misplaced_pct"] = small_share_pct(rowval("wind_misplaced_pct"))
    report["wind_osw_offset_median_km"] = dp2(rowval("wind_osw_offset_median_km")) * " km"
    # Seasonal results, as Results and Discussion quote them: "in all eight bands", "August",
    # "1.55 times the band's mean", "63 of 64", "r from -0.91 to -0.55", "between 3 and 5 m s⁻¹", "about 87%".
    # seasonal_year_left_out_* and panel_confirmed_positives are not quoted and stay unrendered.
    for id in ("seasonal_bands_significant_p90", "seasonal_bands_significant_p95", "seasonal_bands_shuffle_pass",
               "seasonal_misses_bands_pass")
        report[id] = spell(rowval(id))
    end
    for id in ("seasonal_antiphase_gap_min_months", "seasonal_antiphase_gap_max_months",
               "seasonal_holds_fail_phase_gap_months", "mld_rep_lag_abs_band_min_months", "mld_rep_lag_abs_band_max_months")
        report[id] = dp1(rowval(id))
    end
    for id in ("seasonal_consistency_r_median", "seasonal_misses_ratio_s60_45", "mld_rep_r_band_strongest",
               "mld_rep_r_band_weakest")
        report[id] = dp2(rowval(id))
    end
    for (tag, _) in SEASONAL_BANDS
        report["seasonal_peak_month_$tag"] = month_name(rowval("seasonal_peak_month_$tag"))
        report["seasonal_amplitude_$tag"] = dp2(rowval("seasonal_amplitude_$tag"))
    end
    for id in ("seasonal_holds_checks_total", "seasonal_holds_checks_passed")
        report[id] = grouped(rowval(id))
    end
    for id in ("detectability_peak_wind_min_ms", "detectability_peak_wind_max_ms")
        report[id] = whole(rowval(id))
    end
    report["centers_amc_positives_share_pct"] = about_pct(rowval("centers_amc_positives_share_pct"))
    # Center cycles: every center with a fitted harmonic has all four rows. The month is
    # quoted only where the Holm-adjusted p is below alpha; otherwise "–".
    for (id, _, _, _, _, _, _) in rows
        m = match(r"^(center_amc_\d\d)_(peak_month|amplitude|cycle_p|cycle_p_holm)$", id)
        m === nothing && continue
        report[id] = m[2] == "peak_month" ?
                         (parse(Float64, rowval("$(m[1])_cycle_p_holm")) >= CENTER_CYCLE_ALPHA ? "–" : month_name(rowval(id))) :
                     m[2] == "amplitude" ? dp2(rowval(id)) : p_form(rowval(id))
    end
    # Gate: no center at or above alpha after Holm's adjustment is quoted with a month name.
    for (id, _, _, _, _, _, _) in rows
        m = match(r"^(center_amc_\d\d)_peak_month$", id)
        m === nothing && continue
        ph = parse(Float64, rowval("$(m[1])_cycle_p_holm"))
        ph >= CENTER_CYCLE_ALPHA && get(report, id, "") in MONTH_NAMES &&
            error("$id is quoted as $(report[id]), but its Holm-adjusted p $ph is at or above alpha $CENTER_CYCLE_ALPHA")
    end
    # The band tests: each p exact, or "p < 0.001" below that; the largest Holm p as the
    # number alone, since Results writes "Holm-adjusted p ≤ X"; the Wald statistic to one decimal.
    for (tag, _) in SEASONAL_BANDS
        for k in ("glm_p", "glm_p_holm", "shuffle_p")
            report["seasonal_band_$(k)_$tag"] = p_form(rowval("seasonal_band_$(k)_$tag"))
        end
        report["seasonal_band_glm_wald_$tag"] = dp1(rowval("seasonal_band_glm_wald_$tag"))
    end
    report["seasonal_band_glm_p_holm_max"] = p_bound(rowval("seasonal_band_glm_p_holm_max"))
    # Centroids as the Supplementary Table prints them: "7.2° S", "2.2° E"; 0 takes no hemisphere.
    for (id, _, _, _, _, _, _) in rows
        m = match(r"^center_amc_\d\d_centroid_(lat|lon)$", id)
        m === nothing && continue
        report[id] = degrees(rowval(id), m[1] == "lat" ? ("N", "S") : ("E", "W"))
    end
    report["timing_cells_tabulated"] = grouped(rowval("timing_cells_tabulated"))
    report["timing_cells_mapped"] = grouped(rowval("timing_cells_mapped"))
    # The six synthetic-suite rows:
    # "1.16 times"; "0 of 200 replicates", in digits; power as a percentage, a unit transform of the stored
    # fraction, so the text writes no % after the number; the MDA pair to two decimals.
    report["pair_excess_within_pass"] = dp2(rowval("pair_excess_within_pass"))
    report["synthetic_null_robust"] = whole(rowval("synthetic_null_robust"))
    report["synthetic_null_replicates"] = whole(rowval("synthetic_null_replicates"))
    report["synthetic_power_p90"] = pct0(rowval("synthetic_power_p90"))
    report["synthetic_mda_min"] = dp2_half_up(rowval("synthetic_mda_min"))
    report["synthetic_mda_max"] = dp2_half_up(rowval("synthetic_mda_max"))
    # The rain test over the IMERG months: "from September 2017 to September 2025", "95 months",
    # "in all eight bands", amplitude change to two decimals, month of maximum change to one.
    report["rain_full_panel_months"] = grouped(rowval("rain_full_panel_months"))
    report["rain_full_first_month"] = month_year(rowval("rain_full_first_month"))
    report["rain_full_last_month"] = month_year(rowval("rain_full_last_month"))
    report["rain_full_bands_pass_any"] = spell(rowval("rain_full_bands_pass_any"))
    report["rain_full_max_amplitude_change_any"] = dp2(rowval("rain_full_max_amplitude_change_any"))
    report["rain_full_max_phase_change_any_months"] = dp1(rowval("rain_full_max_phase_change_any_months"))
    # The harvested share, one decimal as Methods quotes shares; a share under 100 that would print
    # as 100.0% refuses, since it would read as complete. The panel's span as the cycle is first reported:
    # "from September 2017 to October 2026".
    for id in ("harvest_cdse_share_pct", "harvest_cdse_share_panel_pct", "harvest_cdse_share_panel_kept_pct")
        report[id] = harvest_share_pct(rowval(id))
    end
    report["panel_first_month"] = month_year(rowval("panel_first_month"))
    # The climate description: the cycle's months by state spelled as the text gives counts ("57 La Niña, 32
    # neutral and 16 El Niño", "two"), the Indian Ocean hotspots likewise; each hotspot's relative occurrence to two
    # decimals, as Supplementary Tables 4 and 5 print it. Their month counts are quoted by the tables alone and
    # stay unrendered, as hotspot positives do in Supplementary Table 1.
    if !REPRODUCE
        for s in ("el_nino", "la_nina", "neutral", "no_value")
            report["climate_months_enso_$s"] = spell(rowval("climate_months_enso_$s"))
        end
        for s in ("positive", "negative", "neutral", "no_value")
            report["climate_months_iod_$s"] = spell(rowval("climate_months_iod_$s"))
        end
        report["climate_indian_ocean_hotspots"] = spell(rowval("climate_indian_ocean_hotspots"))
    end
    for (id, _, _, _, _, _, _) in rows
        occursin(r"^center_amc_\d\d_(enso|iod)_[a-z_]+_relative$", id) && !endswith(id, "_months_relative") &&
            (report[id] = dp2(rowval(id)))
    end
    report["panel_last_month"] = month_year(rowval("panel_last_month"))

    ids = Set(r[1] for r in rows)
    length(ids) == length(rows) || error("a claim_id is defined twice in rows")
    orphans = sort([k for k in keys(report) if !(k in ids)])
    isempty(orphans) || error("report_as names claim_id(s) that no row defines: " *
                              join(orphans, ", "))

    open(OUT, "w") do f
        println(f, "claim_id,value,report_as,unit,description,source,hash,status,updated")
        for (id, val, unit, desc, src, hash, status) in rows
            st = (IMAGE_SET_FROZEN && status == "provisional") ? "established" : status
            fields = [id, val, minus_sign(get(report, id, "")), unit, desc, src, hash, st, today]
            println(f, join(csvfield.(fields), ","))
        end
    end

    println("wrote $OUT  ($(length(rows)) rows)")
    println()
    println("headline numbers:")
    println("  WV vignettes harvested      : $(acq["unique_vignettes"])  ($(acq["first_day"]) to $(acq["last_day"]))")
    println("  active-day median rate      : $(acq["active_day_median"]) vignettes/day")
    println("  latency floor (all rows)    : $(lat["floor_all_h"]) h  (n $(lat["n_all"]))")
    println("  latency median (since $(lat["since_acquisition"])) : $(lat["median_h"]) h  (n $(lat["n_window_6h"]))")
    println("  within 6 h of sensing       : $(lat["within_6h_pct"])% of held imagery")
    println("  study regions / papers      : $(lits["study_regions"]) / $(lits["papers"])")
    println("  SCS share region/paper/area : $(lits["scs_share_by_region_pct"])% / $(lits["scs_share_by_paper_pct"])% / $(lits["scs_share_by_area_pct"])%")
    println("  prior studied % of ocean    : $(lit_pct)%")
    println("  WV footprint % of ocean     : $(foot_pct)%")
    println("  WV reach (r2 / r3)          : $(reach["iws_reach_h3_r2_pct"])% / $(reach["iws_reach_h3_r3_pct"])%")
    println("  literature reach (r2 / r3)  : $(reach["lit_reach_h3_r2_pct"])% / $(reach["lit_reach_h3_r3_pct"])%")
    println("  lit reach within envelope   : $(env["lit_reach_envelope_full_pct"])%  ($(env["lit_reach_envelope_full_cells"]) of $(env["denom_envelope_full_cells"]) r2 cells)")
    println("  confirmed positives         : $(pos["n_positive"])")
    println("  wind matched / no ECMWF     : $(wind_match_pct)% / $(wind_ecmwf_missing_pct)%")
    println("  seasonal run                : $srel")
    for rule in CENTER_RULES
        println("  centers $(rpad(RULE_TAG[rule], 4)) $(rule == baseline ? "(baseline)" : "          ")  : " *
                "$(cprov["centers_$rule"]) centers, $(cprov["cells_elevated_$rule"]) cells, " *
                "$(cprov["positives_in_centers_$rule"]) positives")
    end
    println()
    println("producer-backed rows plus one external reference row (wv_archive_start_year) carried verbatim; no pending rows.")
    println(IMAGE_SET_FROZEN ? "image set frozen: provisional rows written as established." :
            "seasonal rows are provisional until the final run.")
end

# Each reported form against an expected value written out in the test.
function selftest()
    fails = String[]
    check(name, got, want) = (ok = got == want; println("  $name: ", ok ? "PASS" : "FAIL (got $got, want $want)");
                              ok || push!(fails, name))
    refuses(f) = try f(); "no error" catch; "error" end
    # 1 - 0.8497 = 0.1503 -> 15.03% -> 15; 1 - 0.9134 = 0.0866 -> 9; 1 - 0.7323 = 0.2677 -> 27;
    # 1 - 0.6066 = 0.3934 -> 39
    check("reduction 0.8497", about_reduction_pct("0.8497"), "about 15%")
    check("reduction 0.9134", about_reduction_pct("0.9134"), "about 9%")
    check("reduction 0.7323", about_reduction_pct("0.7323"), "about 27%")
    check("reduction 0.6066", about_reduction_pct("0.6066"), "about 39%")
    # 1 is no reduction, 1.2 an increase, 0 and below undefined: each refuses
    check("reduction refuses 1", refuses(() -> about_reduction_pct("1.0")), "error")
    check("reduction refuses 1.2", refuses(() -> about_reduction_pct("1.2")), "error")
    check("reduction refuses 0", refuses(() -> about_reduction_pct("0")), "error")
    # 0.002002 / 0.000900 = 2.2244 -> "2.2"; 2.25 -> "2.2" or "2.3" is a tie, so 2.26 -> "2.3"
    check("one decimal 2.2244", dp1("2.2244"), "2.2")
    check("one decimal 2.26", dp1("2.26"), "2.3")
    check("about pct 12.285", about_pct("12.285"), "about 12%")
    # Shares: one decimal at 1% and above, two below; 1.0 -> "1.0%"; 0.004 prints 0.00% and refuses.
    # Small share: 0.0037 -> "0.004%"; 0.005 belongs to share_pct; 0.0004 prints 0.000% and refuses.
    check("share 55.5519", share_pct("55.5519"), "55.6%")
    check("share 99.9027", share_pct("99.9027"), "99.9%")
    check("share 1.0", share_pct("1.0"), "1.0%")
    check("share 0.8179", share_pct("0.8179"), "0.82%")
    check("share 0.0702", share_pct("0.0702"), "0.07%")
    check("share refuses 0.004", refuses(() -> share_pct("0.004")), "error")
    # Harvested shares (the three harvest_cdse_share rows): 93.3825 -> "93.4%", 99.3275 -> "99.3%", 100.0 -> "100.0%";
    # 99.96 is under 100 but would print 100.0%, and refuses.
    check("harvest share 93.3825", harvest_share_pct("93.3825"), "93.4%")
    check("harvest share 99.3275", harvest_share_pct("99.3275"), "99.3%")
    check("harvest share 100.0", harvest_share_pct("100.0"), "100.0%")
    check("harvest share refuses 99.96", refuses(() -> harvest_share_pct("99.96")), "error")
    check("small share 0.0037", small_share_pct("0.0037"), "0.004%")
    check("small share refuses 0.005", refuses(() -> small_share_pct("0.005")), "error")
    check("small share refuses 0.0004", refuses(() -> small_share_pct("0.0004")), "error")
    # The minus sign: "-0.91" -> "−0.91"; a pair "-0.91 to -0.55" takes it twice; "-.5" takes it; a date, the model
    # version and an en dash ("–", the unquoted month) stay as they are; "0.91" is unchanged.
    check("minus -0.91", minus_sign("-0.91"), "\u22120.91")
    check("minus pair", minus_sign("r from -0.91 to -0.55"), "r from \u22120.91 to \u22120.55")
    check("minus -.5", minus_sign("-.5"), "\u2212.5")
    check("minus keeps a date", minus_sign("2017-01-07"), "2017-01-07")
    check("minus keeps the model version", minus_sign("20260721-01"), "20260721-01")
    check("minus keeps an en dash", minus_sign("\u2013"), "\u2013")
    check("minus keeps 0.91", minus_sign("0.91"), "0.91")
    # small integers spelled, larger ones grouped: 1 -> "one", 10 -> "ten", 34 -> "34", 786034 -> "786,034"
    check("spell 1", spell("1"), "one")
    check("spell 10", spell("10"), "ten")
    check("spell 34", spell("34"), "34")
    check("grouped 786034", grouped("786034"), "786,034")
    # The bound floors: 99.6055 -> "more than 99%", where rounding would print 100%. Grouping starts above 999.
    check("over pct 99.6055", over_pct("99.6055"), "more than 99%")
    check("grouped 999", grouped("999"), "999")
    check("grouped 1000", grouped("1000"), "1,000")
    # Phases (January = 1, folded into (0, 12]): 7.879 -> 8 August; 1.883 -> 2 February; 11.343 -> 11 November;
    # 12 -> December; 0.6 -> 1 January; 0.4 -> 0, which is December. 0 and 12.5 lie outside (0, 12] and refuse.
    check("month 7.879", month_name("7.878934407389381"), "August")
    check("month 1.883", month_name("1.882702028033837"), "February")
    check("month 11.343", month_name("11.343033439285092"), "November")
    check("month 12", month_name("12.0"), "December")
    check("month 0.6", month_name("0.6"), "January")
    check("month 0.4", month_name("0.4"), "December")
    check("month refuses 0", refuses(() -> month_name("0")), "error")
    check("month refuses 12.5", refuses(() -> month_name("12.5")), "error")
    # month_year: "2017-09" -> "September 2017", "2025-12" -> "December 2025"; "2017-13" and "201709" refuse
    check("month_year 2017-09", month_year("2017-09"), "September 2017")
    check("month_year 2025-12", month_year("2025-12"), "December 2025")
    check("month_year refuses 2017-13", refuses(() -> month_year("2017-13")), "error")
    check("month_year refuses 201709", refuses(() -> month_year("201709")), "error")
    # p: 1/10001 -> "p < 0.001"; 0.0407959 -> 0.041; 0.0028997 -> 0.0029; 0.3151685 -> 0.32; 0.00996 -> 0.010
    # (two figures after rounding up a decade); 0.001 -> 0.0010; 1 -> 1.0; 0 and above 1 refuse
    check("p 1/10001", p_form("9.999000099990002e-05"), "p < 0.001")
    check("p 0.0408", p_form("0.04079592040795921"), "p = 0.041")
    check("p 0.0029", p_form("0.0028997100289971"), "p = 0.0029")
    check("p 0.315", p_form("0.31516848315168483"), "p = 0.32")
    # p_bound: the number alone; 0.0323 -> "0.032"; below 0.001 refuses
    check("p bound 0.0323", p_bound("0.03229677032296770"), "0.032")
    check("p bound refuses 1/10001", refuses(() -> p_bound("9.999000099990002e-05")), "error")
    # degrees: -7.158 S -> "7.2° S"; 2.245 E -> "2.2° E"; -0.04 rounds to 0.0 -> "0.0°"
    check("degrees -7.158", degrees("-7.158033580303448", ("N", "S")), "7.2° S")
    check("degrees 2.245", degrees("2.245139066329642", ("E", "W")), "2.2° E")
    check("degrees -0.04", degrees("-0.04", ("N", "S")), "0.0°")
    # dp2_half_up: 0.175 -> 0.18 (dp2 gives 0.17); 0.429 -> 0.43; 0.1749 -> 0.17; 1.005 -> 1.01; "1e-3" refuses
    check("dp2 half up 0.175", dp2_half_up("0.175"), "0.18")
    check("dp2 half up 0.429", dp2_half_up("0.429"), "0.43")
    check("dp2 half up 0.1749", dp2_half_up("0.1749"), "0.17")
    check("dp2 half up 1.005", dp2_half_up("1.005"), "1.01")
    check("dp2 half up refuses 1e-3", refuses(() -> dp2_half_up("1e-3")), "error")
    # pct0: 1.0 -> "100%"; 0.98 -> "98%"; 1.2 refuses
    check("pct0 1.0", pct0("1.0"), "100%")
    check("pct0 0.98", pct0("0.98"), "98%")
    check("pct0 refuses 1.2", refuses(() -> pct0("1.2")), "error")
    # Holm over the eight band p values of the registered run reproduces its glm_p_holm column (largest 0.0323)
    check("holm bands", round.(holm_adjust([0.00029997, 0.01009899, 0.01619838, 0.00099990, 0.02509749, 0.00009999,
                                            0.00179982, 0.00009999]), digits = 4),
          round.([0.0018, 0.0303, 0.0324, 0.0050, 0.0324, 0.0008, 0.0072, 0.0008], digits = 4))
    check("p 0.00996", p_form("0.00996"), "p = 0.010")
    check("p 0.001", p_form("0.001"), "p = 0.0010")
    check("p 1", p_form("1.0"), "p = 1.0")
    check("p refuses 0", refuses(() -> p_form("0")), "error")
    check("p refuses 1.2", refuses(() -> p_form("1.2")), "error")
    # Holm, m = 4: 0.01, 0.04, 0.03, 0.005 -> sorted 0.005 x 4 = 0.02, 0.01 x 3 = 0.03, 0.03 x 2 = 0.06,
    # 0.04 x 1 = 0.04 raised to 0.06 (monotone). Ties: 0.01, 0.01 -> 0.02 each. Cap: 0.6, 0.7 -> 1.2 capped to 1, 0.7
    # raised to 1. 0 refuses.
    check("holm m=4", round.(holm_adjust([0.01, 0.04, 0.03, 0.005]), digits = 12), [0.03, 0.06, 0.06, 0.02])
    check("holm ties", round.(holm_adjust([0.01, 0.01]), digits = 12), [0.02, 0.02])
    check("holm cap", holm_adjust([0.6, 0.7]), [1.0, 1.0])
    check("holm refuses 0", refuses(() -> holm_adjust([0.0, 0.5])), "error")
    # whole: "3.0" -> "3", "5" -> "5"; 3.5 refuses
    check("whole 3.0", whole("3.0"), "3")
    check("whole 5", whole("5"), "5")
    check("whole refuses 3.5", refuses(() -> whole("3.5")), "error")
    # median: (1, 2, 3) -> 2; (1, 2, 3, 4) -> 2.5
    check("median odd", median_of([3.0, 1.0, 2.0]), 2.0)
    check("median even", median_of([4.0, 1.0, 3.0, 2.0]), 2.5)
    # JSON: nested object, array, escapes, exponent, literals
    j = parse_json("""{"a": [1, 2.5e1, "x\\"y\\u0041"], "b": {"c": true, "d": null, "e": []}, "f": -0.5}""")
    check("json array", j["a"], Any[1.0, 25.0, "x\"yA"])
    check("json literals", (j["b"]["c"], j["b"]["d"], j["b"]["e"], j["f"]), (true, nothing, Any[], -0.5))
    check("json refuses trailing", refuses(() -> parse_json("{} x")), "error")
    # Peak wind, width 1, top bin 4. Curve A: d 1, 3, 0, 2, 0 with the empty bin 2 merged into 1, so A peaks in
    # bins 1-2, 1 to 3 m/s. Curve B peaks in bin 0, 0 to 1 m/s. Lowest 0, highest 3. A curve peaking in the top
    # bin refuses; so does a curve missing a bin.
    pw(c, ds, mi) = [Dict("region" => c, "subswath" => "WV1", "wind_bin" => string(k - 1), "d" => string(ds[k]),
                          "merged_into" => string(mi[k])) for k in eachindex(ds)]
    a = pw("A", [1, 3, 0, 2, 0.5], [0, 1, 1, 3, 4])
    b = pw("B", [4, 3, 2, 1, 0.5], [0, 1, 2, 3, 4])
    lo, hi, _ = peak_wind_span(vcat(a, b), 1.0, 4)
    check("peak wind span", (lo, hi), (0.0, 3.0))
    check("peak wind refuses top", refuses(() -> peak_wind_span(pw("C", [0, 0, 0, 0, 1], [0, 1, 2, 3, 4]), 1.0, 4)), "error")
    check("peak wind refuses a missing bin", refuses(() -> peak_wind_span(a[1:4], 1.0, 4)), "error")
    println(isempty(fails) ? "=== all passed ===" : "=== $(length(fails)) failed: $(join(fails, ", ")) ===")
    isempty(fails)
end

"--selftest" in ARGS ? exit(selftest() ? 0 : 1) : main()
