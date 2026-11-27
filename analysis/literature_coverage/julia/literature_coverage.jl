#!/usr/bin/env julia
# Literature spatial-coverage analysis: counts and bbox-union areas of the prior
# ISW study regions, from the canonical workbook. The values aggregator takes the
# literature numbers in paper_values.csv from this script's summary.
#
# Each geolocated row is one study region (multi-region papers are decomposed
# into disjoint boxes, so regions > papers). The SCS share is reported three
# ways: by region, by paper and by area.
#
# Area = cos-weighted union of the study-region boxes: a fine lat/lon grid, each
# cell whose centre falls in any box marked once (overlaps merge), summed by each
# cell's true spherical area R^2 . dlon . (sin lat_top - sin lat_bot). Same "fill
# and sum, overlaps merged" basis as the WV footprint area, so the two are
# comparable. None of the study boxes cross the antimeridian, so no wrap handling.
#
# First run, from this folder:  julia --project=. -e 'using Pkg; Pkg.instantiate()'
# Then:                         julia --project=. literature_coverage.jl
#                               julia --project=. literature_coverage.jl --selftest

using XLSX
using SHA
using Printf

const R_KM = 6371.0088
const OCEAN_KM2 = 361_900_000.0          # same denominator as the WV figures
const SHEET = "ISW Literature Coverage"
const REPO_ROOT = normpath(joinpath(@__DIR__, "..", "..", ".."))
const CANONICAL_WORKBOOK = joinpath(REPO_ROOT, "data", "ISW_literature_spatial_coverage.xlsx")

# Column indices in the sheet (row 1 group headers, row 2 column headers, data
# from row 3): A paper id, C year, D title, G ocean basin, H..K lat/lon bbox, Q DOI.
const COL_PID, COL_YEAR, COL_TITLE, COL_BASIN = 1, 3, 4, 7
const COL_LATMIN, COL_LATMAX, COL_LONMIN, COL_LONMAX = 8, 9, 10, 11
const COL_DOI = 17
const HEADERS = Dict(COL_PID => "Paper ID", COL_YEAR => "Year Published", COL_TITLE => "Title",
                     COL_BASIN => "Ocean Basin", COL_LATMIN => "Lat Min DD", COL_LATMAX => "Lat Max DD",
                     COL_LONMIN => "Lon Min DD", COL_LONMAX => "Lon Max DD", COL_DOI => "DOI")


tonum(x) = x === missing ? nothing :
           x isa Number ? Float64(x) :
           x isa AbstractString ? tryparse(Float64, strip(x)) : nothing


"""Cos-weighted union area (km^2) of axis-aligned lat/lon boxes, by rasterising
to a `grid_deg` grid and summing the true spherical area of each covered cell."""
function union_area_km2(boxes; grid_deg = 0.1)
    g = grid_deg
    nlon = round(Int, 360 / g)
    nlat = round(Int, 180 / g)
    covered = falses(nlat, nlon)
    for (latmin, latmax, lonmin, lonmax) in boxes
        # cell i centre = -180 + (i-0.5)g ; covered when lonmin <= centre <= lonmax
        i_lo = max(1, ceil(Int, (lonmin + 180) / g + 0.5))
        i_hi = min(nlon, floor(Int, (lonmax + 180) / g + 0.5))
        j_lo = max(1, ceil(Int, (latmin + 90) / g + 0.5))
        j_hi = min(nlat, floor(Int, (latmax + 90) / g + 0.5))
        (i_lo <= i_hi && j_lo <= j_hi) || continue
        @inbounds covered[j_lo:j_hi, i_lo:i_hi] .= true
    end
    total = 0.0
    for j in 1:nlat
        n = count(@view covered[j, :])
        n == 0 && continue
        lat_bot = -90 + (j - 1) * g
        lat_top = -90 + j * g
        cell = R_KM^2 * deg2rad(g) * (sin(deg2rad(lat_top)) - sin(deg2rad(lat_bot)))
        total += n * cell
    end
    return total
end


function box_analytic_km2(latmin, latmax, lonmin, lonmax)
    return R_KM^2 * deg2rad(lonmax - lonmin) *
           (sin(deg2rad(latmax)) - sin(deg2rad(latmin)))
end


"""DOI as a comparison key: whitespace trimmed, any resolver or `doi:` prefix removed, case
folded (DOIs are case-insensitive). Empty when the cell is empty."""
function doi_key(x)
    x === missing && return ""
    s = lowercase(strip(string(x)))
    s = replace(s, r"^(https?://)?(dx\.)?doi\.org/" => "", r"^doi:\s*" => "")
    return strip(s)
end


"""Title as a comparison key: Unicode compatibility-normalized with diacritics removed and
case folded, then every run of non-alphanumeric characters (punctuation, dashes, spaces)
collapsed to one space."""
function title_key(x)
    x === missing && return ""
    s = Base.Unicode.normalize(string(x); compat = true, stripmark = true, casefold = true)
    return strip(replace(s, r"[^\p{L}\p{N}]+" => " "))
end


"""Pairs of distinct paper ids that share a DOI key or a title key. `rows` holds
(pid, title, doi) for every row with a paper id. Rows of one paper (a paper with several study
regions) share both keys by design and are not a duplicate. Returns one line per clash."""
function duplicate_papers(rows)
    clashes = String[]
    for (label, keyf, field) in (("DOI", doi_key, 3), ("title", title_key, 2))
        seen = Dict{String,Vector{String}}()
        for row in rows
            k = keyf(row[field])
            isempty(k) && continue
            ids = get!(seen, k, String[])
            pid = string(row[1])
            pid in ids || push!(ids, pid)
        end
        for k in sort(collect(keys(seen)))
            ids = seen[k]
            length(ids) > 1 && push!(clashes, "papers $(join(ids, " and ")) share the $label \"$k\"")
        end
    end
    return clashes
end


"""Refuse a workbook that carries one paper under two ids: the paper and region counts and
the union area would count it twice."""
function check_no_duplicates(data, path)
    for col in (COL_PID, COL_TITLE, COL_DOI)
        ok = size(data, 1) >= 2 && size(data, 2) >= col && data[2, col] isa AbstractString &&
             strip(data[2, col]) == HEADERS[col]
        ok || error("REFUSE: $(basename(path)) has no \"$(HEADERS[col])\" header in column $col of row 2, " *
                    "so it cannot be checked for a paper carried under two ids")
    end
    rows =[(data[r, COL_PID], data[r, COL_TITLE], data[r, COL_DOI])
            for r in 3:size(data, 1) if data[r, COL_PID] !== missing]
    clashes = duplicate_papers(rows)
    isempty(clashes) && return nothing
    error("REFUSE: $(basename(path)) carries a paper under two ids; keep the earlier id, remove the " *
          "later one and leave its number unused:\n  " * join(clashes, "\n  "))
end


"""Write a two-header-row workbook in the coverage sheet's layout, one data row per tuple
(pid, title, doi, latmin, latmax, lonmin, lonmax)."""
function write_test_workbook(path, rows)
    XLSX.openxlsx(path, mode = "w") do xf
        sh = xf[1]
        XLSX.rename!(sh, SHEET)
        sh[1, 1] = "PAPER"
        for (c, h) in HEADERS
            sh[2, c] = h
        end
        for (i, (pid, title, doi, a, b, c, d)) in enumerate(rows)
            r = i + 2
            sh[r, COL_PID] = pid; sh[r, COL_TITLE] = title; sh[r, COL_DOI] = doi
            sh[r, COL_YEAR] = 2000; sh[r, COL_BASIN] = "Test Ocean"
            sh[r, COL_LATMIN] = a; sh[r, COL_LATMAX] = b; sh[r, COL_LONMIN] = c; sh[r, COL_LONMAX] = d
        end
    end
end


"""True when `f()` throws an error whose message contains every string in `needles`."""
function refuses(f, needles...)
    try
        f()
    catch e
        msg = sprint(showerror, e)
        all(n -> occursin(n, msg), needles) && return true
        println("selftest: refused, but the message lacks $(needles): $msg")
        return false
    end
    return false
end


function selftest_duplicates()
    @assert doi_key("https://doi.org/10.1029/2023JC020152 ") == "10.1029/2023jc020152"
    @assert doi_key("doi:10.1029/2023jc020152") == "10.1029/2023jc020152"
    @assert doi_key("http://dx.doi.org/10.1029/2023JC020152") == "10.1029/2023jc020152"
    @assert title_key("Internal solitary waves in the Mozambique Channel: Observations") ==
            title_key("INTERNAL SOLITARY WAVES IN THE MOZAMBIQUE CHANNEL — OBSERVATIONS.")
    @assert title_key("Magalhães") == title_key("Magalhaes")

    clean = [(1, "Paper one", "10.1/a", 0.0, 1.0, 0.0, 1.0),
             (1, "Paper one", "10.1/a", 5.0, 6.0, 5.0, 6.0),    # one paper, two regions
             (2, "Paper two", missing, 2.0, 3.0, 2.0, 3.0),     # no DOI
             (3, "Paper three", missing, 2.0, 3.0, 2.0, 3.0)]
    planted_doi = vcat(clean, [(9, "A different title", "https://doi.org/10.1/A", 0.0, 1.0, 0.0, 1.0)])
    planted_title = vcat(clean, [(7, "PAPER  TWO.", missing, 2.0, 3.0, 2.0, 3.0)])

    dir = mktempdir()
    p_clean, p_doi, p_title = (joinpath(dir, "$n.xlsx") for n in ("clean", "doi", "title"))
    write_test_workbook(p_clean, clean)
    write_test_workbook(p_doi, planted_doi)
    write_test_workbook(p_title, planted_title)

    @assert check_no_duplicates(XLSX.readxlsx(p_clean)[SHEET][:], p_clean) === nothing "clean workbook refused"
    @assert length(load_regions(p_clean)) == 4
    @assert refuses(() -> check_no_duplicates(XLSX.readxlsx(p_doi)[SHEET][:], p_doi),
                    "REFUSE", "papers 1 and 9", "DOI \"10.1/a\"") "planted DOI duplicate not refused"
    @assert refuses(() -> check_no_duplicates(XLSX.readxlsx(p_title)[SHEET][:], p_title),
                    "REFUSE", "papers 2 and 7", "title \"paper two\"") "planted title duplicate not refused"
    # A workbook without the DOI header is refused, not read blind.
    p_nodoi = joinpath(dir, "nodoi.xlsx")
    XLSX.openxlsx(p_nodoi, mode = "w") do xf
        sh = xf[1]
        XLSX.rename!(sh, SHEET)
        sh[2, COL_PID] = "Paper ID"; sh[2, COL_TITLE] = "Title"
        sh[3, COL_PID] = 1; sh[3, COL_TITLE] = "Paper one"
    end
    @assert refuses(() -> check_no_duplicates(XLSX.readxlsx(p_nodoi)[SHEET][:], p_nodoi),
                    "REFUSE", "no \"DOI\" header") "workbook without a DOI column not refused"
    # End to end: the stage itself refuses the planted workbook before it writes anything.
    out = joinpath(dir, "out")
    @assert refuses(() -> run_stage(p_doi, out, 0.1), "REFUSE", "papers 1 and 9") "stage ran on a duplicate"
    @assert !isdir(out) "stage wrote output for a refused workbook"
    run_stage(p_clean, out, 1.0; quiet = true)
    @assert isfile(joinpath(out, "literature_coverage_summary.csv"))
    println("selftest: duplicate gate ok (planted DOI and title duplicates refused, naming both ids)")
end


function selftest()
    a = box_analytic_km2(0, 10, 0, 10)
    r = union_area_km2([(0.0, 10.0, 0.0, 10.0)]; grid_deg = 0.1)
    @assert abs(r - a) / a < 0.01 "single-box union off analytic by >1% ($r vs $a)"

    # Two boxes overlapping in [5,10]x[5,10]; union = A1 + A2 - overlap.
    b1 = box_analytic_km2(0, 10, 0, 10)
    b2 = box_analytic_km2(5, 15, 5, 15)
    ov = box_analytic_km2(5, 10, 5, 10)
    analytic_union = b1 + b2 - ov
    r2 = union_area_km2([(0.0, 10.0, 0.0, 10.0), (5.0, 15.0, 5.0, 15.0)]; grid_deg = 0.1)
    @assert r2 < b1 + b2 "union should be less than the naive sum"
    @assert abs(r2 - analytic_union) / analytic_union < 0.01 "two-box union off by >1%"
    selftest_duplicates()
    println("selftest: ok")
end


function parse_args(args)
    opts = Dict{String,Any}("workbook" => CANONICAL_WORKBOOK,
                            "outdir" => joinpath(@__DIR__, "output"),
                            "grid-deg" => "0.1", "selftest" => false)
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--selftest"
            opts["selftest"] = true
            i += 1
        elseif a in ("--workbook", "--outdir", "--grid-deg")
            i + 1 <= length(args) || error("missing value for $a")
            opts[a[3:end]] = args[i + 1]
            i += 2
        else
            error("unknown argument: $a")
        end
    end
    return opts
end


function load_regions(path)
    sh = XLSX.readxlsx(path)[SHEET]
    data = sh[:]                                  # used range as a matrix
    check_no_duplicates(data, path)
    nrows = size(data, 1)
    regions = NamedTuple[]
    for r in 3:nrows
        pid = data[r, COL_PID]
        pid === missing && continue
        latmin = tonum(data[r, COL_LATMIN]); latmax = tonum(data[r, COL_LATMAX])
        lonmin = tonum(data[r, COL_LONMIN]); lonmax = tonum(data[r, COL_LONMAX])
        any(v === nothing for v in (latmin, latmax, lonmin, lonmax)) && continue
        basin = data[r, COL_BASIN] === missing ? "" : string(data[r, COL_BASIN])
        yr = tonum(data[r, COL_YEAR])
        push!(regions, (pid = pid, basin = basin, year = yr,
                        box = (latmin, latmax, lonmin, lonmax),
                        scs = occursin("South China Sea", basin)))
    end
    return regions
end


"""Read the workbook, refuse it if it carries a paper under two ids, and write the summary and
the basin tally into `outdir`. Nothing is written for a refused workbook."""
function run_stage(path, outdir, grid; quiet = false)
    isfile(path) || error("workbook not found: $path")
    sha = open(io -> bytes2hex(SHA.sha256(io)), path)

    regions = load_regions(path)
    isempty(regions) && error("no geolocated study regions found in $path")

    scs = filter(r -> r.scs, regions)
    n_regions = length(regions)
    n_papers = length(unique(r.pid for r in regions))
    n_scs_regions = length(scs)
    n_scs_papers = length(unique(r.pid for r in scs))

    studied_km2 = union_area_km2([r.box for r in regions]; grid_deg = grid)
    scs_km2 = union_area_km2([r.box for r in scs]; grid_deg = grid)

    share_region = 100 * n_scs_regions / n_regions
    share_paper = 100 * n_scs_papers / n_papers
    share_area = 100 * scs_km2 / studied_km2
    studied_pct_ocean = 100 * studied_km2 / OCEAN_KM2

    years = sort([Int(round(r.year)) for r in regions if r.year !== nothing])
    yr_min, yr_max = isempty(years) ? (0, 0) : (years[1], years[end])

    # Basin tally (by region), for the discussion.
    basins = Dict{String,Int}()
    for r in regions
        basins[r.basin] = get(basins, r.basin, 0) + 1
    end

    mkpath(outdir)
    summary = joinpath(outdir, "literature_coverage_summary.csv")
    open(summary, "w") do f
        println(f, "metric,value")
        println(f, "input_workbook,$(basename(path))")
        println(f, "input_sha256,$sha")
        println(f, "grid_deg,$grid")
        println(f, "study_regions,$n_regions")
        println(f, "papers,$n_papers")
        println(f, "scs_regions,$n_scs_regions")
        println(f, "scs_papers,$n_scs_papers")
        println(f, "scs_share_by_region_pct,$(round(share_region; digits=2))")
        println(f, "scs_share_by_paper_pct,$(round(share_paper; digits=2))")
        println(f, "scs_share_by_area_pct,$(round(share_area; digits=2))")
        println(f, "studied_union_km2,$(round(studied_km2; digits=0))")
        println(f, "scs_union_km2,$(round(scs_km2; digits=0))")
        println(f, "studied_pct_ocean,$(round(studied_pct_ocean; digits=3))")
        println(f, "year_min,$yr_min")
        println(f, "year_max,$yr_max")
    end

    tally = joinpath(outdir, "literature_basin_tally.csv")
    open(tally, "w") do f
        println(f, "ocean_basin,study_regions")
        for b in sort(collect(keys(basins)); by = k -> -basins[k])
            println(f, "\"$b\",$(basins[b])")
        end
    end

    quiet && return
    @printf("\n=== Literature spatial coverage ===\n")
    @printf("workbook : %s\n", basename(path))
    @printf("sha256   : %s\n", sha)
    @printf("regions  : %d   papers: %d   (%d-%d)\n", n_regions, n_papers, yr_min, yr_max)
    @printf("SCS      : %d regions / %d papers\n", n_scs_regions, n_scs_papers)
    @printf("SCS share: %.1f%% by region   %.1f%% by paper   %.1f%% by area\n",
            share_region, share_paper, share_area)
    @printf("area     : studied union %.0f km2 = %.2f%% of ocean; SCS union %.0f km2\n",
            studied_km2, studied_pct_ocean, scs_km2)
    @printf("\nwrote %s\n", summary)
    @printf("wrote %s\n", tally)
end


function main()
    opts = parse_args(ARGS)
    if opts["selftest"]
        selftest()
        return
    end
    run_stage(opts["workbook"], opts["outdir"], parse(Float64, opts["grid-deg"]))
end

main()
