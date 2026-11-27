# Figures of the seasonal cycle: the band cycles, the detection centers' cycles, and the MLD comparison. Panel titles
# say "hotspot", as the paper does; keys and code keep "center".
# The timing map is the fourth, drawn in Python with the other maps (../timing_map.py).
#
# 210 mm wide at 1 pt per unit, Helvetica 8 pt, lines >= 1 pt, value axes
# from zero, panel letters bold lower case. Years are ordered, so they take viridis, oldest dark and
# newest light, cut at 0.85 so the last year is not a yellow lost on white. A categorical palette was
# tried first: the record holds more July-to-June years than Okabe-Ito has hues besides the black of the mean.
#
#   julia --project=analysis/seasonal/julia analysis/seasonal/julia/seasonal_figures.jl --run-dir runs/<run>
#   julia --project=analysis/seasonal/julia analysis/seasonal/julia/seasonal_figures.jl --selftest

using CSV, CairoMakie, SHA, Printf, TOML

# the stages read nothing but this config; the centers figure draws its [centers] rule, the baseline
const CONFIG = joinpath(@__DIR__, "..", "config.toml")

year_colors(n) = n == 1 ? [get(cgrad(:viridis), 0.0)] : [get(cgrad(:viridis), 0.85 * (i - 1) / (n - 1)) for i in 1:n]
const MONTH_TICKS = (1:12, ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
# north on the left, its southern mirror on the right, poleward at the top: antiphase reads across a row
const BAND_GRID = [("45to60", "-60to-45"), ("30to45", "-45to-30"), ("15to30", "-30to-15"), ("0to15", "-15to0")]
# rates are per effective acquisition; per 1,000 reads without leading zeros
const PER = 1000.0

latlabel(x) = x == 0 ? "0°" : string(abs(x), "° ", x > 0 ? "N" : "S")

"Band key \"-15to0\" as \"15° S–0°\"."
function band_label(b::AbstractString)
    lo, hi = parse.(Int, split(b, "to"))
    string(latlabel(lo), "–", latlabel(hi))
end

"July-to-June year k as \"2022–23\", given the calendar year of its first July."
jj_label(k, first_july) = (y = first_july + k - 1; @sprintf("%d–%02d", y, (y + 1) % 100))

"The origin a table's years were numbered from: July of cal_year starts jj_year."
function first_july_of(cal_year, cal_month, jj_year)
    fj = unique(@. ifelse(cal_month >= 7, cal_year, cal_year - 1) - jj_year + 1)
    length(fj) == 1 || error("the table's jj_year implies $(length(fj)) origins: $fj")
    only(fj)
end

function table(path)
    isfile(path) || error("refusing: missing input $path")
    f = CSV.File(path; stringtype = String)
    Dict(String(c) => collect(getproperty(f, c)) for c in propertynames(f))
end

num(v) = [ismissing(x) ? NaN : Float64(x) for x in v]
str(v) = [string(x) for x in v]
# a group key that may be read as a number ("1.0") or text ("1")
key(x) = x isa Number ? string(Int(x)) : String(x)

sha(path) = bytes2hex(open(sha256, path))

function setup_axis(ax)
    ax.xticks = MONTH_TICKS
    ax.xgridvisible = false
    ax.ygridvisible = false
    ax.topspinevisible = false
    ax.rightspinevisible = false
    ax.spinewidth = 1
    ax.xtickwidth = 1
    ax.ytickwidth = 1
    xlims!(ax, 0.5, 12.5)
end

new_figure(h) = Figure(; size = (595, h), fontsize = 8, backgroundcolor = :white,
                       fonts = (; regular = "Helvetica", bold = "Helvetica Bold"))

"Index ranges of the runs of consecutive calendar months in the sorted months mo: a missing month starts a new
run, so a line or band drawn per run breaks at the gap."
function month_segments(mo)
    isempty(mo) && return UnitRange{Int}[]
    starts = [1; findall(diff(mo) .!= 1) .+ 1]
    [starts[i]:(i < length(starts) ? starts[i + 1] - 1 : length(mo)) for i in eachindex(starts)]
end

"One unit's panel: every year's value by month, the mean over years and its interval. Returns the
plotted rows for the sidecar."
function cycle_panel!(ax, unit, ym, cyc, years)
    cols = year_colors(length(years))
    m = cyc["unit"] .== unit
    mo, mean_, half = cyc["cal_month"][m], cyc["mean"][m] .* PER, cyc["half_interval"][m] .* PER
    o = sortperm(mo); mo, mean_, half = mo[o], mean_[o], half[o]
    ok = .!isnan.(mean_)
    # the mean and its interval break at a missing calendar month (hotspot 25 has no August)
    segs = month_segments(mo[ok])
    for s in segs
        k = findall(ok)[s]
        band!(ax, mo[k], max.(mean_[k] .- half[k], 0), mean_[k] .+ half[k]; color = (:black, 0.12))
    end
    yv = ym["unit"] .== unit
    top = 0.0
    for (i, y) in enumerate(years)
        s = yv .& (ym["jj_year"] .== y) .& .!isnan.(ym["rate"])
        any(s) || continue
        scatter!(ax, ym["cal_month"][s], ym["rate"][s] .* PER; markersize = 4.5, color = cols[i], strokewidth = 0)
        top = max(top, maximum(ym["rate"][s]) * PER)
    end
    for s in segs
        k = findall(ok)[s]
        lines!(ax, mo[k], mean_[k]; color = :black, linewidth = 1.25)
    end
    top = max(top, maximum(mean_[ok] .+ half[ok]; init = 0.0))
    ylims!(ax, 0, 1.08 * top)
    [(unit, mo[k], mean_[k] / PER, half[k] / PER) for k in eachindex(mo)]
end

function year_legend(fig, pos, years, first_july)
    cols = year_colors(length(years))
    elems = Any[MarkerElement(; marker = :circle, color = cols[i], markersize = 5, strokewidth = 0) for i in eachindex(years)]
    push!(elems, LineElement(; color = :black, linewidth = 1.25))
    push!(elems, PolyElement(; color = (:black, 0.12)))
    labels = [[jj_label(y, first_july) for y in years]; "mean over years"; "95% interval"]
    # two rows: ten years and the two keys overflow 595 pt in one row and were clipped
    Legend(fig[pos...], elems, labels; orientation = :horizontal, nbanks = 2, framevisible = false,
           patchsize = (8, 8), colgap = 8, tellheight = true, tellwidth = false)
end

function save_figure(fig, out, name)
    save(joinpath(out, "$name.pdf"), fig; pt_per_unit = 1)
    save(joinpath(out, "$name.png"), fig; px_per_unit = 300 / 72)
    println("  wrote $name.pdf, $name.png")
end

"A CSV field: quoted when it holds a comma, a quote or a line break (a place label holds a comma)."
csvq(x) = (s = string(x); occursin(r"[\",\n]", s) ? "\"" * replace(s, "\"" => "\"\"") * "\"" : s)

function write_stats(path, header, rows, inputs)
    open(path, "w") do io
        println(io, join(header, ","))
        for r in rows
            println(io, join(csvq.(r), ","))
        end
    end
    open(path * ".inputs", "w") do io
        println(io, "input,sha256")
        for p in inputs
            println(io, "$(p),$(sha(p))")
        end
    end
end

function by_unit(t, col)
    t["unit"] = [key(x) for x in t[col]]
    for c in ("rate", "mean", "half_interval")
        haskey(t, c) && (t[c] = num(t[c]))
    end
    t
end

years_of(ym) = sort(unique(ym["jj_year"]))

# The centers figure: the 12 fitted centers with the
# most confirmed positives, 4 columns × 3 rows; every other fitted center in a supplementary figure, in the same
# order, 4 columns, a new page after 24 panels.
const CENTER_COLS = 4
const MAIN_PANELS = 12
const PAGE_PANELS = 24
# The main page is panels b onward of Fig. 3, whose panel a is the hotspot map that
# figures/python/plot_hotspot_map.py draws and stacks above these. Supplementary pages start at a.
const MAIN_FIRST_LETTER = 'b'

"Fitted centers ranked by confirmed positives over the span, most first, ties by center id (numeric). The rank
uses the counts alone. positives: unit => confirmed positives."
rank_centers(units, positives) = sort(collect(units); by = u -> (-positives[u], parse(Int, u)))

"For n ranked fitted centers: the main figure's (panels, rows) and the supplementary pages as (panels, rows),
CENTER_COLS columns each. Below 12 fitted centers all are in the main figure, in the rows they fill."
function center_layout(n)
    n >= 1 || error("refusing: no center has a fitted annual harmonic")
    nm = min(n, MAIN_PANELS)
    rest = n - nm
    pages = Tuple{Int, Int}[(k, cld(k, CENTER_COLS)) for k in (min(PAGE_PANELS, rest - s) for s in 0:PAGE_PANELS:rest - 1)]
    (nm, cld(nm, CENTER_COLS)), pages
end

place_label(lat, lon) = @sprintf("%.1f° %s, %.1f° %s", abs(lat), lat >= 0 ? "N" : "S", abs(lon), lon >= 0 ? "E" : "W")

const RULE_NAME = Dict("annual_mean_corrected" => "annual-mean corrected occurrence", "4d" => "the reviewed-set rule")
const SMALL = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
spell(n) = 1 <= n <= 9 ? SMALL[n] : string(n)

"Centers with a fitted annual harmonic are drawn; the others are counted and named in the caption.
units: every center; amp: unit => amplitude, absent or NaN when none was fitted."
function split_by_harmonic(units, amp)
    has(u) = haskey(amp, u) && !isnan(amp[u])
    filter(has, units), filter(!has, units)
end

"The caption's sentence for the centers not drawn; n_months: unit => months with a mean."
function undrawn_sentence(undrawn, places, n_months, min_years)
    isempty(undrawn) && return ""
    who = join(["center $u ($(places[u]))" for u in undrawn], ", ", " and ")
    m = [get(n_months, u, 0) for u in undrawn]
    has = length(m) == 1 ? "it has $(only(m)) calendar month$(only(m) == 1 ? "" : "s")" :
          "they have $(join(m, ", ", " and ")) calendar months, respectively,"
    string(uppercasefirst(who), length(m) == 1 ? " is" : " are", " not drawn: ", has,
           " with a mean over at least $(spell(min_years)) years, too few for an annual harmonic.")
end

center_column(cfg) = "center_" * cfg["centers"]["rule"]

function band_figure(run, out)
    ymp, cyp = joinpath(run, "robust", "band_year_month.csv"), joinpath(run, "robust", "band_cycle.csv")
    ym, cyc = by_unit(table(ymp), "band"), by_unit(table(cyp), "band")
    fj = first_july_of(ym["cal_year"], ym["cal_month"], ym["jj_year"])
    years = years_of(ym)
    fig = new_figure(560)
    rows = []
    letters = 'a':'z'
    for (r, pair) in enumerate(BAND_GRID), (c, b) in enumerate(pair)
        ax = Axis(fig[r, c]; title = string(letters[2(r - 1) + c], "   ", band_label(b)), titlealign = :left,
                  titlesize = 8, titlefont = :bold,
                  ylabel = c == 1 ? "positives per 1,000\neffective acquisitions" : "")
        setup_axis(ax)
        append!(rows, cycle_panel!(ax, b, ym, cyc, years))
    end
    year_legend(fig, (length(BAND_GRID) + 1, 1:2), years, fj)
    rowgap!(fig.layout, 6)
    save_figure(fig, out, "seasonal_band_cycles")
    write_stats(joinpath(out, "seasonal_band_cycles.stats.csv"), ["band", "cal_month", "mean", "half_interval"],
                rows, [ymp, cyp])
    println("  band cycles: $(length(BAND_GRID) * 2) bands, years $(join([jj_label(y, fj) for y in years], " "))")
end

const CENTER_PANEL_TEXT =
    "Each panel gives positives per 1,000 effective acquisitions by calendar month: points, each " *
    "July-to-June year, from dark purple (earliest) to light green (latest); black line, the mean " *
    "over years; gray band, its 95% interval. Panel titles give each center's number and centroid.\n"
const CENTER_CYCLE_HEADER = ["center", "cal_month", "mean", "half_interval"]
const CENTER_LIST_HEADER = ["order", "center", "place", "positives", "page", "panel", "status"]

"One page of center panels in CENTER_COLS columns, row by row in the order given, saved as name, lettered from
first. Returns the plotted cycle rows. A page with fewer panels than columns keeps the column width of a full page."
function center_page(units, nrow, places, ym, cyc, years, fj, out, name; first = 'a')
    fig = new_figure(125 * nrow + 30)
    rows = []
    for (i, u) in enumerate(units)
        r, c = fldmod1(i, CENTER_COLS)
        ax = Axis(fig[r, c]; title = string(first + i - 1, "   hotspot ", u, "\n", places[u]), titlealign = :left,
                  titlesize = 8, titlefont = :bold,
                  ylabel = c == 1 ? "positives per 1,000\neffective acquisitions" : "")
        setup_axis(ax)
        append!(rows, cycle_panel!(ax, u, ym, cyc, years))
    end
    for c in (length(units) + 1):CENTER_COLS
        Box(fig[1, c]; color = :transparent, strokevisible = false)
    end
    year_legend(fig, (nrow + 1, 1:CENTER_COLS), years, fj)
    rowgap!(fig.layout, 6)
    save_figure(fig, out, name)
    rows
end

function centers_figure(run, out, cfg)
    rule = center_column(cfg)
    ymp = joinpath(run, "robust", "$(rule)_year_month.csv")
    cyp = joinpath(run, "robust", "$(rule)_cycle.csv")
    hp = joinpath(run, "robust", "$(rule)_harmonic_tests.csv")
    cnp = joinpath(run, "centers", "$(replace(rule, "center_" => "centers_")).csv")
    ym, cyc, harm = by_unit(table(ymp), rule), by_unit(table(cyp), rule), by_unit(table(hp), rule)
    cn = table(cnp)
    fj = first_july_of(ym["cal_year"], ym["cal_month"], ym["jj_year"])
    years = years_of(ym)
    # every center counts, from the centers table; the harmonic decides which are drawn, the confirmed
    # positives their order
    all_units = sort([key(x) for x in cn["center"]]; by = x -> parse(Int, x))
    amp = Dict(harm["unit"][i] => num(harm["amplitude"])[i] for i in eachindex(harm["unit"]))
    n_months = Dict(harm["unit"][i] => Int(harm["n_months"][i]) for i in eachindex(harm["unit"]))
    positives = Dict(key(cn["center"][i]) => Int(cn["positives"][i]) for i in eachindex(cn["center"]))
    fitted, undrawn = split_by_harmonic(all_units, amp)
    where_ = Dict(key(cn["center"][i]) => (cn["centroid_lat"][i], cn["centroid_lon"][i]) for i in eachindex(cn["center"]))
    places = Dict(u => place_label(where_[u]...) for u in all_units)
    ranked = rank_centers(fitted, positives)
    (nm, nrow), pages = center_layout(length(ranked))
    min_years = cfg["occurrence"]["min_years_per_month"]
    inputs = [ymp, cyp, hp, cnp]
    name = "seasonal_$(rule)"

    # main figure: the first nm in rank order; its sidecar also names the centers without a harmonic
    main = ranked[1:nm]
    cycles = center_page(main, nrow, places, ym, cyc, years, fj, out, name; first = MAIN_FIRST_LETTER)
    list = Any[(k, u, places[u], positives[u], 1, MAIN_FIRST_LETTER + k - 1, "drawn") for (k, u) in enumerate(main)]
    for u in undrawn
        push!(list, ("", u, places[u], positives[u], "", "",
                     "not drawn: $(get(n_months, u, 0)) calendar month$(get(n_months, u, 0) == 1 ? "" : "s") with a mean over at least " *
                     "$(spell(min_years)) years, too few for an annual harmonic"))
    end
    write_stats(joinpath(out, "$name.stats.csv"), CENTER_LIST_HEADER, list, inputs)
    write_stats(joinpath(out, "$name.cycles.csv"), CENTER_CYCLE_HEADER, cycles, inputs)

    # supplementary: the rest, same order, a new page after PAGE_PANELS panels
    s, slist, scycles = nm, Any[], Any[]
    for (p, (np, nr)) in enumerate(pages)
        units = ranked[(s + 1):(s + np)]
        append!(scycles, center_page(units, nr, places, ym, cyc, years, fj, out, "$(name)_supp_p$p"))
        append!(slist, [(s + k, u, places[u], positives[u], p, 'a' + k - 1, "drawn") for (k, u) in enumerate(units)])
        s += np
    end
    s == length(ranked) || error("the figures drew $s of $(length(ranked)) fitted centers")
    ns = length(ranked) - nm
    if ns > 0
        write_stats(joinpath(out, "$(name)_supp.stats.csv"), CENTER_LIST_HEADER, slist, inputs)
        write_stats(joinpath(out, "$(name)_supp.cycles.csv"), CENTER_CYCLE_HEADER, scycles, inputs)
    end

    rule_name = RULE_NAME[cfg["centers"]["rule"]]
    shown = ns == 0 ?
        "All $(length(ranked)) are drawn, in order of confirmed positives over the span (a, the most; ties by " *
        "center number). " :
        "The $nm with the most confirmed positives over the span are drawn, in that order (a, the most; ties by " *
        "center number); the other $ns are in Supplementary Fig. 5. "
    write(joinpath(out, "$name.caption.md"),
          "Seasonal cycle of occurrence at the detection centers, the centers drawn by $rule_name. " *
          "Of $(length(all_units)) centers, $(length(ranked)) have a fitted annual harmonic. " * shown *
          undrawn_sentence(undrawn, places, n_months, min_years) * (isempty(undrawn) ? "" : " ") *
          CENTER_PANEL_TEXT)
    if ns > 0
        write(joinpath(out, "$(name)_supp.caption.md"),
              "Seasonal cycle of occurrence at the $ns detection centers with a fitted annual harmonic that " *
              "Fig. 3 does not draw, the centers drawn by $rule_name, continuing its order by confirmed positives " *
              "over the span (ties by center number)" *
              (length(pages) > 1 ? ", on $(length(pages)) pages. " : ". ") * CENTER_PANEL_TEXT)
    end
    println("  centers ($rule): $(length(all_units)), fitted $(length(ranked)); main $(join(main, " "))")
    println("  supplementary: $(ns == 0 ? "none" : join(ranked[(nm + 1):end], " ")) " *
            "($(length(pages)) page$(length(pages) == 1 ? "" : "s")); not drawn $(join(undrawn, " "))")
end

"Each cycle over its own twelve-month mean, so occurrence and MLD share one dimensionless axis."
relative(v) = v ./ (sum(v) / length(v))

function mld_figure(run, out)
    cyp = joinpath(run, "robust", "band_cycle.csv")
    cmp = joinpath(run, "mld", "mld_comparison.csv")
    fields = [("mld_rep_m", "#0072B2", :solid, "mixed-layer depth, ARMOR3D reprocessed"),
              ("mld_clim_m", "#56B4E9", :dash, "mixed-layer depth, de Boyer Montégut climatology")]
    paths = [joinpath(run, "mld", "band_$(f)_cycle.csv") for (f, _) in fields]
    cyc = by_unit(table(cyp), "band")
    cm = table(cmp)
    mt = [by_unit(table(p), "band") for p in paths]
    for t in mt
        t["mld"] = num(t["mld"])
    end
    fig = new_figure(560)
    rows = []
    for (r, pair) in enumerate(BAND_GRID), (c, b) in enumerate(pair)
        k = cm["unit"] .== "band" .&& str(cm["band"]) .== b .&& cm["field"] .== "mld_rep_m"
        rr = count(k) == 1 ? replace(@sprintf("r = %.2f", only(cm["r"][k])), "-" => "−") : "r not computed"
        ax = Axis(fig[r, c]; title = string('a' + 2(r - 1) + c - 1, "   ", band_label(b), "   ", rr),
                  titlealign = :left, titlesize = 8, titlefont = :bold,
                  ylabel = c == 1 ? "value over its\nannual mean" : "")
        setup_axis(ax)
        m = cyc["unit"] .== b
        mo, v = cyc["cal_month"][m], cyc["mean"][m]
        o = sortperm(mo)
        mo, v = mo[o], v[o]
        top = 0.0
        if length(mo) == 12 && !any(isnan, v)
            rv = relative(v)
            lines!(ax, mo, rv; color = :black, linewidth = 1.25)
            scatter!(ax, mo, rv; color = :black, markersize = 4)
            top = maximum(rv)
            append!(rows, [(b, "occurrence", mo[i], rv[i]) for i in 1:12])
        end
        for ((f, col, ls, _), t) in zip(fields, mt)
            s = t["unit"] .== b
            fm, fv = t["cal_month"][s], t["mld"][s]
            o = sortperm(fm)
            fm, fv = fm[o], fv[o]
            (length(fm) == 12 && !any(isnan, fv)) || continue
            rv = relative(fv)
            lines!(ax, fm, rv; color = col, linewidth = 1.25, linestyle = ls)
            top = max(top, maximum(rv))
            append!(rows, [(b, f, fm[i], rv[i]) for i in 1:12])
        end
        ylims!(ax, 0, 1.08 * top)
    end
    elems = [[LineElement(; color = :black, linewidth = 1.25)];
             [LineElement(; color = col, linewidth = 1.25, linestyle = ls) for (_, col, ls, _) in fields]]
    Legend(fig[length(BAND_GRID) + 1, 1:2], elems, ["ISW occurrence, mean over years"; [l for (_, _, _, l) in fields]];
           orientation = :horizontal, framevisible = false, patchsize = (14, 8), colgap = 10, tellwidth = false)
    rowgap!(fig.layout, 6)
    save_figure(fig, out, "seasonal_mld")
    write_stats(joinpath(out, "seasonal_mld.stats.csv"), ["band", "series", "cal_month", "over_annual_mean"], rows,
                [cyp, cmp, paths...])
end

function selftest()
    fails = String[]
    check(name, got, want) = (ok = got == want; println("  $name: ", ok ? "PASS" : "FAIL (got $got, want $want)");
                              ok || push!(fails, name))
    check("band label", band_label("-15to0"), "15° S–0°")
    check("band label, north", band_label("45to60"), "45° N–60° N")
    # July 2021 starts year 1: year 2 is 2022-23, year 0 is 2020-21
    check("year label", [jj_label(2, 2021), jj_label(0, 2021)], ["2022–23", "2020–21"])
    # May 2021 in year 0, July 2021 in year 1, June 2022 in year 1: origin 2021
    check("origin", first_july_of([2021, 2021, 2022], [5, 7, 6], [0, 1, 1]), 2021)
    check("origin refuses two", try first_july_of([2021, 2021], [5, 7], [0, 2]); "no error" catch; "error" end, "error")
    # 1, 2, 3 over their mean 2: 0.5, 1, 1.5
    check("relative", relative([1.0, 2.0, 3.0]), [0.5, 1.0, 1.5])
    check("center key", [key(1.0), key("7")], ["1", "7"])
    # hotspot 25 has no August: months 1-7 and 9-12 are two segments, drawn apart
    check("month segments, one gap", month_segments([1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12]), [1:7, 8:11])
    check("month segments, none missing", month_segments(collect(1:12)), [1:12])
    check("month segments, two gaps", month_segments([1, 2, 4, 5, 9]), [1:2, 3:4, 5:5])
    # Ranked by positives, most first: 2 and 3 tie at 30 and go by id; 9 and 10 tie at 5 and go 9 first
    # (numeric, where text would put "10" before "9"); 1 (10) sits between.
    check("rank centers", rank_centers(["1", "2", "3", "9", "10"],
                                       Dict("1" => 10, "2" => 30, "3" => 30, "9" => 5, "10" => 5)),
          ["2", "3", "1", "9", "10"])
    # Expected layouts, 4 columns. 5: all five in the main figure, ceil(5/4) = 2 rows, no supplementary.
    check("layout 5", center_layout(5), ((5, 2), Tuple{Int, Int}[]))
    # 12: the main figure full, 4 × 3, no supplementary.
    check("layout 12", center_layout(12), ((12, 3), Tuple{Int, Int}[]))
    # 13: 12 in the main figure; 1 left, one page of ceil(1/4) = 1 row.
    check("layout 13", center_layout(13), ((12, 3), [(1, 1)]))
    # 30: 12 in the main figure; 18 left, under 24, one page of ceil(18/4) = 5 rows.
    check("layout 30", center_layout(30), ((12, 3), [(18, 5)]))
    # 40: 12 in the main figure; 28 left: page 1 holds 24 in 6 rows, page 2 the other 4 in 1 row.
    check("layout 40", center_layout(40), ((12, 3), [(24, 6), (4, 1)]))
    check("layout refuses 0", try center_layout(0); "no error" catch; "error" end, "error")
    # a place label holds a comma, so it is quoted; a number is not
    check("csv field", [csvq("7.2° S, 2.2° E"), csvq(3), csvq("drawn")], ["\"7.2° S, 2.2° E\"", "3", "drawn"])
    # 4.7, -107.9: "4.7° N, 107.9° W"
    check("place label", place_label(4.7, -107.9), "4.7° N, 107.9° W")
    # "18" and "19" have no amplitude (NaN, and absent); "1" has one
    check("split by harmonic", split_by_harmonic(["1", "18", "19"], Dict("1" => 0.5, "18" => NaN)),
          (["1"], ["18", "19"]))
    check("undrawn sentence, two",
          undrawn_sentence(["18", "19"], Dict("18" => "34.0° N, 140.4° E", "19" => "48.1° N, 12.9° W"),
                           Dict("18" => 3, "19" => 1), 3),
          "Center 18 (34.0° N, 140.4° E) and center 19 (48.1° N, 12.9° W) are not drawn: they have 3 and 1 " *
          "calendar months, respectively, with a mean over at least three years, too few for an annual harmonic.")
    check("undrawn sentence, one",
          undrawn_sentence(["19"], Dict("19" => "48.1° N, 12.9° W"), Dict("19" => 1), 3),
          "Center 19 (48.1° N, 12.9° W) is not drawn: it has 1 calendar month with a mean over at least " *
          "three years, too few for an annual harmonic.")
    check("undrawn sentence, none", undrawn_sentence(String[], Dict(), Dict(), 3), "")
    check("center column", center_column(Dict("centers" => Dict("rule" => "annual_mean_corrected"))),
          "center_annual_mean_corrected")
    println(isempty(fails) ? "=== all passed ===" : "=== $(length(fails)) failed: $(join(fails, ", ")) ===")
    isempty(fails)
end

function main(args)
    "--selftest" in args && exit(selftest() ? 0 : 1)
    i = findfirst(==("--run-dir"), args)
    i === nothing && error("refusing: --run-dir is required")
    run = args[i + 1]
    isdir(run) || error("refusing: no run folder $run")
    t = time()
    out = joinpath(run, "figures")
    mkpath(out)
    band_figure(run, out)
    centers_figure(run, out, TOML.parsefile(CONFIG))
    mld_figure(run, out)
    @printf("=== done, %.0fs ===\n", time() - t)
end

main(ARGS)
