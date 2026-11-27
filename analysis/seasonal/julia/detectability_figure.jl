# Supplementary figure: the detectability of ISW signatures by wind speed.
# Reads the table detectability.py writes, detectability/detectability.csv, and nothing else: d in 1 m/s bins
# of the ECMWF 10 m wind speed, all winds of 12 m/s and above in one bin, one curve per region (tropics,
# extratropics) and WV sub-swath.
#
# 210 mm wide at 1 pt per unit, Helvetica 8 pt, lines >= 1 pt, the value axis from
# zero. The four curves are categorical and take Okabe-Ito hues, a warm pair for the tropics and a blue pair for
# the extratropics, the darker of each pair for WV1:
#   tropics WV1 vermillion #D55E00, tropics WV2 orange #E69F00,
#   extratropics WV1 blue #0072B2, extratropics WV2 sky blue #56B4E9.
# Fonts: Helvetica throughout, the unit's superscript as rich text so it stays in Helvetica; Helvetica has no "≥",
# so the top bin's "≥" alone falls back to TeX Gyre Heros, embedded (checked with pdffonts).
# The dashed black line marks d = 1, the average detectability at which occurrence is reported.
#
#   julia --project=analysis/seasonal/julia analysis/seasonal/julia/detectability_figure.jl --run-dir runs/<run>
#   julia --project=analysis/seasonal/julia analysis/seasonal/julia/detectability_figure.jl --selftest

using CSV, CairoMakie, SHA, Printf

const NAME = "seasonal_detectability"
# (region, sub-swath, color, color name, label): the legend order, and the order the caption names them in
const CURVES = [("tropics", "WV1", "#D55E00", "vermillion", "tropics, WV1"),
                ("tropics", "WV2", "#E69F00", "orange", "tropics, WV2"),
                ("extratropics", "WV1", "#0072B2", "blue", "extratropics, WV1"),
                ("extratropics", "WV2", "#56B4E9", "sky blue", "extratropics, WV2")]

sha(path) = bytes2hex(open(sha256, path))

"Bin k covers k to k + 1 m/s; the top bin holds every wind at or above its lower edge."
wind_label(k, top) = k == top ? "≥ $(top)" : "$(k)–$(k + 1)"

function table(path)
    isfile(path) || error("refusing: missing input $path")
    f = CSV.File(path; stringtype = String)
    Dict(String(c) => collect(getproperty(f, c)) for c in propertynames(f))
end

"One curve's (bins, d), bins sorted. Refuses an absent curve, a repeated bin or a gap in the bins."
function curve(t, region, subswath)
    m = (t["region"] .== region) .& (t["subswath"] .== subswath)
    any(m) || error("refusing: no detectability rows for $region $subswath")
    k, d = Int.(t["wind_bin"][m]), Float64.(t["d"][m])
    o = sortperm(k)
    k, d = k[o], d[o]
    allunique(k) || error("refusing: $region $subswath repeats a wind bin")
    k == collect(first(k):last(k)) || error("refusing: $region $subswath has a gap in its wind bins: $k")
    k, d
end

peak_edges(k, d) = (b = k[argmax(d)]; (b, b + 1))

function figure(run)
    path = joinpath(run, "detectability", "detectability.csv")
    t = table(path)
    curves = [(c, curve(t, c[1], c[2])...) for c in CURVES]
    bins = curves[1][2]
    all(c[2] == bins for c in curves) || error("refusing: the four curves do not share their wind bins")
    first(bins) == 0 || error("refusing: the wind bins do not start at 0")
    top = last(bins)
    fig = Figure(; size = (595, 300), fontsize = 8, backgroundcolor = :white,
                 fonts = (; regular = "Helvetica", bold = "Helvetica Bold"))
    ax = Axis(fig[1, 1]; xlabel = rich("ECMWF 10 m wind speed (m s", superscript("−1"), ")"), ylabel = "detectability, d",
              xticks = (bins, [wind_label(k, top) for k in bins]))
    ax.xgridvisible = false
    ax.ygridvisible = false
    ax.topspinevisible = false
    ax.rightspinevisible = false
    ax.spinewidth = 1
    ax.xtickwidth = 1
    ax.ytickwidth = 1
    hlines!(ax, [1.0]; color = :black, linewidth = 1, linestyle = :dash)
    rows = []
    for ((region, sw, col, cname, _), k, d) in curves
        scatterlines!(ax, k, d; color = col, linewidth = 1.25, markersize = 5, markercolor = col, strokewidth = 0)
        lo, hi = peak_edges(k, d)
        append!(rows, [(region, sw, cname, k[i], wind_label(k[i], top), d[i]) for i in eachindex(k)])
        @printf("  %s %s (%s): peak %d–%d m/s, d %.2f; top bin d %.3f\n", region, sw, cname, lo, hi, maximum(d), d[end])
    end
    xlims!(ax, -0.5, top + 0.5)
    ylims!(ax, 0, 1.08 * maximum(maximum(c[3]) for c in curves))
    elems = [LineElement(; color = c[3], linewidth = 1.25) for c in CURVES]
    elems = [[e, MarkerElement(; marker = :circle, color = c[3], markersize = 5, strokewidth = 0)]
             for (e, c) in zip(elems, CURVES)]
    push!(elems, [LineElement(; color = :black, linewidth = 1, linestyle = :dash)])
    Legend(fig[1, 2], elems, [[c[5] for c in CURVES]; "d = 1"]; framevisible = false, patchsize = (14, 8),
           rowgap = 2, tellheight = false)
    out = joinpath(run, "figures")
    mkpath(out)
    save(joinpath(out, "$NAME.pdf"), fig; pt_per_unit = 1)
    save(joinpath(out, "$NAME.png"), fig; px_per_unit = 300 / 72)
    println("  wrote $NAME.pdf, $NAME.png")
    open(joinpath(out, "$NAME.stats.csv"), "w") do io
        println(io, "region,subswath,color,wind_bin,wind_label,d")
        for r in rows
            println(io, join(r, ","))
        end
    end
    open(joinpath(out, "$NAME.stats.csv.inputs"), "w") do io
        println(io, "$path,$(sha(path))")
    end
    lo = minimum(peak_edges(c[2], c[3])[1] for c in curves)
    hi = maximum(peak_edges(c[2], c[3])[2] for c in curves)
    println("  peaks between $lo and $hi m/s over the four curves")
end

function selftest()
    fails = String[]
    check(name, got, want) = (ok = got == want; println("  $name: ", ok ? "PASS" : "FAIL (got $got, want $want)");
                              ok || push!(fails, name))
    check("wind label", [wind_label(0, 12), wind_label(11, 12), wind_label(12, 12)], ["0–1", "11–12", "≥ 12"])
    # d largest in bin 4: the peak spans 4 to 5 m/s
    check("peak edges", peak_edges([0, 1, 2, 3, 4, 5], [0.5, 1.0, 1.5, 2.0, 2.5, 1.0]), (4, 5))
    t = Dict("region" => ["tropics", "tropics", "tropics", "extratropics"],
             "subswath" => ["WV1", "WV1", "WV1", "WV1"],
             "wind_bin" => [2, 0, 1, 0], "d" => [0.3, 0.1, 0.2, 9.0])
    # rows out of order come back sorted, the other region's row left out
    check("curve sorted", curve(t, "tropics", "WV1"), ([0, 1, 2], [0.1, 0.2, 0.3]))
    check("curve refuses absent", try curve(t, "tropics", "WV2"); "no error" catch; "error" end, "error")
    g = Dict("region" => ["tropics", "tropics"], "subswath" => ["WV1", "WV1"], "wind_bin" => [0, 2], "d" => [1.0, 1.0])
    check("curve refuses a gap", try curve(g, "tropics", "WV1"); "no error" catch; "error" end, "error")
    r = Dict("region" => ["tropics", "tropics"], "subswath" => ["WV1", "WV1"], "wind_bin" => [0, 0], "d" => [1.0, 1.0])
    check("curve refuses a repeat", try curve(r, "tropics", "WV1"); "no error" catch; "error" end, "error")
    check("four curves, four hues", length(unique(c[3] for c in CURVES)), 4)
    println(isempty(fails) ? "=== all passed ===" : "=== $(length(fails)) failed: $(join(fails, ", ")) ===")
    isempty(fails)
end

function main(args)
    "--selftest" in args && exit(selftest() ? 0 : 1)
    i = findfirst(==("--run-dir"), args)
    i === nothing && error("refusing: --run-dir is required")
    run = args[i + 1]
    isdir(run) || error("refusing: no run folder $run")
    figure(run)
end

main(ARGS)
