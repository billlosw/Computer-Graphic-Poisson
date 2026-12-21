"""Build report figures from one completed experiment batch."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from run_examples import ROOT


METHODS = {"ldlt": "LDLT", "gs": "GS", "cg": "CG", "pcg-ssor": "SSOR-PCG",
           "pcg-icc": "ICC-PCG", "mg": "Multigrid"}
COLORS = dict(zip(METHODS, ["#344054", "#be4829", "#2462b5", "#00856e", "#9054a2", "#ca8400"]))
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlepad": 10, "pdf.fonttype": 42,
                     "axes.labelcolor": "#344054", "text.color": "#19273c"})


def save(fig, path, also_png=False):
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=.15)
    if also_png and path.suffix == ".pdf":
        fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=.15)
    plt.close(fig)


def read_csv(path):
    return pd.read_csv(path, dtype={"case": str}, keep_default_na=False, na_values=[""])


def source(case, name):
    folder, = ROOT.glob(f"{case}_*")
    return np.asarray(Image.open(folder / f"{name}.png"))


def crop(case, margin=24):
    y, x = np.where(source(case, "mask") == 255)
    return np.s_[max(0,y.min()-margin):y.max()+margin+1, max(0,x.min()-margin):x.max()+margin+1]


def display(ax, image, title):
    ax.imshow(image)
    ax.set_title(title, fontsize=10)
    ax.set_axis_off()


def mixed_stats(images, output):
    # Count directed edges from each unknown, including boundary neighbors.
    fg = source("02","fg").astype(float)
    bg = source("02","bg").astype(float)
    mask = source("02","mask") == 255
    y, x = np.where(mask)
    choices = []
    for dy, dx in ((1,0),(-1,0),(0,1),(0,-1)):
        valid = (y+dy >= 0) & (y+dy < mask.shape[0]) & (x+dx >= 0) & (x+dx < mask.shape[1])
        p = y[valid], x[valid]
        q = y[valid]+dy, x[valid]+dx
        s, t = fg[p]-fg[q], bg[p]-bg[q]
        channel = abs(t) > abs(s)
        rgb = (t*t).sum(axis=1) > (s*s).sum(axis=1)
        choices.append(np.column_stack([channel, rgb]))
    edges = np.vstack(choices)
    records = []
    for rule in ("channel","rgb"):
        target = edges[:,:3] if rule == "channel" else np.repeat(edges[:,3:], 3, axis=1)
        pixels = np.asarray(Image.open(images/f"02_{rule}.png"))[mask].astype(float)
        # Compare output and source chromatic components after removing mean intensity.
        delta = pixels - fg[mask]
        chroma = delta - delta.mean(axis=1, keepdims=True)
        records.append(dict(rule=rule, directed_edges=len(target), target_components=target.sum(),
                            source_components=target.size-target.sum(),
                            mixed_edges=(target.any(axis=1) & ~target.all(axis=1)).sum(),
                            mean_chroma_shift=np.linalg.norm(chroma,axis=1).mean()))
    stats = pd.DataFrame(records)
    stats.to_csv(output/"03_mixed.csv", index=False)
    return stats


def application_figures(root, output):
    images = root/"images"

    def image(name):
        return np.asarray(Image.open(images/f"{name}.png"))

    fig, axes = plt.subplots(3,3, figsize=(11,8.4), layout="constrained",
                             gridspec_kw={"height_ratios":[.55,1,.56]})
    for row, case in enumerate(("01","02")):
        region = crop(case)
        for ax, name, title in zip(axes[row], ("paste","clone","channel"),
                                   ("Direct paste","Source gradients","Mixed gradients")):
            display(ax, image(f"{case}_{name}")[region], f"{case}   {title}")
    for ax, name, label in zip(axes[2], ("07","08","08_reverse"),
                               ("07   Concealment","08   Forward","08   Reverse")):
        display(ax, image(name)[crop(name[:2])], label)
    save(fig, output/"02_cloning.png")

    stats = mixed_stats(images, output)
    fig, axes = plt.subplots(1,3, figsize=(10,3.6), layout="constrained")
    region = crop("02")
    display(axes[0], source("02","bg")[region], "Target")
    for ax, row, title in zip(axes[1:], stats.itertuples(), ("Per channel","RGB vector")):
        fraction = row.target_components/(3*row.directed_edges)
        display(ax, image("02_"+row.rule)[region], f"{title}  ·  {fraction:.1%} target components")
    save(fig, output/"03_mixed.png")

    fig, axes = plt.subplots(3,3, figsize=(10,9), layout="constrained")
    panels = [
        (source("03","bg"),"03   Input"), (image("03"),"Texture flattening"),
        (source("05","bg"),"05   Input (one tile)"),
        (source("04","bg"),"04   Input"), (image("04"),"Illumination"),
        (image("05_grid"),"05   Seamless tiling (2 × 2)"),
        (source("06","bg"),"06   Input"), (image("06_decolor"),"Selective decolorization"),
        (image("06_recolor"),"Recoloring")]
    for ax, (pixels, title) in zip(axes.flat, panels):
        display(ax, pixels, title)
    save(fig, output/"04_edits.png")


def timing_table(runs):
    timed = runs[runs.stage.str.startswith("time")].copy()
    timed["linear_ms"] = timed.setup_ms + timed.solve_ms
    keys = ["domain_ms","assembly_ms","setup_ms","solve_ms","linear_ms","total_ms","wall_ms"]
    groups = timed.groupby("configuration")
    table = groups.first()[["case","solver","method","n","omega","levels","smooth","actual_levels","rtol"]]
    table[keys] = groups[keys].median()
    table["success"] = groups.status.apply(lambda s: s.eq("ok").all())
    table["run_ids"] = groups.run_id.agg("|".join)
    return table


def convergence(root, output, runs, channels):
    history = read_csv(root/"history.csv")
    for x, label, filename in (("iteration","Iteration / V-cycle","06_iterations"),
                               ("elapsed_ms","Diagnostic time (ms)","06_time")):
        fig, axes = plt.subplots(1,2, figsize=(11,4.5), layout="constrained")
        for ax, case in zip(axes, ("02","square128")):
            subset = runs[(runs.stage == "history") & (runs.case == case)]
            for run in subset.itertuples():
                samples = history[history.run_id == run.run_id]
                for c, curve in samples.groupby("channel"):
                    color = COLORS[run.solver]
                    values = curve.relative.where(curve.relative > 0)
                    ax.plot(curve[x], values, color=color, lw=1.4 if c == 0 else .8,
                            alpha=1 if c == 0 else .38, label=METHODS[run.solver] if c == 0 else None)
                    status = channels[(channels.run_id == run.run_id) & (channels.channel == c)]
                    if status.status.iloc[0] != "converged":
                        ax.scatter(curve[x].iloc[-1], values.iloc[-1], marker="x", color=color)
            ax.set_xscale("symlog", linthresh=1 if x == "iteration" else .1)
            ax.set_yscale("log")
            ax.axhline(1e-6, ls=":", color="gray")
            ax.set(title="02   Mixed gradients" if case == "02" else "128 × 128 square",
                   xlabel=label, ylabel="Relative residual")
            ax.grid(alpha=.17)
        axes[0].legend(fontsize=8)
        fig.supxlabel("Each line is one channel.   ×  iteration limit     ···  relative tolerance", fontsize=9)
        save(fig, output/f"{filename}.pdf")


def scaling(table, output):
    sides = (32, 64, 128, 256, 512, 1024, 1536, 2048)
    keys = [f"square{n}_{s}" for n in sides for s in METHODS if f"square{n}_{s}" in table.index]
    data = table.loc[keys]
    data.to_csv(output/"07_scaling.csv")
    fig, ax = plt.subplots(figsize=(8.6, 4.8), layout="constrained")
    for solver, name in METHODS.items():
        d = data[data.solver == solver].sort_values("n")
        if d.empty:
            continue
        valid = d.success & (d.method != "single_level_ldlt")
        ax.plot(d.n, d.total_ms.where(valid), "o-", label=name, color=COLORS[solver], ms=4)
        for selector, marker in ((~d.success,"x"), (d.method == "single_level_ldlt","s")):
            if selector.any():
                ax.scatter(d.n[selector], d.total_ms[selector], marker=marker, color=COLORS[solver])
    ax.set(xscale="log", yscale="log", xlabel="Unknowns", ylabel="Median total time (ms)")
    ax.grid(alpha=.2)
    ax.legend(ncol=2, fontsize=9)
    fig.supxlabel("GS omitted for side ≥ 1024; ICC omitted for side ≥ 1536.", fontsize=9)
    save(fig, output/"07_scaling.pdf", also_png=True)

    present_sides = [n for n in sides if f"square{n}_mg" in table.index]
    side_to_idx = {n: i for i, n in enumerate(present_sides)}
    fig, axes = plt.subplots(2,3, figsize=(11.5, 6.2), layout="constrained")
    components = ["domain_ms","assembly_ms","setup_ms","solve_ms"]
    for ax, (solver, name) in zip(axes.flat, METHODS.items()):
        d = data[data.solver == solver].sort_values("n")
        xs = [side_to_idx[int(round(np.sqrt(v)))] for v in d.n]
        for key in components:
            ax.plot(xs, d[key].where(d[key] > 0), "o-", ms=3, label=key[:-3].title())
        ax.set(title=name, yscale="log", ylabel="Median time (ms)")
        ax.set_xticks(range(len(present_sides)), present_sides, rotation=30, ha="right")
        ax.grid(axis="y", alpha=.2)
    axes.flat[0].legend(fontsize=8)
    fig.supxlabel("Square side (pixels)   ·   Zero setup times omitted. GS stops at 512; ICC stops at 1024.", fontsize=9)
    save(fig, output/"07_breakdown.pdf", also_png=True)


def preconditioners(table, output):
    cases = ["01","02","square256"]
    solvers = ["cg","pcg-ssor_w0.8","pcg-ssor","pcg-ssor_w1.5","pcg-icc"]
    names = ["CG","SSOR 0.8","SSOR 1.0","SSOR 1.5","ICC"]
    data = table.loc[[f"{case}_{s}" for case in cases for s in solvers]].copy()
    fig, axes = plt.subplots(1,3, figsize=(11,4), layout="constrained", sharey=True)
    for ax, case in zip(axes, cases):
        d = data[data.case == case]
        valid = d.success & d.success.iloc[0]
        for offset, metric, label, color in [(-.18,"linear_ms","Setup + solve","#2462b5"),
                                             (.18,"total_ms","Total","#00856e")]:
            speedup = (d[metric].iloc[0]/d[metric]).where(valid)
            data.loc[d.index,metric[:-3]+"_speedup"] = speedup
            bars = ax.bar(np.arange(5)+offset, speedup, width=.36, color=color, label=label)
            ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2, rotation=90)
        ax.set_xticks(range(5), names, rotation=32, ha="right")
        ax.set_title("256 × 256 square" if case == "square256" else f"Case {case}")
        ax.axhline(1, color="#344054", ls=":", lw=1)
        ax.margins(y=.24)
    axes[0].set_ylabel("Speedup over CG (×)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    save(fig, output/"08_pcg.pdf", also_png=True)
    data.to_csv(output/"08_pcg.csv")


def multigrid(table, channels, output):
    data = table[(table.solver == "mg") & table.case.isin(["05","square256"])].copy()
    cycles = channels.groupby("run_id").iterations.max()
    data["cycles"] = [cycles.loc[ids.split("|")].median() for ids in data.run_ids]
    data.to_csv(output/"09_multigrid.csv")
    fig, axes = plt.subplots(2,2, figsize=(9,6), layout="constrained")
    for col, case in enumerate(("square256","05")):
        subset = data[data.case == case]
        for smooth, group in subset.groupby("smooth"):
            d = group.sort_values("levels")
            for ax, key in zip(axes[:,col], ("linear_ms","cycles")):
                label = "1 sweep" if smooth == 1 else f"{int(smooth)} sweeps"
                ax.plot(range(len(d)), d[key], "o-", label=label, ms=4)
                ax.set_xticks(range(len(d)), [f"{int(r.levels)} / {int(r.actual_levels)}"
                                              for r in d.itertuples()])
                ax.grid(axis="y", alpha=.2)
        axes[0,col].set_title("256 × 256 square" if col == 0 else "05   Tiling")
        axes[1,col].set_xlabel("Level limit / actual levels")
    axes[0,0].set_ylabel("Setup + solve (ms)")
    axes[1,0].set_ylabel("Max cycles across RGB")
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    save(fig, output/"09_multigrid.pdf", also_png=True)


def shapes(runs, channels, output):
    names = ["square64","strip","ring","blocks","edge"] + [f"{n:02}" for n in range(1,9)]
    keys = [f"{name}_{s}" for name in names for s in METHODS]
    selected = runs[runs.configuration.isin(keys) & ~runs.stage.isin(["warmup","history"])]
    detail = selected.merge(channels, on="run_id", suffixes=("_run","_channel"))
    detail.to_csv(output/"10_shapes.csv", index=False)
    fig, ax = plt.subplots(figsize=(9,6), layout="constrained")
    labels = []
    for i, case in enumerate(names):
        subset = detail[detail.case == case]
        title = "Square" if case == "square64" else case.title()
        labels.append(f"{title}    {subset.n.iloc[0]:,}")
        for j, solver in enumerate(METHODS):
            d = subset[subset.solver == solver]
            stopped = d[d.status_channel != "converged"]
            label = "direct" if d.iterations.isna().all() else f"{int(d.iterations.max()):,}"
            color = "#e0f2ec"
            if len(stopped):
                label = f"{label}  ×" if stopped.status_channel.eq("max_iter").all() else stopped.status_channel.iloc[0]
                color = "#ffe0d4"
            ax.add_patch(plt.Rectangle((j-.49,i-.48),.98,.96,facecolor=color))
            ax.text(j,i,label,ha="center",va="center",fontsize=9)
    ax.set_xlim(-.5,len(METHODS)-.5)
    ax.set_ylim(len(names)-.5,-.5)
    ax.set_xticks(range(len(METHODS)), METHODS.values())
    ax.set_yticks(range(len(names)), labels)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=7)
    ax.spines[["left","bottom"]].set_visible(False)
    ax.axhline(4.5, color="#344054", lw=1)
    ax.set_xlabel("Case and unknown count at left.   Cells show maximum iterations or cycles.   ×  iteration limit")
    save(fig, output/"10_shapes.pdf")


def tolerance(root, table, output):
    accuracy = read_csv(root/"05_accuracy.csv")
    reference = np.asarray(Image.open(root/"images/02.png"), dtype=int)
    region = crop("02",8)
    fig, axes = plt.subplots(2,4, figsize=(11,5.8), layout="constrained")
    records, heatmaps = [], []
    for col, suffix in enumerate(("_1e-3","_1e-4","","_1e-8")):
        key = "02_cg"+suffix
        timing = table.loc[key]
        run_id = timing.run_ids.split("|")[0]
        pixels = np.asarray(Image.open(root/run_id/"output.png"), dtype=int)
        error = accuracy[accuracy.configuration == key].relative_error.max()
        delta = np.abs(pixels-reference).max(axis=2)
        display(axes[0,col], pixels[region].astype(np.uint8),
                f"rtol {timing.rtol:.0e}   ·   {timing.total_ms:.1f} ms")
        ax = axes[1,col]
        heatmaps.append(ax.imshow(delta[region], cmap="magma", interpolation="nearest"))
        changed = np.count_nonzero(delta)
        ax.set_title(f"Error {error:.2e}\n{changed:,} pixels changed", fontsize=9)
        ax.set_axis_off()
        records.append(dict(run_id=run_id, timing_ids=timing.run_ids, rtol=timing.rtol, total_ms=timing.total_ms,
                            relative_error=error, max_png_delta=delta.max(),
                            changed_pixels=changed))
    maximum = max(1, max(r["max_png_delta"] for r in records))
    for heat in heatmaps:
        heat.set_clim(0, maximum)
    fig.colorbar(heatmaps[0], ax=axes[1,:], shrink=.8, label="Max |ΔRGB| vs LDLT")
    fig.supxlabel("Error is the maximum relative solution error across channels before quantization.", fontsize=9)
    save(fig, output/"11_tolerance.png")
    pd.DataFrame(records).to_csv(output/"11_tolerance.csv", index=False)


def plot(root, output):
    manifest = json.loads((root/"summary.json").read_text(encoding="utf8"))
    runs = read_csv(root/"runs.csv")
    if len(runs) != manifest["count"] or not runs.run_id.is_unique:
        raise ValueError(f"Inconsistent run inventory in {root}")
    output.mkdir(parents=True, exist_ok=True)
    channels = read_csv(root/"channels.csv")
    table = timing_table(runs)
    application_figures(root, output)
    convergence(root, output, runs, channels)
    scaling(table, output)
    preconditioners(table, output)
    multigrid(table, channels, output)
    shapes(runs, channels, output)
    tolerance(root, table, output)
    sources = {
        "batch": root.name,
        "02_cloning": ["metrics/examples/01.json", "metrics/examples/02.json",
                       "metrics/examples/07.json", "metrics/examples/08.json"],
        "03_mixed": ["metrics/examples/02.json", "03_mixed.csv"],
        "04_edits": [f"metrics/examples/0{i}.json" for i in range(3,7)],
        "06_iterations_and_time": runs.loc[runs.stage == "history", "run_id"].tolist(),
        "07_scaling_and_breakdown": "07_scaling.csv",
        "08_pcg": "08_pcg.csv",
        "09_multigrid": "09_multigrid.csv",
        "10_shapes": "10_shapes.csv",
        "11_tolerance": ["11_tolerance.csv", "05_accuracy.csv", "metrics/examples/02.json"],
    }
    (output/"sources.json").write_text(json.dumps(sources, indent=2), encoding="utf8")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--run-id")
    args = parser.parse_args()
    if args.run_id:
        root = args.input / args.run_id
    else:
        completed = sorted(args.input.glob("suite_*/summary.json"))
        if not completed:
            parser.error("No completed suite found")
        root = completed[-1].parent
    plot(root, args.output/root.name)
