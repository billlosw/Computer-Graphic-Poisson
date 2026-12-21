"""Run the pilot or the complete Poisson editing experiment matrix."""
import argparse
import csv
import json
import platform
import statistics
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from run_examples import RESULTS, ROOT, run_case


SOLVERS = ("gs", "ldlt", "cg", "pcg-ssor", "pcg-icc", "mg")
SCALING_CANVAS = 2060
SCALING_SIDES = (32, 64, 128, 256, 512, 1024, 1536, 2048)
LARGE_SCALING_SOLVERS = {
    "square1024": ("ldlt", "cg", "pcg-ssor", "pcg-icc", "mg"),
    "square1536": ("ldlt", "cg", "pcg-ssor", "mg"),
    "square2048": ("ldlt", "cg", "pcg-ssor", "mg"),
}


def pilot_inputs(directory):
    mixed, = ROOT.glob("02_*")
    tile, = ROOT.glob("05_*")
    rng = np.random.default_rng(2026)
    for name in ("fg", "bg"):
        rgb = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        Image.fromarray(rgb).save(directory / f"{name}.png")
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[16:48, 16:48] = 255
    Image.fromarray(mask).save(directory / "mask.png")
    return {
        "02": [mixed/"fg.png", mixed/"bg.png", mixed/"mask.png", "{out}", 1],
        "05": ["edit", "tile", tile/"bg.png", tile/"mask.png", "{out}"],
        "square32": [directory/"fg.png", directory/"bg.png", directory/"mask.png", "{out}", 0],
    }


def invoke(directory, command):
    args = list(map(str, command))
    (directory/"command.json").write_text(json.dumps(args, indent=2), encoding="utf8")
    start = time.perf_counter()
    process = subprocess.run(args, cwd=directory, capture_output=True)
    elapsed = (time.perf_counter() - start) * 1000
    (directory/"stderr.txt").write_bytes(process.stderr)
    (directory/"process.json").write_text(json.dumps({
        "exit_code": process.returncode, "wall_ms": elapsed,
    }), encoding="utf8")
    return process, elapsed


def rows(path):
    with path.open(newline="", encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def sample(exe, inputs, solver, directory, stage, extra=()):
    directory.mkdir()
    command = [exe, *["output.png" if arg == "{out}" else arg for arg in inputs],
               "--solver", solver, "--metrics", "run.csv", *extra]
    if stage == "history":
        command.extend(["--history", "history.csv"])
    process, wall = invoke(directory, command)
    if not (directory/"run.csv").exists():
        raise RuntimeError(f"Missing metrics, see {directory/'stderr.txt'}")
    run, = rows(directory/"run.csv")
    channels = rows(directory/"run.csv.channels.csv")
    ok = run["status"] == "ok"
    if (process.returncode != (0 if ok else 1) or len(channels) != int(run["channels"])
            or ok != (directory/"output.png").exists()
            or ok != all(c["status"] == "converged" for c in channels)):
        raise ValueError(f"Inconsistent solver status in {directory}")
    internal = sum(float(run[key]) for key in ("domain_ms", "assembly_ms", "setup_ms", "solve_ms"))
    if not 0 <= internal <= float(run["total_ms"]) <= wall:
        raise ValueError(f"Inconsistent timing in {directory}")
    if solver == "mg":
        levels = rows(directory/"run.csv.levels.csv")
        if len(levels) != int(run["actual_levels"]) or not levels[-1]["stop_reason"]:
            raise ValueError(f"Incomplete hierarchy in {directory}")
    if stage == "history" and run["method"] != "single_level_ldlt":
        history = rows(directory/"history.csv")
        for channel in channels:
            curve = [r for r in history if r["channel"] == channel["channel"]]
            if (len(curve) != int(channel["iterations"]) + 1
                    or curve[-1]["residual"] != channel["residual"]):
                raise ValueError(f"Incomplete history in {directory}")
    return {"run_id": directory.name, "stage": stage, "wall_ms": wall, **run}


def pilot(exe, repeat):
    root = RESULTS / "metrics" / datetime.now().strftime("pilot_%Y%m%d_%H%M%S_%f")
    root.mkdir(parents=True)
    start = time.perf_counter()
    print(root, flush=True)
    environment = dict(cpu=platform.processor(), os=platform.platform(), threads=1,
                       python=platform.python_version(), numpy=np.__version__,
                       executable=str(exe), build=exe.parent.name, repeat=repeat, seed=2026)
    (root/"environment.json").write_text(json.dumps(environment, indent=2), encoding="utf8")
    comparison = exe.with_name("solver_comparison" + exe.suffix)
    assembly = exe.with_name("test_assembly" + exe.suffix)
    invoke(root, [assembly, ROOT])[0].check_returncode()
    failed = []
    limited = {}
    cases = pilot_inputs(root)
    failure = sample(exe, cases["05"], "gs", root/"expected_failure", "history",
                     ["--max-iter", 1])
    if failure["status"] != "failed" or not any(
            c["status"] == "max_iter" for c in rows(root/"expected_failure/run.csv.channels.csv")):
        raise ValueError("Expected a recorded iteration limit")
    medians = []
    with (root/"pilot.csv").open("w", newline="", encoding="utf8") as stream:
        writer = None
        for case, inputs in cases.items():
            for solver in SOLVERS:
                times = []
                stages = ["warmup", *[f"time{i+1}" for i in range(repeat)]]
                if solver != "ldlt":
                    stages.append("history")
                for stage in stages:
                    directory = root / f"{case}_{solver}_{stage}"
                    record = {"case": case, **sample(exe, inputs, solver, directory, stage)}
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(record))
                        writer.writeheader()
                    writer.writerow(record)
                    stream.flush()
                    if record["status"] != "ok":
                        if case == "05" and solver == "gs" and all(
                            c["status"] in ("converged", "max_iter")
                            for c in rows(directory/"run.csv.channels.csv")
                        ):
                            limited[f"{case}_{solver}"] = directory.name
                            break
                        failed.append(directory.name)
                    elif stage.startswith("time"):
                        times.append(float(record["total_ms"]))
                median = statistics.median(times) if len(times) == repeat else None
                medians.append({"case": case, "solver": solver, "median_total_ms": median})
                print(case, solver, "median total_ms", median, flush=True)

    comparisons = {"known": []}
    for case in ("02", "05"):
        for solver in SOLVERS:
            if f"{case}_{solver}" in limited:
                continue
            comparisons[f"{case}_{solver}"] = ["--case", case, "--solver", solver, "--rtol", "1e-6"]
    for name, args in comparisons.items():
        directory = root / f"accuracy_{name}"
        directory.mkdir()
        process, _ = invoke(directory, [comparison, *args])
        (directory/"accuracy.csv").write_bytes(process.stdout)
        if process.returncode:
            failed.append(directory.name)
    summary = dict(wall_seconds=time.perf_counter() - start, medians=medians,
                   failures=failed, iteration_limits=limited)
    (root/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    if failed:
        raise RuntimeError(f"Failed runs in {root}: {failed}")


def suite_inputs(root):
    directory = root / "inputs"
    directory.mkdir()
    rng = np.random.default_rng(2026)
    for name in ("fg", "bg"):
        rgb = rng.integers(0, 256, (1024, 1024, 3), dtype=np.uint8)
        Image.fromarray(rgb).save(directory / f"{name}.png")
    rng_large = np.random.default_rng(2026)
    for name in ("fg_large", "bg_large"):
        rgb = rng_large.integers(0, 256, (SCALING_CANVAS, SCALING_CANVAS, 3), dtype=np.uint8)
        Image.fromarray(rgb).save(directory / f"{name}.png")
    cases = {}
    mask = np.zeros((1024, 1024), dtype=np.uint8)

    def save(name, area):
        if np.count_nonzero(mask) != area:
            raise ValueError(f"Wrong area for {name}")
        path = directory / f"{name}.png"
        Image.fromarray(mask).save(path)
        cases[name] = [directory/"fg.png", directory/"bg.png", path, "{out}", 0]
        mask.fill(0)

    mask_large = np.zeros((SCALING_CANVAS, SCALING_CANVAS), dtype=np.uint8)

    def save_large(name, area):
        if np.count_nonzero(mask_large) != area:
            raise ValueError(f"Wrong area for {name}")
        path = directory / f"{name}.png"
        Image.fromarray(mask_large).save(path)
        cases[name] = [directory/"fg_large.png", directory/"bg_large.png", path, "{out}", 0]
        mask_large.fill(0)

    for side in reversed(SCALING_SIDES):
        start = (SCALING_CANVAS - side) // 2
        mask_large[start:start+side, start:start+side] = 255
        save_large(f"square{side}", side**2)
    mask[508:516, 256:768] = 255
    save("strip", 4096)
    mask[472:552, 472:552] = 255
    mask[488:536, 488:536] = 0
    save("ring", 4096)
    mask[480:544, 448:480] = mask[480:544, 544:576] = 255
    save("blocks", 4096)
    mask[:64, 480:544] = 255
    save("edge", 4096)
    edits = {"03": "flatten", "04": "illuminate", "05": "tile", "06": "decolor"}
    for i in range(1, 9):
        case = f"{i:02}"
        folder, = ROOT.glob(f"{case}_*")
        bg, mask_path = folder/"bg.png", folder/"mask.png"
        if case in edits:
            cases[case] = ["edit", edits[case], bg, mask_path, "{out}"]
        else:
            cases[case] = [folder/"fg.png", bg, mask_path, "{out}", int(case == "02")]
    return cases


def configurations(cases):
    # Share identical configurations between experiments.
    for case in cases:
        solvers = LARGE_SCALING_SOLVERS.get(case, SOLVERS)
        for solver in solvers:
            timed = not case.isdigit() or (case in ("01", "02") and solver in ("cg","pcg-ssor","pcg-icc"))
            if case == "05" and solver == "mg":
                timed = True
            yield case, solver, "", [], timed, case in ("02", "square128")
    for case in ("01", "02", "square256"):
        for omega in ("0.8", "1.5"):
            yield case, "pcg-ssor", f"_w{omega}", ["--omega", omega], True, False
    for case in ("square256", "05"):
        for levels in (2, 4, 6, 10):
            for smooth in (1, 2, 4):
                if (levels, smooth) == (10, 2):
                    continue
                extra = ["--levels", levels, "--smooth", smooth]
                yield case, "mg", f"_l{levels}_s{smooth}", extra, True, False
    for tol in ("1e-3", "1e-4", "1e-8"):
        yield "02", "cg", f"_{tol}", ["--rtol", tol], True, False


def write_rows(path, records):
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def accuracy(exe, root):
    comparison = exe.with_name("solver_comparison" + exe.suffix)
    records = []
    jobs = [("known", [])]
    for case in ("01", "02"):
        for solver in SOLVERS:
            tolerances = ("1e-3", "1e-4", "1e-6", "1e-8") if (case,solver) == ("02","cg") else ("1e-6",)
            for tol in tolerances:
                suffix = "" if tol == "1e-6" else f"_{tol}"
                jobs.append((case+"_"+solver+suffix, ["--case",case,"--solver",solver,"--rtol",tol]))
    for label, args in jobs:
        directory = root / f"accuracy_{label}"
        directory.mkdir()
        process, _ = invoke(directory, [comparison, *args])
        path = directory/"accuracy.csv"
        path.write_bytes(process.stdout)
        data = rows(path)
        if not data:
            raise RuntimeError(f"Missing comparison results in {directory}")
        limited = any(row["status"] == "max_iter" for row in data)
        if not args or not limited or process.returncode != 1:
            process.check_returncode()
        for row in data:
            records.append({"run_id": directory.name, "configuration": label, **row})
    write_rows(root/"05_accuracy.csv", records)
    return {(r["configuration"],r["channel"]): r for r in records}


def collect(root, runs, errors):
    channels, histories, levels = [], [], []
    for run in runs:
        key = run["run_id"]
        directory = root / key
        for channel in rows(directory/"run.csv.channels.csv"):
            error = errors.get((run["configuration"], channel["channel"]), {})
            channels.append({"run_id": key, **channel, "accuracy_id": error.get("run_id",""),
                             "relative_error": error.get("relative_error",""),
                             "max_error": error.get("max_error","")})
        for filename, table in (("history.csv", histories), ("run.csv.levels.csv", levels)):
            if (directory/filename).exists():
                table.extend({"run_id": key, **r} for r in rows(directory/filename))
    write_rows(root/"channels.csv", channels)
    write_rows(root/"history.csv", histories)
    write_rows(root/"levels.csv", levels)


def suite(exe, repeat):
    root = RESULTS / "metrics" / datetime.now().strftime("suite_%Y%m%d_%H%M%S_%f")
    root.mkdir(parents=True)
    print(root, flush=True)
    start = time.perf_counter()
    environment = dict(cpu=platform.processor(), os=platform.platform(), threads=1,
                       python=platform.python_version(), numpy=np.__version__,
                       executable=str(exe), build=exe.parent.name, repeat=repeat, seed=2026,
                       opencv="4.10.0", eigen="3.4.0")
    (root/"environment.json").write_text(json.dumps(environment, indent=2), encoding="utf8")
    cases = suite_inputs(root)
    runs = []
    for case, solver, suffix, extra, timed, diagnostic in configurations(cases):
        label = f"{case}_{solver}{suffix}"
        stages = ["warmup", *[f"time{i+1}" for i in range(repeat)]] if timed else ["check"]
        if diagnostic and solver != "ldlt":
            stages.append("history")
        for stage in stages:
            directory = root / f"{label}_{stage}"
            record = sample(exe, cases[case], solver, directory, stage, extra)
            runs.append({"case": case, "configuration": label, **record})
        write_rows(root/"runs.csv", runs)
        print(label, record["status"], round(time.perf_counter()-start, 1), flush=True)
    assembly = exe.with_name("test_assembly" + exe.suffix)
    invoke(root, [assembly, ROOT])[0].check_returncode()
    collect(root, runs, accuracy(exe, root))
    for i in range(1,9):
        run_case(exe, f"{i:02}", root)
    summary = dict(wall_seconds=time.perf_counter()-start, count=len(runs),
                   failed=[r["run_id"] for r in runs if r["status"] != "ok"])
    (root/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")


def scaling_only(exe, repeat, resume_dir=None):
    """Run only the scaling matrix (32..2048 on 2060x2060 canvas) and merge into latest suite."""
    base = RESULTS / "metrics" / "suite_20261219_tile"
    if resume_dir is not None:
        root = resume_dir
        root.mkdir(parents=True, exist_ok=True)
    else:
        root = RESULTS / "metrics" / datetime.now().strftime("suite_%Y%m%d_scaling")
        root.mkdir(parents=True)
    print(root, flush=True)
    start = time.perf_counter()
    env = json.loads((base/"environment.json").read_text(encoding="utf8"))
    env["batch"] = root.name
    env["scaling_canvas"] = SCALING_CANVAS
    env["scaling_sides"] = list(SCALING_SIDES)
    (root/"environment.json").write_text(json.dumps(env, indent=2), encoding="utf8")

    # Copy static artifacts from base suite so plot_results.py can consume this batch directly.
    import shutil
    for item in ("01_assembly.csv", "05_accuracy.csv", "history.csv", "images", "metrics"):
        src, dst = base / item, root / item
        if dst.exists():
            continue
        if src.is_dir():
            shutil.copytree(src, dst)
        elif src.exists():
            shutil.copy2(src, dst)
    for d in base.iterdir():
        if d.is_dir() and d.name.startswith("02_cg") and not (root / d.name).exists():
            shutil.copytree(d, root / d.name)

    directory = root / "inputs"
    directory.mkdir(exist_ok=True)
    if not (directory / "fg_large.png").exists():
        rng_large = np.random.default_rng(2026)
        for name in ("fg_large", "bg_large"):
            rgb = rng_large.integers(0, 256, (SCALING_CANVAS, SCALING_CANVAS, 3), dtype=np.uint8)
            Image.fromarray(rgb).save(directory / f"{name}.png")
    mask_large = np.zeros((SCALING_CANVAS, SCALING_CANVAS), dtype=np.uint8)
    cases = {}
    for side in reversed(SCALING_SIDES):
        path = directory / f"square{side}.png"
        if not path.exists():
            start_idx = (SCALING_CANVAS - side) // 2
            mask_large[start_idx:start_idx+side, start_idx:start_idx+side] = 255
            Image.fromarray(mask_large).save(path)
            mask_large.fill(0)
        cases[f"square{side}"] = [directory/"fg_large.png", directory/"bg_large.png", path, "{out}", 0]

    # Keep non-scaling runs from base suite; re-run square256 tuning on same canvas so E8/E9 stay consistent.
    old_scaling_configs = {f"square{s}_{sol}" for s in (16, 32, 64, 128, 256, 512) for sol in SOLVERS}
    base_runs = [r for r in rows(base/"runs.csv")
                 if not (r["configuration"] in old_scaling_configs and r["stage"] != "history")
                 and not r["configuration"].startswith(("square256_pcg-ssor_w", "square256_mg_l"))]
    kept_ids = {r["run_id"] for r in base_runs}
    base_channels = [r for r in rows(base/"channels.csv") if r["run_id"] in kept_ids]
    base_levels = [r for r in rows(base/"levels.csv") if r["run_id"] in kept_ids]

    new_runs, new_channels, new_levels = [], [], []
    jobs = []
    for side in SCALING_SIDES:
        case = f"square{side}"
        for solver in LARGE_SCALING_SOLVERS.get(case, SOLVERS):
            jobs.append((case, solver, "", []))
    for omega in ("0.8", "1.5"):
        jobs.append(("square256", "pcg-ssor", f"_w{omega}", ["--omega", omega]))
    for levels in (2, 4, 6, 10):
        for smooth in (1, 2, 4):
            if (levels, smooth) == (10, 2):
                continue
            jobs.append(("square256", "mg", f"_l{levels}_s{smooth}", ["--levels", levels, "--smooth", smooth]))

    for case, solver, suffix, extra in jobs:
        label = f"{case}_{solver}{suffix}"
        stages = ["warmup", *[f"time{i+1}" for i in range(repeat)]]
        reused = True
        for stage in stages:
            run_dir = root / f"{label}_{stage}"
            if (run_dir/"run.csv").exists() and (run_dir/"process.json").exists():
                run_row, = rows(run_dir/"run.csv")
                proc = json.loads((run_dir/"process.json").read_text(encoding="utf8"))
                record = {"run_id": run_dir.name, "stage": stage, "wall_ms": proc["wall_ms"], **run_row}
            else:
                reused = False
                if run_dir.exists():
                    shutil.rmtree(run_dir)
                record = sample(exe, cases[case], solver, run_dir, stage, extra)
            full = {"case": case, "configuration": label, **record}
            new_runs.append(full)
            for ch in rows(run_dir/"run.csv.channels.csv"):
                new_channels.append({"run_id": run_dir.name, **ch, "accuracy_id": "",
                                     "relative_error": "", "max_error": ""})
            if (run_dir/"run.csv.levels.csv").exists():
                new_levels.extend({"run_id": run_dir.name, **lv}
                                  for lv in rows(run_dir/"run.csv.levels.csv"))
        write_rows(root/"runs.csv", base_runs + new_runs)
        tag = "reused" if reused else "ran"
        print(label, tag, record["status"], f"total_ms={float(record['total_ms']):.1f}",
              f"elapsed={round(time.perf_counter()-start, 1)}s", flush=True)

    all_runs = base_runs + new_runs
    write_rows(root/"runs.csv", all_runs)
    write_rows(root/"channels.csv", base_channels + new_channels)
    write_rows(root/"levels.csv", base_levels + new_levels)
    summary = dict(wall_seconds=time.perf_counter()-start, count=len(all_runs),
                   failed=[r["run_id"] for r in all_runs if r["status"] != "ok"],
                   other_runs_from=base.name, retested_scaling_sides=list(SCALING_SIDES))
    (root/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--suite", choices=["all", "scaling"])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.repeat < 3:
        parser.error("Use at least three timing runs")
    if args.pilot:
        pilot(args.exe.resolve(), args.repeat)
    elif args.suite == "scaling":
        scaling_only(args.exe.resolve(), args.repeat, args.resume.resolve() if args.resume else None)
    else:
        suite(args.exe.resolve(), args.repeat)
