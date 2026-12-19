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
    cases = {}
    mask = np.zeros((1024, 1024), dtype=np.uint8)

    def save(name, area):
        if np.count_nonzero(mask) != area:
            raise ValueError(f"Wrong area for {name}")
        path = directory / f"{name}.png"
        Image.fromarray(mask).save(path)
        cases[name] = [directory/"fg.png", directory/"bg.png", path, "{out}", 0]
        mask.fill(0)

    for side in (512, 256, 128, 64, 32, 16):
        start = (1024-side)//2
        mask[start:start+side, start:start+side] = 255
        save(f"square{side}", side**2)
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
        for solver in SOLVERS:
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--suite", choices=["all"])
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.repeat < 3:
        parser.error("Use at least three timing runs")
    experiment = pilot if args.pilot else suite
    experiment(args.exe.resolve(), args.repeat)
