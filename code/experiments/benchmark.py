"""Pilot solver timings, convergence histories and floating-point comparisons."""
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

from run_examples import RESULTS, ROOT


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
                        failed.append(directory.name)
                    elif stage.startswith("time"):
                        times.append(float(record["total_ms"]))
                median = statistics.median(times) if len(times) == repeat else None
                medians.append({"case": case, "solver": solver, "median_total_ms": median})
                print(case, solver, "median total_ms", median, flush=True)

    comparisons = {"known": []}
    for case in ("02", "05"):
        for solver in SOLVERS:
            comparisons[f"{case}_{solver}"] = ["--case", case, "--solver", solver, "--rtol", "1e-6"]
    for name, args in comparisons.items():
        directory = root / f"accuracy_{name}"
        directory.mkdir()
        process, _ = invoke(directory, [comparison, *args])
        (directory/"accuracy.csv").write_bytes(process.stdout)
        if process.returncode:
            failed.append(directory.name)
    summary = dict(wall_seconds=time.perf_counter() - start, medians=medians, failures=failed)
    (root/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    if failed:
        raise RuntimeError(f"Failed runs in {root}: {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--pilot", action="store_true", required=True)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.repeat < 3:
        parser.error("Use at least three timing runs")
    pilot(args.exe.resolve(), args.repeat)
