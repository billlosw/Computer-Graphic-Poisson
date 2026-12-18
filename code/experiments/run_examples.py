"""Run the supplied examples through the public CLI and verify lossless outputs."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "code/results"


def run_case(exe, case):
    folder, = ROOT.glob(f"{case}_*")
    bg, fg, mask = (folder / name for name in ("bg.png", "fg.png", "mask.png"))
    selected = np.asarray(Image.open(mask)) == 255
    images = RESULTS / "images"
    metrics = RESULTS / "metrics/examples"
    for directory in (images, metrics):
        directory.mkdir(parents=True, exist_ok=True)
    records = []

    def run(name, args, target=bg, options=()):
        output = images / f"{name}.png"
        command = [exe, *args, *options]
        command = [str(output) if item == "{out}" else str(item) for item in command]
        subprocess.run(command, check=True)
        pixels = np.asarray(Image.open(output))
        expected = np.asarray(Image.open(target))
        if not np.array_equal(pixels[~selected], expected[~selected]):
            raise ValueError(f"{name}: outside-mask pixels changed")
        records.append(command)

    if case in ("01", "02", "07", "08"):
        inputs = [fg, bg, mask, "{out}"]
        run(case, [*inputs, int(case == "02")])
        if case == "08":
            run("08_reverse", [bg, fg, mask, "{out}", 0], fg)
        if case in ("01", "02"):
            Image.composite(Image.open(fg), Image.open(bg), Image.open(mask)).save(
                images / f"{case}_paste.png")
            for name, mode, mixing in [("clone", 0, "channel"), ("channel", 1, "channel"),
                                       ("rgb", 1, "rgb")]:
                label = f"{case}_{name}"
                run(label, [*inputs, mode], options=[
                    "--mixed", mixing, "--metrics", metrics / f"{label}.csv"])
    else:
        raise ValueError(case)
    info = {"commands": records, "crop": Image.open(mask).getbbox()}
    (metrics / f"{case}.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    print(case, len(records), "outputs verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--cases", nargs="+", default=["all"])
    args = parser.parse_args()
    cases = [f"{i:02}" for i in range(1,9)] if args.cases == ["all"] else args.cases
    for case in cases:
        run_case(args.exe.resolve(), case)
