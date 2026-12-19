"""Run the supplied examples through the public CLI and verify lossless outputs."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "code/results"


def luminance(pixels):
    red, green, blue = pixels.astype(float).T
    return (0.299 * red + 0.587 * green + 0.114 * blue).T


def brightness(pixels, selected):
    values = luminance(pixels)[selected]
    return {
        "mean": float(values.mean()),
        "percentiles_5_50_95": np.percentile(values, [5, 50, 95]).tolist(),
        "saturated_fraction": float(np.any(pixels[selected] == 255, axis=1).mean()),
    }


def seam_errors(pixels):
    image = pixels.astype(float)
    y, x = np.array(image.shape[:2]) // 2
    return {
        "center_vertical": float(np.abs(image[:, x] - image[:, x-1]).mean()),
        "center_horizontal": float(np.abs(image[y] - image[y-1]).mean()),
        "wrap_vertical": float(np.abs(image[:, 0] - image[:, -1]).mean()),
        "wrap_horizontal": float(np.abs(image[0] - image[-1]).mean()),
    }


def run_case(exe, case, results=RESULTS):
    folder, = ROOT.glob(f"{case}_*")
    bg, fg, mask = (folder / name for name in ("bg.png", "fg.png", "mask.png"))
    selected = np.asarray(Image.open(mask)) == 255
    images = results / "images"
    metrics = results / "metrics/examples"
    for directory in (images, metrics):
        directory.mkdir(parents=True, exist_ok=True)
    records = []
    info = {"commands": records, "crop": Image.open(mask).getbbox()}

    def run(name, args, target=bg, options=()):
        output = images / f"{name}.png"
        command = [exe, *args, *options]
        command = [str(output) if item == "{out}" else str(item) for item in command]
        subprocess.run(command, check=True)
        pixels = np.asarray(Image.open(output))
        expected = np.asarray(Image.open(target))
        if name == "06_decolor":
            gray = np.floor(luminance(expected) + 0.5)
            expected = np.repeat(gray[:, :, None], 3, axis=2)
        if name == "05":
            y, x = np.array(pixels.shape[:2]) // 2
            if not (np.array_equal(pixels[y-1], pixels[y]) and
                    np.array_equal(pixels[:, x-1], pixels[:, x])):
                raise ValueError("Opposite tile edges differ")
        elif not np.array_equal(pixels[~selected], expected[~selected]):
            raise ValueError(f"{name}: outside-mask pixels changed")
        records.append(command)
        return pixels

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
    elif case in ("03", "04", "05", "06"):
        operations = {"03": ["flatten"], "04": ["illuminate"],
                      "05": ["tile"], "06": ["decolor", "recolor"]}
        original = np.asarray(Image.open(bg))
        for operation in operations[case]:
            label = f"{case}_{operation}" if case == "06" else case
            pixels = run(label, ["edit", operation, bg, mask, "{out}"],
                         options=["--metrics", metrics / f"{label}.csv"])
            if operation == "flatten":
                info["stroke_threshold"] = 100
            elif operation == "illuminate":
                info["before"] = brightness(original, selected)
                info["after"] = brightness(pixels, selected)
                log_y = np.log(np.maximum(luminance(original), 1e-6))
                horizontal = selected[:, 1:] & selected[:, :-1]
                vertical = selected[1:] & selected[:-1]
                dx = np.diff(log_y, axis=1)[horizontal]
                dy = np.diff(log_y, axis=0)[vertical]
                info["mean_difference"] = float((abs(dx).sum() + abs(dy).sum()) / (dx.size + dy.size))
            elif operation == "tile":
                info["before"] = seam_errors(original)
                info["after"] = seam_errors(pixels)
                Image.fromarray(np.tile(pixels, (2, 2, 1))).save(images / "05_grid.png")
            crop = info["crop"]
            if operation == "illuminate":
                height, width = original.shape[:2]
                crop = (width//4, 0, 3*width//4, height//2)
            if operation == "tile":
                height, width = original.shape[:2]
                crop = (width//2-64, height//2-64, width//2+64, height//2+64)
            info["detail_crop"] = crop
            pair = np.hstack([Image.fromarray(data).crop(crop) for data in (original, pixels)])
            Image.fromarray(pair).save(images / f"{label}_detail.png")
    else:
        raise ValueError(case)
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
