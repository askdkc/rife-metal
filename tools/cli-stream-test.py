#!/usr/bin/env python3
"""Release integration test. Requires ffprobe, ffmpeg, NumPy, and Pillow."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--cli", default=".build/release/rife-metal")
args = parser.parse_args()
cli = [args.cli, "-m", "Sources/RifeMetal/Resources/rife-v4.25.rmw"]
a, b = [Path(f"Tests/fixtures/frame_{name}.png") for name in "ab"]
times = ["0.25", "0.5", "0.75"]
steps = ["--timesteps", ",".join(times)]


def read(path):
    with Image.open(path) as im:
        return np.array(im.convert("RGB"), dtype=np.int16)


with tempfile.TemporaryDirectory(dir=".build") as directory:
    root = Path(directory)
    jobs = [(a, b, root / "forward.png"), (b, a, root / "reverse.png")]
    batch = "".join(f"{x}\t{y}\t{output}\n" for x, y, output in jobs)
    subprocess.run(cli + steps + ["--batch"], input=batch, text=True, check=True)
    expected = [read(a)]
    for x, y, template in jobs:
        for t in times:
            # Independent single-timestep call checks both batch reset and order.
            single = root / "single.png"
            subprocess.run(cli + ["-0", x, "-1", y, "-o", single, "--timesteps", t], check=True)
            actual = read(template.with_stem(f"{template.stem}_t{t}"))
            np.testing.assert_array_equal(actual, read(single))
            expected.append(actual)
        expected.append(read(y))

    movie = root / "movie.mov"
    paths = f"{a}\n{b}\n{a}\n"
    subprocess.run(cli + steps + ["--sequence", "--fps", "24", "-o", movie],
                   input=paths, text=True, check=True)
    metadata = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "frame=pts_time:stream=color_space,color_transfer",
        "-of", "json", movie]))
    np.testing.assert_allclose([float(frame["pts_time"]) for frame in metadata["frames"]],
                               np.arange(9) / 96, atol=1e-6)
    assert metadata["streams"][0]["color_space"] == "bt709"
    assert metadata["streams"][0]["color_transfer"] == "iec61966-2-1"
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", movie, "-pix_fmt", "rgb24",
                                   "-f", "rawvideo", "-"])
    rgb = np.stack(expected)
    delta = np.abs(np.frombuffer(raw, dtype=np.uint8).reshape(rgb.shape) - rgb)
    assert delta.max() <= 3 and delta.mean() < 0.5
    print(f"Verified {len(rgb)} ordered frames, maximum RGB error {delta.max()}, mean {delta.mean():.3f}")

    bad = subprocess.run(cli + ["--sequence", "--timesteps", "0.75,0.25", "-o", root / "bad.mov"],
                         input=paths, text=True, capture_output=True)
    assert bad.returncode != 0 and not (root / "bad.mov").exists()
