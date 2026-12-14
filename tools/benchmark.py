#!/usr/bin/env python3
"""Measure release inference on macOS. Run from the package root."""
import argparse
import csv
import os
from pathlib import Path
import re
import statistics as stats
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=Path(".build/measurements"))
parser.add_argument("--iterations", type=int, default=5)
parser.add_argument("--soak", type=int, default=0, help="additional 1080p fast stream pushes")
parser.add_argument("--binary", type=Path, help="reuse a previously built release harness")
args = parser.parse_args()
out = args.output
out.mkdir(parents=True, exist_ok=True)
binary = args.binary
if not binary:
    subprocess.run(["swift", "build", "-c", "release"], check=True)
    build = Path(subprocess.check_output(["swift", "build", "-c", "release", "--show-bin-path"],
                                         text=True).strip())
    binary = build / "rife-benchmark"
    libs = [str(build / "libRifeMetal.a")] if (build / "libRifeMetal.a").exists() else [
        str(obj) for module in ["RifeMetal", "RifeMetalCore"]
        for obj in (build / (module + ".build")).glob("*.o")]
    subprocess.run(["swiftc", "-O", "-I", build, "tools/benchmark.swift", *libs, "-o", binary], check=True)


def measure(w, h, tier, mode, count, profile=False, name=None):
    label = name or f"{tier}-{h}-{mode}" + ("-profile" if profile else "")
    env = {k: v for k, v in os.environ.items()
           if k not in ("RIFE_VERBOSE", "RIFE_DUMP_DIR", "RIFE_PROFILE_STAGES")}
    if profile:
        env["RIFE_VERBOSE"] = "1"
    data = out / (label + ".csv")
    log = out / (label + ".log")
    with data.open("w") as f, log.open("w") as err:
        subprocess.run([binary, str(w), str(h), tier, str(count), mode], stdout=f,
                       stderr=err, env=env, check=True)
    with data.open() as f:
        rows = [list(map(int, r[3:])) for r in csv.reader(f)]
    assert len(rows) == count + 1
    assert all(r[0] == i and r[1] == (3 if mode == "multi" else 1) for i, r in enumerate(rows))
    assert all(r[-1] == rows[i % (2 if mode == "stream" else 1)][-1] for i, r in enumerate(rows))
    return rows, log.read_text()


def summarize(w, h, tier, mode):
    rows, _ = measure(w, h, tier, mode, args.iterations)
    sampled, log = measure(w, h, tier, mode, 3, profile=True)
    n = rows[0][1]
    assert rows[0][-1] == sampled[0][-1]
    ms = [r[2] / n / 1e6 for r in rows[1:]]
    cpu = [r[3] / n / 1e6 for r in rows[1:]]
    gpu = list(map(float, re.findall(r"gpu_span=([\d.]+)", log)))
    assert len(gpu) == 4*n and min(gpu) > 0
    metal = int(re.search(r"sampled_peak=(\d+)", log)[1])
    metal = max(metal, max(r[7] for r in sampled))
    return [tier, h, mode, len(ms), round(rows[0][2]/1e6, 2),
            *[round(x, 2) for x in (min(ms), stats.median(ms), max(ms), 1000/stats.mean(ms),
                                    stats.median(cpu), 100*sum(cpu)/sum(ms), stats.median(gpu[n:]))],
            *[round(x/2**20, 2) for x in (max(r[6] for r in rows), metal, rows[0][4], rows[-1][8])]]


with (out / "summary.csv").open("w") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow("tier height mode n cold_call_ms min_ms median_ms max_ms fps cpu_ms cpu_pct gpu_span_ms "
                    "peak_footprint_MiB sampled_metal_MiB swap_start_MiB swap_end_MiB".split())
    for w, h in [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)]:
        for tier in ["hq", "balanced", "fast"]:
            for mode in ["single", "multi", "stream"]:
                row = summarize(w, h, tier, mode)
                writer.writerow(row)
                f.flush()
                print(*row, flush=True)
if args.soak:
    measure(1920, 1080, "fast", "stream", args.soak, name="soak")
