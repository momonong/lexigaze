"""Sample a local NVIDIA board and integrate measured power over UTC run intervals."""

import argparse
import csv
import json
import math
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


COLUMNS = ("utc", "power_w", "memory_mib", "gpu_percent", "temperature_c")


def utc_point(value):
    point = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if point.utcoffset() is None:
        raise ValueError("An explicit UTC offset is required")
    return point.timestamp()


def collect(args):
    if args.seconds <= 0 or args.interval <= 0 or args.stop_file.exists():
        raise ValueError("Use a positive duration, interval, and an unused stop file")
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["nvidia-smi", "-i", str(args.gpu),
           "--query-gpu=power.draw.instant,memory.used,utilization.gpu,temperature.gpu",
           "--format=csv,noheader,nounits"]
    deadline = time.monotonic() + args.seconds
    with args.csv.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        while time.monotonic() < deadline and not args.stop_file.exists():
            tick = time.monotonic()
            before = time.time()
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
            timestamp = datetime.fromtimestamp((before + time.time()) / 2, timezone.utc)
            row = next(csv.reader([result.stdout.strip()]), [])
            if result.returncode or len(row) != 4:
                values = [""] * 4
            else:
                values = [v.strip() if v.strip() not in ("[N/A]", "N/A") else "" for v in row]
            writer.writerow([timestamp.isoformat(timespec="milliseconds"), *values])
            stream.flush()
            time.sleep(max(0, tick + args.interval - time.monotonic()))


def interval_stats(csv_path, start, end, max_gap=4.0):
    lo, hi = utc_point(start), utc_point(end)
    if hi <= lo:
        raise ValueError("End must be later than start")
    rows = []
    with Path(csv_path).open(encoding="utf-8", newline="") as stream:
        for raw in csv.DictReader(stream):
            t = utc_point(raw["utc"])
            fields = [float(raw[key]) if raw[key] else None for key in COLUMNS[1:]]
            rows.append((t, *fields))
    total_j = covered = 0.0
    peaks = [None, None, None, None]
    n = 0
    for row in rows:
        if lo <= row[0] <= hi:
            n += 1
            for j, v in enumerate(row[1:]):
                if v is not None and math.isfinite(v):
                    peaks[j] = v if peaks[j] is None else max(peaks[j], v)
    for prev, cur in zip(rows, rows[1:]):
        t0, w0 = prev[:2]
        t1, w1 = cur[:2]
        left, right = max(lo, t0), min(hi, t1)
        if right <= left or not (0 < t1 - t0 <= max_gap) or w0 is None or w1 is None:
            continue
        slope = (w1 - w0) / (t1 - t0)
        total_j += (w0 + slope * ((left + right) / 2 - t0)) * (right - left)
        covered += right - left
    return {"start_utc": start, "end_utc": end, "wall_seconds": hi - lo, "samples": n,
            "power_covered_seconds": covered, "power_coverage_fraction": covered / (hi - lo),
            "board_energy_wh_measured": total_j / 3600 if covered else None,
            "board_mean_w_measured": total_j / covered if covered else None,
            "board_peak_w": peaks[0], "board_peak_memory_mib": peaks[1],
            "board_peak_utilization_percent": peaks[2], "board_peak_temperature_c": peaks[3],
            "max_interpolation_gap_seconds": max_gap}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest="action", required=True)
    capture = operations.add_parser("collect")
    capture.add_argument("--csv", required=True, type=Path)
    capture.add_argument("--stop-file", required=True, type=Path)
    capture.add_argument("--seconds", type=int, default=28800)
    capture.add_argument("--interval", type=float, default=1.0)
    capture.add_argument("--gpu", type=int, default=0)
    summary = operations.add_parser("summarize")
    summary.add_argument("--csv", required=True, type=Path)
    summary.add_argument("--start", required=True)
    summary.add_argument("--end", required=True)
    args = parser.parse_args()
    if args.action == "collect":
        collect(args)
    else:
        print(json.dumps(interval_stats(args.csv, args.start, args.end), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
