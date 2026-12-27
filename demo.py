"""Recheck the mean drift of a five-cycle OpenFOAM force history.

Python 3.8+ with no external dependencies. The sample window was selected by
the CFD workflow. This demo does not infer a period or certify the flow model.
"""
import csv
import gzip
import json
import math
from bisect import bisect_left
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = ("CL", "CD", "CM")
FLOORS = (0.010, 0.003, 0.005)


def read_history(path):
    """Read physical time in seconds and three dimensionless coefficients."""
    with gzip.open(path, "rt", encoding="ascii", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != ["time_s", *NAMES]:
            raise ValueError("Expected time_s,CL,CD,CM")
        rows = []
        for index, row in enumerate(reader, start=2):
            values = tuple(map(float, row))
            if len(values) != 4 or not all(map(math.isfinite, values)):
                raise ValueError(f"Invalid coefficient row {index}")
            if rows and values[0] <= rows[-1][0]:
                raise ValueError(f"Duplicate or reversed time at row {index}")
            rows.append(values)
    if len(rows) < 2:
        raise ValueError("Insufficient history")
    return tuple(zip(*rows))


def at(t, y, x):
    """Interpolate at a window boundary without extrapolating."""
    i = bisect_left(t, x)
    if i < len(t) and t[i] == x:
        return y[i]
    if not 0 < i < len(t):
        raise ValueError("Boundary outside sample")
    weight = (x - t[i - 1]) / (t[i] - t[i - 1])
    return y[i - 1] + weight * (y[i] - y[i - 1])


def time_mean(t, y):
    """Trapezoidal time average, including the two window boundaries."""
    dt = [b - a for a, b in zip(t, t[1:])]
    if not dt or len(t) != len(y) or min(dt) <= 0:
        raise ValueError("Invalid time grid")
    area = math.fsum(
        h * (a + b) / 2 for h, a, b in zip(dt, y, y[1:])
    )
    return area / (t[-1] - t[0])


def mean_between(t, y, left, right):
    if not t[0] <= left < right <= t[-1]:
        raise ValueError("Invalid window")
    i, j = bisect_left(t, left), bisect_left(t, right)
    if t[i] == left:
        i += 1
    times = [left, *t[i:j], right]
    values = [at(t, y, left), *y[i:j], at(t, y, right)]
    return time_mean(times, values)


def summarize(t, y, floor):
    """Compare cycles 1–2 against 4–5. Include cycle 3 in the full mean."""
    period = (t[-1] - t[0]) / 5
    edges = [t[0] + i * period for i in range(5)] + [t[-1]]
    means = [mean_between(t, y, a, b) for a, b in zip(edges, edges[1:])]
    early = mean_between(t, y, edges[0], edges[2])
    late = mean_between(t, y, edges[3], edges[5])
    delta = abs(late - early)
    tolerance = max(floor, 0.02 * max(abs(early), abs(late)))
    return dict(mean=time_mean(t, y), cycles=means, change=delta,
                tolerance=tolerance, stable=delta <= tolerance)


def main():
    t, *channels = read_history(HERE / "forces.csv.gz")
    ref = json.loads((HERE / "reference.json").read_text(encoding="utf-8"))
    if len(t) != ref["rows"] or [t[0], t[-1]] != ref["window_s"]:
        raise ValueError("Unexpected sample window")
    print(f"NACA2246  +16 deg  |  {len(t):,} rows  |  5 cycles")
    print("      time mean    abs. drift    tolerance   drift check")
    for i, (name, data, floor) in enumerate(zip(NAMES, channels, FLOORS)):
        result = summarize(t, data, floor)
        for key in ("mean", "change", "tolerance"):
            if abs(result[key] - ref[key][i]) > 1e-9:
                raise ValueError(f"{name}: {key} does not match the archived run")
        for j, value in enumerate(result["cycles"]):
            if abs(value - ref["cycle_means"][j][i]) > 1e-9:
                raise ValueError(f"{name}: mismatch in cycle {j+1}")
        state = "PASS" if result["stable"] else "REVIEW"
        print(f"{name:2s}  {result['mean']:11.7f}  {result['change']:11.7f}  "
              f"{result['tolerance']:11.7f}   {state}")
    print("Matches archived window statistics. Physical validation is separate.")


if __name__ == "__main__":
    main()
