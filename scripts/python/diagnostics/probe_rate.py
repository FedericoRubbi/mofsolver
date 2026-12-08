# probe_rate.py
"""Throughput of a probe run of the released XtalNet -> whole epochs that fit a budget of minutes.

    python scripts/python/diagnostics/probe_rate.py <log> <steps_per_epoch> <minutes> [overhead]

Reads the ConsoleLogging lines ("[YYYY-mm-dd HH:MM:SS,ms][ConsoleLogging][INFO] - Epoch e, batch b: ...", written
every 50 batches) of epoch 0, skips the first logged interval (warm-up and compilation) and fits the steps per second
over the rest. Prints "<epochs> <steps_per_s> <steps_per_epoch>". `overhead` (default 0.08) is the fraction of the
budget kept for validation, the test pass and checkpoint writes.
"""

import re
import sys
from datetime import datetime

LINE = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3})\]\[ConsoleLogging\]\[INFO\] - Epoch (\d+), batch (\d+):")


def logged_batches(text: str) -> list[tuple[float, int]]:
    """(time, batch) of the logged batches of epoch 0 after the first."""
    points = [
        (datetime.strptime(match[1], "%Y-%m-%d %H:%M:%S,%f").timestamp(), int(match[2]), int(match[3]))
        for match in LINE.finditer(text)
    ]
    return [(time, batch) for time, epoch, batch in points if epoch == 0][1:]


def main() -> None:
    log, per_epoch, minutes = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    overhead = float(sys.argv[4]) if len(sys.argv) > 4 else 0.08
    with open(log, errors="ignore") as handle:
        points = logged_batches(handle.read())
    if len(points) < 3:
        print("0 0 0")
        return
    rate = (points[-1][1] - points[0][1]) / (points[-1][0] - points[0][0])
    epochs = int(minutes * 60 * (1 - overhead) * rate // per_epoch)
    print(f"{epochs} {rate:.3f} {per_epoch}")


if __name__ == "__main__":
    main()
