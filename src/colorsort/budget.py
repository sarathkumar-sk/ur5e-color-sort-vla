"""Chooses the batch size and number of steps that fit a time limit, from short speed tests."""
import re


def seconds_per_step(text):
    """The last timing LeRobot printed; the first ones include start-up. None if the 30-step test did not finish."""
    t = re.findall(r"\bstep_s:([\d.]+)", text)
    return float(t[-1]) if len(t) >= 3 else None


def choose(speeds, hours, max_samples=200_000):
    """speeds {batch: seconds per step} -> (batch, steps, save_every): most samples seen, then larger batch."""
    ok = {b: s for b, s in speeds.items() if s}
    if not ok:
        raise SystemExit("Every speed test failed. Read the output above for the reason.")
    steps = {b: int(min(hours * 3600 / s, max_samples / b)) // 100 * 100 for b, s in ok.items()}
    batch = max(steps, key=lambda b: (steps[b] * b, b))
    n = steps[batch]
    if n < 400:
        raise SystemExit("Training is too slow here. Read the output above for the reason.")
    return batch, n, n // 400 * 100
