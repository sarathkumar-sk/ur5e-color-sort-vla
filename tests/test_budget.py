import pytest

from colorsort.budget import choose, seconds_per_step

LOG = "step:10 smpl:160 updt_s:1.063 step_s:3.763 smp/s:4\nstep:20 smpl:320 updt_s:0.9 step_s:0.941\nstep:30 step_s:0.95\n"


def test_reads_last_timing_or_failure():
    assert seconds_per_step(LOG) == 0.95
    assert seconds_per_step("step:10 step_s:3.7") is None
    assert seconds_per_step("step:10 step_s:2.0\nstep:20 step_s:1.0\ntorch.OutOfMemoryError") is None


def test_choice_fits_the_time():
    assert choose({8: 1.0, 16: 1.5}, 7) == (16, 12500, 3100)  # capped by max_samples
    b, n, every = choose({8: 2.0, 16: None}, 7)
    assert b == 8 and n * 2.0 <= 7 * 3600 and n // every == 4
    b, n, every = choose({8: 3.0, 16: 5.0}, 7)
    assert b == 16 and n * 5 <= 7 * 3600
    with pytest.raises(SystemExit):
        choose({8: None, 16: None}, 7)
