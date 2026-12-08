import numpy as np
import pytest

from scstop import MartingaleMajorityCertificate
from scstop.multiple import e_bh, mmc_evalue


def brute_e_bh(e, alpha):
    m = len(e)
    order = sorted(e, reverse=True)
    ks = [k for k in range(1, m + 1) if order[k - 1] >= m / (alpha * k)]
    if not ks:
        return np.zeros(m, dtype=bool)
    return np.asarray(e) >= order[max(ks) - 1]


def test_e_bh_matches_definition():
    rng = np.random.default_rng(0)
    for _ in range(500):
        m = int(rng.integers(1, 40))
        e = rng.lognormal(1.0, 2.0, size=m)
        alpha = float(rng.uniform(0.01, 0.3))
        np.testing.assert_array_equal(e_bh(e, alpha), brute_e_bh(e, alpha))


def test_e_bh_edge_cases():
    assert e_bh([], 0.1).size == 0
    assert not e_bh([5.0, 9.0], 0.1).any()          # need e >= 2 / 0.1 = 20 for the top one
    assert e_bh([20.0, 9.0], 0.1).tolist() == [True, False]
    with pytest.raises(ValueError):
        e_bh([-1.0], 0.1)
    with pytest.raises(ValueError):
        e_bh([1.0], 1.0)


def test_trace_matches_run_and_threshold():
    rng = np.random.default_rng(1)
    rule = MartingaleMajorityCertificate(epsilon=0.1, budget=40)
    for _ in range(300):
        stream = rng.choice(3, size=40, p=[0.5, 0.3, 0.2])
        decision = rule.run(stream)
        traced, log_run, log_oth = rule.trace(stream)
        assert traced == decision
        answer, e = mmc_evalue(rule, stream)
        assert answer == decision.answer
        assert (decision.status == "stopped") == (e >= 1 / 0.1 - 1e-9)
        assert e == pytest.approx(np.exp(min(log_run, log_oth)))
