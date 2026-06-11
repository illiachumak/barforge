from examples import quickstart, sma_crossover, multi_timeframe


def test_quickstart_runs():
    s = quickstart.run()
    assert s["n"] >= 1


def test_sma_crossover_near_breakeven():
    s = sma_crossover.run()
    assert s["n"] >= 5
    # a naive SMA crossover on random-walk data must not be a strong edge after
    # realistic fees + slippage — this is the honest point of the example.
    assert abs(s["ev_R"]) < 0.5


def test_multi_timeframe_runs():
    s = multi_timeframe.run()
    assert s["n"] >= 1
