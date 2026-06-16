import runpy


def test_developing_example_runs():
    """The example script runs end-to-end without error and prints a summary."""
    ns = runpy.run_path("examples/developing_htf.py")
    assert "trades" in ns
    assert isinstance(ns["trades"], list)
