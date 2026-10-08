import pytest
from experiments.benchmark import run_benchmark


def test_benchmark_execution(tmp_path):
    # Never overwrite the checked-in measured report from a test run.
    report = run_benchmark(config_path="experiments/config.json", report_path=str(tmp_path / "report.json"))

    assert report is not None
    assert "baseline" in report
    assert "learned" in report
    assert "tool_accuracy" in report["baseline"]
    assert "tool_accuracy" in report["learned"]
    # Check that tool accuracy and rewards are valid floats
    assert 0.0 <= report["baseline"]["tool_accuracy"]["mean"] <= 1.0
    assert 0.0 <= report["learned"]["tool_accuracy"]["mean"] <= 1.0
    assert report["learned"]["avg_reward"]["mean"] > 0.0
