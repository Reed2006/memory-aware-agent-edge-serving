import importlib.util
from pathlib import Path

import pandas as pd
import pytest


spec = importlib.util.spec_from_file_location(
    'final_report', Path(__file__).resolve().parents[1] / 'scripts/phase2/8_final_report.py')
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def test_long_task_tail_uses_each_tasks_reference_and_keeps_runs_separate():
    jobs = pd.DataFrame([
        ('a', 'long', 'ok', 1., 100., 100.),
        ('a', 'long', 'ok', 1.2, 60., 50.),
        ('a', 'long', 'ok', 3.5, 140., 40.),
        ('a', 'short', 'ok', 1000., 10000., 10.),
        ('a', 'long', 'error', 1000., 10000., 10.),
        ('b', 'long', 'ok', 1.2, 12., 10.),
        ('b', 'long', 'ok', 1.6, 16., 10.),
    ], columns=['run_id', 'task_class', 'status', 'slowdown', 'latency_s', 'isolated_s'])

    result = report.long_task_metrics(jobs)

    assert result.loc['a', 'count'] == 3
    assert result.loc['a', 'slowdown_mean'] == pytest.approx(1.9)
    assert result.loc['a', 'contention_p95_s'] == pytest.approx(91.)
    assert result.loc['b', 'count'] == 2
    assert result.loc['b', 'contention_p95_s'] == pytest.approx(5.8)


def test_long_task_metrics_require_isolated_reference():
    with pytest.raises(ValueError, match='isolated_s'):
        report.long_task_metrics(pd.DataFrame(columns=[
            'run_id', 'task_class', 'status', 'slowdown', 'latency_s']))
