from __future__ import annotations

import math

import pytest

from reachy_nix_experiment.ab_benchmark import (
    BENCHMARK_TEST_SPECS,
    ABBenchmarkError,
    PairedTestInput,
    analyze_paired_samples,
    build_abba_schedule,
    evaluate_ab_suite,
    holm_bonferroni_adjust,
)


def test_build_abba_schedule_counterbalances_order() -> None:
    sched = build_abba_schedule(5)
    assert sched == [
        ("stock", "nix"),
        ("nix", "stock"),
        ("stock", "nix"),
        ("nix", "stock"),
        ("stock", "nix"),
    ]
    with pytest.raises(ABBenchmarkError, match="num_trials"):
        build_abba_schedule(0)


def test_analyze_paired_samples_detects_real_gain_and_null_equivalence() -> None:
    stock = [100.0, 102.0, 98.0, 101.0, 99.0, 103.0, 100.5, 99.5, 101.5, 98.5, 100.2, 101.8]
    nix = [82.0, 84.0, 80.5, 83.0, 81.0, 85.0, 82.2, 81.5, 83.4, 80.8, 82.1, 83.6]

    stats = analyze_paired_samples(
        stock,
        nix,
        lower_is_better=True,
        bootstrap_iters=2000,
        seed=42,
    )
    assert stats.n_pairs == 12
    assert stats.missing_count == 0
    assert stats.nix_mean < stats.stock_mean
    assert stats.delta_mean < -15.0
    assert stats.rel_change_pct < -15.0
    assert stats.ci95_delta_high < -15.0
    assert stats.p_value_ttest < 1e-6
    assert stats.p_value_wilcoxon < 0.005
    assert stats.cohens_dz < -3.0

    tie = analyze_paired_samples(
        [100.0] * 10,
        [100.0] * 10,
        lower_is_better=False,
        bootstrap_iters=500,
        seed=7,
    )
    assert tie.delta_mean == 0.0
    assert tie.rel_change_pct == 0.0
    assert tie.cohens_dz == 0.0
    assert tie.p_value_ttest == 1.0
    assert tie.p_value_wilcoxon == 1.0


def test_analyze_paired_samples_fails_closed_on_missing_or_nan() -> None:
    with pytest.raises(ABBenchmarkError, match="equal length"):
        analyze_paired_samples([1.0, 2.0], [1.0])
    with pytest.raises(ABBenchmarkError, match="non-finite"):
        analyze_paired_samples([1.0, math.nan, 3.0], [1.0, 2.0, 3.0])
    with pytest.raises(ABBenchmarkError, match="at least 2"):
        analyze_paired_samples([1.0], [1.0])


def test_holm_bonferroni_and_full_15_test_suite_evaluation() -> None:
    assert len(BENCHMARK_TEST_SPECS) == 15
    adj = holm_bonferroni_adjust([0.001, 0.02, 0.04, 0.50])
    assert len(adj) == 4
    assert adj[0] == pytest.approx(0.004)
    assert adj[1] == pytest.approx(0.06)
    assert adj[2] == pytest.approx(0.08)
    assert adj[3] == pytest.approx(0.50)

    inputs: list[PairedTestInput] = []
    for idx, spec in enumerate(BENCHMARK_TEST_SPECS):
        if idx in (0, 1):
            s_rt = [50.0 + (i % 3) * 1.2 for i in range(12)]
            n_rt = [38.0 + (i % 3) * 1.1 for i in range(12)]
        else:
            s_rt = [20.0 + ((i * 7 + idx) % 5) * 0.3 for i in range(12)]
            n_rt = [20.0 + ((i * 7 + idx + 1) % 5) * 0.3 for i in range(12)]
        inputs.append(
            PairedTestInput(
                test_id=spec.test_id,
                stock_runtime_samples=s_rt,
                nix_runtime_samples=n_rt,
                stock_accuracy_samples=[100.0] * 12,
                nix_accuracy_samples=[100.0] * 12,
            )
        )

    report = evaluate_ab_suite(inputs, alpha=0.05, bootstrap_iters=1000, seed=123)
    assert report["num_tests"] == 15
    assert report["significant_nix_runtime_wins"] == 2
    assert report["significant_stock_runtime_wins"] == 0
    assert report["accuracy_parity_all_tests"] is True
    assert len(report["subsystem_slices"]) >= 4
    assert "verdict" in report

    with pytest.raises(ABBenchmarkError, match="15"):
        evaluate_ab_suite(inputs[:-1])
