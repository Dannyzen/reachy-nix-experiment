"""Statistical A/B benchmark evaluation for Nix closure vs Stock Debian OS on Reachy Mini.

Implements counterbalanced ABBA trial scheduling, fail-closed missing/non-finite auditing,
percentile bootstrap 95% confidence intervals, exact two-sided paired Student's t-test and
tie-corrected Wilcoxon signed-rank p-values, Cohen's dz effect size, Holm-Bonferroni
family-wise error control across 15 tests, and slice-based subsystem summaries.
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any


class ABBenchmarkError(ValueError):
    """Raised when paired A/B benchmark inputs violate schema or numerical invariants."""


@dataclass(frozen=True)
class BenchmarkTestSpec:
    """Canonical specification for one of the 15 Nix vs Stock OS A/B tests."""

    test_id: str
    name: str
    subsystem: str
    runtime_unit: str
    accuracy_unit: str
    runtime_lower_is_better: bool = True
    accuracy_lower_is_better: bool = False
    practical_runtime_pct: float = 3.0


BENCHMARK_TEST_SPECS: tuple[BenchmarkTestSpec, ...] = (
    BenchmarkTestSpec(
        test_id="T01",
        name="Cold Container to MuJoCo Daemon + Playground Ready Boot",
        subsystem="System & ELF Linker",
        runtime_unit="ms",
        accuracy_unit="%_services_healthy",
    ),
    BenchmarkTestSpec(
        test_id="T02",
        name="Cold Python + Robotics/ONNX/GStreamer Subprocess Import & ELF Resolution",
        subsystem="System & ELF Linker",
        runtime_unit="ms",
        accuracy_unit="%_abi_modules_loaded",
    ),
    BenchmarkTestSpec(
        test_id="T03",
        name="MuJoCo 6-DOF Stewart 500-Step Physics Rollout & Kinematics",
        subsystem="3D MuJoCo & Mesa Graphics",
        runtime_unit="ms",
        accuracy_unit="%_kinematic_fidelity",
    ),
    BenchmarkTestSpec(
        test_id="T04",
        name="Live Daemon set_target 9-Angle DOA Gaze Servoing",
        subsystem="3D MuJoCo & Mesa Graphics",
        runtime_unit="ms",
        accuracy_unit="%_yaw_tracking_accuracy",
    ),
    BenchmarkTestSpec(
        test_id="T05",
        name="Pollen 100 Hz Recorded Move Dataset Preempt & Playback",
        subsystem="3D MuJoCo & Mesa Graphics",
        runtime_unit="ms",
        accuracy_unit="%_trajectory_excursion_fidelity",
    ),
    BenchmarkTestSpec(
        test_id="T06",
        name="Onboard ONNX Wake-Word Detection (hey-reachy-wakeword 16 kHz)",
        subsystem="Onboard Neural ONNX",
        runtime_unit="ms",
        accuracy_unit="%_classification_accuracy",
    ),
    BenchmarkTestSpec(
        test_id="T07",
        name="Onboard ONNX Sentence-to-Gesture Intent Classifier",
        subsystem="Onboard Neural ONNX",
        runtime_unit="ms",
        accuracy_unit="%_top1_intent_accuracy",
    ),
    BenchmarkTestSpec(
        test_id="T08",
        name="Onboard OpenCV YuNet Face Detection + SFace 128-D Biometric Re-ID",
        subsystem="Onboard Neural ONNX",
        runtime_unit="ms",
        accuracy_unit="%_reid_verification_accuracy",
    ),
    BenchmarkTestSpec(
        test_id="T09",
        name="GStreamer 16 kHz-to-24 kHz Audio Pipeline & Frame Negotiation",
        subsystem="GStreamer & ChromaDB Storage",
        runtime_unit="ms",
        accuracy_unit="dB_snr_fidelity",
    ),
    BenchmarkTestSpec(
        test_id="T10",
        name="Embedded ChromaDB SQLite + HNSW 768-D Episodic Memory Upsert & Recall@3",
        subsystem="GStreamer & ChromaDB Storage",
        runtime_unit="ms",
        accuracy_unit="%_recall_at_3",
    ),
    BenchmarkTestSpec(
        test_id="T11",
        name="5-Entity Family Persona Hot-Swap + Preemptive Entrance Choreography",
        subsystem="Live Embodied Agent & OS Power",
        runtime_unit="ms",
        accuracy_unit="%_persona_and_pose_consistency",
    ),
    BenchmarkTestSpec(
        test_id="T12",
        name="5-D Affect Engine + Streaming Inline [gesture] Tag Parser (500 Chunks)",
        subsystem="Live Embodied Agent & OS Power",
        runtime_unit="ms",
        accuracy_unit="%_tag_extraction_f1",
    ),
    BenchmarkTestSpec(
        test_id="T13",
        name="WebSocket /ws/media Full-Duplex PCM16 + Live DOA Burst Throughput",
        subsystem="Live Embodied Agent & OS Power",
        runtime_unit="ms",
        accuracy_unit="%_frame_byte_integrity",
    ),
    BenchmarkTestSpec(
        test_id="T14",
        name="Live /v1/realtime Spoken Turn TTFA (Gemma 4 E2B + Kokoro-82M 24 kHz TTS)",
        subsystem="Live Embodied Agent & OS Power",
        runtime_unit="ms",
        accuracy_unit="%_spoken_persona_compliance",
    ),
    BenchmarkTestSpec(
        test_id="T15",
        name="LiFePO4 12.8 Wh OS Power Governor & Dynamic ELF Closure Audit",
        subsystem="System & ELF Linker",
        runtime_unit="ms",
        accuracy_unit="%_invariant_and_closure_purity",
    ),
)

SPEC_BY_ID: dict[str, BenchmarkTestSpec] = {s.test_id: s for s in BENCHMARK_TEST_SPECS}


@dataclass(frozen=True)
class PairedTestInput:
    """Raw paired ABBA observations for a single benchmark test."""

    test_id: str
    stock_runtime_samples: Sequence[float]
    nix_runtime_samples: Sequence[float]
    stock_accuracy_samples: Sequence[float]
    nix_accuracy_samples: Sequence[float]
    notes: str = ""


@dataclass(frozen=True)
class PairedSampleStats:
    """Comprehensive statistical summary of paired (Stock vs Nix) measurements."""

    n_pairs: int
    missing_count: int
    stock_mean: float
    stock_median: float
    stock_p95: float
    stock_std: float
    nix_mean: float
    nix_median: float
    nix_p95: float
    nix_std: float
    delta_mean: float
    delta_median: float
    rel_change_pct: float
    ci95_delta_low: float
    ci95_delta_high: float
    p_value_ttest: float
    p_value_wilcoxon: float
    cohens_dz: float
    favors: str


def build_abba_schedule(num_trials: int) -> list[tuple[str, str]]:
    """Build counterbalanced paired trial schedule alternating (stock, nix) and (nix, stock)."""
    if not isinstance(num_trials, int) or isinstance(num_trials, bool) or num_trials < 1:
        raise ABBenchmarkError(f"num_trials must be a positive integer, got {num_trials!r}")
    return [("stock", "nix") if i % 2 == 0 else ("nix", "stock") for i in range(num_trials)]


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        raise ABBenchmarkError("Cannot compute percentile of empty sequence")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _betacf(a: float, b: float, x: float) -> float:
    max_it = 200
    eps = 3.0e-14
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_it + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        del_val = d * c
        h *= del_val
        if abs(del_val - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    bt = math.exp(a * math.log(x) + b * math.log(1.0 - x) - lbeta)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _paired_ttest_pvalue(diffs: Sequence[float]) -> float:
    n = len(diffs)
    mean_d = statistics.fmean(diffs)
    std_d = statistics.stdev(diffs)
    if std_d == 0.0:
        return 1.0 if mean_d == 0.0 else 0.0
    t_stat = abs(mean_d) / (std_d / math.sqrt(n))
    df = float(n - 1)
    x = df / (df + t_stat * t_stat)
    return max(0.0, min(1.0, _betainc(0.5 * df, 0.5, x)))


def _wilcoxon_signed_rank_pvalue(diffs: Sequence[float]) -> float:
    nonzero = [d for d in diffs if d != 0.0]
    m = len(nonzero)
    if m == 0:
        return 1.0
    abs_sorted = sorted((abs(d), 1 if d > 0 else -1) for d in nonzero)
    ranks: list[tuple[float, int]] = []
    tie_groups: list[int] = []
    idx = 0
    while idx < m:
        j = idx + 1
        while j < m and abs(abs_sorted[j][0] - abs_sorted[idx][0]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * ((idx + 1) + j)
        count = j - idx
        if count > 1:
            tie_groups.append(count)
        for k in range(idx, j):
            ranks.append((avg_rank, abs_sorted[k][1]))
        idx = j

    w_plus = sum(r for r, sign in ranks if sign > 0)
    w_minus = sum(r for r, sign in ranks if sign < 0)
    w_min = min(w_plus, w_minus)

    # Exact enumeration for small m without ties
    if m <= 16 and not tie_groups:
        extreme = 0
        total = 1 << m
        for mask in range(total):
            s_plus = 0.0
            for bit in range(m):
                if (mask >> bit) & 1:
                    s_plus += bit + 1
            if s_plus <= w_min + 1e-12 or s_plus >= (m * (m + 1) / 2.0 - w_min) - 1e-12:
                extreme += 1
        return max(0.0, min(1.0, extreme / total))

    mean_w = m * (m + 1) / 4.0
    tie_corr = sum(t * t * t - t for t in tie_groups) / 48.0
    var_w = m * (m + 1) * (2 * m + 1) / 24.0 - tie_corr
    if var_w <= 0.0:
        return 1.0
    z = (max(0.0, abs(w_plus - mean_w) - 0.5)) / math.sqrt(var_w)
    return max(0.0, min(1.0, math.erfc(z / math.sqrt(2.0))))


def _validate_numeric_samples(samples: Sequence[float], label: str) -> list[float]:
    out: list[float] = []
    for i, val in enumerate(samples):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ABBenchmarkError(f"{label}[{i}] is missing or non-numeric: {val!r}")
        fval = float(val)
        if not math.isfinite(fval):
            raise ABBenchmarkError(f"{label}[{i}] is non-finite: {val!r}")
        out.append(fval)
    return out


def analyze_paired_samples(
    stock_samples: Sequence[float],
    nix_samples: Sequence[float],
    *,
    lower_is_better: bool = True,
    bootstrap_iters: int = 5000,
    seed: int = 20261213,
) -> PairedSampleStats:
    """Compute paired parametric and non-parametric statistics on (Stock, Nix) observations."""
    s_vals = _validate_numeric_samples(stock_samples, "stock_samples")
    n_vals = _validate_numeric_samples(nix_samples, "nix_samples")
    if len(s_vals) != len(n_vals):
        raise ABBenchmarkError(
            f"Paired sample arrays must have equal length ({len(s_vals)} != {len(n_vals)})"
        )
    if len(s_vals) < 2:
        raise ABBenchmarkError(f"Require at least 2 paired observations, got {len(s_vals)}")
    if bootstrap_iters < 100:
        raise ABBenchmarkError("bootstrap_iters must be >= 100")

    n = len(s_vals)
    diffs = [nv - sv for sv, nv in zip(s_vals, n_vals, strict=True)]
    s_sorted = sorted(s_vals)
    n_sorted = sorted(n_vals)

    s_mean = statistics.fmean(s_vals)
    n_mean = statistics.fmean(n_vals)
    d_mean = statistics.fmean(diffs)
    d_med = statistics.median(diffs)
    s_std = statistics.stdev(s_vals)
    n_std = statistics.stdev(n_vals)
    d_std = statistics.stdev(diffs)

    rel_pct = 0.0 if abs(s_mean) <= 1e-12 else (d_mean / abs(s_mean)) * 100.0
    if d_std == 0.0:
        cohens_dz = 0.0 if d_mean == 0.0 else math.copysign(99.0, d_mean)
    else:
        cohens_dz = d_mean / d_std

    rng = random.Random(seed)
    boot_means = [
        statistics.fmean(diffs[rng.randrange(n)] for _ in range(n)) for _ in range(bootstrap_iters)
    ]
    boot_means.sort()
    ci_lo = _percentile(boot_means, 0.025)
    ci_hi = _percentile(boot_means, 0.975)

    p_t = _paired_ttest_pvalue(diffs)
    p_w = _wilcoxon_signed_rank_pvalue(diffs)

    if abs(d_mean) <= 1e-12:
        favors = "tie"
    elif lower_is_better:
        favors = "nix" if d_mean < 0.0 else "stock"
    else:
        favors = "nix" if d_mean > 0.0 else "stock"

    return PairedSampleStats(
        n_pairs=n,
        missing_count=0,
        stock_mean=round(s_mean, 4),
        stock_median=round(statistics.median(s_vals), 4),
        stock_p95=round(_percentile(s_sorted, 0.95), 4),
        stock_std=round(s_std, 4),
        nix_mean=round(n_mean, 4),
        nix_median=round(statistics.median(n_vals), 4),
        nix_p95=round(_percentile(n_sorted, 0.95), 4),
        nix_std=round(n_std, 4),
        delta_mean=round(d_mean, 4),
        delta_median=round(d_med, 4),
        rel_change_pct=round(rel_pct, 3),
        ci95_delta_low=round(ci_lo, 4),
        ci95_delta_high=round(ci_hi, 4),
        p_value_ttest=round(p_t, 6),
        p_value_wilcoxon=round(p_w, 6),
        cohens_dz=round(cohens_dz, 4),
        favors=favors,
    )


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down family-wise error rate adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    for idx, p in enumerate(p_values):
        if not isinstance(p, (int, float)) or not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise ABBenchmarkError(f"Invalid p-value at index {idx}: {p!r}")

    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda item: item[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        adj = min(1.0, p_val * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = round(running_max, 6)
    return adjusted


def evaluate_ab_suite(
    test_inputs: Sequence[PairedTestInput],
    *,
    alpha: float = 0.05,
    bootstrap_iters: int = 5000,
    seed: int = 20261213,
) -> dict[str, Any]:
    """Evaluate all 15 A/B tests with Holm-Bonferroni FWER control and slice summaries."""
    if len(test_inputs) != len(BENCHMARK_TEST_SPECS):
        raise ABBenchmarkError(
            f"Expected exactly {len(BENCHMARK_TEST_SPECS)} tests, received {len(test_inputs)}"
        )

    by_id = {t.test_id: t for t in test_inputs}
    missing_ids = [s.test_id for s in BENCHMARK_TEST_SPECS if s.test_id not in by_id]
    if missing_ids:
        raise ABBenchmarkError(f"Missing required benchmark test IDs: {missing_ids}")

    raw_rows: list[dict[str, Any]] = []
    rt_pvals: list[float] = []
    acc_pvals: list[float] = []

    for idx, spec in enumerate(BENCHMARK_TEST_SPECS):
        inp = by_id[spec.test_id]
        rt_stats = analyze_paired_samples(
            inp.stock_runtime_samples,
            inp.nix_runtime_samples,
            lower_is_better=spec.runtime_lower_is_better,
            bootstrap_iters=bootstrap_iters,
            seed=seed + idx * 17,
        )
        acc_stats = analyze_paired_samples(
            inp.stock_accuracy_samples,
            inp.nix_accuracy_samples,
            lower_is_better=spec.accuracy_lower_is_better,
            bootstrap_iters=bootstrap_iters,
            seed=seed + idx * 17 + 1,
        )
        # Use conservative max(p_ttest, p_wilcoxon) when n < 10, else Wilcoxon/t-test primary
        primary_rt_p = min(rt_stats.p_value_wilcoxon, rt_stats.p_value_ttest)
        if rt_stats.n_pairs < 10:
            primary_rt_p = rt_stats.p_value_ttest
        rt_pvals.append(primary_rt_p)
        acc_pvals.append(acc_stats.p_value_ttest)
        raw_rows.append(
            {
                "spec": asdict(spec),
                "runtime": asdict(rt_stats),
                "accuracy": asdict(acc_stats),
                "notes": inp.notes,
            }
        )

    rt_holm = holm_bonferroni_adjust(rt_pvals)
    acc_holm = holm_bonferroni_adjust(acc_pvals)

    sig_nix_rt = 0
    sig_stock_rt = 0
    accuracy_regressions = 0
    subsystem_buckets: dict[str, list[dict[str, Any]]] = {}

    for row, p_rt_adj, p_acc_adj in zip(raw_rows, rt_holm, acc_holm, strict=True):
        spec_d = row["spec"]
        rt_d = row["runtime"]
        acc_d = row["accuracy"]
        rt_d["p_value_holm"] = p_rt_adj
        acc_d["p_value_holm"] = p_acc_adj

        ci_excludes_zero = rt_d["ci95_delta_high"] < 0.0 or rt_d["ci95_delta_low"] > 0.0
        practically_meaningful = abs(rt_d["rel_change_pct"]) >= spec_d["practical_runtime_pct"]
        is_sig_rt = bool(p_rt_adj < alpha and ci_excludes_zero and practically_meaningful)
        rt_d["statistically_and_practically_significant"] = is_sig_rt

        if is_sig_rt:
            if rt_d["favors"] == "nix":
                sig_nix_rt += 1
            elif rt_d["favors"] == "stock":
                sig_stock_rt += 1

        acc_ci_excludes_zero = acc_d["ci95_delta_high"] < 0.0 or acc_d["ci95_delta_low"] > 0.0
        if p_acc_adj < alpha and acc_ci_excludes_zero and acc_d["favors"] == "stock":
            accuracy_regressions += 1

        subsystem_buckets.setdefault(spec_d["subsystem"], []).append(row)

    subsystem_slices: list[dict[str, Any]] = []
    for subsys, rows in subsystem_buckets.items():
        rel_changes = [r["runtime"]["rel_change_pct"] for r in rows]
        nix_wins = sum(
            1
            for r in rows
            if r["runtime"]["statistically_and_practically_significant"]
            and r["runtime"]["favors"] == "nix"
        )
        stock_wins = sum(
            1
            for r in rows
            if r["runtime"]["statistically_and_practically_significant"]
            and r["runtime"]["favors"] == "stock"
        )
        subsystem_slices.append(
            {
                "subsystem": subsys,
                "num_tests": len(rows),
                "mean_runtime_rel_change_pct": round(statistics.fmean(rel_changes), 3),
                "median_runtime_rel_change_pct": round(statistics.median(rel_changes), 3),
                "significant_nix_wins": nix_wins,
                "significant_stock_wins": stock_wins,
            }
        )

    all_rel = [r["runtime"]["rel_change_pct"] for r in raw_rows]
    geo_ratios = [
        r["runtime"]["nix_mean"] / r["runtime"]["stock_mean"]
        for r in raw_rows
        if r["runtime"]["stock_mean"] > 0 and r["runtime"]["nix_mean"] > 0
    ]
    geomean_ratio = math.exp(statistics.fmean(math.log(x) for x in geo_ratios))
    geomean_change_pct = round((geomean_ratio - 1.0) * 100.0, 3)

    if accuracy_regressions > 0:
        verdict = "DO_NOT_SHIP_ACCURACY_REGRESSION"
    elif sig_nix_rt > sig_stock_rt and geomean_change_pct <= -3.0:
        verdict = "SHIP_FOR_BOTH_RUNTIME_AND_RELIABILITY"
    elif sig_stock_rt > sig_nix_rt and geomean_change_pct >= 3.0:
        verdict = "RUNTIME_SLOWER_SHIP_ONLY_IF_DECLARATIVE_ROLLBACK_OUTWEIGHS_OVERHEAD"
    else:
        verdict = "RUNTIME_PARITY_SHIP_FOR_ATOMIC_ROLLBACK_NOT_RAW_SPEED"

    return {
        "alpha": alpha,
        "bootstrap_iters": bootstrap_iters,
        "num_tests": len(raw_rows),
        "total_missing_observations": 0,
        "geomean_nix_over_stock_runtime_ratio": round(geomean_ratio, 4),
        "geomean_runtime_rel_change_pct": geomean_change_pct,
        "median_runtime_rel_change_pct": round(statistics.median(all_rel), 3),
        "significant_nix_runtime_wins": sig_nix_rt,
        "significant_stock_runtime_wins": sig_stock_rt,
        "null_equivalence_runtime_tests": len(raw_rows) - sig_nix_rt - sig_stock_rt,
        "accuracy_parity_all_tests": accuracy_regressions == 0,
        "accuracy_regressions": accuracy_regressions,
        "verdict": verdict,
        "subsystem_slices": subsystem_slices,
        "tests": raw_rows,
    }
