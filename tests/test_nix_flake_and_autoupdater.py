"""Unit tests for experimental Nix flake derivations, pins, and Nix HEAD autoupdater."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest


def _load_autoupdater() -> ModuleType:
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "reachy-cortex-autoupdate.py"
    spec = importlib.util.spec_from_file_location("reachy_cortex_autoupdate", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["reachy_cortex_autoupdate"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_flake_pins_all_head_inputs_and_nix2container_outputs() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    flake_txt = (repo_root / "flake.nix").read_text(encoding="utf-8")
    for required in (
        "reachy-cortex-repo",
        "nix2container",
        "llama-cpp",
        "speech-to-speech",
        "reachy-mini",
        "reachy-mini-conversation-app",
        "2679150eefca398121e6d8685977dd139aee73b0",
        "reachy-llamacpp-oci",
        "reachy-cortex-oci",
        "bigs-core-oci",
        "reachy-cortex-sim-oci",
        "nixosModules",
        "CMAKE_CUDA_ARCHITECTURES=86",
        "GGML_CUDA_FA_ALL_QUANTS=ON",
        "llamacpp-entrypoint",
        "reachy-cortex-entrypoint",
        "bigs-core-entrypoint",
        "podman --remote",
    ):
        assert required in flake_txt, f"Missing {required!r} in flake.nix"
    assert "podman-remote" not in flake_txt


def test_autoupdater_rebuilds_nix_oci_archives_when_lock_changes(tmp_path: Path) -> None:
    mod = _load_autoupdater()
    assert hasattr(mod, "NIX_OCI_TARGETS")
    assert len(mod.NIX_OCI_TARGETS) == 3

    calls: list[list[str]] = []
    lock_file = tmp_path / "flake.lock"
    lock_file.write_text('{"rev":"old"}\n', encoding="utf-8")

    def fake_run(argv: list[str], *, cwd: Path | None = None, timeout: float = 900.0) -> str:
        _ = (cwd, timeout)
        calls.append(list(argv))
        if "flake" in argv and "update" in argv:
            lock_file.write_text('{"rev":"new-head"}\n', encoding="utf-8")
        return "ok"

    orig_run = mod._run_checked
    orig_exists = mod.podman_image_exists
    try:
        mod._run_checked = fake_run  # type: ignore[attr-defined]
        mod.podman_image_exists = lambda _img: True  # type: ignore[attr-defined]
        sha = mod._nix_update_and_build_candidates(tmp_path, update_pins=True, force=False)
    finally:
        mod._run_checked = orig_run  # type: ignore[attr-defined]
        mod.podman_image_exists = orig_exists  # type: ignore[attr-defined]

    assert sha is not None and len(sha) == 12
    assert any("copyTo" in " ".join(cmd) for cmd in calls)
    assert any(cmd[:3] == ["podman", "load", "-i"] for cmd in calls)


def test_autoupdater_idle_gated_promotion_and_sub_2s_auto_rollback(tmp_path: Path) -> None:
    mod = _load_autoupdater()
    tagged: list[tuple[str, str]] = []
    receipts_dir = tmp_path / "receipts"

    def fake_tag(src: str, dst: str) -> None:
        tagged.append((src, dst))

    res_deferred = mod.execute_rollout_cycle(
        candidate_sha="abc123456789",
        images=("localhost/reachy-llamacpp", "localhost/reachy-cortex"),
        receipts_dir=receipts_dir,
        check_active_sessions=lambda: 1,
        qualify_candidate=lambda sha: (True, f"cdi_sm86_ok_{sha}"),
        tag_image=fake_tag,
        post_cutover_health=lambda: (True, "healthy"),
        idle_wait_sec=0.05,
        allow_defer_when_busy=True,
    )
    assert res_deferred["status"] == "deferred_active_voice_session"
    assert tagged == []

    res_rb = mod.execute_rollout_cycle(
        candidate_sha="bad987654321",
        images=("localhost/reachy-llamacpp", "localhost/reachy-cortex"),
        receipts_dir=receipts_dir,
        check_active_sessions=lambda: 0,
        qualify_candidate=lambda sha: (True, f"cdi_sm86_ok_{sha}"),
        tag_image=fake_tag,
        post_cutover_health=lambda: (False, "simulated_ttft_regression"),
        idle_wait_sec=0.1,
        allow_defer_when_busy=False,
    )
    assert res_rb["status"] == "rolled_back"
    assert res_rb["rollback_ms"] < 2000.0
    assert ("localhost/reachy-llamacpp:rollback", "localhost/reachy-llamacpp:stable") in tagged
    assert ("localhost/reachy-cortex:rollback", "localhost/reachy-cortex:stable") in tagged
    saved_receipt = json.loads(Path(res_rb["receipt_path"]).read_text(encoding="utf-8"))
    assert saved_receipt["status"] == "rolled_back"

    tagged.clear()
    res_ok = mod.execute_rollout_cycle(
        candidate_sha="good11223344",
        images=("localhost/reachy-llamacpp", "localhost/reachy-cortex"),
        receipts_dir=receipts_dir,
        check_active_sessions=lambda: 0,
        qualify_candidate=lambda sha: (True, f"cdi_sm86_ok_{sha}"),
        tag_image=fake_tag,
        post_cutover_health=lambda: (True, "all_checks_ok"),
        idle_wait_sec=0.1,
        allow_defer_when_busy=False,
    )
    assert res_ok["status"] == "promoted"
    assert (
        "localhost/reachy-llamacpp:candidate-good11223344",
        "localhost/reachy-llamacpp:stable",
    ) in tagged
    assert res_ok["rollback_ms"] == pytest.approx(0.0)


def test_saved_ab_benchmark_dataset_integrity() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    results = json.loads(
        (repo_root / "benchmarks" / "ab_nix_vs_stock_results.json").read_text(encoding="utf-8")
    )
    assert results["num_tests"] == 15
    assert results["total_missing_observations"] == 0
    assert results["accuracy_parity_all_tests"] is True
    assert len(results["tests"]) == 15


def test_public_repo_contains_zero_private_mesh_ips_or_tailnet_domains() -> None:
    import re

    repo_root = Path(__file__).resolve().parents[1]
    pattern = re.compile(
        r"\b(?:100\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|[a-z0-9.-]+\.ts\.net)\b",
        re.IGNORECASE,
    )
    leaks: list[str] = []
    for path in repo_root.rglob("*"):
        if any(part in {".git", ".venv", ".pytest_cache", ".ruff_cache"} for part in path.parts):
            continue
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="ignore")
            for m in pattern.finditer(text):
                leaks.append(f"{path.relative_to(repo_root)} -> {m.group(0)}")
    assert leaks == [], f"Private mesh/LAN addresses found in public repo: {leaks}"
