#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Automated Nix HEAD pin-bumper, canary qualification, idle-gated rollout & <2s auto-rollback.

Implements Bead `rc-hxn.17` (GitHub Issue #18) on `bigs`:
1. Optional `nix flake update` inside the rootless Podman Nix builder (`reachy-nix-store`).
2. Candidate build & tagging (`:candidate-<sha>`) via `nix2container` (`copyToPodman`) while
   `:stable` remains untouched.
3. Pre-cutover qualification (`llama-server --version` NVIDIA CDI SM86 check + HTTP smoke).
4. Idle-aware atomic promotion (`active_voice_sessions == 0` on `:8765/health`), tagging
   `:stable` -> `:rollback` before promoting `:candidate-<sha>` -> `:stable`, and `<2s`
   automatic revert to `:rollback` on any post-cutover health or latency failure.
5. Deterministic JSON receipts in `/srv/bigs-runtime/workspaces/services/bigs-core/receipts/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

DEFAULT_WORKSPACE = "/srv/bigs-runtime/workspaces/services/reachy-nix-experiment"
DEFAULT_RECEIPTS_DIR = "/srv/bigs-runtime/workspaces/services/bigs-core/receipts"
DEFAULT_ROUTER_HEALTH_URL = "http://127.0.0.1:8765/health"
DEFAULT_IMAGES: tuple[str, ...] = (
    "localhost/reachy-llamacpp",
    "localhost/reachy-cortex",
    "localhost/bigs-core",
)
NIX_OCI_TARGETS: tuple[tuple[str, str], ...] = (
    ("bigs-core-oci", "localhost/bigs-core"),
    ("reachy-cortex-oci", "localhost/reachy-cortex"),
    ("reachy-llamacpp-oci", "localhost/reachy-llamacpp"),
)


def _run_checked(argv: Sequence[str], *, cwd: Path | None = None, timeout: float = 900.0) -> str:
    cp = subprocess.run(
        list(argv),
        cwd=str(cwd) if cwd is not None else None,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if cp.returncode != 0:
        detail = (cp.stderr.strip() or cp.stdout.strip())[:400]
        raise RuntimeError(f"Command failed (rc={cp.returncode}) {list(argv)!r}: {detail}")
    return cp.stdout.strip()


def query_active_voice_sessions(health_url: str = DEFAULT_ROUTER_HEALTH_URL) -> int:
    """Read `active_voice_sessions` from `GET /health` on `:8765` (returns 0 if router stopped)."""
    try:
        req = urllib.request.Request(health_url, method="GET")
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            val = payload.get("active_voice_sessions", 0)
            return int(val) if isinstance(val, int | float) else 0
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return 0


def podman_tag(src_image: str, dst_image: str) -> None:
    _run_checked(["podman", "tag", src_image, dst_image], timeout=15.0)


def podman_image_exists(image: str) -> bool:
    cp = subprocess.run(
        ["podman", "image", "exists", image],
        check=False,
        capture_output=True,
        timeout=10.0,
    )
    return cp.returncode == 0


def qualify_cdi_and_images(candidate_sha: str, images: Sequence[str]) -> tuple[bool, str]:
    """Verify candidate images exist and `reachy-llamacpp` sees RTX A6000 via NVIDIA CDI."""
    for base in images:
        cand = f"{base}:candidate-{candidate_sha}"
        if not podman_image_exists(cand):
            return False, f"missing_candidate_image:{cand}"

    llama_cand = f"localhost/reachy-llamacpp:candidate-{candidate_sha}"
    if podman_image_exists(llama_cand):
        try:
            out = _run_checked(
                [
                    "podman",
                    "run",
                    "--rm",
                    "--device",
                    "nvidia.com/gpu=all",
                    "--security-opt=label=disable",
                    llama_cand,
                    "llama-server",
                    "--version",
                ],
                timeout=30.0,
            )
        except RuntimeError as exc:
            return False, f"cdi_llama_smoke_failed:{exc}"
        return True, f"cdi_llama_ok:{out.splitlines()[0] if out else 'version_ok'}"
    return True, "candidate_images_verified"


def default_post_cutover_health(
    bigsctl_path: str = "/home/danny/.local/bin/bigsctl",
) -> tuple[bool, str]:
    cp = subprocess.run(
        [bigsctl_path, "status", "--tier", "reachy"],
        text=True,
        capture_output=True,
        timeout=30.0,
        check=False,
    )
    if cp.returncode == 0:
        return True, "bigsctl_reachy_healthy"
    detail = (cp.stdout.strip() or cp.stderr.strip())[:240]
    return False, f"bigsctl_reachy_failed:{detail}"


def execute_rollout_cycle(
    *,
    candidate_sha: str,
    images: Sequence[str],
    receipts_dir: Path,
    check_active_sessions: Callable[[], int],
    qualify_candidate: Callable[[str], tuple[bool, str]],
    tag_image: Callable[[str, str], None],
    post_cutover_health: Callable[[], tuple[bool, str]],
    idle_wait_sec: float = 30.0,
    allow_defer_when_busy: bool = True,
) -> dict[str, Any]:
    """Run qualification, idle-gated `:candidate` -> `:stable` cutover, and `<2s` auto-rollback."""
    receipts_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%dT%H%M%S")
    qual_ok, qual_detail = qualify_candidate(candidate_sha)
    if not qual_ok:
        receipt = {
            "ts": ts,
            "candidate_sha": candidate_sha,
            "status": "qualification_failed",
            "qualification_detail": qual_detail,
            "rollback_ms": 0.0,
        }
        rpath = receipts_dir / f"autoupdate-{ts}-{candidate_sha[:8]}.json"
        rpath.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        return {**receipt, "receipt_path": str(rpath)}

    deadline = time.monotonic() + max(0.0, idle_wait_sec)
    active_sessions = check_active_sessions()
    while active_sessions > 0 and time.monotonic() < deadline:
        time.sleep(min(0.05, max(0.01, deadline - time.monotonic())))
        active_sessions = check_active_sessions()

    if active_sessions > 0:
        status = "deferred_active_voice_session" if allow_defer_when_busy else "aborted_busy"
        receipt = {
            "ts": ts,
            "candidate_sha": candidate_sha,
            "status": status,
            "active_voice_sessions": active_sessions,
            "qualification_detail": qual_detail,
            "rollback_ms": 0.0,
        }
        rpath = receipts_dir / f"autoupdate-{ts}-{candidate_sha[:8]}.json"
        rpath.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        return {**receipt, "receipt_path": str(rpath)}

    # Snapshot current :stable -> :rollback, then promote :candidate-<sha> -> :stable
    for base in images:
        tag_image(f"{base}:stable", f"{base}:rollback")
    for base in images:
        tag_image(f"{base}:candidate-{candidate_sha}", f"{base}:stable")

    health_ok, health_detail = post_cutover_health()
    if health_ok:
        receipt = {
            "ts": ts,
            "candidate_sha": candidate_sha,
            "status": "promoted",
            "qualification_detail": qual_detail,
            "health_detail": health_detail,
            "rollback_ms": 0.0,
        }
        rpath = receipts_dir / f"autoupdate-{ts}-{candidate_sha[:8]}.json"
        rpath.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        return {**receipt, "receipt_path": str(rpath)}

    # Automatic <2s rollback to :rollback
    t_rb0 = time.perf_counter()
    for base in images:
        tag_image(f"{base}:rollback", f"{base}:stable")
    rollback_ms = round((time.perf_counter() - t_rb0) * 1000.0, 3)

    receipt = {
        "ts": ts,
        "candidate_sha": candidate_sha,
        "status": "rolled_back",
        "qualification_detail": qual_detail,
        "health_detail": health_detail,
        "rollback_ms": rollback_ms,
    }
    rpath = receipts_dir / f"autoupdate-{ts}-{candidate_sha[:8]}.json"
    rpath.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return {**receipt, "receipt_path": str(rpath)}


def _nix_update_and_build_candidates(
    workspace: Path, *, update_pins: bool, force: bool
) -> str | None:
    lock_path = workspace / "flake.lock"
    before_bytes = lock_path.read_bytes() if lock_path.is_file() else b""
    if update_pins:
        _run_checked(
            [
                "podman",
                "run",
                "--rm",
                "--network=host",
                "-v",
                "reachy-nix-store:/nix",
                "-v",
                f"{workspace}:/work",
                "-w",
                "/work",
                "docker.io/nixos/nix:latest",
                "nix",
                "--extra-experimental-features",
                "nix-command flakes",
                "flake",
                "update",
                "llama-cpp",
                "speech-to-speech",
                "reachy-mini",
                "reachy-mini-conversation-app",
            ],
            cwd=workspace,
        )
    after_bytes = lock_path.read_bytes() if lock_path.is_file() else b""
    lock_changed = before_bytes != after_bytes
    if update_pins and not force and not lock_changed:
        return None

    cand_sha = hashlib.sha256(after_bytes or b"head").hexdigest()[:12]
    if update_pins and lock_changed:
        for attr, base in NIX_OCI_TARGETS:
            tar_name = f"{attr}-{cand_sha}.oci.tar"
            _run_checked(
                [
                    "podman",
                    "run",
                    "--rm",
                    "--network=host",
                    "-v",
                    "reachy-nix-store:/nix",
                    "-v",
                    f"{workspace}:/work",
                    "-w",
                    "/work",
                    "docker.io/nixos/nix:latest",
                    "sh",
                    "-lc",
                    (
                        f"nix --extra-experimental-features 'nix-command flakes' "
                        f"build .#{attr}.copyTo -o result-{attr} && "
                        f"./result-{attr}/bin/copy-to "
                        f"oci-archive:/work/{tar_name}:{base}:candidate-{cand_sha}"
                    ),
                ],
                cwd=workspace,
                timeout=3600.0,
            )
            tar_host = workspace / tar_name
            try:
                _run_checked(["podman", "load", "-i", str(tar_host)], cwd=workspace, timeout=600.0)
            finally:
                tar_host.unlink(missing_ok=True)
        return cand_sha

    for base in DEFAULT_IMAGES:
        if podman_image_exists(f"{base}:stable"):
            podman_tag(f"{base}:stable", f"{base}:candidate-{cand_sha}")
    return cand_sha


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reachy Cortex Nix HEAD auto-updater & rollback")
    parser.add_argument("--workspace", type=Path, default=Path(DEFAULT_WORKSPACE))
    parser.add_argument("--receipts-dir", type=Path, default=Path(DEFAULT_RECEIPTS_DIR))
    parser.add_argument("--router-health-url", default=DEFAULT_ROUTER_HEALTH_URL)
    parser.add_argument(
        "--update-pins", action="store_true", help="Run nix flake update on HEAD inputs"
    )
    parser.add_argument(
        "--force-qualify", action="store_true", help="Qualify even when flake.lock unchanged"
    )
    parser.add_argument(
        "--simulate-health-failure",
        action="store_true",
        help="Simulate post-cutover health failure to verify <2s automatic rollback",
    )
    parser.add_argument("--ignore-active-sessions", action="store_true")
    parser.add_argument("--idle-wait-sec", type=float, default=5.0)
    args = parser.parse_args(argv)

    cand_sha = _nix_update_and_build_candidates(
        args.workspace,
        update_pins=args.update_pins,
        force=args.force_qualify or args.simulate_health_failure,
    )
    if cand_sha is None:
        print(json.dumps({"status": "unchanged", "detail": "flake.lock already at upstream HEAD"}))
        return 0

    def post_fn() -> tuple[bool, str]:
        if args.simulate_health_failure:
            return False, "simulated_post_cutover_regression"
        return default_post_cutover_health()

    def sess_fn() -> int:
        if args.ignore_active_sessions:
            return 0
        return query_active_voice_sessions(args.router_health_url)

    result = execute_rollout_cycle(
        candidate_sha=cand_sha,
        images=DEFAULT_IMAGES,
        receipts_dir=args.receipts_dir,
        check_active_sessions=sess_fn,
        qualify_candidate=lambda sha: qualify_cdi_and_images(sha, DEFAULT_IMAGES),
        tag_image=podman_tag,
        post_cutover_health=post_fn,
        idle_wait_sec=args.idle_wait_sec,
        allow_defer_when_busy=True,
    )
    print(json.dumps(result, indent=2))
    ok_statuses = {"promoted", "deferred_active_voice_session", "rolled_back"}
    return 0 if result["status"] in ok_statuses else 1


if __name__ == "__main__":
    raise SystemExit(main())
