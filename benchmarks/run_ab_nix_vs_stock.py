#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "websockets>=14.0",
# ]
# ///
"""Counterbalanced 15-test A/B benchmark: Nix Closure vs Stock Debian 13 OS on Reachy Simulator.

Runs Control (Stock Debian 13 Trixie FHS, `localhost/reachy-cortex-sim-stock:latest`) and
Treatment (Nix single-glibc 2.44 closure, `localhost/reachy-cortex-sim-nix:latest`) on identical
`--cpus=4 --memory=4g` (Raspberry Pi CM4 4-core / 4 GB envelope) containers on `bigs`, executing
15 paired accuracy-and-runtime tests in counterbalanced ABBA trial order.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from reachy_nix_experiment.ab_benchmark import (  # noqa: E402
    PairedTestInput,
    build_abba_schedule,
    evaluate_ab_suite,
)

STOCK_IMAGE = os.environ.get("AB_STOCK_IMAGE", "localhost/reachy-cortex-sim-stock:latest")
NIX_IMAGE = os.environ.get("AB_NIX_IMAGE", "localhost/reachy-cortex-sim-nix:latest")
SOURCE_STATE_DIR = Path(
    os.environ.get(
        "AB_SOURCE_STATE_DIR",
        "/srv/bigs-runtime/workspaces/services/reachy-cortex-sim-state",
    )
)
WORK_ROOT = Path(os.environ.get("AB_WORK_ROOT", "/tmp/reachy-ab-bench"))
WORKER_SCRIPT_PATH = Path(__file__).resolve().parent / "in_container_ab_worker.py"
OUTPUT_JSON = Path(
    os.environ.get(
        "AB_OUTPUT_JSON",
        str(REPO_ROOT / "benchmarks" / "ab_nix_vs_stock_results.json"),
    )
)

VARIANTS: dict[str, dict[str, Any]] = {
    "stock": {
        "container": "ab-stock-os",
        "image": STOCK_IMAGE,
        "display": ":101",
        "daemon_port": 28000,
        "vnc_port": 25900,
        "novnc_port": 26080,
        "playground_port": 26081,
        "router_port": 28765,
    },
    "nix": {
        "container": "ab-nix-os",
        "image": NIX_IMAGE,
        "display": ":102",
        "daemon_port": 38000,
        "vnc_port": 35900,
        "novnc_port": 36080,
        "playground_port": 36081,
        "router_port": 38765,
    },
}


def _run_cmd(
    args: list[str],
    *,
    check: bool = True,
    timeout: float = 120.0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, check=check, capture_output=True, text=True, timeout=timeout)


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 25.0,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw.strip() else {}


def _prepare_variant_state_dir(variant: str) -> Path:
    vdir = WORK_ROOT / f"state-{variant}"
    if vdir.exists():
        shutil.rmtree(vdir)
    vdir.mkdir(parents=True, exist_ok=True)
    src_cache = SOURCE_STATE_DIR / "cache"
    if src_cache.is_dir():
        shutil.copytree(src_cache, vdir / "cache", symlinks=True)
    shutil.copy2(WORKER_SCRIPT_PATH, vdir / "ab_worker.py")
    return vdir


def _stop_container(name: str) -> None:
    _run_cmd(["podman", "rm", "-f", "-t", "2", name], check=False, timeout=30.0)


def _start_variant_container(variant: str, state_dir: Path) -> tuple[float, float]:
    """Cold-boot a variant container and return `(ready_ms, accuracy_pct)`."""
    cfg = VARIANTS[variant]
    name = cfg["container"]
    _stop_container(name)

    t0 = time.perf_counter()
    _run_cmd(
        [
            "podman",
            "run",
            "-d",
            "--name",
            name,
            "--network=host",
            "--cpus=4",
            "--memory=4g",
            "-e",
            "BIGS_IP=127.0.0.1",
            "-e",
            "HF_HOME=/var/lib/reachy-sim/cache/huggingface",
            "-e",
            "PREFETCH_REACHIE_ASSETS=0",
            "-e",
            f"DISPLAY_NUM={cfg['display']}",
            "-e",
            f"DAEMON_PORT={cfg['daemon_port']}",
            "-e",
            f"VNC_PORT={cfg['vnc_port']}",
            "-e",
            f"NOVNC_PORT={cfg['novnc_port']}",
            "-e",
            f"PLAYGROUND_PORT={cfg['playground_port']}",
            "-e",
            f"ROUTER_PORT={cfg['router_port']}",
            "-v",
            f"{state_dir}:/var/lib/reachy-sim",
            cfg["image"],
        ],
        timeout=60.0,
    )

    urls = (
        f"http://127.0.0.1:{cfg['daemon_port']}/api/daemon/status",
        f"http://127.0.0.1:{cfg['router_port']}/health",
        f"http://127.0.0.1:{cfg['playground_port']}/health",
    )
    deadline = time.perf_counter() + 45.0
    healthy_count = 0
    while time.perf_counter() < deadline:
        ok = 0
        for u in urls:
            with contextlib.suppress(Exception), urllib.request.urlopen(u, timeout=1.0) as resp:
                if resp.status == 200:
                    ok += 1
        healthy_count = ok
        if ok == 3:
            break
        time.sleep(0.08)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms, round((healthy_count / 3.0) * 100.0, 4)


def _collect_container_metadata(variant: str) -> dict[str, Any]:
    cfg = VARIANTS[variant]
    name = cfg["container"]
    img_res = _run_cmd(
        ["podman", "image", "inspect", cfg["image"], "--format", "{{.Size}}"],
        timeout=15.0,
    )
    mem_res = _run_cmd(
        ["podman", "stats", "--no-stream", "--format", "{{.MemUsage}}", name],
        timeout=15.0,
    )
    probe_script = (
        "import json, platform, mujoco, onnxruntime, chromadb, PIL; "
        "glibc = platform.libc_ver(); "
        "print(json.dumps({'python': platform.python_version(), 'libc': glibc, "
        "'mujoco': mujoco.__version__, 'onnxruntime': onnxruntime.__version__, "
        "'chromadb': chromadb.__version__, 'pillow': PIL.__version__}))"
    )
    probe = _run_cmd(["podman", "exec", name, "python3", "-c", probe_script], timeout=20.0)
    size_bytes = int(img_res.stdout.strip() or "0")
    return {
        "image": cfg["image"],
        "image_size_bytes": size_bytes,
        "image_size_gib": round(size_bytes / (1024**3), 3),
        "steady_state_mem_usage": mem_res.stdout.strip(),
        "versions": json.loads(probe.stdout.strip()),
    }


class PersistentContainerWorker:
    """Persistent stdin/stdout JSON-RPC worker inside a running benchmark container."""

    def __init__(self, variant: str, state_dir: Path) -> None:
        self.variant = variant
        self.container = VARIANTS[variant]["container"]
        shutil.copy2(WORKER_SCRIPT_PATH, state_dir / "ab_worker.py")
        self.proc = subprocess.Popen(
            [
                "podman",
                "exec",
                "-i",
                self.container,
                "python3",
                "-u",
                "/var/lib/reachy-sim/ab_worker.py",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert self.proc.stdout is not None
        ready_line = self.proc.stdout.readline().strip()
        if not ready_line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"Worker for {variant} failed startup: {err}")
        parsed = json.loads(ready_line)
        if parsed.get("status") != "ready":
            raise RuntimeError(f"Unexpected worker greeting for {variant}: {parsed}")

    def call(self, test_id: str) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps({"cmd": test_id}) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline().strip()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"Worker {self.variant} EOF on {test_id}: {err}")
        resp = json.loads(line)
        return dict(resp["result"])

    def close(self) -> None:
        if self.proc.poll() is None and self.proc.stdin is not None:
            try:
                self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5.0)
            except Exception:
                self.proc.kill()


def _probe_t02_cold_import(variant: str) -> tuple[float, float]:
    name = VARIANTS[variant]["container"]
    code = (
        "import time; t0=time.perf_counter(); "
        "import reachy_cortex, mujoco, onnxruntime, chromadb, websockets, PIL, gi; "
        "gi.require_version('Gst', '1.0'); from gi.repository import Gst; Gst.init(None); "
        "print((time.perf_counter()-t0)*1000.0)"
    )
    res = _run_cmd(["podman", "exec", name, "python3", "-c", code], timeout=30.0)
    ms = float(res.stdout.strip().splitlines()[-1])
    return ms, 100.0 if res.returncode == 0 else 0.0


def _probe_t04_doa_sweep(variant: str) -> tuple[float, float]:
    cfg = VARIANTS[variant]
    pg = f"http://127.0.0.1:{cfg['playground_port']}"
    dm = f"http://127.0.0.1:{cfg['daemon_port']}"
    angles = (-75.0, -50.0, -25.0, 0.0, 25.0, 50.0, 75.0, -40.0, 40.0)
    t0 = time.perf_counter()
    for deg in angles:
        _http_json(f"{pg}/api/set-doa", method="POST", payload={"azimuth_deg": deg})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    time.sleep(0.18)
    st = _http_json(f"{dm}/api/state/full")
    total_yaw_deg = math.degrees(float(st["head_pose"]["yaw"]) + float(st["body_yaw"]))
    err_deg = abs(total_yaw_deg - 40.0)
    acc = max(0.0, min(100.0, 100.0 * (1.0 - err_deg / 90.0)))
    return elapsed_ms, round(acc, 4)


def _probe_t05_recorded_dataset_moves(variant: str) -> tuple[float, float]:
    cfg = VARIANTS[variant]
    pg = f"http://127.0.0.1:{cfg['playground_port']}"
    dm = f"http://127.0.0.1:{cfg['daemon_port']}"
    moves = ("amazed1", "laughing2", "chicken_peck", "groovy_sway_and_roll", "dizzy_spin")
    t0 = time.perf_counter()
    ok_modes = 0
    for mv in moves:
        res = _http_json(f"{pg}/api/gesture", method="POST", payload={"gesture": mv})
        if res.get("mode") == "recorded_dataset":
            ok_modes += 1
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    time.sleep(0.25)
    st = _http_json(f"{dm}/api/state/full")
    hp = st["head_pose"]
    excursion = (
        abs(hp["x"])
        + abs(hp["y"])
        + abs(hp["z"])
        + abs(hp["roll"])
        + abs(hp["pitch"])
        + abs(hp["yaw"])
    )
    acc = ((ok_modes / len(moves)) * 80.0) + (20.0 if excursion > 1e-4 else 0.0)
    return elapsed_ms, round(acc, 4)


def _probe_t11_entity_hotswap(variant: str) -> tuple[float, float]:
    cfg = VARIANTS[variant]
    pg = f"http://127.0.0.1:{cfg['playground_port']}"
    cast = ("captain-starlight", "professor-sprocket", "coach-ziggy", "eliezer", "reachie")
    t0 = time.perf_counter()
    consistent = 0
    for slug in cast:
        sw = _http_json(f"{pg}/api/switch-profile", method="POST", payload={"profile_id": slug})
        if sw.get("active_profile") == slug and sw.get("entity_meta"):
            consistent += 1
    st = _http_json(f"{pg}/api/state")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if st.get("active_profile") == "reachie":
        consistent += 1
    return elapsed_ms, round((consistent / 6.0) * 100.0, 4)


async def _ws_burst_async(port: int) -> tuple[float, float]:
    from websockets.asyncio.client import connect as ws_connect

    pcm_b64 = base64.b64encode(b"\x10\x00" * 320).decode("ascii")
    url = f"ws://127.0.0.1:{port}/ws/media"
    t0 = time.perf_counter()
    valid_replies = 0
    expected_replies = 21
    async with ws_connect(url, max_size=4 * 1024 * 1024) as ws:
        init_msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
        if init_msg.get("type") == "state":
            valid_replies += 1
        for i in range(10):
            await ws.send(json.dumps({"type": "mic_pcm16", "data": pcm_b64}))
            await ws.send(json.dumps({"type": "set_doa", "azimuth_deg": float((i - 5) * 10)}))
            r1 = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
            if r1.get("type") == "state":
                valid_replies += 1
            await ws.send(json.dumps({"type": "ping"}))
            r2 = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
            if r2.get("type") == "pong":
                valid_replies += 1
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms, round((valid_replies / expected_replies) * 100.0, 4)


def _probe_t13_ws_burst(variant: str) -> tuple[float, float]:
    port = VARIANTS[variant]["playground_port"]
    return asyncio.run(_ws_burst_async(port))


LIVE_PROMPTS: tuple[tuple[str, str], ...] = (
    ("reachie", "Say hello in one short sentence!"),
    ("captain-starlight", "What star are we flying toward right now?"),
    ("professor-sprocket", "How does a gear make a wheel spin stronger?"),
    ("coach-ziggy", "Give me a quick cheer for stretching!"),
    ("eliezer", "Give one sharp principle about testing hypotheses."),
)


def _probe_t14_live_realtime_ask(variant: str, trial_idx: int) -> tuple[float, float]:
    cfg = VARIANTS[variant]
    pg = f"http://127.0.0.1:{cfg['playground_port']}"
    entity, prompt = LIVE_PROMPTS[trial_idx % len(LIVE_PROMPTS)]
    _http_json(f"{pg}/api/switch-profile", method="POST", payload={"profile_id": entity})
    res = _http_json(f"{pg}/api/ask", method="POST", payload={"text": prompt}, timeout=30.0)
    ttfa_ms = float(res.get("first_audio_ms") or 0.0)
    reply = str(res.get("reply") or "")
    audio_bytes = int(res.get("audio_bytes") or 0)
    checks = [
        res.get("active_profile") == entity,
        bool(reply.strip()),
        "**" not in reply and "*(" not in reply,
        audio_bytes > 4800,
        ttfa_ms > 0.0,
    ]
    return ttfa_ms, round((sum(1 for c in checks if c) / len(checks)) * 100.0, 4)


def _probe_t15_power_and_closure(variant: str) -> tuple[float, float]:
    name = VARIANTS[variant]["container"]
    code = (
        "import json, pathlib, time; "
        "from reachy_cortex.power_profiles import estimate_power_budget; "
        "t0 = time.perf_counter(); "
        "bp = estimate_power_budget('performance', bluetooth_offload=False); "
        "bb = estimate_power_budget('balanced', bluetooth_offload=True); "
        "bs = estimate_power_budget('power-saver', bluetooth_offload=True); "
        "maps = pathlib.Path('/proc/self/maps').read_text(encoding='utf-8'); "
        "libcs = {ln.split()[-1] for ln in maps.splitlines() "
        "if len(ln.split()) >= 6 and 'libc.so.6' in ln.split()[-1]}; "
        "ms = (time.perf_counter() - t0) * 1000.0; "
        "rt_order = bs.estimated_runtime_minutes > bb.estimated_runtime_minutes; "
        "rt_order = rt_order and (bb.estimated_runtime_minutes > bp.estimated_runtime_minutes); "
        "ok = rt_order and (len(libcs) == 1); "
        "print(json.dumps({'ms': ms, 'ok': ok, 'libcs': sorted(libcs)}))"
    )
    t0 = time.perf_counter()
    res = _run_cmd(["podman", "exec", name, "python3", "-c", code], timeout=20.0)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    parsed = json.loads(res.stdout.strip().splitlines()[-1])
    return wall_ms, 100.0 if parsed["ok"] else 0.0


def _run_abba_pairs(
    num_trials: int,
    probe_fn: Any,
    *,
    pass_trial_idx: bool = False,
) -> tuple[list[float], list[float], list[float], list[float]]:
    if pass_trial_idx:
        _ = probe_fn("stock", 0)
        _ = probe_fn("nix", 0)
    else:
        _ = probe_fn("stock")
        _ = probe_fn("nix")

    s_rt: list[float] = []
    n_rt: list[float] = []
    s_acc: list[float] = []
    n_acc: list[float] = []
    for idx, (first, second) in enumerate(build_abba_schedule(num_trials)):
        pair_res: dict[str, tuple[float, float]] = {}
        for v in (first, second):
            pair_res[v] = probe_fn(v, idx) if pass_trial_idx else probe_fn(v)
        s_rt.append(pair_res["stock"][0])
        s_acc.append(pair_res["stock"][1])
        n_rt.append(pair_res["nix"][0])
        n_acc.append(pair_res["nix"][1])
    return s_rt, n_rt, s_acc, n_acc


def main() -> int:
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    stock_state = _prepare_variant_state_dir("stock")
    nix_state = _prepare_variant_state_dir("nix")

    workers: dict[str, PersistentContainerWorker] = {}
    all_inputs: list[PairedTestInput] = []
    metadata: dict[str, Any] = {}

    try:
        print("[AB] Running T01 (Cold Container Ready Boot, N=6 ABBA pairs)...", flush=True)
        t01_s_rt: list[float] = []
        t01_n_rt: list[float] = []
        t01_s_acc: list[float] = []
        t01_n_acc: list[float] = []
        for idx, (first, second) in enumerate(build_abba_schedule(6)):
            boot_res: dict[str, tuple[float, float]] = {}
            for v in (first, second):
                sdir = stock_state if v == "stock" else nix_state
                boot_res[v] = _start_variant_container(v, sdir)
            t01_s_rt.append(boot_res["stock"][0])
            t01_s_acc.append(boot_res["stock"][1])
            t01_n_rt.append(boot_res["nix"][0])
            t01_n_acc.append(boot_res["nix"][1])
            s_ms = boot_res["stock"][0]
            n_ms = boot_res["nix"][0]
            print(f"  T01 pair {idx + 1}/6: stock={s_ms:.1f}ms nix={n_ms:.1f}ms", flush=True)

        all_inputs.append(
            PairedTestInput(
                test_id="T01",
                stock_runtime_samples=t01_s_rt,
                nix_runtime_samples=t01_n_rt,
                stock_accuracy_samples=t01_s_acc,
                nix_accuracy_samples=t01_n_acc,
                notes="6 counterbalanced ABBA cold container launches (--cpus=4 --memory=4g)",
            )
        )

        time.sleep(2.0)
        metadata["stock"] = _collect_container_metadata("stock")
        metadata["nix"] = _collect_container_metadata("nix")
        workers["stock"] = PersistentContainerWorker("stock", stock_state)
        workers["nix"] = PersistentContainerWorker("nix", nix_state)

        print("[AB] Running T02 (Cold Python + Robotics/ONNX Import, N=20 pairs)...", flush=True)
        s_rt, n_rt, s_acc, n_acc = _run_abba_pairs(20, _probe_t02_cold_import)
        all_inputs.append(PairedTestInput("T02", s_rt, n_rt, s_acc, n_acc))

        worker_trial_counts = {
            "T03": 20,
            "T06": 24,
            "T07": 24,
            "T08": 20,
            "T09": 20,
            "T10": 16,
            "T12": 24,
        }
        for tid, n_trials in worker_trial_counts.items():
            print(f"[AB] Running {tid} (steady-state worker, N={n_trials} pairs)...", flush=True)

            def _wprobe(v: str, _tid: str = tid) -> tuple[float, float]:
                r = workers[v].call(_tid)
                return float(r["runtime_ms"]), float(r["accuracy"])

            s_rt, n_rt, s_acc, n_acc = _run_abba_pairs(n_trials, _wprobe)
            all_inputs.append(PairedTestInput(tid, s_rt, n_rt, s_acc, n_acc))

        print("[AB] Running T04 (Live Daemon set_target 9-Angle DOA Sweep, N=20)...", flush=True)
        all_inputs.append(PairedTestInput("T04", *_run_abba_pairs(20, _probe_t04_doa_sweep)))

        print("[AB] Running T05 (Pollen 100 Hz Recorded Move Dataset, N=16)...", flush=True)
        all_inputs.append(
            PairedTestInput("T05", *_run_abba_pairs(16, _probe_t05_recorded_dataset_moves))
        )

        print("[AB] Running T11 (5-Entity Persona Hot-Swap + Choreography, N=20)...", flush=True)
        all_inputs.append(PairedTestInput("T11", *_run_abba_pairs(20, _probe_t11_entity_hotswap)))

        print("[AB] Running T13 (WebSocket /ws/media Full-Duplex Burst, N=20)...", flush=True)
        all_inputs.append(PairedTestInput("T13", *_run_abba_pairs(20, _probe_t13_ws_burst)))

        print("[AB] Running T14 (Live /v1/realtime Spoken Turn TTFA, N=10)...", flush=True)
        all_inputs.append(
            PairedTestInput(
                "T14",
                *_run_abba_pairs(10, _probe_t14_live_realtime_ask, pass_trial_idx=True),
            )
        )

        print("[AB] Running T15 (OS Power Governor & ELF Linker Audit, N=20)...", flush=True)
        all_inputs.append(
            PairedTestInput("T15", *_run_abba_pairs(20, _probe_t15_power_and_closure))
        )

    finally:
        for w in workers.values():
            w.close()
        _stop_container(VARIANTS["stock"]["container"])
        _stop_container(VARIANTS["nix"]["container"])
        shutil.rmtree(WORK_ROOT, ignore_errors=True)

    evaluated = evaluate_ab_suite(all_inputs, alpha=0.05, bootstrap_iters=10000, seed=20261213)
    evaluated["environment_metadata"] = metadata
    evaluated["experimental_design"] = {
        "trial_counterbalancing": "ABBA paired alternating order",
        "resource_envelope": "--cpus=4 --memory=4g (Raspberry Pi CM4 4-core / 4 GiB equivalent)",
        "network_mode": "--network=host with isolated ports (zero NAT/slirp4netns distortion)",
        "multiple_testing_correction": "Holm-Bonferroni FWER across 15 tests (alpha=0.05)",
        "confidence_intervals": "10,000-resample percentile bootstrap 95% CI on (Nix - Stock)",
    }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(evaluated, indent=2) + "\n", encoding="utf-8")
    print(f"[AB] Saved full 15-test statistical results to {OUTPUT_JSON}", flush=True)
    print(
        json.dumps(
            {
                "verdict": evaluated["verdict"],
                "geomean_runtime_rel_change_pct": evaluated["geomean_runtime_rel_change_pct"],
                "significant_nix_runtime_wins": evaluated["significant_nix_runtime_wins"],
                "significant_stock_runtime_wins": evaluated["significant_stock_runtime_wins"],
                "null_equivalence_runtime_tests": evaluated["null_equivalence_runtime_tests"],
                "accuracy_parity_all_tests": evaluated["accuracy_parity_all_tests"],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
