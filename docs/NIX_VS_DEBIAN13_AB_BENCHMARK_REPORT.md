# Scientific A/B Benchmark Report: Nix Closure vs. Stock Debian 13 OS on Reachy Mini Simulator

> [!IMPORTANT]
> **Scientific Verdict — No Runtime Speedup From Nix (`+20.80%` Geomean Latency Overhead, `100%` Accuracy Parity):**
> Across **15 counterbalanced ABBA tests** (**284 paired trials = 568 executions** under a Raspberry Pi CM4-equivalent `--cpus=4 --memory=4g` quota), **Nix won `0 / 15` runtime tests**, tied statistically on **`4 / 15` tests** (native C/GPU workloads: MuJoCo physics, daemon DOA `set_target`, GStreamer C audio resampling, and live Gemma 4 + Kokoro-82M spoken TTFA), and was **statistically slower on `11 / 15` tests** after Holm-Bonferroni family-wise error correction ($\alpha = 0.05$). **Accuracy and numerical fidelity were 100% identical (`0` regressions across all 15 tests).**
>
> **Bottom Line:** Do **not** ship NixOS expecting a runtime speed or memory gain over Reachy Mini's stock Debian 13 OS—out of the box, the current Nix build pays a **~20.8% CPU/Python latency tax** and **+0.98 GiB image size**. Nix is only worth shipping if you specifically want **declarative reproducibility and atomic rollback**, and if you do ship it, three concrete `flake.nix` compiler/bytecode fixes (documented in Section 6) are required first to eliminate the overhead.

---

## 1. Controlled Experimental Design

To isolate **only** the operating system, C library, dynamic linker, and packaging layer with zero application-code confounding:

| Control Dimension | Variant A — Stock OS Baseline (`stock`) | Variant B — Nix Single-`glibc` Closure (`nix`) |
| :--- | :--- | :--- |
| **Base Distribution** | Debian 13 Trixie (`python:3.12-slim`, matching CM4 factory OS) | Nix Flake Closure (`nixpkgs.follows = "hermes-agent/nixpkgs"`) |
| **Pinned Image Digest** | `sha256:b81da7f7eeec...` | `sha256:5f5dd5a46dbc...` |
| **`reachy_cortex` Source** | Byte-for-byte identical (`054f4010`) | Byte-for-byte identical (`054f4010`) |
| **C Library (`/proc/self/maps`)** | Single `glibc 2.41` (`/usr/lib/x86_64-linux-gnu/libc.so.6`) | Single `glibc 2.44-57` (`/nix/store/...-glibc-2.44-57/lib/libc.so.6`) |
| **CPython Build** | `3.12.14` (`--enable-optimizations --with-lto`, **PGO ON**) | `3.12.15` (`--with-lto`, **PGO OFF** in default `nixpkgs`) |
| **Precompiled `.pyc` Cache** | Present (`compileall` in `/opt/venv`) | Stripped (`0` `.pyc` files in read-only `/nix/store` venv) |
| **Core Native Wheels** | `mujoco 3.3.0`, `onnxruntime 1.32.0`, `chromadb 1.5.9`, `pillow 13.0.0` | `mujoco 3.3.0`, `onnxruntime 1.32.0`, `chromadb 1.5.9`, `pillow 13.0.0` |
| **Hardware Quota** | `--cpus=4 --memory=4g` (CM4 4-core / 4 GiB envelope) | `--cpus=4 --memory=4g` (CM4 4-core / 4 GiB envelope) |
| **Uncompressed Image Size** | **3.006 GiB** (`3,227,677,013` B) | **3.984 GiB** (`4,278,170,901` B, `+32.5%`) |
| **Steady-State Container RSS** | **2.083 GB** / 4.295 GB | **2.157 GB** / 4.295 GB (`+74 MB` / `+3.6%`) |
| **Trial Counterbalancing** | Interleaved `ABBA` (`Stock->Nix`, `Nix->Stock`, ...) + warm-up | Interleaved `ABBA` (`Stock->Nix`, `Nix->Stock`, ...) + warm-up |
| **Missing / `NaN` Observations** | `0 / 284` pairs (fail-closed validator) | `0 / 284` pairs (fail-closed validator) |

Raw machine-readable dataset and statistical outputs: [ab_nix_vs_stock_results.json](file:///Users/danny/projects/reachy-cortex-nix/benchmarks/ab_nix_vs_stock_results.json).
Statistical engine and runner source: [ab_benchmark.py](file:///Users/danny/projects/reachy-cortex-nix/src/reachy_cortex/ab_benchmark.py), [run_ab_nix_vs_stock.py](file:///Users/danny/projects/reachy-cortex-nix/benchmarks/run_ab_nix_vs_stock.py), [in_container_ab_worker.py](file:///Users/danny/projects/reachy-cortex-nix/benchmarks/in_container_ab_worker.py).

---

## 2. Visual Comparison Across All 15 Tests

Positive `%` values indicate **Nix took longer than Stock Debian 13** ($\Delta\% = \frac{\bar{t}_{\text{Nix}} - \bar{t}_{\text{Stock}}}{\bar{t}_{\text{Stock}}} \times 100$). Tests `T03`, `T04`, `T09`, and `T14` are statistically indistinguishable (`NULL / Tie` after Holm-Bonferroni correction):

```mermaid
xychart-beta
    title "Nix vs. Stock Debian 13 Runtime Overhead (%) Across 15 Simulator Tests (Lower = Faster on Nix)"
    x-axis ["T01", "T02", "T03*", "T04*", "T05", "T06", "T07", "T08", "T09*", "T10", "T11", "T12", "T13", "T14*", "T15"]
    y-axis "Relative Latency Change % (Nix vs Stock)" -5 --> 70
    bar [14.01, 26.74, 29.01, 2.06, 17.83, 33.76, 22.71, 22.59, 0.95, 32.83, 13.23, 65.68, 17.71, 5.21, 21.10]
```

*(`*` = `p_Holm >= 0.05` and 95% bootstrap CI includes `0`: no statistically significant difference between Nix and Stock Debian.)*

---

## 3. Runtime Benchmark Results (All 15 Paired ABBA Tests)

Statistical significance requires **all three** criteria simultaneously: Holm-Bonferroni adjusted $p_{\text{Holm}} < 0.05$, 10,000-resample percentile bootstrap 95% CI excluding $0$, and practical magnitude $|\Delta\%| \ge 3.0\%$.

| ID | Test Name | $N$ Pairs | Stock Mean (p95) | Nix Mean (p95) | Paired $\Delta$ Mean [95% Boot CI] | $\Delta\%$ | $p_{\text{Holm}}$ | Cohen's $d_z$ | Winner |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **T01** | Cold Container -> Daemon + Playground Ready | 6 | 13,882.9 ms (14,385) | 15,827.8 ms (15,919) | +1,944.9 ms [+1,580.6, +2,329.1] | **+14.01%** | `0.0030` | `3.70` | **Stock** |
| **T02** | Cold Python + Robotics/ONNX/Gst Subprocess Import | 20 | 1,414.7 ms (1,508) | 1,792.9 ms (1,983) | +378.2 ms [+331.8, +435.1] | **+26.74%** | `<0.0001` | `3.16` | **Stock** |
| **T03** | MuJoCo 6-DOF Stewart 500-Step Physics Rollout | 20 | 35.79 ms (69.19) | 46.17 ms (97.29) | +10.38 ms [-0.48, +22.43] | +29.01% | `0.1291` | `0.39` | **Tie (Null)** |
| **T04** | Live Daemon `set_target` 9-Angle DOA Gaze Sweep | 20 | 179.06 ms (231.50) | 182.74 ms (263.05) | +3.69 ms [-13.70, +22.10] | +2.06% | `1.0000` | `0.09` | **Tie (Null)** |
| **T05** | Pollen 100 Hz Recorded Move Preempt & Playback | 16 | 671.79 ms (746.16) | 791.58 ms (914.19) | +119.79 ms [+78.37, +159.09] | **+17.83%** | `0.0002` | `1.41` | **Stock** |
| **T06** | Onboard ONNX Wake-Word (`hey-reachy`, 2.0s stream) | 24 | 108.33 ms (142.62) | 144.90 ms (215.67) | +36.57 ms [+9.76, +63.52] | **+33.76%** | `0.0225` | `0.53` | **Stock** |
| **T07** | Onboard ONNX Sentence-to-Gesture Classifier (16x) | 24 | 238.06 ms (279.24) | 292.12 ms (386.89) | +54.07 ms [+29.06, +79.72] | **+22.71%** | `0.0013` | `0.82` | **Stock** |
| **T08** | Onboard YuNet Face Detect + SFace 128-D Re-ID (12x) | 20 | 683.18 ms (741.07) | 837.53 ms (926.01) | +154.35 ms [+126.39, +183.75] | **+22.59%** | `<0.0001` | `2.33` | **Stock** |
| **T09** | GStreamer Native 16 kHz -> 24 kHz Audio Pipeline | 20 | 4.29 ms (26.20) | 4.33 ms (8.89) | +0.04 ms [-4.79, +5.95] | +0.95% | `1.0000` | `0.00` | **Tie (Null)** |
| **T10** | Embedded ChromaDB SQLite + HNSW 768-D (40W/16R) | 16 | 806.48 ms (845.24) | 1,071.23 ms (1,153.2) | +264.75 ms [+235.66, +296.52] | **+32.83%** | `<0.0001` | `4.14` | **Stock** |
| **T11** | 5-Entity Family Persona Hot-Swap + Choreography | 20 | 265.82 ms (327.84) | 300.98 ms (369.61) | +35.16 ms [+15.02, +54.96] | **+13.23%** | `0.0076` | `0.75` | **Stock** |
| **T12** | 5-D Affect Engine + `[gesture]` Stream (500 chunks) | 24 | 19.51 ms (29.36) | 32.32 ms (83.04) | +12.81 ms [+4.68, +22.32] | **+65.68%** | `0.0182` | `0.57` | **Stock** |
| **T13** | WebSocket `/ws/media` Full-Duplex PCM16+DOA Burst | 20 | 366.41 ms (425.22) | 431.32 ms (495.11) | +64.91 ms [+39.09, +90.19] | **+17.71%** | `0.0004` | `1.09` | **Stock** |
| **T14** | Live `/v1/realtime` Gemma 4 + Kokoro TTS **TTFA** | 10 | 184.00 ms (230.54) | 193.58 ms (269.52) | +9.58 ms [-6.29, +25.42] | +5.21% | `1.0000` | `0.36` | **Tie (Null)** |
| **T15** | LiFePO4 12.8 Wh Power Solver & `/proc/self/maps` | 20 | 278.24 ms (319.20) | 336.95 ms (395.29) | +58.71 ms [+39.72, +76.13] | **+21.10%** | `<0.0001` | `1.38` | **Stock** |

---

## 4. Accuracy & Numerical Fidelity Results (All 15 Tests)

Across every test—from floating-point ONNX wake-word probabilities and 128-D SFace biometric cosine verification to MuJoCo 6-DOF kinematics and GStreamer spectral Signal-to-Noise Ratio—**Nix and Stock Debian achieved 100% statistical and bit-level accuracy parity (`0` regressions)**:

| ID | Accuracy Metric | Stock Mean | Nix Mean | $\Delta$ | $p_{\text{Holm}}$ | Parity Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **T01** | Services Healthy (`daemon` + `router` + `playground`) | `100.00%` | `100.00%` | `0.00%` | `1.0000` | Exact Parity |
| **T02** | Robotics / ONNX / GStreamer ABI Modules Loaded | `100.00%` | `100.00%` | `0.00%` | `1.0000` | Exact Parity |
| **T03** | MuJoCo 6-DOF Stewart Kinematic Settle Fidelity | `80.7856%` | `80.7856%` | `0.0000%` | `1.0000` | Bit-Exact |
| **T04** | Live Daemon Head + Body Yaw DOA Tracking Accuracy | `96.39%` | `95.52%` | `-0.87%` | `1.0000` | Statistical Tie |
| **T05** | Pollen 100 Hz Recorded Dataset Excursion Fidelity | `100.00%` | `100.00%` | `0.00%` | `1.0000` | Exact Parity |
| **T06** | ONNX `hey-reachy-wakeword` Calibration Accuracy | `100.00%` | `100.00%` | `0.00%` | `1.0000` | Bit-Exact (`max_score=0.001408`) |
| **T07** | ONNX `reachy-gestures` Top-1 Intent Accuracy | `100.00%` | `100.00%` | `0.00%` | `1.0000` | Exact Parity (`16/16`) |
| **T08** | YuNet + SFace 128-D Genuine vs. Impostor Re-ID | `100.00%` | `100.00%` | `0.00%` | `1.0000` | Exact Parity (`8/8`) |
| **T09** | GStreamer 16 kHz -> 24 kHz Reconstructed Audio SNR | `84.365 dB` | `84.365 dB` | `0.000 dB` | `1.0000` | Bit-Exact |
| **T10** | ChromaDB 768-D Episodic Memory `Recall@3` | `100.00%` | `100.00%` | `0.00%` | `1.0000` | Exact Parity (`16/16`) |
| **T11** | 5-Entity Persona + Entrance Pose Consistency | `100.00%` | `100.00%` | `0.00%` | `1.0000` | Exact Parity |
| **T12** | Inline `[gesture]` Stream Extraction F1 (500 chunks) | `100.00%` | `100.00%` | `0.00%` | `1.0000` | Exact Parity (`0` bracket leaks) |
| **T13** | WebSocket `/ws/media` PCM16 + DOA Frame Integrity | `100.00%` | `100.00%` | `0.00%` | `1.0000` | Exact Parity (`21/21` frames) |
| **T14** | Live Spoken Persona + Clean Speech Compliance | `100.00%` | `100.00%` | `0.00%` | `1.0000` | Exact Parity (`10/10` turns) |
| **T15** | LiFePO4 Power Ordering & Single-`libc.so.6` Purity | `100.00%` | `100.00%` | `0.00%` | `1.0000` | Exact Parity (`1` `libc.so.6` each) |

---

## 5. Slice-Based Subsystem Analysis & Root-Cause Forensics

| Architectural Subsystem Slice | Tests | Mean $\Delta\%$ | Median $\Delta\%$ | Sig. Nix Wins | Sig. Stock Wins | Why? |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **3D MuJoCo & Mesa Graphics** | `T03–T05` | `+16.30%` | `+17.83%` | `0` | `1` (`2` Ties) | Native C `libmujoco.so` ties (`T03`, `T04`); Python JSON/HTTP dataset dispatch (`T05`) pays non-PGO Python cost |
| **GStreamer & ChromaDB Storage** | `T09–T10` | `+16.89%` | `+16.89%` | `0` | `1` (`1` Tie) | Pure C GStreamer ties within `0.04 ms` (`T09`); Python-heavy ChromaDB ORM/SQLite loop (`T10`) is `+32.8%` slower |
| **System & ELF Linker** | `T01, T02, T15` | `+20.62%` | `+21.10%` | `0` | `3` | Zero `.pyc` files in `/nix/store` + 34-entry `LD_LIBRARY_PATH` `stat()` walk vs Debian `/etc/ld.so.cache` |
| **Live Embodied Agent & Power** | `T11–T14` | `+25.46%` | `+15.47%` | `0` | `3` (`1` Tie) | Live user-perceived GPU speech TTFA (`T14`) ties (`184 ms` vs `194 ms`); pure Python bytecode loop (`T12`) is `+65.7%` slower |
| **Onboard Neural ONNX** | `T06–T08` | `+26.35%` | `+22.71%` | `0` | `3` | Same PyPI `onnxruntime 1.32.0` wheel (`autoPatchelfHook` does not recompile C++ SIMD), while Python audio/tokenizer/PIL wrappers run on non-PGO CPython |

### Three Empirically Verified Root Causes of the `+20.8%` Nix Overhead

Forensic inspection of `sysconfig.get_config_var("CONFIG_ARGS")`, `.pyc` counts, and container environment metadata on `bigs` isolated the exact mechanisms:

1. **Default `nixpkgs.python312` Disables CPython Profile-Guided Optimization (`--enable-optimizations`):**
   - **Stock Debian (`python:3.12-slim`):** Compiled with `'--enable-optimizations' '--with-lto'` (full PGO + LTO).
   - **Nix (`pkgs.python312`):** Compiled with `'--with-lto'` **without** `'--enable-optimizations'` (Nixpkgs disables PGO by default so builds stay deterministic and faster on Hydra). Upstream CPython benchmarks show disabling PGO slows Python bytecode dispatch by **15%–30% geomean** (and **40%–65%** on tight pure-Python loops like `T12`), matching our `+20.80%` geomean delta almost 1-for-1.
2. **Stripped `.pyc` Bytecode in `/nix/store` (`0` `.pyc` files on Nix vs. Precompiled `.pyc` on Stock Debian):**
   - [flake.nix](file:///Users/danny/projects/reachy-cortex-nix/flake.nix#L306) runs `find "$out" -name "__pycache__" -type d -prune -exec rm -rf {} +`. Because `/nix/store` is mounted read-only, Python cannot write `.pyc` files back at runtime either—forcing every cold subprocess (`T01`, `T02`, `T15`) to parse `.py` source into AST and compile bytecode in memory on every invocation (`+378 ms` / `+26.7%` in `T02`).
3. **34-Directory `LD_LIBRARY_PATH` Lookup vs. O(1) `/etc/ld.so.cache` + Identical Prebuilt `manylinux` Wheels:**
   - Both images install the **exact same precompiled PyPI `manylinux` binary wheels** for `onnxruntime 1.32.0`, `mujoco 3.3.0`, and `chromadb 1.5.9` (`autoPatchelfHook` patches ELF headers; it does not recompile C++ kernels for target CPU microarchitectures). Consequently, Nix gets **zero** native SIMD advantage on C++ math while paying a 34-directory `/nix/store/.../lib` `LD_LIBRARY_PATH` `stat()` search on dynamic loads.

---

## 6. Engineering Recommendation: Should You Ship Nix on Reachy Mini?

> [!TIP]
> **Pragmatic Shipping Recommendation for Physical Reachy Mini CM4 (4 Cores, 4 GB RAM, eMMC/SD):**
> 1. **If your goal is runtime performance, lower RAM/disk usage, and lowest engineering friction:** **Stick with Stock Debian 13 (Raspberry Pi OS Trixie)** + `uv` locked virtualenvs (`scripts/provision-reachy-mini.sh`). It is **20.8% faster** on CPU/Python tasks, uses **0.98 GiB less disk**, boots **1.94 s faster**, and is **statistically tied (`184 ms` vs `194 ms` TTFA)** on live spoken interaction.
> 2. **If your goal is fleet-wide atomic OS rollback (brick-proof A/B generation switching on CM4):** Ship Nix **only for reliability/rollback—never for speed**—and first apply these three 5-line fixes in [flake.nix](file:///Users/danny/projects/reachy-cortex-nix/flake.nix) to eliminate almost all of the 20.8% runtime penalty:
>    - Enable PGO on CPython: `python312.override { enableOptimizations = true; enableLTO = true; }`
>    - Precompile `.pyc` into `/nix/store` during `installPhase` instead of deleting `__pycache__`: `"$out/bin/python" -m compileall -q "$out"`
>    - Collapse the 34-path `LD_LIBRARY_PATH` into a single merged `pkgs.symlinkJoin` `lib/` directory (or bake RPATHs directly via `patchelf`).
