# `reachy-nix-experiment`

Experimental **Nix Flake**, **NixOS Raspberry Pi CM4 module (`nixosModules.reachyMini`)**, **`nix2container` CUDA 13 SM86 + NVIDIA CDI OCI builders**, **Nix `HEAD` auto-updater (`<2s` auto-rollback)**, and **15-Test Scientific A/B Runtime & Accuracy Benchmark Suite** for **Reachie (`Dannyzen/reachy-cortex`)** on Reachy Mini Wireless.

> **Why This Lives in a Dedicated Experiment Repository:**
> Our controlled 15-test counterbalanced `ABBA` benchmark (`284` paired trials = `568` executions under a CM4-equivalent `--cpus=4 --memory=4g` quota; see [`docs/NIX_VS_DEBIAN13_AB_BENCHMARK_REPORT.md`](docs/NIX_VS_DEBIAN13_AB_BENCHMARK_REPORT.md) and [`benchmarks/ab_nix_vs_stock_results.json`](benchmarks/ab_nix_vs_stock_results.json)) demonstrated **`100%` accuracy parity** across all 15 subsystems alongside a **`+20.80%` geomean CPU/Python latency overhead** (`+0.98 GiB` image footprint) compared to stock **Debian 13 Trixie** (driven primarily by default `nixpkgs` `python312` omitting `--enable-optimizations` PGO, stripped `.pyc` caches in `/nix/store`, and a 34-directory `LD_LIBRARY_PATH` walk).
>
> Consequently, production `Dannyzen/reachy-cortex` ships on **Debian 13 Trixie**, while all Nix derivations, NixOS CM4 configurations, `nix2container` OCI definitions, and statistical A/B benchmarks are preserved here for declarative OS / atomic-rollback experimentation.

---

## Repository Contents

- [`flake.nix`](flake.nix) & [`flake.lock`](flake.lock) — Unified single-`glibc` (`nixpkgs.follows = "hermes-agent/nixpkgs"`) Nix flake building:
  - `.#reachy-cortex`, `.#rishi`, `.#reachy-vision`, `.#reachy-speech`, `.#reachy-motion`, `.#reachy-os-power-profile`, `.#hermes-agent`, `.#patchelf` (`0.19.3`)
  - `.#reachy-cortex-sim-oci` — Layered MuJoCo 3D + noVNC + Family Playground OCI image
  - `.#reachy-llamacpp-oci`, `.#reachy-cortex-oci`, `.#bigs-core-oci` — `nix2container` CUDA 13 (`CMAKE_CUDA_ARCHITECTURES=86`) + NVIDIA CDI rootless Podman OCI images
  - `nixosModules.reachyMini` ([`nix/nixos-module.nix`](nix/nixos-module.nix)) — Declarative CM4 `aarch64` & `bigs` NixOS module with hardware watchdogs, PipeWire A2DP, and power-profile integration
- [`nix/sim-entrypoint.sh`](nix/sim-entrypoint.sh) — Declarative Nix MuJoCo simulator entrypoint (`853x533` `x11vnc` viewport crop, Kokoro-82M 24 kHz TTS auto-detection, Tailscale HTTPS `:8448`/`:8449` support)
- [`scripts/reachy-cortex-autoupdate.py`](scripts/reachy-cortex-autoupdate.py) & [`deploy/`](deploy/) — Automated `nix flake update` `HEAD` pin-bumper, canary qualifier, idle-gated (`active_voice_sessions == 0`) rollout, and `<2s` `:rollback` reverter
- [`src/reachy_nix_experiment/ab_benchmark.py`](src/reachy_nix_experiment/ab_benchmark.py), [`benchmarks/`](benchmarks/), & [`docs/NIX_VS_DEBIAN13_AB_BENCHMARK_REPORT.md`](docs/NIX_VS_DEBIAN13_AB_BENCHMARK_REPORT.md) — Counterbalanced 15-test paired `ABBA` statistical benchmark suite (10,000-resample percentile bootstrap 95% CIs, paired Student's $t$ & Wilcoxon signed-rank tests, Cohen's $d_z$, Holm-Bonferroni FWER control)

---

## Quickstart

```bash
# Run Python statistical & flake integrity test suite
uv run ruff check src tests benchmarks scripts
uv run ruff format --check src tests benchmarks scripts
uv run pytest --cov=reachy_nix_experiment --cov-report=json:coverage.json

# Build Nix derivations / OCI images on Linux
nix build .#reachy-cortex
nix build .#reachy-cortex-sim-oci
nix build .#reachy-llamacpp-oci.copyTo
nix build .#reachy-cortex-oci.copyTo
nix build .#bigs-core-oci.copyTo
```
