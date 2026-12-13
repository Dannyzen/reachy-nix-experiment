Feature: Unified Workstream Capabilities and MuJoCo Simulator Hardware Backend
  As an operator deploying the unified Reachy Cortex Nix stack to the MuJoCo simulator and physical Reachy Mini
  I want Wave-3 soft-knee vocal loudness limiting, OS power profile CLI controls, and a headless/MuJoCo SimReachyMiniHardware backend unified with Phase 7/8 AffectEngine, Hermes multi-profile switching, and Gemma-4/Kokoro-82M fast reflex streaming
  So that every capability built across all workstreams operates reproducibly inside the Nix simulator container and on hardware

  Scenario: Soft-knee vocal loudness limiter boosts speech without clipping
    Given 16-bit PCM or float32 mono speech samples destined for Reachy Mini's internal speaker
    When boost_pcm16_loudness or boost_float32_loudness is applied with +6 dB gain and 0.96 soft-knee ceiling
    Then quiet speech samples double in amplitude while loud peaks saturate smoothly below the ceiling without wraparound
    And malformed byte lengths or invalid limiter parameters fail closed

  Scenario: Operator inspects 12.8 Wh battery power budgets from reachy-cortex-robot CLI
    Given reachy-cortex-robot is invoked with `power budget --profile balanced --json`
    When the CLI computes internal boosted speaker vs Bluetooth offload wattage
    Then JSON output reports total_average_watts and estimated_runtime_minutes for both audio routes and exits 0

  Scenario: ReachyDeviceAgent runs against MuJoCo simulator daemon without physical USB audio or CSI camera
    Given reachy-mini-daemon --sim is running on HTTP :8000 without physical USB 38fb:1001 audio or IMX708 CSI hardware
    When reachy-cortex-device is launched with `--sim-hardware`
    Then SimReachyMiniHardware wakes the simulated robot via the HTTP daemon API and yields safe silent mic/camera polls so Realtime gestures, AffectEngine, ChromaDB, and Hermes profile switching animate the 3D MuJoCo body live
