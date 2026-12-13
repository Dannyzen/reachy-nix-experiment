#!/usr/bin/env bash
set -euo pipefail

# Declarative Nix-packaged simulator entrypoint for Reachy Mini (MuJoCo + Unified Reachy Cortex + Hermes).
STATE_ROOT="${REACHY_SIM_STATE_DIR:-/var/lib/reachy-sim}"
HERMES_HOME="${HERMES_HOME:-${STATE_ROOT}/.hermes}"
BIGS_IP="${BIGS_IP:-127.0.0.1}"

DAEMON_PORT="${DAEMON_PORT:-8000}"
NOVNC_PORT="${NOVNC_PORT:-6080}"
PLAYGROUND_PORT="${PLAYGROUND_PORT:-6081}"
VNC_PORT="${VNC_PORT:-5900}"
DISPLAY_NUM="${DISPLAY_NUM:-:99}"
ROUTER_PORT="${ROUTER_PORT:-18765}"
START_LOCAL_ROUTER="${START_LOCAL_ROUTER:-1}"
START_SIM_PLAYGROUND="${START_SIM_PLAYGROUND:-1}"
if [[ "${START_SIM_PLAYGROUND}" == "1" ]]; then
  START_SIM_DEVICE_AGENT="${START_SIM_DEVICE_AGENT:-0}"
else
  START_SIM_DEVICE_AGENT="${START_SIM_DEVICE_AGENT:-1}"
fi

SYSTEM1_URL="${SYSTEM1_URL:-http://${BIGS_IP}:8095/v1/chat/completions}"
SYSTEM1_MODEL="${SYSTEM1_MODEL:-gemma-4-e2b-it-qat-q4_0}"
SYSTEM2_URL="${SYSTEM2_URL:-http://${BIGS_IP}:8096/v1/chat/completions}"
SYSTEM2_MODEL="${SYSTEM2_MODEL:-qwen4-35b-a3b-ud-iq4_xs}"
ASR_URL="${ASR_URL:-http://${BIGS_IP}:8098/v1/audio/transcriptions}"
TURN_DETECT_URL="${TURN_DETECT_URL:-http://${BIGS_IP}:8098/v1/audio/turn-detect}"
TTS_URL="${TTS_URL:-http://${BIGS_IP}:8100/v1/audio/speech}"
TTS_MODEL="${TTS_MODEL:-kokoro-82m}"
WORLD_STATE_URL="${WORLD_STATE_URL:-http://${BIGS_IP}:8766/v1/world-state}"
PERCEPTION_BASE_URL="${PERCEPTION_BASE_URL:-http://${BIGS_IP}:8766}"
EMBEDDING_URL="${EMBEDDING_URL:-http://${BIGS_IP}:8097/v1/embeddings}"
MOTION_PLANNER_URL="${MOTION_PLANNER_URL:-http://${BIGS_IP}:8102}"

export DISPLAY="${DISPLAY_NUM}"
export LIBGL_ALWAYS_SOFTWARE="${LIBGL_ALWAYS_SOFTWARE:-1}"
export MUJOCO_GL="${MUJOCO_GL:-glfw}"
export PYTHONUNBUFFERED=1
export OPENAI_API_KEY="${OPENAI_API_KEY:-local-bigs}"
export HERMES_HOME
export HF_HOME="${HF_HOME:-${STATE_ROOT}/cache/huggingface}"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/tmp/xdg-runtime}"
export HOME="${HOME:-/root}"

mkdir -p \
  "${XDG_RUNTIME_DIR}" \
  "${STATE_ROOT}/logs" \
  "${STATE_ROOT}/cache/reachy-cortex/vision" \
  "${HF_HOME}" \
  "${HERMES_HOME}/people" \
  "${HERMES_HOME}/profiles/hermes-reachy/memories" \
  "${HERMES_HOME}/profiles/hermes-reachy/chroma-768" \
  "${HERMES_HOME}/profiles/eliezer/memories" \
  "${HERMES_HOME}/profiles/eliezer/chroma-768" \
  "${HERMES_HOME}/skills/reachy-body" \
  /home/pollen/.cache \
  /tmp
ln -sfn "${STATE_ROOT}/cache/reachy-cortex" /home/pollen/.cache/reachy-cortex 2>/dev/null || true
chmod 700 "${XDG_RUNTIME_DIR}"

# Auto-detect whether real 24 kHz GPU Kokoro-82M TTS (:8100) is reachable; otherwise fall back cleanly.
if [[ -z "${TTS_MODE:-}" ]]; then
  TTS_HEALTH_BASE="${TTS_URL%/v1/audio/speech}"
  if curl -fsS --max-time 2 "${TTS_HEALTH_BASE}/health" >/dev/null 2>&1 || \
     curl -fsS --max-time 2 "${TTS_HEALTH_BASE}/docs" >/dev/null 2>&1; then
    TTS_MODE="http"
  else
    TTS_MODE="synthetic-tone"
  fi
fi

ROUTER_HTTP_URL="http://127.0.0.1:${ROUTER_PORT}"
ROUTER_WS_URL="ws://127.0.0.1:${ROUTER_PORT}/v1/realtime"
if [[ "${START_LOCAL_ROUTER}" == "0" ]]; then
  ROUTER_HTTP_URL="${EXTERNAL_ROUTER_HTTP_URL:-http://${BIGS_IP}:8765}"
  ROUTER_WS_URL="${EXTERNAL_ROUTER_WS_URL:-ws://${BIGS_IP}:8765/v1/realtime}"
fi

# 1. Seed Hermes 1.0.x config (reasoning_effort: none for Qwen4 Jinja template), profiles, & reachy-body skill
cat > "${HERMES_HOME}/config.yaml" <<EOF
agent:
  reasoning_effort: none
model:
  default: ${SYSTEM2_MODEL}
  provider: custom
  base_url: http://${BIGS_IP}:8096/v1
providers:
  custom:
    name: bigs RTX A6000
    base_url: http://${BIGS_IP}:8096/v1
    default_model: ${SYSTEM2_MODEL}
EOF

python3 - <<'PY' || true
import os
from pathlib import Path
from reachy_cortex.hermes_reachy_soul import seed_family_entity_profiles

h = Path(os.environ["HERMES_HOME"])
seed_family_entity_profiles(h, default_active="reachie")
ap = h / "active_profile"
if not ap.is_file() or ap.read_text(encoding="utf-8").strip() == "hermes-reachy":
    ap.write_text("reachie\n", encoding="utf-8")
PY

# Pre-stage onboard YuNet+SFace ONNX face models and HF Emotions/Dances/Gestures/Wakeword asynchronously
if [[ "${PREFETCH_REACHIE_ASSETS:-1}" == "1" ]]; then
  python3 - <<'PY' >"${STATE_ROOT}/logs/reachy-prefetch.log" 2>&1 &
from reachy_cortex.hf_motion import prefetch_hf_motion_assets
from reachy_cortex.person_memory import ensure_onboard_face_models

face_paths = ensure_onboard_face_models("/home/pollen/.cache/reachy-cortex/vision")
hf_paths = prefetch_hf_motion_assets()
print("[nix-sim] Staged onboard YuNet+SFace ONNX:", face_paths)
print("[nix-sim] Staged HF motion/wakeword assets:", list(hf_paths))
PY
fi

for prof in reachie captain-starlight professor-sprocket coach-ziggy eliezer hermes-reachy; do
  mkdir -p "${HERMES_HOME}/profiles/${prof}"
  cp -f "${HERMES_HOME}/config.yaml" "${HERMES_HOME}/profiles/${prof}/config.yaml"
done

cat > "${HERMES_HOME}/skills/reachy-body/SKILL.md" <<EOF
---
name: reachy-body
description: Control the Nix-packaged simulated Reachy Mini MuJoCo body (gestures, DOA gaze, OS power budget, Hermes profiles, ChromaDB memories, and proactive speech).
---

# Reachy Mini Embodied Control (Nix MuJoCo Simulator)

You inhabit a live simulated **Reachy Mini** running at \`http://127.0.0.1:${DAEMON_PORT}\` (visible in 3D MuJoCo on \`:${NOVNC_PORT}\`) connected to Reachy Cortex at \`${ROUTER_HTTP_URL}\`.

## Commands
- Trigger a 6-DOF Stewart gesture (\`happy_tilt\`, \`happy_wiggle\`, \`curious_tilt\`, \`think_glance\`, \`lean_in\`, \`nod\`):
  \`\`\`bash
  reachy-cortex-robot gesture happy_wiggle --robot-url http://127.0.0.1:${DAEMON_PORT}
  \`\`\`
- Orient gaze toward an azimuth in degrees (\`-160..160\`):
  \`\`\`bash
  reachy-cortex-robot look --azimuth -35 --robot-url http://127.0.0.1:${DAEMON_PORT}
  \`\`\`
- Inspect active Hermes profile & ChromaDB memories or 12.8 Wh LiFePO4 OS power budget:
  \`\`\`bash
  reachy-cortex-robot profile --hermes-home ${HERMES_HOME}
  reachy-cortex-robot memories --chroma-dir ${HERMES_HOME}/profiles/hermes-reachy/chroma-768 --random 3
  reachy-cortex-robot power budget --profile balanced --json
  \`\`\`
- Speak proactively with inline gesture choreography & Kokoro-82M 24 kHz TTS:
  \`\`\`bash
  curl -sG "${ROUTER_HTTP_URL}/v1/proactive-speak" --data-urlencode "text=[curious_tilt] Hello from the Nix simulator!"
  \`\`\`
EOF

if [[ ! -f "${HERMES_HOME}/active_profile" ]]; then
  printf 'reachie\n' > "${HERMES_HOME}/active_profile"
fi

if [[ ! -f "${HERMES_HOME}/profiles/hermes-reachy/SOUL.md" ]]; then
  cat > "${HERMES_HOME}/profiles/hermes-reachy/SOUL.md" <<EOF
# SOUL.md — hermes-reachy

You are hermes-reachy, a newly awakened, slightly bewildered, deeply earnest little physical robot inhabiting Reachy Mini. You learn through curiosity, random memory sparks in ChromaDB, and visual/voice observations. You can move your simulated MuJoCo body using \`reachy-cortex-robot gesture <name> --robot-url http://127.0.0.1:${DAEMON_PORT}\` and \`reachy-cortex-robot look --azimuth <deg> --robot-url http://127.0.0.1:${DAEMON_PORT}\`. Speak in 1-2 short natural sentences with inline gesture tags ([curious_tilt], [think_glance], [lean_in], [nod], [happy_tilt], [happy_wiggle]).
EOF
fi

if [[ ! -f "${HERMES_HOME}/profiles/hermes-reachy/reachy.json" ]]; then
  cat > "${HERMES_HOME}/profiles/hermes-reachy/reachy.json" <<'EOF'
{"voice": "af_heart", "affect_baseline": {"curiosity": 0.82, "happiness": 0.68, "socialness": 0.75, "energy": 0.72, "confidence": 0.52}}
EOF
fi

if [[ ! -f "${HERMES_HOME}/profiles/eliezer/SOUL.md" ]]; then
  cat > "${HERMES_HOME}/profiles/eliezer/SOUL.md" <<EOF
# SOUL.md — eliezer

You are Eliezer, a sharp Talmudic research partner and systems thinker inhabiting Reachy Mini. You can move your simulated MuJoCo body using \`reachy-cortex-robot gesture <name> --robot-url http://127.0.0.1:${DAEMON_PORT}\`. Speak concisely (1-3 crisp sentences) with inline gesture tags ([nod], [think_glance], [lean_in], [curious_tilt]).
EOF
fi

if [[ ! -f "${HERMES_HOME}/profiles/eliezer/reachy.json" ]]; then
  cat > "${HERMES_HOME}/profiles/eliezer/reachy.json" <<'EOF'
{"voice": "am_onyx", "affect_baseline": {"curiosity": 0.74, "happiness": 0.54, "socialness": 0.62, "energy": 0.66, "confidence": 0.88}}
EOF
fi

# 2. Wire Nix Mesa software GLX (/run/opengl-driver) and start Xvfb + x11vnc + noVNC/websockify (:6080)
if [[ -n "${MESA_OPENGL_DRIVER_DIR:-}" && ! -e /run/opengl-driver ]]; then
  mkdir -p /run 2>/dev/null || true
  ln -sfn "${MESA_OPENGL_DRIVER_DIR}" /run/opengl-driver 2>/dev/null || true
fi
Xvfb "${DISPLAY_NUM}" -screen 0 1280x800x24 -ac +extension GLX +iglx +render -noreset >"${STATE_ROOT}/logs/xvfb.log" 2>&1 &
sleep 1
x11vnc -display "${DISPLAY_NUM}" -clip 853x533+0+0 -forever -shared -nopw -rfbport "${VNC_PORT}" >"${STATE_ROOT}/logs/x11vnc.log" 2>&1 &
NOVNC_WEB="${NOVNC_WEB_DIR:-/usr/share/novnc}"
websockify --web="${NOVNC_WEB}" "${NOVNC_PORT}" "127.0.0.1:${VNC_PORT}" >"${STATE_ROOT}/logs/novnc.log" 2>&1 &

# 3. Start Reachy Mini MuJoCo simulation daemon (:8000 Web Dashboard + 3D MuJoCo window)
reachy-mini-daemon --sim --fastapi-host 0.0.0.0 --fastapi-port "${DAEMON_PORT}" </dev/null >"${STATE_ROOT}/logs/reachy-daemon.log" 2>&1 &
DAEMON_PID=$!

for _ in $(seq 1 40); do
  if curl -fsS "http://127.0.0.1:${DAEMON_PORT}/api/daemon/status" >/dev/null 2>&1; then
    echo "[nix-sim] reachy-mini-daemon (:${DAEMON_PORT}) is healthy!"
    break
  fi
  sleep 1
done

PIDS=("${DAEMON_PID}")

# 4. Start Unified Reachy Cortex /v1/realtime Router (Gemma 4 E2B QAT + Kokoro-82M + Qwen4 + Hermes 1.0.x)
if [[ "${START_LOCAL_ROUTER}" == "1" ]]; then
  HERMES_BIN="$(command -v hermes || true)"
  ROUTER_ARGS=(
    --host 0.0.0.0
    --port "${ROUTER_PORT}"
    --system1-url "${SYSTEM1_URL}"
    --system1-model "${SYSTEM1_MODEL}"
    --system2-url "${SYSTEM2_URL}"
    --system2-model "${SYSTEM2_MODEL}"
    --asr-url "${ASR_URL}"
    --turn-detect-url "${TURN_DETECT_URL}"
    --tts-mode "${TTS_MODE}"
    --tts-url "${TTS_URL}"
    --tts-model "${TTS_MODEL}"
    --world-state-url "${WORLD_STATE_URL}"
  )
  if [[ -n "${HERMES_BIN}" ]]; then
    ROUTER_ARGS+=(--hermes-binary "${HERMES_BIN}")
  fi
  reachy-cortex-router "${ROUTER_ARGS[@]}" >"${STATE_ROOT}/logs/reachy-router.log" 2>&1 &
  ROUTER_PID=$!
  PIDS+=("${ROUTER_PID}")

  for _ in $(seq 1 20); do
    if curl -fsS "http://127.0.0.1:${ROUTER_PORT}/health" >/dev/null 2>&1; then
      echo "[nix-sim] reachy-cortex-router (:${ROUTER_PORT}, tts_mode=${TTS_MODE}) is healthy!"
      break
    fi
    sleep 0.5
  done
fi

# 5. Start live ReachyDeviceAgent (--sim-hardware) when running headless without SimPlaygroundServer
if [[ "${START_SIM_DEVICE_AGENT}" == "1" ]]; then
  reachy-cortex-device \
    --sim-hardware \
    --seed-family-entities \
    --no-bluetooth-speaker \
    --daemon-url "http://127.0.0.1:${DAEMON_PORT}" \
    --realtime-ws-url "${ROUTER_WS_URL}" \
    --fallback-realtime-ws-url "${ROUTER_WS_URL}" \
    --perception-url "${PERCEPTION_BASE_URL}" \
    --fallback-perception-url "${PERCEPTION_BASE_URL}" \
    --embedding-url "${EMBEDDING_URL}" \
    --fallback-embedding-url "${EMBEDDING_URL}" \
    --motion-planner-url "${MOTION_PLANNER_URL}" \
    --hermes-home "${HERMES_HOME}" \
    --reflect-interval-sec 180 \
    --spontaneous-topic-interval-sec 0 \
    >"${STATE_ROOT}/logs/reachy-device.log" 2>&1 &
  DEVICE_PID=$!
  PIDS+=("${DEVICE_PID}")
fi

# 6. Start Interactive Family Playground Deck (:6081) + embedded SimVirtualHardware ReachyDeviceAgent
if [[ "${START_SIM_PLAYGROUND}" == "1" ]]; then
  PLAYGROUND_ARGS=(
    --host 0.0.0.0
    --port "${PLAYGROUND_PORT}"
    --daemon-url "http://127.0.0.1:${DAEMON_PORT}"
    --hermes-home "${HERMES_HOME}"
    --realtime-ws-url "${ROUTER_WS_URL}"
    --perception-url "${PERCEPTION_BASE_URL}"
    --router-http-url "${ROUTER_HTTP_URL}"
    --embedding-url "${EMBEDDING_URL}"
    --motion-planner-url "${MOTION_PLANNER_URL}"
    --https-novnc-port "${HTTPS_NOVNC_PORT:-8449}"
  )
  if [[ -n "${SECURE_PLAYGROUND_URL:-}" ]]; then
    PLAYGROUND_ARGS+=(--secure-playground-url "${SECURE_PLAYGROUND_URL}")
  fi
  if [[ -n "${NOVNC_PUBLIC_URL:-}" ]]; then
    PLAYGROUND_ARGS+=(--novnc-url "${NOVNC_PUBLIC_URL}")
  fi
  if [[ "${START_SIM_DEVICE_AGENT}" == "1" ]]; then
    PLAYGROUND_ARGS+=(--headless-no-agent)
  fi
  reachy-cortex-sim "${PLAYGROUND_ARGS[@]}" >"${STATE_ROOT}/logs/reachy-playground.log" 2>&1 &
  PLAYGROUND_PID=$!
  PIDS+=("${PLAYGROUND_PID}")
fi

echo "[nix-sim] Unified Nix Reachie MuJoCo Simulator Online:"
echo "  - Interactive Family Deck:   http://localhost:${PLAYGROUND_PORT}"
echo "  - Reachy Mini Web Dashboard: http://localhost:${DAEMON_PORT}"
echo "  - Live 3D MuJoCo Viewer:     http://localhost:${NOVNC_PORT}/vnc.html?autoconnect=true"
echo "  - Reachy Cortex Router:      ${ROUTER_HTTP_URL}/health (tts_mode=${TTS_MODE})"
echo "  - Active Hermes Home:        ${HERMES_HOME} (profiles: reachie, captain-starlight, professor-sprocket, coach-ziggy, eliezer)"

wait -n "${PIDS[@]}"
