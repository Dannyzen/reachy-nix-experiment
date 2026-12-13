#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""In-container persistent steady-state worker for Nix vs Stock OS A/B benchmarks."""

from __future__ import annotations

import io
import json
import math
import os
import shutil
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HOME", "/var/lib/reachy-sim/cache/huggingface")

import gi

gi.require_version("Gst", "1.0")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import reachy_mini  # noqa: E402
from gi.repository import Gst  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from reachy_cortex.affect_engine import AffectEngine  # noqa: E402
from reachy_cortex.emergent_chroma import EmergentChromaMemory  # noqa: E402
from reachy_cortex.hf_motion import (  # noqa: E402
    WAKEWORD_FRAME_SAMPLES,
    HeyReachieWakeWordDetector,
    SentenceGestureClassifier,
)
from reachy_cortex.person_memory import (  # noqa: E402
    OnboardYuNetSFaceExtractor,
    PersonEntityStore,
    compute_umeyama_affine_112,
    ensure_onboard_face_models,
)
from reachy_cortex.sim_playground import _INLINE_TAG_RE  # noqa: E402

Gst.init(None)

# 1. Pre-load MuJoCo Reachy Mini Stewart + dual-antenna + body-yaw physics model
_RM_ROOT = Path(reachy_mini.__file__).resolve().parent
_MJCF_CANDIDATES = sorted(_RM_ROOT.rglob("*.xml"))
if not _MJCF_CANDIDATES:
    raise RuntimeError(f"No MJCF XML found under {_RM_ROOT}")

MJ_MODEL: Any = None
for _cand in _MJCF_CANDIDATES:
    try:
        _m = mujoco.MjModel.from_xml_path(str(_cand))
        if _m.nq >= 6 and _m.nu >= 6:
            MJ_MODEL = _m
            break
    except Exception:
        continue
if MJ_MODEL is None:
    MJ_MODEL = mujoco.MjModel.from_xml_path(str(_MJCF_CANDIDATES[0]))
MJ_DATA = mujoco.MjData(MJ_MODEL)

# 2. Pre-load ONNX WakeWord & ONNX SentenceGestureClassifier
WW_DETECTOR = HeyReachieWakeWordDetector(intra_op_threads=2)
GESTURE_CLF = SentenceGestureClassifier(threshold=0.35, intra_op_threads=2)
if GESTURE_CLF._backend != "onnx":
    raise RuntimeError(f"Expected ONNX gesture backend, got {GESTURE_CLF._backend}")

_ww_samples: list[int] = []
for _idx in range(25 * WAKEWORD_FRAME_SAMPLES):
    _t = _idx / 16000.0
    _env = 0.55 if 0.25 <= _t <= 1.55 else 0.02
    _val = _env * (
        0.50 * math.sin(2.0 * math.pi * 210.0 * _t)
        + 0.30 * math.sin(2.0 * math.pi * 630.0 * _t)
        + 0.20 * math.sin(2.0 * math.pi * 1450.0 * _t)
    )
    _ww_samples.append(max(-32767, min(32767, int(_val * 26000))))
WW_PCM_BYTES = struct.pack(f"<{len(_ww_samples)}h", *_ww_samples)

LABELED_UTTERANCES: list[tuple[str, Any, set[str | None]]] = [
    (
        "Thank you so much for helping me build this robot!",
        "heard",
        {"grateful1", "welcoming1", "helpful1", "loving1", "cheerful1"},
    ),
    (
        "Hahaha that joke was absolutely hilarious, you crack me up!",
        "heard",
        {"laughing1", "laughing2", "cheerful1", "enthusiastic1"},
    ),
    (
        "Whoa, look at the rings of Saturn through the telescope, incredible!",
        "heard",
        {"amazed1", "surprised1", "curious1", "enthusiastic1"},
    ),
    (
        "We nailed it, the simulation worked on the very first try, hooray!",
        "said",
        {"success1", "success2", "proud1", "enthusiastic1", "cheerful1"},
    ),
    (
        "I am feeling really sad and lonely tonight.",
        "heard",
        {
            "downcast1",
            "sad1",
            "lonely1",
            "calming1",
            "loving1",
            "understanding1",
            "understanding2",
        },
    ),
    (
        "Hmm, let me think carefully about how that gear ratio works.",
        "said",
        {"thoughtful1", "thoughtful2", "curious1", "inquiring1", "uncertain1"},
    ),
    (
        "Wait, what is that strange blinking light over there?",
        "said",
        {"curious1", "inquiring1", "surprised1", "attentive1", "confused1"},
    ),
    (
        "Oh no, watch out, that tower is about to fall!",
        "heard",
        {"fear1", "scared1", "surprised1", "amazed1"},
    ),
    (
        "Yes, I completely understand what you mean.",
        "said",
        {"yes1", "understanding1", "understanding2", "attentive1", "helpful1"},
    ),
    (
        "No, I do not think that wire belongs on the positive rail.",
        "said",
        {"no1", "uncertain1", "disgusted1", "thoughtful1"},
    ),
    (
        "Welcome home! It is wonderful to see you again!",
        "said",
        {"welcoming1", "welcoming2", "cheerful1", "enthusiastic1", "loving1"},
    ),
    (
        "Ugh, I am exhausted and ready to go to sleep.",
        "said",
        {"tired1", "sleep1", "boredom1", "resigned1", "downcast1"},
    ),
    (
        "Why does this keep jamming every single time?!",
        "heard",
        {"irritated1", "impatient1", "rage1", "confused1", "resigned1"},
    ),
    (
        "Phew, everything is safe and calm again.",
        "said",
        {"relief1", "calming1", "serenity1", "grateful1"},
    ),
    (
        "I am not quite sure which path we should pick yet.",
        "said",
        {"uncertain1", "confused1", "thoughtful1", "thoughtful2"},
    ),
    (
        "The ambient room temperature is twenty one degrees Celsius.",
        "said",
        {None, "attentive1", "understanding1", "thoughtful1"},
    ),
]

# 3. Pre-load Onboard YuNet + SFace ONNX models & build distinct face probes
ensure_onboard_face_models("/home/pollen/.cache/reachy-cortex/vision")
FACE_EXTRACTOR = OnboardYuNetSFaceExtractor(
    cache_dir="/home/pollen/.cache/reachy-cortex/vision",
    intra_op_threads=2,
)


def _make_face_probe_jpeg(
    seed_idx: int,
    variant_jitter: float = 0.0,
) -> tuple[bytes, tuple[tuple[float, float], ...]]:
    rng = np.random.default_rng(1000 + seed_idx)
    img = Image.new("RGB", (320, 192), (32, 38, 52))
    draw = ImageDraw.Draw(img)
    cx = 160.0 + variant_jitter * 2.0
    cy = 96.0 - variant_jitter * 1.5
    rx = 46 + (seed_idx % 4) * 4
    ry = 58 + (seed_idx % 3) * 4
    skin = (
        165 + (seed_idx * 19) % 75,
        130 + (seed_idx * 29) % 70,
        110 + (seed_idx * 37) % 70,
    )
    draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=skin)
    eye_dx = 17 + (seed_idx % 3) * 2
    eye_y = cy - 14 + (seed_idx % 2) * 2
    eye_col = (
        20 + (seed_idx * 43) % 120,
        35 + (seed_idx * 17) % 120,
        50 + (seed_idx * 31) % 150,
    )
    for sign in (-1, 1):
        ex = cx + sign * eye_dx
        draw.ellipse((ex - 7, eye_y - 4, ex + 7, eye_y + 4), fill=(245, 245, 245))
        draw.ellipse((ex - 3, eye_y - 3, ex + 3, eye_y + 3), fill=eye_col)
    nose_y = cy + 6 + (seed_idx % 3)
    nose_fill = (skin[0] - 22, skin[1] - 18, skin[2] - 15)
    draw.polygon([(cx, eye_y + 6), (cx - 6, nose_y), (cx + 6, nose_y)], fill=nose_fill)
    mouth_y = cy + 25 + (seed_idx % 4)
    mouth_w = 16 + (seed_idx % 4) * 3
    draw.arc(
        (cx - mouth_w, mouth_y - 6, cx + mouth_w, mouth_y + 6),
        start=10,
        end=170,
        fill=(150, 55, 65),
        width=3,
    )
    for _ in range(18):
        px = int(cx - rx + rng.integers(6, 2 * rx - 6))
        py = int(cy - ry + rng.integers(4, 2 * ry - 4))
        col = (
            int(rng.integers(20, 235)),
            int(rng.integers(20, 235)),
            int(rng.integers(20, 235)),
        )
        draw.rectangle((px, py, px + 4, py + 4), fill=col)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    lm5 = (
        (cx - eye_dx, eye_y),
        (cx + eye_dx, eye_y),
        (cx, nose_y),
        (cx - mouth_w * 0.7, mouth_y),
        (cx + mouth_w * 0.7, mouth_y),
    )
    return buf.getvalue(), lm5


ENROLLED_PROBES = [_make_face_probe_jpeg(i, 0.0) for i in range(4)]
QUERY_GENUINE_PROBES = [_make_face_probe_jpeg(i, 0.35) for i in range(4)]
QUERY_IMPOSTOR_PROBES = [_make_face_probe_jpeg(100 + i, 0.0) for i in range(4)]

_gst_n = 16000 * 3
_gst_in = [
    int(
        0.45 * 32767 * math.sin(2.0 * math.pi * 440.0 * (i / 16000.0))
        + 0.35 * 32767 * math.sin(2.0 * math.pi * 880.0 * (i / 16000.0))
    )
    for i in range(_gst_n)
]
GST_PCM16_16K = struct.pack(f"<{_gst_n}h", *_gst_in)


def _deterministic_768_embed(texts: list[str]) -> list[list[float]]:
    topics = (
        "saturn",
        "pancake",
        "bicycle",
        "dinosaurs",
        "piano",
        "volcano",
        "submarine",
        "chess",
    )
    vecs: list[list[float]] = []
    for txt in texts:
        low = txt.lower()
        v = [0.0] * 768
        for tidx, kw in enumerate(topics):
            if kw in low:
                for d in range(tidx * 64, (tidx + 1) * 64):
                    v[d] = 1.0
        for i in range(max(0, len(low) - 2)):
            h = ((ord(low[i]) * 131 + ord(low[i + 1]) * 17 + ord(low[i + 2])) % 256) + 512
            v[h] += 0.15
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        vecs.append([x / norm for x in v])
    return vecs


def run_t03_mujoco() -> dict[str, Any]:
    t0 = time.perf_counter()
    mujoco.mj_resetData(MJ_MODEL, MJ_DATA)
    nu = MJ_MODEL.nu
    targets = [0.18 * math.sin(0.4 * k + 0.5) for k in range(nu)]
    for step in range(500):
        phase = min(1.0, step / 150.0)
        for j in range(nu):
            MJ_DATA.ctrl[j] = targets[j] * phase
        mujoco.mj_step(MJ_MODEL, MJ_DATA)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    qpos_finite = bool(np.all(np.isfinite(MJ_DATA.qpos)))
    n_cmp = min(nu, MJ_MODEL.nq)
    err = float(np.mean(np.abs(MJ_DATA.qpos[:n_cmp] - np.array(targets[:n_cmp]))))
    fidelity_pct = max(0.0, min(100.0, 100.0 * (1.0 - min(1.0, err / 1.5)))) if qpos_finite else 0.0
    return {"runtime_ms": elapsed_ms, "accuracy": round(fidelity_pct, 4)}


def run_t06_wakeword() -> dict[str, Any]:
    t0 = time.perf_counter()
    WW_DETECTOR.reset()
    scores: list[float] = []
    frame_bytes = WAKEWORD_FRAME_SAMPLES * 2
    for off in range(0, len(WW_PCM_BYTES), frame_bytes):
        dec = WW_DETECTOR.process_frame(WW_PCM_BYTES[off : off + frame_bytes])
        scores.append(dec.score)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    valid = all(0.0 <= s <= 1.0 and math.isfinite(s) for s in scores) and len(scores) == 25
    no_false_trigger = max(scores) < 0.70
    acc = 100.0 if (valid and no_false_trigger) else 0.0
    return {"runtime_ms": elapsed_ms, "accuracy": acc, "max_score": round(max(scores), 6)}


def run_t07_gestures() -> dict[str, Any]:
    t0 = time.perf_counter()
    correct = 0
    for text, role, accepted in LABELED_UTTERANCES:
        pred = GESTURE_CLF.classify_with_score(text, role=role)
        if pred.gesture in accepted:
            correct += 1
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    acc = (correct / len(LABELED_UTTERANCES)) * 100.0
    return {"runtime_ms": elapsed_ms, "accuracy": round(acc, 4)}


def run_t08_yunet_sface() -> dict[str, Any]:
    tmp_dir = Path(tempfile.mkdtemp(prefix="ab_person_"))
    try:
        store = PersonEntityStore(hermes_home=tmp_dir)
        t0 = time.perf_counter()

        def _full_yunet_plus_sface(
            jpg: bytes,
            fallback_lm5: tuple[tuple[float, float], ...],
        ) -> list[float]:
            frame = FACE_EXTRACTOR._frame_decoder(jpg)
            bgr = frame.to_yunet_bgr_nchw(FACE_EXTRACTOR._det_width, FACE_EXTRACTOR._det_height)
            raw_list = FACE_EXTRACTOR._yunet_sess.run(None, {"input": bgr})
            _ = raw_list[0].shape
            inv_aff = compute_umeyama_affine_112(fallback_lm5)
            rgb112 = frame.warp_rgb_112_nchw(inv_aff)
            vec = FACE_EXTRACTOR._sface_sess.run(None, {"data": rgb112})[0][0]
            arr = np.asarray(vec, dtype=np.float64)
            arr = arr / (np.linalg.norm(arr) or 1.0)
            return arr.tolist()

        enrolled_vecs: list[tuple[str, list[float]]] = []
        for idx, (jpg, lm5) in enumerate(ENROLLED_PROBES):
            v = _full_yunet_plus_sface(jpg, lm5)
            store.upsert_person(display_name=f"Person{idx}", role="family", sface_128d=[v])
            enrolled_vecs.append((f"person{idx}", v))

        correct = 0
        total = 0
        for idx, (jpg, lm5) in enumerate(QUERY_GENUINE_PROBES):
            qv = _full_yunet_plus_sface(jpg, lm5)
            best_id, best_sim = max(
                (
                    (pid, sum(a * b for a, b in zip(qv, ev, strict=True)))
                    for pid, ev in enrolled_vecs
                ),
                key=lambda item: item[1],
            )
            if best_id == f"person{idx}" and best_sim >= 0.75:
                correct += 1
            total += 1

        for jpg, lm5 in QUERY_IMPOSTOR_PROBES:
            qv = _full_yunet_plus_sface(jpg, lm5)
            best_sim = max(
                sum(a * b for a, b in zip(qv, ev, strict=True)) for _, ev in enrolled_vecs
            )
            if best_sim < 0.96:
                correct += 1
            total += 1

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {"runtime_ms": elapsed_ms, "accuracy": round((correct / total) * 100.0, 4)}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_t09_gstreamer() -> dict[str, Any]:
    t0 = time.perf_counter()
    pipeline_spec = (
        "appsrc name=src format=time "
        "caps=audio/x-raw,format=S16LE,channels=1,rate=16000,layout=interleaved "
        "! audioconvert ! audioresample "
        "! capsfilter caps=audio/x-raw,format=S16LE,channels=1,rate=24000,layout=interleaved "
        "! appsink name=sink emit-signals=false sync=false"
    )
    pipeline = Gst.parse_launch(pipeline_spec)
    src = pipeline.get_by_name("src")
    sink = pipeline.get_by_name("sink")
    pipeline.set_state(Gst.State.PLAYING)

    buf = Gst.Buffer.new_allocate(None, len(GST_PCM16_16K), None)
    buf.fill(0, GST_PCM16_16K)
    src.emit("push-buffer", buf)
    src.emit("end-of-stream")

    out_chunks: list[bytes] = []
    while True:
        sample = sink.emit("try-pull-sample", 2_000_000_000)
        if sample is None:
            break
        obuf = sample.get_buffer()
        ok, mapinfo = obuf.map(Gst.MapFlags.READ)
        if ok:
            out_chunks.append(bytes(mapinfo.data))
            obuf.unmap(mapinfo)
    pipeline.set_state(Gst.State.NULL)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    raw_out = b"".join(out_chunks)
    n_out = len(raw_out) // 2
    arr = np.frombuffer(raw_out[: n_out * 2], dtype=np.int16).astype(np.float64) / 32767.0
    seg = arr[12000:60000]
    t_axis = np.arange(len(seg), dtype=np.float64) / 24000.0
    basis = np.column_stack(
        [
            np.sin(2.0 * math.pi * 440.0 * t_axis),
            np.cos(2.0 * math.pi * 440.0 * t_axis),
            np.sin(2.0 * math.pi * 880.0 * t_axis),
            np.cos(2.0 * math.pi * 880.0 * t_axis),
        ]
    )
    coeffs, _, _, _ = np.linalg.lstsq(basis, seg, rcond=None)
    fitted = basis @ coeffs
    noise = seg - fitted
    snr_db = 10.0 * math.log10(
        (float(np.sum(fitted**2)) + 1e-12) / (float(np.sum(noise**2)) + 1e-12)
    )
    return {"runtime_ms": elapsed_ms, "accuracy": round(snr_db, 3)}


def run_t10_chromadb() -> dict[str, Any]:
    tmp_dir = Path(tempfile.mkdtemp(prefix="ab_chroma_"))
    try:
        topics = [
            ("saturn", "Saturn has icy rings made of billions of rock and water-ice particles."),
            ("pancake", "Blueberry pancakes puff up when baking powder releases carbon dioxide."),
            ("bicycle", "Gyroscopic precession and trail help keep a moving bicycle upright."),
            ("dinosaurs", "Theropod dinosaurs evolved hollow bones and feathers before flight."),
            ("piano", "A grand piano hammer strikes three tuned steel strings for rich harmonics."),
            ("volcano", "Shield volcanoes erupt low-viscosity basaltic lava over gentle slopes."),
            ("submarine", "Ballast tanks flood with seawater so a submarine dives smoothly."),
            ("chess", "Controlling the four central squares gives knights maximum mobility."),
        ]
        t0 = time.perf_counter()
        mem = EmergentChromaMemory(persist_dir=tmp_dir, embedding_fn=_deterministic_768_embed)
        try:
            for round_i in range(5):
                for kw, fact in topics:
                    mem.record_conversation_turn(
                        f"Tell me fact {round_i} about {kw}?",
                        f"{fact} (episode {round_i})",
                        speaker="Maya",
                    )
            hits = 0
            queries = 0
            for kw, _ in topics:
                for qprefix in ("What did we learn about", "Remind me of our talk on"):
                    bundle = mem.recall_for_turn(f"{qprefix} {kw}?", semantic_k=3, random_k=1)
                    queries += 1
                    if any(kw in r.text.lower() for r in bundle.associative):
                        hits += 1
        finally:
            mem.close()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {"runtime_ms": elapsed_ms, "accuracy": round((hits / queries) * 100.0, 4)}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_t12_affect_and_tag_stream() -> dict[str, Any]:
    fake_now = [1000.0]
    eng = AffectEngine(clock_sec=lambda: fake_now[0])
    chunks = [
        "[curious_tilt] Oh! Have you ever wondered why fireflies blink in sync?",
        "[happy_wiggle] Haha, that makes my antennas wiggle so fast!",
        "[think_glance] Let me check my memory sparks for a second...",
        "[nod] Yes, four plus four is definitely eight!",
        "[lean_in] Tell me more about your science project!",
    ]
    expected_tags = ["curious_tilt", "happy_wiggle", "think_glance", "nod", "lean_in"] * 100
    t0 = time.perf_counter()
    extracted: list[str] = []
    leaked = 0
    for idx in range(500):
        fake_now[0] += 1.5
        c = chunks[idx % 5]
        if idx % 4 == 0:
            eng.on_familiar_face("Maya")
        elif idx % 4 == 1:
            eng.on_speech_heard(c)
        elif idx % 4 == 2:
            eng.on_memory_spark(confusion_level=0.4)
        else:
            eng.on_tool_success("play_emotion")
        _ = eng.prompt_context()
        _ = eng.idle_micro_pose(phase_rad=idx * 0.1)
        tags = _INLINE_TAG_RE.findall(c)
        extracted.extend(tags)
        cleaned = _INLINE_TAG_RE.sub("", c).strip()
        if "[" in cleaned or "]" in cleaned:
            leaked += 1
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    exact_match = extracted == expected_tags and leaked == 0
    return {"runtime_ms": elapsed_ms, "accuracy": 100.0 if exact_match else 0.0}


DISPATCH = {
    "T03": run_t03_mujoco,
    "T06": run_t06_wakeword,
    "T07": run_t07_gestures,
    "T08": run_t08_yunet_sface,
    "T09": run_t09_gstreamer,
    "T10": run_t10_chromadb,
    "T12": run_t12_affect_and_tag_stream,
}


def main() -> int:
    print(json.dumps({"status": "ready"}), flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        cmd = req.get("cmd")
        if cmd == "quit":
            break
        res = DISPATCH[cmd]()
        print(json.dumps({"status": "ok", "result": res}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
