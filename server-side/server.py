import asyncio
import json
import logging
import os
import time
import numpy as np
import cv2
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse, HTMLResponse
import uvicorn
import mediapipe as mp

from tensorflow.lite.python.interpreter import Interpreter

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("server")

MODEL_PATH = "./isl_mlp_model.tflite"
LABELS_PATH = "./labels.json"
SCALER_MEAN_PATH = "./scaler_mean.npy"
SCALER_SCALE_PATH = "./scaler_scale.npy"

# ---------------------------------------------------------------------------
# Label mapping
# ---------------------------------------------------------------------------
# IMPORTANT: do NOT hardcode an alphabetical A..Z,SPACE list. labels.json
# (and classes.npy) show the real training order has SPACE at index 19,
# between R and T -- i.e. everything T..Z was previously shifted by one
# class. Always load the mapping from labels.json so it can never drift
# out of sync with how the model was actually trained.
with open(LABELS_PATH, "r") as f:
    _labels_raw = json.load(f)
LABELS = [_labels_raw[str(i)] for i in range(len(_labels_raw))]
log.info(f"Loaded {len(LABELS)} labels from {LABELS_PATH}: {LABELS}")

STATIC_IMAGE_MODE = False
# Why False matters here: static_image_mode=True tells MediaPipe to treat
# every incoming frame as an unrelated still photo and re-run full palm
# detection from scratch each time -- no use of the previous frame at
# all. False enables MediaPipe's built-in tracking: it detects once, then
# tracks the hand frame-to-frame with a much cheaper landmark model,
# only re-running full detection if tracking confidence drops (hand
# moves out of frame, occlusion, etc). For a live camera feed -- which
# is what this server actually receives, frame after frame from the same
# physical hand -- tracking mode is both faster AND more temporally
# stable. Static mode was very likely a meaningful contributor to both
# the lag and the per-frame jitter you were seeing, independent of any
# other issue.
MODEL_COMPLEXITY = 0

STABLE_FRAMES_REQUIRED = 6
# This is a time delay, not a frame count, in disguise -- 10 frames at
# your measured 5-15 FPS full-pipeline throughput is 0.7-2.0 seconds of
# pure waiting before ANY letter commits, on top of whatever capture/
# network/processing lag already exists. That reads as "laggy" even if
# every individual frame were processed instantly. 6 is a reasonable
# floor: still enough consecutive agreeing frames to reject one-off
# misreads, but roughly 40% less waiting time than before. If you start
# seeing flicker (a letter commits, then immediately changes to a
# different wrong letter), raise this back up -- that means 6 frames of
# agreement isn't a strong enough filter for your setup's noise level.
# If it still feels slow, this number times your real per-frame latency
# is the actual quantity to budget against -- get the real FPS from the
# breakdown log before pushing this lower, since lowering it further
# without knowing your real FPS just trades stability for guesswork.
CONFIDENCE_THRESHOLD = 0.75

STARTUP_WARMUP_SECONDS = 3.0
# Predictions are fully ignored for this many seconds after a client
# connects. This exists specifically to fix the "first wrong letter
# locks the buffer" bug: MediaPipe's tracker, camera auto-exposure, and
# your own hand are all still settling into a stable state in the first
# moment of a session, and whatever gets predicted during that window
# can win the commit race before the prediction has actually stabilized.
# Ignoring predictions outright during warmup means the assembler never
# even sees those first noisy frames, so it can't lock onto a wrong
# answer before the system (and you) are actually ready.

HAND_APPEARANCE_GRACE_SECONDS = 3.0
# Every time a hand transitions from "not visible" to "visible" (after
# any gap -- including between individual letters), predictions are
# ignored for this many seconds before counting toward a commit. Same
# root cause as the startup warmup, but triggered per-sign instead of
# once: the moment your hand enters frame and starts forming a new
# letter, the first frames of that transition are inherently noisy
# (hand still moving into position), and without this grace period
# those transitional frames can win the commit race the same way the
# very first session frames could.
MISS_TOLERANCE = 3
SPACE_LABEL = "SPACE"
WINDOW_NAME = "ISL Server — Hand Detection"
SHOW_WINDOW = os.environ.get("SHOW_WINDOW", "1") == "1"
# Defaults to True (matches the original local-laptop behavior) but can
# be disabled by setting SHOW_WINDOW=0 in the environment -- which is
# REQUIRED for any headless host (Railway, Render, any other container
# platform). cv2.imshow()/namedWindow() call into an actual display
# server; there is no display attached to a cloud container, so calling
# them there crashes the process immediately on startup. One file, two
# environments: laptop keeps the debug window by default, cloud sets
# SHOW_WINDOW=0 and gets identical processing logic with no window.
LOG_STATS_EVERY = 30  # frames between perf log lines


class HandLandmarkExtractor:
    def __init__(self):
        self._mp_hands = mp.solutions.hands
        self._mp_draw = mp.solutions.drawing_utils
        self._hands = self._mp_hands.Hands(
            static_image_mode=STATIC_IMAGE_MODE,
            max_num_hands=2,
            model_complexity=MODEL_COMPLEXITY,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )

    @staticmethod
    def _normalize_hand(hand: np.ndarray) -> np.ndarray:
        """
        Mirrors train.py's normalize_hand() EXACTLY: makes all 21
        landmarks relative to the wrist (landmark 0), per hand.

        This step was missing here before, and it's the main reason
        accuracy looked broken. The scaler/model were fit on
        wrist-relative coordinates (scaler_mean.npy shows landmark 0's
        mean is exactly [0,0,0] in both the left- and right-hand
        blocks, and every other landmark's mean is a small value like
        -0.05..0.1 -- the signature of "relative to wrist", not "raw
        0-1 frame-normalized position"). Feeding raw MediaPipe
        coordinates (x,y in [0,1] relative to the FRAME, not the
        wrist) straight into that scaler put every input wildly
        out-of-distribution, which is exactly the kind of thing that
        turns "decent accuracy" into "looks random."
        """
        if not np.any(hand):
            return hand
        pts = hand.reshape(21, 3)
        wrist = pts[0].copy()
        pts = pts - wrist
        return pts.flatten()

    def extract(self, frame_rgb):
        # Note: this server intentionally drops frames under load (see the
        # latest-frame-only handoff in stream() below), so MediaPipe's
        # tracker here doesn't always see contiguous frames. That's an
        # acceptable tradeoff -- tracking across a gap still costs far
        # less than full re-detection every single frame would -- and
        # MediaPipe automatically falls back to full detection on its own
        # if tracking confidence drops too low, so a dropped frame can
        # cause one slightly-more-expensive frame right after, not a
        # broken state.
        results = self._hands.process(frame_rgb)
        vector = np.zeros(126, dtype=np.float32)
        if not results.multi_hand_landmarks:
            return None, results

        # results.multi_handedness is parallel to results.multi_hand_landmarks
        # -- each entry says whether THAT detected hand is "Left" or
        # "Right". The training dataset stores hands in fixed left/right
        # slots (X = concatenate([left, right])), not "first hand
        # detected, second hand detected" -- MediaPipe does not guarantee
        # detection order matches anatomical handedness or stays stable
        # frame-to-frame. Without this, a single right-handed signer would
        # land in the "left" slot (offset 0) every time -- the opposite of
        # what the model saw in training for one-handed letters -- while
        # the "right" slot silently stayed zero the whole time.
        handedness_list = results.multi_handedness

        for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            if hand_idx >= 2:
                break

            hand_label = "Left"
            if handedness_list and hand_idx < len(handedness_list):
                hand_label = handedness_list[hand_idx].classification[0].label
            offset = 0 if hand_label == "Left" else 63

            raw = np.zeros(63, dtype=np.float32)
            for lm_idx, lm in enumerate(hand_landmarks.landmark):
                raw[lm_idx * 3 : lm_idx * 3 + 3] = [lm.x, lm.y, lm.z]

            vector[offset : offset + 63] = self._normalize_hand(raw)

        return vector, results


class SignClassifier:
    """
    Loads the tflite model AND the StandardScaler params it was trained
    with. The model expects (raw_landmarks - mean) / scale as input --
    feeding it raw landmarks (as the previous version did) is why
    accuracy looked broken: every input was wildly out-of-distribution
    for the model.
    """

    def __init__(
        self,
        model_path: str = MODEL_PATH,
        mean_path: str = SCALER_MEAN_PATH,
        scale_path: str = SCALER_SCALE_PATH,
    ):
        self._interp = Interpreter(model_path=model_path)
        self._interp.allocate_tensors()
        self._in = self._interp.get_input_details()
        self._out = self._interp.get_output_details()

        self._mean = np.load(mean_path).astype(np.float32)
        self._scale = np.load(scale_path).astype(np.float32)
        # Guard against any zero-variance feature blowing up to inf/nan.
        self._scale = np.where(self._scale == 0, 1.0, self._scale)

        if self._mean.shape != (126,) or self._scale.shape != (126,):
            raise ValueError(
                f"Scaler shape mismatch: mean={self._mean.shape}, "
                f"scale={self._scale.shape}, expected (126,) each"
            )

        log.info(f"Model loaded: {model_path}")
        log.info(f"Scaler loaded: mean{self._mean.shape}, scale{self._scale.shape}")

    def predict(self, vector: np.ndarray):
        scaled = (vector.astype(np.float32) - self._mean) / self._scale
        data = scaled.reshape(self._in[0]["shape"]).astype(np.float32)
        self._interp.set_tensor(self._in[0]["index"], data)
        self._interp.invoke()
        output = self._interp.get_tensor(self._out[0]["index"])[0]
        idx = int(np.argmax(output))
        confidence = float(output[idx])
        label = LABELS[idx] if idx < len(LABELS) else "UNKNOWN"
        return label, confidence


class PredictionGate:
    """
    Decides whether a given frame's prediction is allowed to reach the
    TextAssembler at all, enforcing two grace periods:

      1. Startup warmup: the first STARTUP_WARMUP_SECONDS after a client
         connects, every prediction is suppressed outright.
      2. Hand-appearance grace: every time a hand goes from not-visible
         to visible, the next HAND_APPEARANCE_GRACE_SECONDS of
         predictions are suppressed, regardless of how many hands are
         visible or what's being predicted.

    Suppressed frames are reported to the caller as "no hand / no
    prediction" equivalents so TextAssembler treats them exactly like
    any other low-confidence/no-hand frame -- it doesn't need to know
    grace periods exist at all, keeping that class unchanged and simple.
    """

    def __init__(self):
        self._session_start = time.monotonic()
        self._hand_was_visible = False
        self._hand_appeared_at = None

    def allow(self, has_hand: bool) -> bool:
        now = time.monotonic()

        if now - self._session_start < STARTUP_WARMUP_SECONDS:
            return False

        if has_hand and not self._hand_was_visible:
            # Hand just appeared after being absent -- start (or
            # restart) the per-appearance grace timer.
            self._hand_appeared_at = now
        self._hand_was_visible = has_hand

        if not has_hand:
            return False

        if self._hand_appeared_at is not None and now - self._hand_appeared_at < HAND_APPEARANCE_GRACE_SECONDS:
            return False

        return True

    def seconds_remaining(self) -> float:
        """For display/logging: how much grace time is left right now, 0 if none."""
        now = time.monotonic()
        warmup_left = STARTUP_WARMUP_SECONDS - (now - self._session_start)
        if warmup_left > 0:
            return warmup_left
        if self._hand_appeared_at is not None:
            appearance_left = HAND_APPEARANCE_GRACE_SECONDS - (now - self._hand_appeared_at)
            if appearance_left > 0:
                return appearance_left
        return 0.0


class TextAssembler:
    def __init__(self):
        self.buffer = ""
        self._current = None
        self._count = 0
        self._miss_count = 0
        self._last_committed = None

    def update(self, label, confidence):
        if label is None or confidence < CONFIDENCE_THRESHOLD:
            self._miss_count += 1
            if self._miss_count > MISS_TOLERANCE:
                self._current = None
                self._count = 0
                self._last_committed = None
            return {"event": "none"}

        self._miss_count = 0

        if label == self._current:
            self._count += 1
        else:
            self._current = label
            self._count = 1
            self._last_committed = None

        if self._count < STABLE_FRAMES_REQUIRED:
            return {"event": "none"}

        if label == self._last_committed:
            return {"event": "none"}

        self._last_committed = label

        if label == SPACE_LABEL:
            word = self.buffer
            self.buffer = ""
            return {"event": "word_complete", "word": word}

        self.buffer += label
        return {"event": "letter_committed", "letter": label, "buffer": self.buffer}


_extractor: HandLandmarkExtractor = None
_classifier: SignClassifier = None
_mp_draw = mp.solutions.drawing_utils
_mp_hands = mp.solutions.hands

# Holds the most recent annotated (landmarks + label + buffer overlay)
# frame as JPEG bytes, written by the processor loop in stream() and
# read by the MJPEG endpoint below. This is what replaces cv2.imshow()
# for anyone NOT physically at the machine server.py is running on --
# which is everyone, once this is deployed to Railway. A plain dict with
# a single key works fine here: there's only ever one active client
# stream at a time in this app's design, and "latest wins, no queue" is
# the same philosophy already used for incoming frames.
_latest_annotated_jpeg = {"bytes": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _extractor, _classifier
    try:
        _extractor = HandLandmarkExtractor()
        _classifier = SignClassifier()
        log.info("Server ready — waiting for client")
    except Exception as exc:
        log.error(f"Startup error: {exc}")
    yield


app = FastAPI(title="ISL Server", lifespan=lifespan)


def _process_frame(raw: bytes, extractor: HandLandmarkExtractor, classifier: SignClassifier):
    """
    Decode + landmark extraction + classification.

    Runs inside asyncio.to_thread so it never blocks the event loop that
    drains the socket -- combined with the latest-frame-only handoff in
    stream() below, this is what bounds end-to-end latency regardless of
    how slow a single frame is to process: the socket keeps draining at
    full client FPS, this function only ever sees the most recent frame,
    and any number of frames that arrived while it was busy are simply
    overwritten and dropped instead of queueing up.
    """
    timings = {}

    t = time.monotonic()
    arr = np.frombuffer(raw, np.uint8)
    # IMREAD_GRAYSCALE because the client now sends grayscale JPEGs.
    # cv2.imdecode handles this regardless of whether the source JPEG was
    # written from a 1-channel or 3-channel array.
    frame_gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    timings["decode"] = time.monotonic() - t
    if frame_gray is None:
        return None

    t = time.monotonic()
    # MediaPipe's Hands.process() expects a 3-channel RGB image even when
    # the source is grayscale -- this is a cheap stack, not a real color
    # conversion, so it doesn't reintroduce the cost grayscale capture
    # was meant to avoid.
    frame_rgb = cv2.cvtColor(frame_gray, cv2.COLOR_GRAY2RGB)
    landmarks, results = extractor.extract(frame_rgb)
    timings["mediapipe"] = time.monotonic() - t

    label, confidence = None, 0.0
    t = time.monotonic()
    if landmarks is not None:
        label, confidence = classifier.predict(landmarks)
    timings["tflite"] = time.monotonic() - t

    return {
        "frame_gray": frame_gray,
        "results": results,
        "label": label,
        "confidence": confidence,
        "has_hand": landmarks is not None,
        "timings": timings,
    }


@app.websocket("/stream")
async def stream(ws: WebSocket):
    await ws.accept()
    log.info("Client connected")

    if _extractor is None or _classifier is None:
        log.error("Model not ready — closing connection")
        await ws.close(code=1011)
        return

    assembler = TextAssembler()
    gate = PredictionGate()
    if SHOW_WINDOW:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    # Latest-frame-only handoff between the socket reader and the
    # processor. If the processor falls behind, older frames are
    # overwritten and dropped instead of queueing.
    latest = {"raw": None, "seq": 0}
    disconnected = asyncio.Event()

    async def receiver():
        try:
            while True:
                raw = await ws.receive_bytes()
                latest["raw"] = raw
                latest["seq"] += 1
        except WebSocketDisconnect:
            log.info("Client disconnected")
        except Exception as exc:
            log.error(f"Receiver error: {exc}")
        finally:
            disconnected.set()

    async def processor():
        last_seq = 0
        last_hand_state = False  # tracks transitions for the hand_status event below
        stage_totals = {"decode": 0.0, "mediapipe": 0.0, "tflite": 0.0, "display": 0.0, "gap": 0.0}
        n = 0
        last_arrival = time.monotonic()
        try:
            while not disconnected.is_set():
                if latest["seq"] == last_seq or latest["raw"] is None:
                    await asyncio.sleep(0.005)
                    continue

                now = time.monotonic()
                stage_totals["gap"] += now - last_arrival
                last_arrival = now

                last_seq = latest["seq"]
                raw = latest["raw"]

                out = await asyncio.to_thread(_process_frame, raw, _extractor, _classifier)
                if out is None:
                    continue
                for k in ("decode", "mediapipe", "tflite"):
                    stage_totals[k] += out["timings"][k]

                gated_label, gated_confidence = out["label"], out["confidence"]
                allowed = gate.allow(out["has_hand"])
                remaining = gate.seconds_remaining()
                if not allowed:
                    # Suppressed by warmup or hand-appearance grace --
                    # feed the assembler a "no prediction" frame so it
                    # behaves exactly like any ordinary no-hand/low-
                    # confidence frame and never sees the real (possibly
                    # noisy) label/confidence for this frame at all.
                    gated_label, gated_confidence = None, 0.0

                result = assembler.update(gated_label, gated_confidence)

                # Tell the client whenever hand-presence actually
                # CHANGES (not every frame -- that would be one
                # websocket message per processed frame for no benefit,
                # since the client only needs to react on transitions
                # to drive something like an LED). This is intentionally
                # independent of the grace-period gating above: an LED
                # indicating "a hand is in frame" should reflect physical
                # reality immediately, even during the 3s settling
                # window where PREDICTIONS are being suppressed -- those
                # are two different concerns and shouldn't be coupled.
                if out["has_hand"] != last_hand_state:
                    last_hand_state = out["has_hand"]
                    await ws.send_text(json.dumps({
                        "event": "hand_status",
                        "has_hand": out["has_hand"],
                    }))

                if remaining > 0:
                    # Tell the client there's an active grace period and
                    # how long is left, so the OLED can render a visible
                    # countdown instead of just sitting blank/ambiguous
                    # during this window.
                    await ws.send_text(json.dumps({
                        "event": "warmup",
                        "seconds_remaining": round(remaining, 1),
                        "has_hand": out["has_hand"],
                    }))

                t_disp = time.monotonic()
                # Build the annotated frame unconditionally -- this is
                # just drawing (cvtColor/putText/rectangle), it's cheap,
                # and it's now needed regardless of SHOW_WINDOW because
                # the MJPEG endpoint below needs a frame to serve even
                # when there's no local display to imshow() into (i.e.
                # always, on Railway).
                display = cv2.cvtColor(out["frame_gray"], cv2.COLOR_GRAY2BGR)
                if out["has_hand"]:
                    for hand_lm in out["results"].multi_hand_landmarks:
                        _mp_draw.draw_landmarks(display, hand_lm, _mp_hands.HAND_CONNECTIONS)
                    bar_w = int(out["confidence"] * 150)
                    cv2.rectangle(display, (10, 8), (10 + bar_w, 22), (0, 200, 100), -1)
                    cv2.putText(display, f"{out['label']}  {out['confidence']:.2f}", (10, 42),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 80), 2)
                    cv2.putText(display, f"buf: {assembler.buffer}", (10, 68),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 220, 0), 2)
                else:
                    cv2.putText(display, "NO HANDS", (10, 38),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 2)
                if remaining > 0:
                    cv2.putText(display, f"GRACE {remaining:.1f}s", (10, 95),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

                # Publish to the MJPEG slot. JPEG quality kept modest
                # (70) since this is a debug view, not the model's
                # actual input -- no accuracy tradeoff here at all,
                # tflite already ran on the original frame above.
                ok_enc, jpg = cv2.imencode(".jpg", display, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                if ok_enc:
                    _latest_annotated_jpeg["bytes"] = jpg.tobytes()

                if SHOW_WINDOW:
                    cv2.imshow(WINDOW_NAME, display)
                    cv2.waitKey(1)
                stage_totals["display"] += time.monotonic() - t_disp

                if result["event"] != "none":
                    log.info(f"Event → client: {result}")
                    await ws.send_text(json.dumps(result))

                n += 1
                if n >= LOG_STATS_EVERY:
                    parts = ", ".join(f"{k}={1000*v/n:.0f}ms" for k, v in stage_totals.items())
                    log.info(f"Per-frame breakdown ({n} frames): {parts}")
                    stage_totals = {k: 0.0 for k in stage_totals}
                    n = 0
        except Exception as exc:
            log.error(f"Processor error: {exc}")

    try:
        await asyncio.gather(receiver(), processor())
    finally:
        if SHOW_WINDOW:
            cv2.destroyWindow(WINDOW_NAME)


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": _classifier is not None}


async def _mjpeg_generator():
    """
    Yields the latest annotated frame as a multipart/x-mixed-replace
    stream -- the standard MJPEG-over-HTTP format browsers have
    natively supported in an <img> tag for decades. This is what
    replaces cv2.imshow() for anyone not physically at the machine:
    cv2.imshow() draws to a local OS window, which doesn't exist on
    Railway; this instead serves the same annotated frame over HTTP, so
    any browser anywhere can watch it live via a plain URL.

    Polls at ~15fps (sleep 0.066s) rather than trying to match the
    server's actual processing FPS exactly -- this is a debug view for
    human eyes, not a measurement tool, and 15fps is already smoother
    than a human needs to confirm "yes, landmarks are tracking my hand
    correctly" or "yes, that's the letter I'm holding."
    """
    boundary = b"--frame"
    while True:
        jpg_bytes = _latest_annotated_jpeg["bytes"]
        if jpg_bytes is not None:
            yield (
                boundary + b"\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: " + str(len(jpg_bytes)).encode() + b"\r\n\r\n"
                + jpg_bytes + b"\r\n"
            )
        await asyncio.sleep(0.066)


@app.get("/mjpeg")
async def mjpeg():
    return StreamingResponse(
        _mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/debug", response_class=HTMLResponse)
async def debug_page():
    # Minimal, self-contained page -- no separate static files to
    # manage, no build step, just one inline HTML response. Points its
    # <img> tag at /mjpeg above; the browser handles the multipart
    # stream natively, no JS polling loop needed.
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>ISL Server — Live Debug View</title>
        <style>
            body { background: #111; color: #eee; font-family: system-ui, sans-serif;
                   display: flex; flex-direction: column; align-items: center; padding: 24px; }
            h1 { font-size: 1.1rem; color: #9cf; margin-bottom: 4px; }
            p { color: #888; font-size: 0.85rem; margin-top: 0; }
            img { max-width: 95vw; border: 2px solid #333; border-radius: 8px; margin-top: 12px; }
        </style>
    </head>
    <body>
        <h1>ISL Server — Live Debug View</h1>
        <p>This replaces the laptop's cv2 window when running on a remote host. Refresh if the stream stalls.</p>
        <img src="/mjpeg" alt="live annotated camera feed">
    </body>
    </html>
    """


if __name__ == "__main__":
    # Railway (and most container platforms) assign a port dynamically
    # via the PORT environment variable and route external traffic to
    # whatever you bind there -- a hardcoded port=8000 will simply not
    # receive traffic on Railway. Locally, PORT is unset, so this falls
    # back to 8000 exactly as before -- no change for laptop use.
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port, ws_max_size=1_048_576)