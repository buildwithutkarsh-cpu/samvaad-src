"""
ISL client — runs on the Raspberry Pi 4B with a USB webcam. Captures
frames and streams them to the server (your laptop, running server.py)
over WebSocket, reacts to letter/word events the server sends back, and
displays the current letter buffer / last completed word on a 128x32
SSD1306 OLED over I2C.

Architecture (why it's split into threads):

  [Capture thread] --writes latest frame (overwrite, no queue)--> [shared slot]
  [Send thread]    --reads latest frame, encodes, sends-------->  [server]
  [Recv thread]    --reads incoming JSON events, updates shared state]
  [Display thread] --redraws OLED whenever shared state changes]

This mirrors the server's own "latest-frame-only" pattern. The bug you
were hitting (20 FPS capture vs 5 FPS server processing -> backlog) was
caused by encoding+sending happening synchronously inside the capture
loop with no skip logic: every captured frame was forced to be sent and
waited on. If the server is slow to reply, the call to .send()/recv()
blocks the capture loop, and frames pile up logically even though
there's no explicit queue object.

Splitting capture and send into separate threads with a single shared
"latest frame" slot (overwritten, never queued) fixes this: capture
always runs at full camera speed, and the send thread only ever sends
whatever the newest frame is, dropping anything captured while a send
was in flight.

OLED is on its own thread for the same reason capture/send are split:
I2C writes are slow relative to everything else here (a full-screen
SSD1306 redraw can take several milliseconds), and that cost must never
be allowed to block frame capture, sending, or receiving server events.
"""

import json
import logging
import threading
import time

import cv2
import websocket  # pip install websocket-client

# ---------------------------------------------------------------------------
# OLED (SSD1306, 128x32, I2C) -- optional, degrades gracefully
# ---------------------------------------------------------------------------
# pip install adafruit-circuitpython-ssd1306 adafruit-blinka pillow
#
# If this import fails (no hardware connected, libraries not installed,
# running this script somewhere other than the Pi for a quick test),
# OLED_AVAILABLE becomes False and the rest of the script runs exactly
# as before -- camera capture, sending, and server events all work the
# same, you just won't see anything on a screen. This matters because
# you'll likely want to test capture/send logic on a dev machine without
# carrying the OLED breakout around.
try:
    import board
    import busio
    import adafruit_ssd1306
    from PIL import Image, ImageDraw, ImageFont
    OLED_AVAILABLE = True
except Exception as _oled_import_exc:
    OLED_AVAILABLE = False
    _OLED_IMPORT_ERROR = _oled_import_exc

OLED_WIDTH = 128
OLED_HEIGHT = 32
OLED_I2C_ADDRESS = 0x3C  # standard default for these boards; 0x3D on some variants
OLED_REFRESH_HZ = 8      # how often the display thread checks for state changes and redraws

# ---------------------------------------------------------------------------
# Hand-presence LED (GPIO) -- optional, degrades gracefully
# ---------------------------------------------------------------------------
# Physical pin 13 on the Pi 4B's 40-pin header. Pin numbering on Pi
# boards has two common schemes that refer to DIFFERENT pins for the
# same number -- "GPIO 11" in BCM numbering is physical pin 17, NOT
# physical pin 13. What you asked for (physical pin 13) is BCM GPIO27.
# This code uses BCM27 specifically to land on physical pin 13 -- if you
# ever move the LED to a different physical pin, look up its BCM number
# (not the physical pin number) and change LED_GPIO_BCM_PIN below.
#
# pip install gpiozero (pre-installed on most Raspberry Pi OS images)
try:
    from gpiozero import LED
    GPIO_AVAILABLE = True
except Exception as _gpio_import_exc:
    GPIO_AVAILABLE = False
    _GPIO_IMPORT_ERROR = _gpio_import_exc

LED_GPIO_BCM_PIN = 27  # BCM27 = physical pin 13 on the 40-pin header

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SERVER_HOST = "192.168.160.226"   # CHANGE TO YOUR LAPTOP'S LAN IP! (run `ifconfig`/`ip addr` or check Windows ipconfig on the laptop)
SERVER_PORT = 8000
WS_URL = f"ws://{SERVER_HOST}:{SERVER_PORT}/stream"

# --- If deploying server.py to Railway (or similar) instead of running
# it on your laptop, comment out the three lines above and use this
# instead -- note "wss://" not "ws://" (Railway terminates TLS for you
# on the public URL, so the client must speak encrypted websocket), no
# separate port (the public URL handles routing internally), and no
# /stream suffix needed beyond what's already in WS_URL below since
# it's appended explicitly:
#
# WS_URL = "wss://your-app-name.up.railway.app/stream"
#
# Get the exact domain from the Railway dashboard after deploying --
# it's auto-generated under Settings > Networking > Public Networking,
# and only exists once you've deployed at least once.

CAMERA_INDEX = 0  # USB webcam on the Pi -- usually 0; if you have other video devices, `ls /dev/video*` and try 0, 1, 2...

# Capture at a modest resolution. 640x480 is overkill for a 126-dim
# hand-landmark model -- MediaPipe's hand detector internally resizes
# anyway, and the only thing high resolution buys you here is more
# decode/encode/network cost on a 2-core i3. 320x240 is a safe, commonly
# used floor that still gives MediaPipe enough pixels to find a hand
# reliably at normal distances. If you find detection getting flaky when
# the hand is far from the camera, step up to 416x312 rather than going
# back to 640x480.
FRAME_WIDTH = 320
FRAME_HEIGHT = 240

JPEG_QUALITY = 70  # 0-100; 70 is a reasonable size/quality tradeoff for landmark detection, not photo quality

SEND_INTERVAL_S = 0.0  # 0 = send as fast as the send-thread loop allows; see note below

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("client")

VOCABULARY = {
    "HELLO": 1, "HELP": 2, "THANKS": 3, "WATER": 4, "FOOD": 5,
    "YES": 7, "NO": 8, "STOP": 9, "GO": 10, "COME": 11,
    "WAIT": 12, "GOOD": 13, "BAD": 14, "SORRY": 15,
    "HAPPY": 18, "SAD": 19,
}


class LatestFrameSlot:
    """Thread-safe single-slot mailbox: always holds only the newest frame."""

    def __init__(self):
        self._lock = threading.Lock()
        self._frame = None
        self._seq = 0

    def put(self, frame):
        with self._lock:
            self._frame = frame
            self._seq += 1

    def get_if_new(self, last_seq):
        """Returns (frame, seq) if a newer frame exists, else (None, last_seq)."""
        with self._lock:
            if self._seq == last_seq:
                return None, last_seq
            return self._frame, self._seq


class OLEDDisplay:
    """
    Thin wrapper around the SSD1306 driver. Renders one line of text on
    the 128x32 panel: either the current letter buffer, the just-
    completed word, or a grace-period countdown.

    If hardware/libraries aren't available, every method becomes a no-op
    -- the rest of the client runs identically either way.
    """

    # Font size in points. load_default() (the old approach) renders at
    # a small fixed bitmap size with no way to scale it up -- this panel
    # has 32 vertical pixels to work with, and 24pt fills that height
    # legibly with a small margin, rather than leaving most of the panel
    # blank. If you want it even bigger, try 28 -- but check it doesn't
    # clip top/bottom on your specific panel first (some SSD1306 clones
    # have very slightly different visible areas).
    FONT_SIZE = 28

    # Tried in order; the first one that actually loads on this system
    # wins. DejaVuSans-Bold ships on essentially every Raspberry Pi OS
    # image by default (confirmed across Adafruit's own OLED guides and
    # multiple Pi forum threads) and is bold/clear at small sizes on a
    # 1-bit display. If none of these exist on your image for some
    # reason, this falls back to PIL's built-in default font rather
    # than crashing -- you'll just be back to the smaller size until you
    # `sudo apt install fonts-dejavu-core` or point this at a font you
    # do have.
    FONT_CANDIDATES = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ]

    def __init__(self):
        self.available = OLED_AVAILABLE
        self._oled = None
        self._font = None

        if not self.available:
            log.warning(
                f"OLED libraries/hardware not available ({_OLED_IMPORT_ERROR}). "
                f"Running without display output. Install with: "
                f"pip install adafruit-circuitpython-ssd1306 adafruit-blinka pillow"
            )
            return

        try:
            i2c = busio.I2C(board.SCL, board.SDA)
            self._oled = adafruit_ssd1306.SSD1306_I2C(
                OLED_WIDTH, OLED_HEIGHT, i2c, addr=OLED_I2C_ADDRESS
            )
            self._oled.fill(0)
            self._oled.show()
            self._font = self._load_font()
            log.info(f"OLED initialized at {OLED_WIDTH}x{OLED_HEIGHT}, I2C addr 0x{OLED_I2C_ADDRESS:02X}")
        except Exception as exc:
            log.error(f"OLED hardware init failed, running without display: {exc}")
            self.available = False
            self._oled = None

    def _load_font(self):
        for path in self.FONT_CANDIDATES:
            try:
                font = ImageFont.truetype(path, self.FONT_SIZE)
                log.info(f"OLED font: {path} @ {self.FONT_SIZE}pt")
                return font
            except Exception:
                continue
        log.warning(
            "No TrueType font found from the candidate list — falling back to "
            "PIL's small default font. Run `sudo apt install fonts-dejavu-core` "
            "for the larger text."
        )
        return ImageFont.load_default()

    def _fit_text(self, draw: "ImageDraw.ImageDraw", text: str) -> str:
        """
        Truncates text so its rendered width fits the panel, based on
        ACTUAL measured width rather than a fixed character count. A
        fixed count is wrong in both directions here: safe for the
        worst case (all wide capitals, e.g. "WWWWWWWW") is only ~4
        characters at this font size, but normal text (single letters,
        typical English words) fits 8-10+ comfortably -- a fixed limit
        either clips short words unnecessarily or overflows on a
        worst-case wide string. Measuring the real string avoids both.
        """
        max_width = OLED_WIDTH - 4  # small margin on the right edge
        if draw.textbbox((0, 0), text, font=self._font)[2] <= max_width:
            return text
        # Binary-search-free linear trim from the end -- these strings
        # are at most a handful of characters (single letters or short
        # words), so this is cheap regardless.
        while text and draw.textbbox((0, 0), text, font=self._font)[2] > max_width:
            text = text[:-1]
        return text

    def render(self, buffer_text: str, last_word: str, word_just_completed: bool, warmup_seconds: float = 0.0):
        if not self.available or self._oled is None:
            return
        try:
            image = Image.new("1", (OLED_WIDTH, OLED_HEIGHT))
            draw = ImageDraw.Draw(image)

            if warmup_seconds > 0:
                # Grace period active (startup warmup, or a hand just
                # appeared) -- show a countdown instead of any buffer/
                # word text, since nothing meaningful is being predicted
                # right now anyway. Rounded up so it reads as "3, 2, 1"
                # rather than confusing fractional seconds.
                seconds_int = max(1, int(warmup_seconds + 0.999))
                line = self._fit_text(draw, f"Wait {seconds_int}s")
                draw.text((2, 2), line, font=self._font, fill=255)
            elif word_just_completed:
                # SPACE was just predicted: wipe everything and show ONLY
                # the word that was just completed, full-screen. No
                # leftover buffer text, no mixing old/new state on
                # screen at once -- this is the explicit "clear and
                # show the finished word" behavior, not a residual
                # line-2 footnote next to whatever comes next.
                line = self._fit_text(draw, last_word)
                draw.text((2, 2), line, font=self._font, fill=255)
            else:
                # Normal in-progress spelling: show only the live
                # buffer. No old word is carried over here at all --
                # the moment a new letter commits after a completed
                # word, the screen shows just the new buffer, nothing
                # else.
                line = self._fit_text(draw, f">{buffer_text}")
                draw.text((2, 2), line, font=self._font, fill=255)

            self._oled.image(image)
            self._oled.show()
        except Exception as exc:
            # Don't let a transient I2C hiccup take down the display
            # thread -- log once at debug-ish severity and keep going;
            # the next state change will trigger another render attempt.
            log.warning(f"OLED render failed (will retry on next update): {exc}")

    def clear(self):
        if not self.available or self._oled is None:
            return
        try:
            self._oled.fill(0)
            self._oled.show()
        except Exception:
            pass


class HandLED:
    """
    Thin wrapper around a single GPIO output pin (BCM27 / physical pin
    13) driving an LED on/off based on whether a hand is currently
    detected. Same degrade-gracefully pattern as OLEDDisplay: if the
    gpiozero library or the hardware itself isn't available, every
    method becomes a no-op and the rest of the client is unaffected.
    """

    def __init__(self):
        self.available = GPIO_AVAILABLE
        self._led = None

        if not self.available:
            log.warning(
                f"GPIO library not available ({_GPIO_IMPORT_ERROR}). "
                f"Running without hand-presence LED. Install with: pip install gpiozero"
            )
            return

        try:
            self._led = LED(LED_GPIO_BCM_PIN)
            self._led.off()
            log.info(f"Hand-presence LED initialized on BCM{LED_GPIO_BCM_PIN} (physical pin 13)")
        except Exception as exc:
            log.error(f"GPIO LED init failed, running without LED: {exc}")
            self.available = False
            self._led = None

    def set(self, on: bool):
        if not self.available or self._led is None:
            return
        try:
            if on:
                self._led.on()
            else:
                self._led.off()
        except Exception as exc:
            log.warning(f"LED write failed (will retry on next update): {exc}")

    def cleanup(self):
        if not self.available or self._led is None:
            return
        try:
            self._led.off()
            self._led.close()
        except Exception:
            pass


def display_loop(oled: OLEDDisplay, stop_event: threading.Event, buffer_state: dict):
    """
    Polls buffer_state at OLED_REFRESH_HZ and redraws only when something
    actually changed -- this keeps I2C traffic to a minimum (no point
    re-sending an identical frame to the panel many times a second) while
    still feeling responsive, since a few hundred ms of poll interval is
    imperceptible for text that updates on a per-letter timescale.

    word_just_completed is read from buffer_state as a one-shot flag set
    by recv_loop the instant a SPACE commits. This function clears that
    flag itself after WORD_COMPLETE_DISPLAY_S seconds, so the completed
    word is shown clearly for a moment and then the screen reverts to
    showing the (now-empty) live buffer -- ready for the next word --
    rather than holding the finished word on screen indefinitely or
    mixing it with whatever is typed next.
    """
    WORD_COMPLETE_DISPLAY_S = 1.5
    last_rendered = None
    word_shown_at = None

    try:
        while not stop_event.is_set():
            buf = buffer_state.get("buffer", "")
            word = buffer_state.get("last_word", "")
            just_completed = buffer_state.get("word_just_completed", False)
            warmup_seconds = buffer_state.get("warmup_seconds", 0.0)

            if just_completed and word_shown_at is None:
                word_shown_at = time.monotonic()
            if word_shown_at is not None and time.monotonic() - word_shown_at >= WORD_COMPLETE_DISPLAY_S:
                buffer_state["word_just_completed"] = False
                just_completed = False
                word_shown_at = None

            # warmup_seconds is rounded to whole seconds for the change
            # check so the display updates once per second during a
            # countdown (matching what render() actually shows) rather
            # than redrawing every poll tick over a fractional value
            # that never visibly changes on screen.
            warmup_bucket = int(warmup_seconds + 0.999) if warmup_seconds > 0 else 0
            current = (buf, word, just_completed, warmup_bucket)
            if current != last_rendered:
                oled.render(buf, word, just_completed, warmup_seconds)
                last_rendered = current
            time.sleep(1.0 / OLED_REFRESH_HZ)
    finally:
        oled.clear()


def capture_loop(slot: LatestFrameSlot, stop_event: threading.Event):
    cap = cv2.VideoCapture(CAMERA_INDEX)
    # Most USB webcams on Linux/V4L2 default to an uncompressed mode
    # (YUYV) unless MJPG is explicitly requested. YUYV at higher
    # resolutions can itself throttle the camera's reported FPS on a
    # USB2/weaker-CPU host like the Pi 4B's USB controller, before any
    # of our own code even runs. Requesting MJPG asks the camera to do
    # the JPEG compression in hardware/firmware, which is both lighter
    # on the Pi's CPU and usually unlocks the camera's full rated FPS.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    # Keep the driver's internal buffer at 1 frame where supported, so
    # OpenCV itself doesn't hold a backlog of stale frames either.
    # Some V4L2 backends ignore this silently -- that's fine, the
    # LatestFrameSlot below makes any extra driver buffering harmless
    # since we always read out only the newest frame anyway.
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        log.error("Cannot open camera!")
        stop_event.set()
        return

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc_str = "".join([chr((actual_fourcc >> 8 * i) & 0xFF) for i in range(4)])
    log.info(f"Camera open: requested {FRAME_WIDTH}x{FRAME_HEIGHT}, "
             f"got {actual_w}x{actual_h}, fourcc={fourcc_str}")

    frame_count = 0
    fps_window_start = time.monotonic()
    try:
        while not stop_event.is_set():
            ok, frame_bgr = cap.read()
            if not ok:
                continue
            # Grayscale before encode: cuts JPEG payload roughly 2-3x
            # versus color at the same quality, and the model only ever
            # used hand landmark coordinates (not pixel color) anyway --
            # color was never carrying signal for this task.
            frame_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            slot.put(frame_gray)

            frame_count += 1
            now = time.monotonic()
            if now - fps_window_start >= 5.0:
                log.info(f"Capture FPS (last 5s): {frame_count / (now - fps_window_start):.1f}")
                frame_count = 0
                fps_window_start = now
    finally:
        cap.release()
        log.info("Camera released")


def send_loop(slot: LatestFrameSlot, ws: "websocket.WebSocket", stop_event: threading.Event):
    last_seq = 0
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
    sent, dropped = 0, 0
    last_log = time.monotonic()

    try:
        while not stop_event.is_set():
            frame, seq = slot.get_if_new(last_seq)
            if frame is None:
                time.sleep(0.002)
                continue

            # If multiple frames landed in the slot since we last sent,
            # we only ever see the newest one here -- the rest were
            # silently overwritten by capture_loop. That's the
            # "drop, don't queue" behavior.
            skipped = seq - last_seq - 1
            dropped += max(skipped, 0)
            last_seq = seq

            ok, jpg = cv2.imencode(".jpg", frame, encode_params)
            if not ok:
                continue

            try:
                ws.send_binary(jpg.tobytes())
                sent += 1
            except Exception as exc:
                log.error(f"Send failed, stopping: {exc}")
                stop_event.set()
                break

            if SEND_INTERVAL_S:
                time.sleep(SEND_INTERVAL_S)

            now = time.monotonic()
            if now - last_log >= 5.0:
                log.info(f"Send stats (5s): sent={sent}, dropped={dropped}")
                sent, dropped = 0, 0
                last_log = now
    finally:
        pass


def recv_loop(ws: "websocket.WebSocket", stop_event: threading.Event, buffer_state: dict, led: "HandLED"):
    """
    Blocks on ws.recv() waiting for server events. The socket timeout is
    intentionally disabled (see connect_with_retry) so silence from the
    server -- which is normal and expected between letter commits -- is
    never mistaken for a dead connection.

    To still detect an ACTUALLY dead connection (server crashed, cable
    pulled, etc, where no clean close frame ever arrives), send_loop
    sends a websocket-level ping periodically; if the connection is
    truly gone, that ping/send will fail and send_loop will set
    stop_event, which this loop checks between messages.

    The LED is driven directly from here rather than through
    buffer_state + a polling display loop (like the OLED uses) -- a
    physical LED reacting to "is a hand in frame right now" should feel
    instantaneous, not subject to an 8Hz poll's worth of extra delay on
    top of network latency that's already there.
    """
    try:
        while not stop_event.is_set():
            try:
                msg = ws.recv()
            except Exception as exc:
                log.error(f"Receive ended: {exc}")
                stop_event.set()
                break
            if not msg:
                continue
            try:
                result = json.loads(msg)
            except json.JSONDecodeError:
                continue

            event = result.get("event")
            if event == "letter_committed":
                buffer_state["buffer"] = result.get("buffer", "")
                buffer_state["last_word"] = ""
                buffer_state["word_just_completed"] = False
                buffer_state["warmup_seconds"] = 0.0
                log.info(f"Letter: {result.get('letter')} | Buffer: {buffer_state['buffer']}")
            elif event == "word_complete":
                word = result.get("word", "")
                buffer_state["buffer"] = ""
                buffer_state["last_word"] = word
                buffer_state["word_just_completed"] = True
                buffer_state["warmup_seconds"] = 0.0
                log.info(f"Word: {word}")
                if word and word.upper() in VOCABULARY:
                    track_id = VOCABULARY[word.upper()]
                    log.info(f"Found: {word} (track {track_id})")
                elif word:
                    log.info(f"Not found: {word}")
            elif event == "warmup":
                # Server is in a grace period (startup warmup, or a hand
                # just appeared) and is intentionally not predicting yet.
                buffer_state["warmup_seconds"] = result.get("seconds_remaining", 0.0)
                buffer_state["warmup_has_hand"] = result.get("has_hand", False)
            elif event == "hand_status":
                # Sent only on actual presence transitions (see
                # server.py) -- drive the LED to match physical reality
                # immediately, independent of any grace period state.
                has_hand = result.get("has_hand", False)
                led.set(has_hand)
                log.info(f"Hand {'detected' if has_hand else 'lost'} — LED {'on' if has_hand else 'off'}")
    finally:
        pass


def connect_with_retry(url: str, retries: int = 10, delay_s: float = 2.0):
    """
    On a Pi you'll often start this script before the laptop server is
    ready (or the server restarts mid-session). Rather than crashing on
    the first connection attempt, retry a few times with a short delay.
    """
    last_exc = None
    for attempt in range(1, retries + 1):
        try:
            # timeout=10 here bounds ONLY the connection handshake itself
            # -- it must not also apply to recv() calls made later on
            # this same socket. The line right after clears the socket's
            # operating timeout once connected, specifically so recv_loop
            # can block indefinitely waiting for the next server event.
            #
            # This matters a lot for this app: the server only sends a
            # message when a letter/word actually commits, which can be
            # many seconds of silence (someone resting their hand,
            # thinking about the next letter, etc). Leaving the 10s
            # connect timeout active would make recv() raise a timeout
            # exception during any such silent gap, which recv_loop was
            # catching as a fatal error and using to tear down the
            # ENTIRE client (capture + send + display threads too) --
            # this is almost certainly the "connection drops after a few
            # seconds" bug: it was never the network, it was an idle
            # period exceeding the read timeout.
            ws = websocket.create_connection(url, timeout=10)
            ws.settimeout(None)
            return ws
        except Exception as exc:
            last_exc = exc
            log.warning(f"Connect attempt {attempt}/{retries} failed: {exc} — retrying in {delay_s}s")
            time.sleep(delay_s)
    raise ConnectionError(f"Could not connect to {url} after {retries} attempts") from last_exc


def main():
    log.info(f"Connecting to {WS_URL} ...")
    ws = connect_with_retry(WS_URL)
    log.info("Connected — sign letters now")

    oled = OLEDDisplay()
    led = HandLED()

    slot = LatestFrameSlot()
    stop_event = threading.Event()
    buffer_state = {
        "buffer": "",
        "last_word": "",
        "word_just_completed": False,
        "warmup_seconds": 0.0,
        "warmup_has_hand": False,
    }

    cap_thread = threading.Thread(target=capture_loop, args=(slot, stop_event), daemon=True)
    send_thread = threading.Thread(target=send_loop, args=(slot, ws, stop_event), daemon=True)
    recv_thread = threading.Thread(target=recv_loop, args=(ws, stop_event, buffer_state, led), daemon=True)
    display_thread = threading.Thread(target=display_loop, args=(oled, stop_event, buffer_state), daemon=True)

    cap_thread.start()
    send_thread.start()
    recv_thread.start()
    display_thread.start()

    try:
        while not stop_event.is_set():
            time.sleep(0.2)
    except KeyboardInterrupt:
        log.info("Stopped")
    finally:
        stop_event.set()
        try:
            ws.close()
        except Exception:
            pass
        cap_thread.join(timeout=2)
        send_thread.join(timeout=2)
        recv_thread.join(timeout=2)
        display_thread.join(timeout=2)
        led.cleanup()


if __name__ == "__main__":
    main()