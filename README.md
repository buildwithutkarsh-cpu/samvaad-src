# SAMVAAD

Real-time Indian Sign Language (ISL) fingerspelling recognition. A Raspberry Pi client captures video, streams it to a server for hand-landmark detection and classification, and the recognized letters are assembled into words and shown on an OLED display.

## How It Works

1. **Client** (Raspberry Pi) captures grayscale camera frames and streams them over a WebSocket to the server.
2. **Server** runs MediaPipe Hands to extract 21 3D landmarks per hand, normalizes them, and feeds them into a lightweight TFLite MLP classifier to predict the signed letter.
3. Predictions are debounced and stabilized over consecutive frames before being committed, so a letter only registers once a sign is held steady.
4. Committed letters are assembled into words on the server and sent back to the client.
5. The client displays the current word on a 128×32 OLED panel and lights an LED (physical pin 13) whenever a hand is detected in frame.
6. A live annotated MJPEG stream (landmarks overlay + buffer text) is also exposed by the server for remote viewing.

## Components

- `server.py` — FastAPI WebSocket server: frame decoding, hand-landmark extraction, classification, text assembly, and MJPEG streaming.
- `client.py` — Raspberry Pi client: camera capture, frame streaming, OLED display rendering, and hand-presence LED control.
- `isl_mlp_model.tflite` — Trained MLP classifier (hand landmarks → letter).
- `scaler_mean.npy` / `scaler_scale.npy` — Feature normalization parameters used before inference.
- `classes.npy` / `labels.json` — Class index to letter/label mapping (A–Z plus SPACE).

## Hardware

- Raspberry Pi with camera module
- 128×32 I2C OLED display
- LED on physical pin 13 (BCM27), indicating hand detection

## Running

Start the server:
```bash
python server.py
```

Start the client on the Raspberry Pi:
```bash
python3 client.py
```

The client connects to the server over WebSocket, streams camera frames, and renders recognized text on the OLED in real time.