# pepper — Pepper robot client

Runs **on the Pepper robot** under NAOqi. Two jobs:

1. **Voice link** — records 3-second microphone chunks (all 4 mics, 16 kHz WAV),
   streams each to the STT server over TCP, and speaks back any reply the server
   sends using `ALTextToSpeech`.
2. **Tablet dashboard** — opens the Scout mission web page on Pepper's chest
   tablet via `ALTabletService`.

## How it works

```mermaid
flowchart TB
    START["start"] --> DNS["resolve SERVER_HOST → IP<br/>(tablet can't do DNS)"]
    DNS --> DASH["open dashboard on tablet<br/>ALTabletService (8080)"]
    DASH --> CONN["connect audio socket<br/>by hostname (5005)"]
    CONN --> LOOP

    subgraph LOOP["record / send / speak loop"]
        REC["record 3 s · 4 mics · 16 kHz WAV"] --> SEND["send WAV to server"]
        SEND --> WAIT{"reply within<br/>RECV_WAIT?"}
        WAIT -- yes --> SAY["ALTextToSpeech.say(reply)"]
        WAIT -- no --> REC
        SAY --> REC
    end

    LOOP -. "Ctrl+C" .-> STOP["stop mic · hide tablet · close socket"]
```

## Requirements

- Python 2.7 with the **NAOqi** Python SDK (`naoqi` module), running on or
  connected to the robot (NAOqi services on `127.0.0.1:9559`).

## Run

```bash
python2 main.py
```

Press `Ctrl+C` to stop — it cleanly stops the mic recorder and hides the tablet webview.

## How it reaches the server

The robot resolves hostnames over DNS fine, so the **audio socket connects by
hostname** (`SERVER_HOST`). The tablet's WebView **cannot** do DNS, so the script
resolves the hostname to a numeric IP locally and hands that URL to the tablet.

## Configuration

Edit the constants at the top of [`main.py`](main.py) — usually nothing needs
changing unless the server hostname moves:

| Setting | Default | Notes |
|---------|---------|-------|
| `SERVER_HOST` | `testbed-gpu.info.uvt.ro` | STT server hostname |
| `AUDIO_PORT` | `5005` | Audio in / speech out |
| `WEB_PORT` | `8080` | Tablet dashboard URL |
| `CHUNK_SECONDS` | `3.0` | Mic chunk length |
| `RECV_WAIT` | `0.6` | Seconds to wait for a reply per chunk |
| `FILE_PATH` | `/home/nao/chunk.wav` | Temp recording path on the robot |

Uses the same 16-byte ASCII size-header framing as the rest of the system.
The server (`server/`) must be running first.
