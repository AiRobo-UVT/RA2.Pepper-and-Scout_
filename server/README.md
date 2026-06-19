# server — STT + intent router for Pepper & Scout

The brain of the system. Runs on a PC (ideally with a GPU). It:

1. Receives 3-second WAV chunks from **Pepper** over TCP.
2. Cleans the audio — downmixes Pepper's 4 mics to mono, high-passes fan rumble,
   spectral-denoises, normalises level, and gates near-silent chunks.
3. Transcribes with **faster-whisper** (`large-v3` by default).
4. **Routes** the transcript: a spoken reply goes back to Pepper, and/or a JSON
   command is sent to the **Scout Mini**. A single utterance can fan out to both
   (e.g. *"room 36"* → Pepper speaks its canned line **and** Scout drives to waypoint 36).
5. Serves a live **mission dashboard** to Pepper's tablet and relays Scout's
   camera + status telemetry to it.

## How it works

```mermaid
flowchart TB
    PEP["Pepper"] -- "WAV chunk (5005)" --> CLEAN
    subgraph PIPE["per-chunk pipeline"]
        CLEAN["downmix 4→1 mic<br/>high-pass · denoise<br/>normalise · RMS gate"] --> WSP["faster-whisper<br/>transcribe"]
        WSP --> ROUTE["route(text)"]
    end
    ROUTE -- "spoken reply" --> PEP
    ROUTE -- "JSON cmd (5006)" --> SCOUT["Scout Mini"]

    SCOUT -- "camera + status (5007)" --> TLM["telemetry thread"]
    TLM --> CACHE[("latest frame<br/>+ status")]
    CACHE --> HTTP["web server (8080)"]
    HTTP -- "dashboard" --> TABLET["Pepper tablet"]
```

The server runs four threads: the Pepper audio loop (main), the Scout command
link, the Scout telemetry receiver, and the tablet HTTP server.

## Requirements

- Python 3.9+
- A CUDA GPU is recommended (`large-v3` + `float16`). CPU works with `medium` + `int8`.

```bash
pip install faster-whisper noisereduce soundfile scipy numpy
# json + threading + http.server are stdlib
```

## Run

```bash
python main.py
```

On start it loads the Whisper model, then opens four listeners and blocks waiting
for clients to connect.

## Ports

| Port | Purpose |
|------|---------|
| 5005 | Pepper — audio in, speech reply out |
| 5006 | Scout — JSON commands out (acks read back) |
| 5007 | Scout — telemetry in (camera JPEGs + status JSON) |
| 8080 | Pepper tablet — HTTP dashboard (`/`, `/frame.jpg`, `/status.json`) |

## Configuration

Edit the constants near the top of [`main.py`](main.py):

| Setting | Default | Notes |
|---------|---------|-------|
| `MODEL_SIZE` | `large-v3` | Use `medium` if you have < 10 GB VRAM |
| `DEVICE` / `COMPUTE_TYPE` | `cuda` / `float16` | Use `cpu` / `int8` without a GPU |
| `LANGUAGE` | `None` | `None` auto-detects; force with `"en"`, `"ro"`, … |
| `RMS_GATE` | `0.006` | Silence gate — quieter chunks skip transcription |
| `NOISE_PROP` | `0.9` | noisereduce aggressiveness (0–1) |
| `USE_FRONT_MIC_ONLY` | `False` | `True` = mic channel 0 only; `False` = average all |

## Intent routing

```mermaid
flowchart TD
    T["transcript"] --> SHORT{"short utterance<br/>(≤ 6 words)?"}
    SHORT -- yes --> CTRL{"control word?"}
    CTRL -- "cancel/home/stop/resume" --> C["reply + control cmd → Scout"]
    CTRL -- no --> ROOM
    SHORT -- no --> ROOM{"room number?"}
    ROOM -- "yes" --> R["Pepper speaks<br/>+ Scout goto label"]
    ROOM -- no --> NAV{"'go to &lt;place&gt;'?"}
    NAV -- yes --> N["reply + Scout goto place"]
    NAV -- no --> ECHO{"ECHO_UNMATCHED?"}
    ECHO -- true --> E["Pepper repeats transcript"]
    ECHO -- false --> SILENT["stay silent"]
```

`route(text)` returns `(pepper_reply, scout_cmd)`:

- **Room numbers** — `"room 36"` / `"roam 036"` → Pepper speaks (from `ROOM_RESPONSES`,
  with a generic fallback) and Scout gets `{"cmd": "goto", "label": "36"}`. Leading
  zeros are ignored, so `36` and `036` match.
- **Navigation** — `"go / navigate / take me to <place>"` → `{"cmd": "goto", "label": "<place>"}`.
  A connector word (`to`, `towards`, `into`) is required so "go on" isn't a destination.
- **Controls** (only on short utterances) — `stop`, `resume`, `home` ("come back"),
  `cancel` ("never mind") → matching control command to Scout plus a spoken acknowledgement.
- **Unmatched** — Pepper repeats the transcript if `ECHO_UNMATCHED` is `True`, else stays silent.

Add room responses by editing the `ROOM_RESPONSES` dict.
