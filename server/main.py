"""
PC-side server for Pepper + Scout Mini.
- Receives WAV chunks from Pepper over TCP (16-byte ASCII size header + payload).
- Cleans audio: downmix Pepper's 4 mics -> mono, denoise, energy gate.
- Transcribes with faster-whisper (large-v3 = best open STT today).
- ROUTES the transcript:
      * a spoken reply  -> back to Pepper        (PORT 5005, unchanged)
      * a JSON command  -> to Scout Mini         (SCOUT_PORT 5006, same framing)
  A single utterance can fan out to BOTH robots (e.g. "room 36" makes Pepper
  speak its canned line AND sends Scout to waypoint 36).

Pepper's client is unchanged. Scout connects to SCOUT_PORT and receives
JSON commands using the identical 16-byte-header framing.

Install (Python 3.9+):
    pip install faster-whisper noisereduce soundfile scipy numpy
    # json + threading are stdlib

Run:
    python server.py
"""

import io
import re
import json
import socket
import sys
import time
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import soundfile as sf
import noisereduce as nr
from scipy.signal import resample_poly, butter, sosfiltfilt
from faster_whisper import WhisperModel


# ---------- Config ----------
HOST = "0.0.0.0"
PORT       = 5005          # Pepper  (audio in / speech out)  -- unchanged
SCOUT_PORT = 5006          # Scout Mini (JSON commands out)   -- new
TLM_PORT   = 5007          # Scout Mini (camera + status in)  -- new
WEB_PORT   = 8080          # Pepper tablet web UI             -- new

# Whisper
MODEL_SIZE   = "large-v3"          # best accuracy. Use "medium" if you have <10GB VRAM.
DEVICE       = "cuda"              # "cuda" if you have a GPU, else "cpu"
COMPUTE_TYPE = "float16"           # "float16" on GPU, "int8" on CPU
LANGUAGE     = None                # None = auto-detect; e.g. "en", "ro", "fr" to force

# Audio / noise control
TARGET_SR        = 16000           # Whisper's native sample rate
HIGHPASS_HZ      = 80              # cut HVAC rumble / fan noise from Pepper itself
NOISE_PROP       = 0.9             # noisereduce aggressiveness 0..1
RMS_GATE         = 0.006           # silence/noise gate on cleaned audio (skip if quieter)
USE_FRONT_MIC_ONLY = False         # True = use channel 0 only; False = average all mics
# ----------------------------


# ---------- Intent routing ----------
# Map a room number (string, as it appears in your building) to what Pepper says.
# Keys are matched against the digits Whisper transcribed, with leading zeros
# stripped, so "036", "36", and "0036" all hit the same entry.
ROOM_RESPONSES = {
    "36":  "My colleague Scott will assist you.",
    # Add more like:  "101": "Please take the elevator to the first floor.",
}

ECHO_UNMATCHED = True   # if True, Pepper repeats the transcript when no rule matches.
                        # Set to False if you want Pepper silent unless a rule fires.

# Catches "room 036", "roam 36", "rum thirty-six" (digits only), "to room036", etc.
_ROOM_RE = re.compile(r"\b(?:room|roam|rum|raum)\s*0*(\d{1,4})\b", re.IGNORECASE)

# Generic "go to <place>" -> Scout navigates to a named waypoint.
# A connector word (to / towards / into) is REQUIRED so "go on" / "carry on"
# don't get mistaken for a destination.
_NAV_RE = re.compile(
    r"\b(?:go|navigate|drive|head|guide me|take me|bring me|walk me)\b"
    r"\s+(?:to|towards?|over to|into)\s+(.+)$", re.IGNORECASE)

# Control verbs (only honoured on SHORT utterances to avoid firing mid-sentence).
_STOP_RE   = re.compile(r"\b(?:stop|halt|freeze|hold on|wait there|stay)\b", re.IGNORECASE)
_RESUME_RE = re.compile(r"\b(?:resume|continue|carry on|keep going)\b",      re.IGNORECASE)
_HOME_RE   = re.compile(r"\b(?:go home|come back|return home|come home|back home|head home)\b", re.IGNORECASE)
_CANCEL_RE = re.compile(r"\b(?:cancel|never ?mind|abort|forget it|stand down)\b", re.IGNORECASE)


def route(text):
    """
    Decide what each robot should do for a transcript.

    Returns (pepper_reply, scout_cmd):
        pepper_reply : str  -> Pepper speaks it, or None to stay silent
        scout_cmd    : dict -> JSON command sent to Scout, or None to do nothing

    A single utterance can return BOTH (the "one to Pepper, one to Scout" case).
    """
    if not text:
        return None, None

    low   = text.lower()
    short = len(low.split()) <= 6   # control verbs only count on short commands

    # ---- control commands (highest priority) ------------------------
    if short and _CANCEL_RE.search(low):
        print("[SERVER][INTENT] cancel -> Scout")
        return "Okay, standing down.", {"cmd": "cancel"}
    if short and _HOME_RE.search(low):
        print("[SERVER][INTENT] home -> Scout")
        return "Heading back home.", {"cmd": "home"}
    if short and _STOP_RE.search(low):
        print("[SERVER][INTENT] stop -> Scout")
        return "Stopping.", {"cmd": "stop"}
    if short and _RESUME_RE.search(low):
        print("[SERVER][INTENT] resume -> Scout")
        return "Resuming.", {"cmd": "resume"}

    # ---- room number -> Pepper speaks AND Scout navigates -----------
    m = _ROOM_RE.search(text)
    if m:
        num   = m.group(1).lstrip("0") or "0"
        reply = ROOM_RESPONSES.get(num) or "Okay, taking you to room {}.".format(num)
        print("[SERVER][INTENT] room={} -> Pepper speaks + Scout goto".format(num))
        return reply, {"cmd": "goto", "label": num}

    # ---- generic 'go to <place>' -> Scout navigates -----------------
    m = _NAV_RE.search(text)
    if m:
        dest = m.group(1).strip().rstrip(".!?,")
        if len(dest) > 1:
            print("[SERVER][INTENT] goto '{}' -> Scout".format(dest))
            return "Okay, heading to {}.".format(dest), {"cmd": "goto", "label": dest}

    # ---- nothing matched -------------------------------------------
    return (text if ECHO_UNMATCHED else None), None
# ------------------------------------


# ---------- Scout command channel ----------
# Scout connects to SCOUT_PORT and is held open by this thread. Commands are
# pushed from the Pepper loop via send_to_scout(). Same 16-byte-header framing.
_scout_conn = None
_scout_lock = threading.Lock()


def scout_server_thread():
    """Accept and hold the Scout connection; print any acks it sends back."""
    global _scout_conn
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((HOST, SCOUT_PORT))
    s.listen(1)
    print(f"[SERVER] Scout link listening on {HOST}:{SCOUT_PORT}")

    while True:
        conn, addr = s.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        with _scout_lock:
            _scout_conn = conn
        print(f"[SERVER] Scout connected from {addr}")
        try:
            # Read optional acks/status from Scout so we can log them.
            while True:
                header = recvall(conn, 16)
                if header is None:
                    break
                try:
                    size = int(header.strip())
                except ValueError:
                    print(f"[SERVER][SCOUT][ERROR] bad header: {header!r}")
                    break
                payload = recvall(conn, size)
                if payload is None:
                    break
                print(f"[SERVER][SCOUT][ACK] {payload.decode('utf-8', 'ignore')}")
        except Exception as e:
            print(f"[SERVER][SCOUT][ERROR] {e}")
        finally:
            with _scout_lock:
                _scout_conn = None
            try:
                conn.close()
            except Exception:
                pass
            print("[SERVER] Scout disconnected — waiting for reconnect...")


def send_to_scout(cmd):
    """JSON-encode and send a command to Scout. Returns True if delivered."""
    with _scout_lock:
        conn = _scout_conn
    if conn is None:
        print(f"[SERVER][SCOUT] not connected — dropped {cmd}")
        return False
    try:
        send_text(conn, json.dumps(cmd))
        return True
    except Exception as e:
        print(f"[SERVER][SCOUT][ERROR] send failed: {e}")
        return False
# -------------------------------------------


# ---------- Socket framing ----------
def recvall(sock, n):
    """Receive exactly n bytes or return None on disconnect."""
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def send_text(sock, text):
    """Send a UTF-8 string with a 16-byte left-justified ASCII size header."""
    payload = text.encode("utf-8")
    header = str(len(payload)).ljust(16).encode("ascii")
    sock.sendall(header)
    sock.sendall(payload)


# ---------- Scout telemetry + tablet web UI ----------
# Scout streams camera JPEGs (b'F'...) and mission status (b'S'...) to TLM_PORT.
# We keep the latest of each and relay them to the Pepper tablet via a tiny
# HTTP server: the tablet polls /frame.jpg for video and /status.json for state.
_latest_jpeg   = None
_latest_status = "{}"
_tlm_lock      = threading.Lock()


def telemetry_server_thread():
    """Receive 'S' (status JSON) and 'F' (JPEG) messages from Scout."""
    global _latest_jpeg, _latest_status
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((HOST, TLM_PORT))
    s.listen(1)
    print(f"[SERVER] Scout telemetry listening on {HOST}:{TLM_PORT}")
    while True:
        conn, addr = s.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f"[SERVER] Scout telemetry connected from {addr}")
        try:
            while True:
                header = recvall(conn, 16)
                if header is None:
                    break
                try:
                    size = int(header.strip())
                except ValueError:
                    break
                payload = recvall(conn, size)
                if payload is None:
                    break
                kind, data = payload[:1], payload[1:]
                if kind == b"F":
                    with _tlm_lock:
                        _latest_jpeg = data
                elif kind == b"S":
                    with _tlm_lock:
                        _latest_status = data.decode("utf-8", "ignore")
        except Exception as e:
            print(f"[SERVER][TLM][ERROR] {e}")
        finally:
            conn.close()
            print("[SERVER] Scout telemetry disconnected — waiting for reconnect...")


TABLET_HTML = b"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1">
<title>Scout Mission</title>
<style>
  html,body{margin:0;height:100%;background:#0b0f17;color:#e8eef7;
    font-family:-apple-system,Segoe UI,Roboto,sans-serif;}
  .wrap{display:flex;flex-direction:column;height:100%;}
  .video{flex:1;display:flex;align-items:center;justify-content:center;
    background:#000;overflow:hidden;}
  .video img{max-width:100%;max-height:100%;object-fit:contain;}
  .panel{padding:14px 18px;background:#121826;border-top:2px solid #1f2a3d;}
  .row{display:flex;align-items:center;gap:14px;flex-wrap:wrap;}
  .state{font-size:26px;font-weight:700;padding:6px 14px;border-radius:10px;background:#2a3550;}
  .target{font-size:20px;opacity:.9;} .dist{font-size:18px;opacity:.7;}
  .flags{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px;}
  .chip{font-size:14px;padding:5px 12px;border-radius:20px;background:#26344c;}
  .chip.on{background:#b3261e;color:#fff;font-weight:700;}
  .clear{background:#1e7d44;color:#fff;}
  .reason{margin-top:8px;font-size:14px;color:#ffd479;min-height:18px;}
  .S-GO_WAYPOINT{background:#1e7d44;} .S-RETURN_HOME{background:#9a6b00;}
  .S-AT_WAYPOINT{background:#0a6e7a;} .S-IDLE{background:#2a3550;}
  .S-ESTOP{background:#b3261e;} .S-WAIT_PATH{background:#b3261e;}
  .S-GLASS_SCAN{background:#0a6e7a;}
</style></head>
<body><div class="wrap">
  <div class="video"><img id="cam" alt="Scout camera"></div>
  <div class="panel">
    <div class="row">
      <span id="state" class="state S-IDLE">IDLE</span>
      <span id="target" class="target">Target: \xe2\x80\x94</span>
      <span id="dist" class="dist"></span>
    </div>
    <div id="flags" class="flags"></div>
    <div id="reason" class="reason"></div>
  </div>
</div>
<script>
  // Video: chained single-frame polling (works on old Pepper WebViews).
  var cam = document.getElementById('cam');
  function nextFrame(){ cam.src = '/frame.jpg?' + Date.now(); }
  cam.onload  = function(){ setTimeout(nextFrame, 80); };   // ~12 fps cap
  cam.onerror = function(){ setTimeout(nextFrame, 800); };  // retry on miss
  nextFrame();

  function chip(name,on){ return '<span class="chip'+(on?' on':'')+'">'+name+'</span>'; }
  function poll(){
    var x = new XMLHttpRequest();
    x.open('GET', '/status.json?' + Date.now(), true);
    x.onreadystatechange = function(){
      if(x.readyState===4 && x.status===200){
        try{
          var s = JSON.parse(x.responseText);
          var st = document.getElementById('state');
          st.textContent = (s.state||'IDLE').replace(/_/g,' ');
          st.className = 'state S-' + (s.state||'IDLE');
          document.getElementById('target').textContent =
            'Target: ' + (s.target ? s.target : '\\u2014');
          document.getElementById('dist').textContent =
            (s.dist_m!=null ? s.dist_m + ' m' : '');
          var f = s.flags||{}, any = f.depth||f.person||f.glass||f.manual||f.voice_stop;
          var h = any
            ? chip('DEPTH',f.depth)+chip('PERSON',f.person)+chip('GLASS',f.glass)
              +chip('MANUAL',f.manual)+chip('VOICE-STOP',f.voice_stop)
            : '<span class="chip clear">CLEAR</span>';
          document.getElementById('flags').innerHTML = h;
          var showReason = f.manual||f.person||f.glass||
                           s.state==='WAIT_PATH'||s.state==='ESTOP';
          document.getElementById('reason').textContent = showReason ? (s.reason||'') : '';
        }catch(e){}
      }
    };
    x.send();
  }
  setInterval(poll, 500); poll();
</script>
</body></html>"""


class TabletHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"        # keep-alive (every reply sets Content-Length)

    def log_message(self, *a):           # silence per-request console spam
        pass

    def _send(self, body, ctype, code=200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self._send(TABLET_HTML, "text/html; charset=utf-8")
        elif path == "/status.json":
            with _tlm_lock:
                body = _latest_status.encode("utf-8")
            self._send(body, "application/json")
        elif path == "/frame.jpg":
            with _tlm_lock:
                jpg = _latest_jpeg
            if jpg is None:
                self._send(b"no frame yet", "text/plain", code=503)
            else:
                self._send(jpg, "image/jpeg")
        else:
            self._send(b"not found", "text/plain", code=404)


def web_server_thread():
    httpd = ThreadingHTTPServer((HOST, WEB_PORT), TabletHandler)
    print(f"[SERVER] Tablet web UI on http://{HOST}:{WEB_PORT}/  "
          f"(point Pepper's tablet here)")
    httpd.serve_forever()
# -----------------------------------------------------


# ---------- Audio processing ----------
def highpass(audio, sr, cutoff_hz):
    sos = butter(4, cutoff_hz / (sr / 2.0), btype="highpass", output="sos")
    return sosfiltfilt(sos, audio).astype(np.float32)


def process_audio(wav_bytes):
    """
    wav_bytes -> denoised mono float32 @ 16kHz, or None if too quiet.
    Pepper records 4 channels at 16 kHz when channels=(1,1,1,1).
    Channel order on Pepper: 0=front, 1=rear, 2=left, 3=right.
    """
    audio, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=True)

    # Downmix to mono
    if USE_FRONT_MIC_ONLY:
        mono = audio[:, 0]
    else:
        mono = audio.mean(axis=1)

    # Resample to 16k if needed
    if sr != TARGET_SR:
        mono = resample_poly(mono, TARGET_SR, sr).astype(np.float32)
        sr = TARGET_SR

    # High-pass to kill low rumble (Pepper's own fans/motors)
    mono = highpass(mono, sr, HIGHPASS_HZ)

    # Spectral denoise (non-stationary handles changing background noise)
    mono = nr.reduce_noise(
        y=mono,
        sr=sr,
        stationary=False,
        prop_decrease=NOISE_PROP,
    ).astype(np.float32)

    # Normalize to -3 dBFS peak so Whisper sees consistent level
    peak = float(np.max(np.abs(mono))) or 1.0
    mono = mono * (0.7079 / peak)  # ~ -3 dBFS

    # Energy gate: skip near-silent chunks (saves a Whisper call)
    rms = float(np.sqrt(np.mean(mono ** 2)))
    if rms < RMS_GATE:
        return None, rms

    return mono, rms


# ---------- STT ----------
def load_model():
    print(f"[SERVER] Loading faster-whisper '{MODEL_SIZE}' on {DEVICE} ({COMPUTE_TYPE})...")
    t0 = time.time()
    model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
    print(f"[SERVER] Model loaded in {time.time() - t0:.1f}s")
    return model


def transcribe(model, audio):
    segments, info = model.transcribe(
        audio,
        language=LANGUAGE,
        beam_size=5,
        vad_filter=True,                                # built-in Silero VAD: extra noise rejection
        vad_parameters=dict(min_silence_duration_ms=300),
        condition_on_previous_text=False,               # avoid hallucinated continuations between chunks
        no_speech_threshold=0.5,
        temperature=0.0,
    )
    text = " ".join(s.text.strip() for s in segments).strip()
    return text, info.language, info.language_probability


# ---------- Main loop ----------
def main():
    model = load_model()

    # Start the Scout command channel (separate port, same framing).
    scout_t = threading.Thread(target=scout_server_thread, name="scout-link")
    scout_t.daemon = True
    scout_t.start()

    # Start Scout telemetry receiver + tablet web UI.
    tlm_t = threading.Thread(target=telemetry_server_thread, name="scout-telemetry")
    tlm_t.daemon = True
    tlm_t.start()

    web_t = threading.Thread(target=web_server_thread, name="tablet-web")
    web_t.daemon = True
    web_t.start()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, PORT))
    srv.listen(1)
    print(f"[SERVER] Pepper link listening on {HOST}:{PORT}")

    while True:
        conn, addr = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f"[SERVER] Pepper connected from {addr}")

        try:
            while True:
                header = recvall(conn, 16)
                if header is None:
                    print("[SERVER] Pepper disconnected")
                    break

                try:
                    size = int(header.strip())
                except ValueError:
                    print(f"[SERVER][ERROR] Bad header: {header!r}")
                    break

                wav = recvall(conn, size)
                if wav is None:
                    print("[SERVER][ERROR] Incomplete payload")
                    break

                t0 = time.time()
                audio, rms = process_audio(wav)
                if audio is None:
                    print(f"[SERVER] Skipped (rms={rms:.4f} below gate {RMS_GATE})")
                    continue

                text, lang, lang_p = transcribe(model, audio)
                dt = time.time() - t0
                print(f"[SERVER] {dt*1000:.0f} ms | rms={rms:.3f} | "
                      f"lang={lang} ({lang_p:.2f}) | text={text!r}")

                if not text:
                    continue

                pepper_reply, scout_cmd = route(text)

                # Fan out to Scout (does not block Pepper's reply).
                if scout_cmd is not None:
                    ok = send_to_scout(scout_cmd)
                    print(f"[SERVER][SCOUT] {'sent' if ok else 'DROPPED'}: {scout_cmd}")

                # Reply to Pepper exactly as before.
                if pepper_reply:
                    try:
                        send_text(conn, pepper_reply)
                    except Exception as e:
                        print(f"[SERVER][ERROR] send failed: {e}")
                        break

        except Exception as e:
            print(f"[SERVER][ERROR] {e}")
        finally:
            conn.close()
            print("[SERVER] Waiting for next Pepper client...\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[SERVER] Shutting down")
        sys.exit(0)