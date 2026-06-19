# -*- coding: utf-8 -*-
# Python 2.7 / NAOqi
#
# Pepper client:
#   • opens the Scout mission dashboard on the tablet
#   • streams 3 s mic chunks to the STT server and speaks the replies
#
# The robot reaches the server by HOSTNAME (DNS works on the robot), so the
# audio socket uses the hostname. The tablet's WebView can't resolve DNS, so
# we resolve the hostname to a numeric IP here and hand that to the tablet.
# Nothing to edit unless the hostname changes.

import socket
import time
import select
from naoqi import ALProxy

SERVER_HOST   = "testbed-gpu.info.uvt.ro"   # robot resolves this fine
AUDIO_PORT    = 5005
WEB_PORT      = 8080
CHUNK_SECONDS = 3.0
RECV_WAIT     = 0.6                          # seconds to wait for a reply per chunk
FILE_PATH     = "/home/nao/chunk.wav"


def recvall(sock, n):
    data = ""
    while len(data) < n:
        packet = sock.recv(n - len(data))
        if not packet:
            return None
        data += packet
    return data


def receive_reply(sock, timeout):
    """Wait up to `timeout` s for a reply. Returns utf-8 bytes (what tts.say
       wants on NAOqi/py2) or None if the server stayed silent."""
    r, _, _ = select.select([sock], [], [], timeout)
    if not r:
        return None
    header = recvall(sock, 16)
    if not header:
        return None
    try:
        size = int(header.strip())
    except ValueError:
        return None
    return recvall(sock, size)


def open_dashboard(url):
    """Show the mission dashboard on the tablet. Returns the proxy or None."""
    try:
        tablet = ALProxy("ALTabletService", "127.0.0.1", 9559)
        for action in (tablet.hideWebview, tablet.cleanWebview):
            try:
                action()
            except Exception:
                pass
        tablet.showWebview(url)
        return tablet
    except Exception as e:
        print("[PEPPER] Tablet unavailable:", e)
        return None


def main():
    record = ALProxy("ALAudioRecorder", "127.0.0.1", 9559)
    tts    = ALProxy("ALTextToSpeech",  "127.0.0.1", 9559)

    try:
        record.stopMicrophonesRecording()      # clear any leftover session
    except Exception:
        pass

    # Resolve the hostname to a numeric IP for the tablet (it can't do DNS).
    try:
        server_ip = socket.gethostbyname(SERVER_HOST)
    except Exception:
        server_ip = SERVER_HOST                 # fallback; tablet may not resolve it
    dashboard_url = "http://{}:{}/".format(server_ip, WEB_PORT)
    print("[PEPPER] Tablet ->", dashboard_url)
    tablet = open_dashboard(dashboard_url)

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.connect((SERVER_HOST, AUDIO_PORT))     # robot connects by hostname
    print("[PEPPER] Connected to", SERVER_HOST)

    try:
        while True:
            record.startMicrophonesRecording(FILE_PATH, "wav", 16000, (1, 1, 1, 1))
            time.sleep(CHUNK_SECONDS)
            record.stopMicrophonesRecording()

            with open(FILE_PATH, "rb") as f:
                data = f.read()

            sock.sendall(str(len(data)).ljust(16).encode())
            sock.sendall(data)

            reply = receive_reply(sock, RECV_WAIT)
            if reply:
                tts.say(reply)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            record.stopMicrophonesRecording()
        except Exception:
            pass
        try:
            sock.close()
        except Exception:
            pass
        if tablet is not None:
            try:
                tablet.hideWebview()
            except Exception:
                pass


if __name__ == "__main__":
    main()