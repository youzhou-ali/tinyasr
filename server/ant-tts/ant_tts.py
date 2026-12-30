"""Local /v1/audio/speech adapter for Ant Digital's Qwen3-TTS-Flash.

Run with the path to a Fernet-encrypted MaaS API key. The corresponding
Fernet key belongs in the desktop client's custom speech credential.
"""
import io
import http.client
import json
import struct
import sys
import urllib.error
import urllib.parse
import urllib.request
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

ENDPOINT = "https://maas-api.antdigital.com/api/v1/services/aigc/multimodal-generation/generation"
MODEL = "qwen3-tts-flash"
MAX_AUDIO = 8 * 1024 * 1024
RESULT_HOSTS = {
    "dashscope-result-bj.oss-cn-beijing.aliyuncs.com",
    "dashscope-result-sh.oss-cn-shanghai.aliyuncs.com",
}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def fetch(request, limit):
    with urllib.request.build_opener(NoRedirect).open(request, timeout=20) as r:
        data = r.read(limit + 1)
        length = int(r.headers.get("Content-Length", len(data)))
        if r.status != 200 or len(data) > limit or len(data) != length:
            raise ValueError("invalid response")
        return data


def normalize_wav(audio):
    # DashScope sometimes leaves streaming size sentinels in a finished file.
    # Only fix the known canonical header, never accept a truncated transfer.
    if (audio[:8] == b"RIFF\xbf\xff\xff\x7f" and audio[8:16] == b"WAVEfmt "
            and audio[36:44] == b"data\x9b\xff\xff\x7f"):
        buf = bytearray(audio)
        struct.pack_into("<I", buf, 4, len(buf) - 8)
        struct.pack_into("<I", buf, 40, len(buf) - 44)
        audio = bytes(buf)
    with wave.open(io.BytesIO(audio), "rb") as w:
        if (w.getsampwidth() != 2 or w.getnchannels() not in (1, 2)
                or not 8000 <= w.getframerate() <= 96000 or not w.getnframes()
                or len(w.readframes(w.getnframes())) != w.getnframes() * w.getnchannels() * 2):
            raise ValueError("unsupported WAV")
    return audio


def synthesize(text, voice, key):
    body = {"model": MODEL, "input": {"text": text, "voice": voice, "language_type": "Chinese"}}
    request = urllib.request.Request(
        ENDPOINT, json.dumps(body, ensure_ascii=False).encode(),
        {"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    result = json.loads(fetch(request, 256 * 1024))
    parts = urllib.parse.urlsplit(result["output"]["audio"]["url"])
    if parts.scheme not in ("https", "http") or parts.netloc not in RESULT_HOSTS:
        raise ValueError("unexpected audio origin")
    # Only send the signed URL to OSS, always over TLS, without MaaS credentials.
    url = parts._replace(scheme="https").geturl()
    return normalize_wav(fetch(urllib.request.Request(url), MAX_AUDIO))


class Speech(BaseHTTPRequestHandler):
    timeout = 12

    def log_message(self, *args):
        pass  # Do not log text, signed URLs, or credentials.

    def do_POST(self):
        if self.path != "/v1/audio/speech":
            return self.send_error(404)
        auth = self.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            return self.send_error(401)
        try:
            key = Fernet(auth[7:].encode()).decrypt(self.server.sealed_key).decode()
        except (InvalidToken, ValueError):
            return self.send_error(401)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 32768:
                return self.send_error(413)
            req = json.loads(self.rfile.read(size))
            if not isinstance(req, dict) or req.get("model") != MODEL or req.get("response_format") != "wav":
                return self.send_error(400)
            text, voice = req.get("input"), req.get("voice") or "Cherry"
            if not isinstance(text, str) or not text.strip() or len(text) > 2000 or not isinstance(voice, str) or len(voice) > 64:
                return self.send_error(400)
        except (ValueError, RecursionError):
            return self.send_error(400)
        try:
            wav = synthesize(text, voice, key)
        except urllib.error.HTTPError as err:
            return self.send_error(err.code if err.code in (401, 402, 403, 429) else 502)
        except (ValueError, OSError, KeyError, TypeError, wave.Error, EOFError,
                http.client.HTTPException):
            return self.send_error(502)
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(wav)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(wav)


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 18766), Speech) as server:
        server.sealed_key = Path(sys.argv[1]).read_bytes()
        server.serve_forever()
