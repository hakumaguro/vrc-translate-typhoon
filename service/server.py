"""Tiny local Typhoon ASR service for vrc-translate.

Loads the Thai FastConformer-Transducer ONCE at startup, then transcribes each
posted utterance. The Rust app POSTs a 16 kHz mono WAV to /transcribe and gets
back {"text": "..."}. Stdlib HTTP only — no FastAPI/uvicorn dependency.

Run:  .venv\\Scripts\\python server.py   (optionally:  --port 8765 --device cpu)
"""

import argparse
import json
import os
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# The Windows console defaults to cp1252, which can't encode Thai — printing a
# Thai transcript would raise UnicodeEncodeError and 500 the request. Force UTF-8.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

MODEL = None
LOCK = threading.Lock()  # NeMo transcribe isn't guaranteed thread-safe; serialize


def load_model(device: str):
    global MODEL
    t = time.time()
    print(f"loading typhoon-asr-realtime on {device} (first run downloads ~0.5GB) ...", flush=True)
    import nemo.collections.asr as nemo_asr

    MODEL = nemo_asr.models.ASRModel.from_pretrained(
        "typhoon-ai/typhoon-asr-realtime", map_location=device
    )
    MODEL.eval()
    # warm the graph so the first real utterance isn't slow
    try:
        import numpy as np
        import soundfile as sf

        warm = os.path.join(tempfile.gettempdir(), "typhoon_warm.wav")
        sf.write(warm, np.zeros(16000, dtype="float32"), 16000)
        _transcribe_file(warm)
        os.unlink(warm)
    except Exception as e:
        print(f"  (warmup skipped: {e})", flush=True)
    print(f"model ready in {time.time() - t:.1f}s", flush=True)


def _clean_thai(t: str) -> str:
    # The tokenizer emits a decomposed sara-am (nikhahit U+0E4D + sara aa U+0E32);
    # recombine to the precomposed ำ (U+0E33) so DeepL/VRChat render it correctly.
    return t.replace("ํา", "ำ").strip()


def _transcribe_file(path: str) -> str:
    out = MODEL.transcribe([path], verbose=False)
    if not out:
        return ""
    item = out[0]
    # NeMo returns list[str] or list[Hypothesis] depending on version
    text = item if isinstance(item, str) else getattr(item, "text", str(item))
    return _clean_thai(text)


class Handler(BaseHTTPRequestHandler):
    def _json(self, code, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            # `service` lets the Rust client confirm it's talking to the Thai
            # Typhoon model and not, say, the JP scribe service on the same port.
            self._json(
                200 if MODEL is not None else 503,
                {"ready": MODEL is not None, "service": "typhoon-asr-realtime"},
            )
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path == "/transcribe":
            self._handle_transcribe()
        elif self.path == "/shutdown":
            self._handle_shutdown()
        else:
            self._json(404, {"error": "not found"})

    def _handle_shutdown(self):
        # Let the UI's "Kill server" stop even a service it didn't spawn (one it
        # reused, or an orphan). Reply first, then exit from a side thread so the
        # response actually flushes before the process dies.
        self._json(200, {"stopping": True})
        print("shutdown requested — exiting", flush=True)

        def _bye():
            time.sleep(0.2)
            os._exit(0)

        threading.Thread(target=_bye, daemon=True).start()

    def _handle_transcribe(self):
        length = int(self.headers.get("Content-Length", 0))
        data = self.rfile.read(length)
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        try:
            tmp.write(data)
            tmp.close()
            t = time.time()
            with LOCK:
                text = _transcribe_file(tmp.name)
            print(f"  transcribe {int((time.time() - t) * 1000)}ms -> {text!r}", flush=True)
            self._json(200, {"text": text})
        except Exception as e:
            import traceback
            traceback.print_exc()
            self._json(500, {"error": f"{type(e).__name__}: {e}"})
        finally:
            try:
                os.unlink(tmp.name)
            except OSError:
                pass

    def log_message(self, *_):  # silence default per-request logging
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--device", default="cpu", help="cpu | cuda")
    args = ap.parse_args()

    load_model(args.device)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"listening on http://127.0.0.1:{args.port}  (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")
        sys.exit(0)


if __name__ == "__main__":
    main()
