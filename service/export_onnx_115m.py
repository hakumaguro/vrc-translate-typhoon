"""Exports typhoon-ai/typhoon-asr-streaming-115m (Candidate A, wayfinder ticket
#16/#17) to ONNX (encoder + decoder/joint graphs) into
service/typhoon_export_115m/ - a separate output directory from the
production service/typhoon_export/ (typhoon-asr-realtime), so this benchmark
export never overwrites the model the app actually loads at runtime.

Same procedure as export_onnx.py: requires the service/.venv set up per
CLAUDE.md's "Generating the ASR model files" section. Not called by the app
itself; output files are gitignored, not committed (see .gitignore).
"""
import sys
import time
import traceback

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

print("=== loading model ===", flush=True)
t = time.time()
import nemo.collections.asr as nemo_asr

model = nemo_asr.models.ASRModel.from_pretrained(
    "typhoon-ai/typhoon-asr-streaming-115m", map_location="cpu"
)
model.eval()
print(f"model loaded in {time.time()-t:.1f}s, type={type(model)}", flush=True)
print(f"model class MRO: {[c.__name__ for c in type(model).__mro__]}", flush=True)

print("\n=== export subnets ===", flush=True)
try:
    subnets = model.list_export_subnets()
    print(f"list_export_subnets() -> {subnets}", flush=True)
except Exception as e:
    print(f"list_export_subnets() failed: {type(e).__name__}: {e}", flush=True)

print("\n=== attempting .export() ===", flush=True)
try:
    t = time.time()
    out = model.export("typhoon_export_115m/typhoon-asr-streaming-115m.onnx")
    print(f"export() returned in {time.time()-t:.1f}s -> {out}", flush=True)
except Exception as e:
    print(f"export() FAILED: {type(e).__name__}: {e}", flush=True)
    traceback.print_exc()

print("\n=== writing vocab.txt ===", flush=True)
try:
    tok = model.tokenizer
    vocab_size = tok.vocab_size
    lines = []
    for i in range(vocab_size):
        piece = tok.ids_to_tokens([i])[0]
        lines.append(f"{i}\t{piece}")
    with open("typhoon_export_115m/vocab.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {vocab_size} vocab entries to typhoon_export_115m/vocab.txt", flush=True)
except Exception as e:
    print(f"vocab dump FAILED: {type(e).__name__}: {e}", flush=True)
    traceback.print_exc()

print("\n=== done ===", flush=True)
