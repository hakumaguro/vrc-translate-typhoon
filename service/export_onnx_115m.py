"""Exports typhoon-ai/typhoon-asr-streaming-115m to ONNX (encoder + decoder/joint
graphs) into service/typhoon_export_115m/ - a benchmark-only sibling of
service/typhoon_export.py's output, produced for issue #16 (child of #12,
evaluating this model as a streaming-ASR candidate). Same approach as
service/export_onnx.py, parameterized to a different HF model id and output
dir so the production typhoon-asr-realtime export is untouched. Requires the
service/.venv set up per CLAUDE.md's "Generating the ASR model files" section.
Not called by the app itself, and the .onnx files themselves aren't committed
(see .gitignore)."""
import sys
import time
import traceback

MODEL_ID = "typhoon-ai/typhoon-asr-streaming-115m"
OUT_DIR = "typhoon_export_115m"

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

print(f"=== loading model ({MODEL_ID}) ===", flush=True)
t = time.time()
import nemo.collections.asr as nemo_asr

model = nemo_asr.models.ASRModel.from_pretrained(MODEL_ID, map_location="cpu")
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
    out = model.export(f"{OUT_DIR}/typhoon-asr-streaming-115m.onnx")
    print(f"export() returned in {time.time()-t:.1f}s -> {out}", flush=True)
except Exception as e:
    print(f"export() FAILED: {type(e).__name__}: {e}", flush=True)
    traceback.print_exc()

print("\n=== dumping vocab ===", flush=True)
try:
    import os

    os.makedirs(OUT_DIR, exist_ok=True)
    pieces = model.tokenizer.vocab
    with open(f"{OUT_DIR}/vocab.txt", "w", encoding="utf-8") as f:
        for i, piece in enumerate(pieces):
            f.write(f"{i}\t{piece}\n")
    print(f"wrote {len(pieces)} vocab entries to {OUT_DIR}/vocab.txt", flush=True)
except Exception as e:
    print(f"vocab dump FAILED: {type(e).__name__}: {e}", flush=True)
    traceback.print_exc()

print("\n=== done ===", flush=True)
