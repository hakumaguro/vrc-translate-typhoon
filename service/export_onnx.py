"""Exports typhoon-ai/typhoon-asr-realtime to ONNX (encoder + decoder/joint
graphs) into service/typhoon_export/ - the model files src/asr.rs loads at
runtime. Requires the service/.venv set up per CLAUDE.md's "Generating the
ASR model files" section. Not called by the app itself, and the .onnx files
themselves aren't committed (see .gitignore) - regenerate them here whenever
the upstream Typhoon checkpoint updates."""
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
    "typhoon-ai/typhoon-asr-realtime", map_location="cpu"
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
    out = model.export("typhoon_export/typhoon-asr-realtime.onnx")
    print(f"export() returned in {time.time()-t:.1f}s -> {out}", flush=True)
except Exception as e:
    print(f"export() FAILED: {type(e).__name__}: {e}", flush=True)
    traceback.print_exc()

print("\n=== done ===", flush=True)
