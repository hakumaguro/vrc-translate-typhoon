# vrc-translate (Typhoon ASR edition)

Live Thai voice → JP/EN → VRChat chatbox, using **Typhoon ASR** (Thai-specialized
streaming FastConformer-Transducer) instead of Whisper. Transducers don't
hallucinate/loop on short clips the way Whisper does, so short sentences are
much more accurate.

## Quick start

Needs **Rust 1.85+**, a **DeepL** (or Anthropic) API key, and VRChat open with
**OSC enabled**. No Python needed — ASR runs in-process.

```sh
git clone https://github.com/ph-sophanat/vrc-translate-typhoon
cd vrc-translate-typhoon

# One-time: generate the ONNX model files the app reads at runtime. This step
# needs Python 3.12 (see "Setup notes" below) but the app itself doesn't -
# once these files exist, Python is never touched again.
cd service
py -3.12 -m venv .venv
.venv\Scripts\pip install --index-url https://download.pytorch.org/whl/cpu torch
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python.exe export_onnx.py
cd ..

# Add your key
copy config.example.toml config.toml
#   then edit config.toml: set deepl_key  (or anthropic_key + mt_backend = "claude")

# Run — opens the status window, no separate process to start
cargo run --release
```

Then speak Thai — JA/EN appears in the VRChat chatbox. Full details below.

## Architecture

```
cpal mic → resample 16k → Silero VAD ─(utterance)→ Typhoon ASR (in-process, ort/ONNX Runtime)
                                                                  │ Thai text
DeepL TH→JA/EN  ←──────────────────────────────────────────────┘
   └→ VRChat OSC chatbox
```

STT runs in-process via the `ort` crate (ONNX Runtime) — no Python, no second
process, no HTTP hop.

## Benchmarks

Measured on a 67-clip real Thai corpus (fast/casual speech, slang, English
code-switching, numbers) against ground-truth transcripts.

| Model | Exact match | CER (micro / macro) | Latency (mean) |
|---|---|---|---|
| **Typhoon ASR (shipped)** | **58.2%** | **11.63% / 20.51%** | **123 ms** |
| Typhoon ASR Streaming 115M | 44.8% | 14.08% / 22.90% | 468 ms (~3.8x) |
| Typhoon ASR Streaming 115M + KenLM n-gram | 32.8–43.3% | 14.96–19.65% / 25.43–34.16% | 452–508 ms |
| Typhoon ASR Streaming Nemotron 0.6B | 43.3% | 17.79% / 26.49% | 1206 ms (~9.8x) |
| Typhoon ASR Streaming Nemotron 0.6B + n-gram | not viable — n-gram artifact is a GPU-only NeMo binary, unusable outside NeMo | | |

The shipped model was evaluated in 2026-08 against newer "streaming" Typhoon
releases to see whether they'd improve accuracy. They didn't: every
configuration tested scored below the currently-shipped model on both
accuracy and latency, including when re-tested in chunked/causal decode mode
(each streaming model's own intended inference mode) rather than this app's
whole-utterance decode — ruling out "wrong test mode" as the explanation
(the regressed clips were all shorter than either streaming model's own
attention window, so there was never too much context for them to handle).
**Decision: keep the shipped model, no migration.** Full methodology,
per-clip breakdowns, and root-cause analysis for each result: see the
resolved tickets on [issue #12](https://github.com/hakumaguro/vrc-translate-typhoon/issues/12)
and its children.

## Requirements

| | |
|---|---|
| **OS** | Windows 10/11. Windows-first (system-tray icon); not tested on Linux/macOS. |
| **VRChat** | Running, with **OSC enabled** (Action Menu → Options → OSC → Enabled). |
| **Build toolchain** | [Rust](https://rustup.rs) **1.85+** (2024 edition). |
| **ASR model files** | `service/typhoon_export/*.onnx` + `vocab.txt` (~480 MB) - regenerate with `service/export_onnx.py` (one-time, needs Python 3.12 + `service/.venv`; see "Setup notes"). Not needed at runtime once generated. |
| **RAM** | ~2 GB free for the loaded model. |
| **GPU** | Not used - the in-process ASR runs on CPU only (already fast enough; see `docs/research/pure-rust-asr-feasibility.md`). |
| **Translation key** | A **DeepL** API key (free tier works) for the default backend, **or** an **Anthropic** key for `claude`. |
| **Network** | Internet for DeepL/Claude calls (and, once, for the model download during `export_onnx.py`). No network needed at runtime beyond translation calls. |

> **No toolchain needed for end users:** `powershell -ExecutionPolicy Bypass -File package.ps1` builds a standalone `dist-bundle/` (the exe + the ONNX model files, no Python) that runs with **neither Rust nor Python** installed — just drop in your `config.toml` and run.

## Run (one step)

With VRChat open + OSC enabled:

```
cd C:\dev\vrc-translate-typhoon
cargo run --release
```

ASR loads in-process — no second process, no terminal to babysit. A small
status window opens:

- **Health dots** — Mic / STT / DeepL / VRChat.
- **Input level meter** + a big **Mute** toggle.
- **Latest result** — the Thai it heard and the JA/EN it sent, with latencies.
- **System-tray icon** — right-click for Show/Hide · Toggle mute · Quit.
  Closing the window (✕) hides it to the tray; use **Quit** to actually exit.

On a cold start the window shows *"loading Typhoon model…"* for under a second,
then *"listening — speak Thai."*

**Headless** (console-only, no window/tray): `cargo run --release -- --headless`

## Translation backend (DeepL vs Claude)

Set `mt_backend` in `config.toml`:

- **`deepl`** (default) — fast (~430 ms) and free. Good for clear sentences, but
  translates Thai idioms literally (e.g. `พี่น้อง` → "siblings" instead of
  "folks/everyone") and Japanese can over-interpret.
- **`claude`** — sends the utterance + recent context to Claude with a casual
  VRChat-register prompt; one call returns both JA + EN. Fixes the idiom/context
  errors DeepL can't. Needs `anthropic_key` set; small per-utterance cost.
  Defaults to `claude-haiku-4-5` (low latency) — set `claude_model` to
  `claude-sonnet-4-6` / `claude-opus-4-8` for higher quality (slower).

```toml
mt_backend   = "claude"
anthropic_key = "sk-ant-..."
claude_model  = "claude-haiku-4-5"
```

## Setup notes

- **Generating the ONNX model files** (`service/typhoon_export/*.onnx` + `vocab.txt`)
  is the only step that needs Python, and only once. It uses **Python 3.12**
  (NeMo pins numpy 1.26, which has no 3.14 wheel) in a venv at `service/.venv`:
  `py -3.12 -m venv .venv; .venv\Scripts\pip install --index-url https://download.pytorch.org/whl/cpu torch; .venv\Scripts\pip install -r requirements.txt; .venv\Scripts\python.exe export_onnx.py`
  (run from `service/`). Regenerate any time the upstream Typhoon checkpoint updates.
- GPU: not used — the in-process ASR runs on CPU only, already fast enough.
