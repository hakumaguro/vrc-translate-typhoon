# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Live Thai voice → JP/EN translation piped into the VRChat chatbox. A Rust app
captures the mic, segments speech, and orchestrates STT + translation + OSC.

STT runs **in-process** (`src/asr.rs`) via the `ort` crate (ONNX Runtime): a
Rust port of the Typhoon ASR model (a Thai-specialized streaming
FastConformer-Transducer), exported to ONNX and driven by a hand-written
transducer decode loop. Validated at 94% exact-transcript parity against the
original Python/NeMo model (see issue #3's resolution comment on the tracker
for methodology). Transducers don't hallucinate/loop on short clips the way
Whisper does, so no dedup logic is needed.

A **legacy build still exists** behind the `python-asr-fallback` Cargo
feature, which instead talks to a local Python service (`service/server.py`)
over HTTP — this is temporary migration scaffolding (issue #10 on the
tracker), kept only until the in-process ASR is validated on real usage, then
deleted entirely. Don't design new work around it continuing to exist.

## Commands

```bash
# Run the GUI app — default build, ASR in-process, no Python (opens status window + tray)
cargo run --release

# Legacy Python-service build (temporary, see "python-asr-fallback" above)
cargo run --release --features python-asr-fallback

# Headless mode — no window/tray
cargo run --release -- --headless

# Build only
cargo build --release

# Run the ASR module's unit tests (mel extraction, decode loop, vocab — no
# model files or audio needed)
cargo test

# DeepL latency benchmark (cold vs warm vs idle connection)
cargo run --release --example deepl_bench

# Package a standalone Windows bundle. Output in dist-bundle/. (Still bundles
# the old frozen Python service as of this writing — issue #8 on the tracker
# updates this to ship the ONNX model files instead.)
powershell -ExecutionPolicy Bypass -File package.ps1
```

Most verification is done by running the app and reviewing `translation_log.txt`
(per-utterance TH / primary / secondary blocks written to the working dir) rather
than automated tests. The one exception is `src/asr/`, which has real `cargo test`
unit tests for its pure logic — these don't need the ONNX model files or any
audio; end-to-end ASR correctness is still verified manually, the same as the
rest of the app.

### Generating the ASR model files

The default build reads `service/typhoon_export/{encoder,decoder_joint}-typhoon-asr-realtime.onnx`
and `vocab.txt` (~480MB total, gitignored — not committed) at startup. Regenerate
them with `service/export_onnx.py`, which needs **Python 3.12** (NeMo pins numpy
1.26, no 3.14 wheel) in a venv at `service/.venv`:

```bash
cd service
py -3.12 -m venv .venv
.venv\Scripts\pip install --index-url https://download.pytorch.org/whl/cpu torch
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python.exe export_onnx.py
```

This is the *only* thing that needs Python for the default build — the app
itself never touches it. (The `python-asr-fallback` build additionally needs
this same venv's full NeMo/torch runtime to actually run `server.py`.)

## Architecture

```
cpal mic → resample 16k → Silero VAD ─(utterance)→ Typhoon ASR (in-process, ort/ONNX Runtime)
                                                                  │ Thai text
DeepL/Claude TH→JA/EN ←──────────────────────────────────────────┘
   └→ VRChat OSC chatbox
```

**One process, by default.** `src/asr.rs::TyphoonAsr` loads two `ort::Session`s
(encoder, decoder/joint) at worker-thread startup and runs the whole
mel-spectrogram → encoder → greedy-decode → detokenize pipeline in-process — see
`src/asr/{mel,decode,vocab}.rs`. No Python, no second process, no HTTP.

Under `--features python-asr-fallback` only: the binary instead auto-launches a
Python service on startup (`src/service.rs`) and kills it on exit via a `Drop`
guard, talking to it over HTTP (`src/typhoon.rs`). Before launching it probes the
port: an already-running Typhoon service is reused; a *foreign* ASR service on the
same port (e.g. vrc-jp-scribe) is detected via `/health` and refused. This whole
path — `service.rs`, `typhoon.rs`, the `typhoon_url`-for-ASR usage, the UI's
Server status row + Start/Kill buttons — only compiles under that feature.

**Threading model** (`src/main.rs`): eframe owns the main thread for the UI; the
audio→STT→translate→OSC pipeline (`src/worker.rs::run`) runs on a spawned thread.
They communicate through `src/state.rs::Shared` — lock-free atomics for hot values
(mute flag, mic level RMS) so the audio callback never blocks, and a short-lived
`Mutex<Snapshot>` for the richer per-utterance state the UI reads each frame.

**Pipeline flow** (`src/worker.rs`):
1. `src/audio.rs` — cpal capture at the device rate, downmixed to mono, then
   `StreamResampler` (rubato) to 16 kHz.
2. `src/vad.rs::Segmenter` — Silero VAD in 512-sample (32 ms) chunks; emits a
   complete utterance after ~384 ms of silence, with pre-roll so the first phoneme
   isn't clipped. Tunables are consts at the top of the file.
3. `src/asr.rs::TyphoonAsr::transcribe` (default) or `src/typhoon.rs::Typhoon::transcribe`
   (`python-asr-fallback` only) — same `transcribe(&self, samples: &[f32]) -> Result<String>`
   seam either way; `worker.rs` doesn't need to know which one it's holding
   (see the `Stt` type alias at the top of `worker.rs`).
4. Translation via the `Translator` enum (see below).
5. `src/osc.rs::Vrc` — sends the `primary\nsecondary` two-line result to VRChat's
   OSC chatbox, plus typing indicators.

**Translation backends** (`src/mt.rs::Translator`) selected by `mt_backend` in config:
- `deepl` (`src/translate.rs`) — two parallel API calls (one per target language),
  fast and free.
- `claude` (`src/claude.rs`) — one Messages API call returns both languages with a
  casual VRChat-register system prompt; understands idioms/context DeepL misses.
  Falls back to DeepL per-utterance on any error so the chatbox never goes blank.
  Talks to `POST /v1/messages` over raw reqwest (no official Rust SDK).
- `nllb` (`src/nllb.rs`) — free/offline NLLB-200; runs *inside the same Python
  service* via `/translate`, no extra process or key. Lazily loaded on first call.
  Since the default build no longer auto-launches that service (ASR runs
  in-process now), `nllb` needs `service/server.py` started manually to work.
  Being retired outright (issue #9 on the tracker), not ported to Rust.

The worker keeps a rolling window of the last 3 Thai utterances and passes them as
translation context to disambiguate dropped subjects/idioms. "Thai-only" mode
(`Shared::translate_enabled`) skips translation and sends the raw Thai transcript.

## Config

`config.toml` (next to the exe, falling back to the cwd — see
`Config::load_default`). Copy `config.example.toml` to start. Holds `deepl_key`,
`anthropic_key`, `mt_backend`, target languages, `osc_addr`, `typhoon_url`, model
ids. Note: `claude_model` defaults to `claude-haiku-4-5` (low latency); switch to
`claude-sonnet-4-6` / `claude-opus-4-8` for quality.

`typhoon_url` is **not read by the default build's ASR** (which runs
in-process) — it's only used by the `python-asr-fallback` build, and by
`mt_backend = "nllb"` (which reaches the same local Python service's
`/translate` endpoint). Once NLLB is retired (issue #9), this field's only
remaining purpose is the fallback build.

`package.ps1` ships `config.example.toml` as the bundle's `config.toml` — never
bundle the real key-bearing `config.toml`.

⚠️ `config.toml` holds personal API keys and is gitignored. Keep keys only in your
local `config.toml`; never print, commit, or otherwise propagate them.
