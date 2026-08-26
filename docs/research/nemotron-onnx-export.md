# ONNX export feasibility: migrating to `typhoon-asr-streaming-nemotron-0.6b`

> Follows the confidence-tagging convention established in
> `docs/research/pure-rust-asr-feasibility.md`:
> - **confirmed** — read directly from a primary source (official docs, source code,
>   a repo's own config file, a model card, a maintainer's own words in an issue thread).
> - **inferred** — a reasonable conclusion from primary-source evidence, but not stated
>   outright by that source.
> - **could not verify** — searched for and not found; noted explicitly rather than
>   guessed.

Research date: 2026-08-26. Note: the source files cited under "existing pipeline" below
were read from the main checkout at `C:\dev\vrc-translate-typhoon` — the worktree this
research ran in (`agent-a2abf4a87bc26bc5c`) is pinned to an older commit that predates
the in-process ASR migration and does not contain `src/asr/` or `service/export_onnx.py`.
Line numbers refer to the main checkout's current state as of this research date and may
drift.

---

## What the existing pipeline assumes

The current shipped model (`typhoon-ai/typhoon-asr-realtime`) is exported and driven as a
**non-streaming, cache-free, single-layer-LSTM-decoder RNNT**, in two ONNX graphs with no
cache tensors and no prompt/language input anywhere. Every assumption below would need to
be revisited for the Nemotron-based model — that's the whole point of this document.

- `service/export_onnx.py:19-23` loads the model generically —
  `nemo_asr.models.ASRModel.from_pretrained("typhoon-ai/typhoon-asr-realtime", map_location="cpu")`
  — then calls a single `model.export("typhoon_export/typhoon-asr-realtime.onnx")`
  (`service/export_onnx.py:38`) with no export-config options set. No cache/streaming
  toggle, no prompt handling, no chunk-size selection: the script is a thin, generic
  wrapper around whatever `.export()` does for the loaded class.
- `src/asr/mod.rs:42-49` hard-codes the two output filenames it expects
  (`encoder-typhoon-asr-realtime.onnx`, `decoder_joint-typhoon-asr-realtime.onnx`),
  `ENCODER_DIM = 512`, `HIDDEN_DIM = 640`, `VOCAB_PLUS_BLANK = 2049`.
- `src/asr/mod.rs:107-128` (`run_encoder`): one call per *whole utterance* — inputs are
  just `audio_signal` (`[1, 80, T]`) and `length` (`[1]`); outputs `outputs` and
  `encoded_lengths`. **No cache tensors of any kind are passed in or read back out** —
  this is a fully offline, non-streaming encoder call.
- `src/asr/mod.rs:133-174` (`run_decode`): the decoder/joint ONNX graph's inputs are
  `encoder_outputs`, `targets` (int32 token), `target_length`, and two LSTM state tensors
  `input_states_1`/`input_states_2` each shaped `[1, 1, HIDDEN_DIM]` — i.e. a
  **single-layer** LSTM prediction network. Outputs are `outputs` (joint logits),
  `output_states_1`, `output_states_2`.
- `src/asr/decode.rs:12-13,20-53`: the greedy RNNT decode loop threads exactly one `(h, c)`
  pair of length `HIDDEN_DIM` across the whole utterance, `BLANK_INDEX = 2048` is a fixed
  module constant equal to `vocab_size` (`VOCAB_PLUS_BLANK - 1`), and
  `MAX_SYMBOLS_PER_STEP = 10`. Ported directly from NeMo's
  `GreedyRNNTInfer._greedy_decode` (comment at `src/asr/decode.rs:1-7`, citing NeMo's
  `rnnt_greedy_decoding.py`). No cache/prompt input exists anywhere in this loop.
- `src/asr/mel.rs:12-19`: log-mel extraction is a **whole-utterance, offline** computation
  (`N_MELS = 80`, `N_FFT = 512`, `HOP_LENGTH = 160`, `WIN_LENGTH = 400`, `PREEMPH = 0.97`),
  ported from NeMo's `AudioToMelSpectrogramPreprocessor`/`FilterbankFeatures` — comment at
  `src/asr/mel.rs:1-9`. It is not chunked/streaming; `mel::extract` is called once per
  VAD-segmented utterance from `src/asr/mod.rs:97`.

**Summary:** the whole pipeline is architected around "VAD emits one complete utterance →
one offline encoder pass → one greedy decode pass with a single small LSTM state," with
zero provision for cache tensors, chunked streaming, or any prompt/language conditioning
input. The Nemotron-based model requires all three of those things, as sections A-C below
establish.

---

## A. `typhoon-ai/typhoon-asr-streaming-nemotron-0.6b` (the Thai checkpoint)

- File listing (`hf://models/typhoon-ai/typhoon-asr-streaming-nemotron-0.6b`, fetched
  directly): exactly `.gitattributes`, `LICENSE`, `README.md`, and
  `typhoon-asr-streaming-nemotron-0.6b.nemo` (2,563,993,600 bytes). **No `.onnx` file, no
  export script, no safetensors/config.json, no mention of ONNX anywhere in the
  README.** — confirmed.
- Per the README's "At a glance" table (confirmed, quoted verbatim):
  - Architecture: "FastConformer-Transducer (RNN-T), cache-aware streaming,
    prompt-conditioned"
  - NeMo class: **`EncDecRNNTBPEModelWithPrompt`**
  - Tokenizer: aggregate 15,135 = Nemotron multilingual 13,087 + Thai BPE 2,048 (extends,
    not replaces, the base tokenizer)
  - Language prompt: **required**, `target_lang="th-TH"`
  - Latency knob: `chunk_size` × 80 ms → 1040 / 480 / 80 ms
- Usage snippet in the README (confirmed, quoted):
  ```python
  model = nemo_asr.models.ASRModel.restore_from(
      "typhoon-asr-streaming-nemotron-0.6b.nemo", map_location="cuda")
  model.eval()
  model.set_inference_prompt("th-TH")          # required (prompt-conditioned)
  model.decoding.set_strip_lang_tags(True)     # strip the <xx-XX> tag from output
  ```
  and it states usage "**Requires** NVIDIA NeMo with cache-aware streaming and
  `EncDecRNNTBPEModelWithPrompt` support (see the [project repo] for the pinned commit
  and the full streaming loop / server / demo)" — i.e. this is explicitly *not* assumed to
  work against a stock/mainline NeMo install.
- The linked project repo (`github.com/warit-s/typhoon-asr-streaming`) pins **NeMo source
  commit `907edfd`** as an editable install — confirmed via direct fetch of that repo's
  README. No mention of "export", "onnx", "to_onnx", or ".onnx" was found anywhere in that
  repo's README — confirmed (absence noted directly). Two patches exist under `patches/`
  but the README states they are needed "only to re-train a model or rebuild a 0.6B
  n-gram," not for inference — confirmed.

## B. `nvidia/nemotron-3.5-asr-streaming-0.6b` (the base model)

This repo ships the model in **two independent, complete serializations** — a NeMo `.nemo`
checkpoint (`nemotron-3.5-asr-streaming-0.6b.nemo`, 2.37 GB) *and* an HF
Transformers-native checkpoint (`config.json`, `model.safetensors`, `tokenizer.json`,
`processor_config.json`, `generation_config.json`), plus a `q8_0.gguf` for
NeMo-Speech.cpp — confirmed from the repo's file listing.

- `config.json` (fetched directly, confirmed):
  ```json
  "architectures": ["Nemotron3_5AsrForRNNT"],
  "blank_token_id": 13087,
  "decoder_hidden_size": 640,
  "num_decoder_layers": 2,
  "max_symbols_per_step": 10,
  "num_prompts": 128,
  "default_prompt_id": 101,
  "vocab_size": 13088,
  "encoder_config": {
    "hidden_size": 1024, "num_hidden_layers": 24, "num_mel_bins": 128,
    "subsampling_factor": 8, "sliding_window": 57,
    "default_num_lookahead_tokens": 3,
    "supported_num_lookahead_tokens": [3, 0, 6, 13]
  }
  ```
  Note `blank_token_id: 13087 == vocab_size - 1` — the same "blank = vocab_size" convention
  `src/asr/decode.rs`'s `BLANK_INDEX` already uses, just a different number. Note also
  **`num_decoder_layers: 2`**, vs. the current model's implicit single LSTM layer (state
  shape `[1, 1, 640]` in `src/asr/mod.rs:142-145`) — the new decoder state is twice as
  large per direction. `max_symbols_per_step: 10` matches the current constant's value
  (likely coincidence — same NeMo/RNNT-family default — not evidence the two models share
  more than that default).
- `processor_config.json` (fetched directly, confirmed): feature extractor is
  `NemotronAsrStreamingFeatureExtractor` with `feature_size: 128` (i.e. **128 mel bins**,
  not the current model's 80), `n_fft: 512`, `hop_length: 160`, `win_length: 400`,
  `preemphasis: 0.97`, `sampling_rate: 16000` — same FFT/hop/window/preemphasis constants
  `src/asr/mel.rs` already uses, but a wider mel filterbank. `prompt_dictionary` maps
  locale strings to integer prompt ids, e.g. `"th-TH": 32`, `"en-US": 0`, `"auto": 101`
  (matching `default_prompt_id: 101` in `config.json`).
- README "Model Architecture" section (confirmed, quoted/paraphrased): "FastConformer
  encoder processes audio into an acoustic embedding of shape (D=1024, T). Language
  Encoding expands a 128-dim one-hot language vector across the time axis → (K=128, T)...
  Concatenation along the feature axis → fused tensor (D+K, T). Projection layer maps the
  fused features to the RNNT decoder." **This is the concrete answer to what
  "prompt-conditioned" means for this model: the language prompt is a fixed-size one-hot
  vector fused into the acoustic features via concatenation + a learned projection, not a
  text/token prefix fed into the decoder** — confirmed, directly from the model card's own
  architecture description.
- Streaming/cache knob (README, confirmed): `att_context_size = {left, right}` in 80 ms
  frames; chunk sizes 80/160/320/560/1120 ms correspond to `att_context_size`
  `[56,0]`/`[56,1]`/`[56,3]`/`[56,6]`/`[56,13]` respectively — i.e. streaming is a
  **runtime-selectable knob on a cache-aware encoder**, not baked into separate model
  files, when running via NeMo's own streaming inference script
  (`NeMo/examples/asr/asr_cache_aware_streaming/speech_to_text_cache_aware_streaming_infer.py`,
  linked from the README).
- Transformers-side streaming API (README code sample, confirmed): the HF `AutoProcessor`
  exposes `set_num_lookahead_tokens`, `streaming_latency_ms`,
  `num_samples_first_audio_chunk`, `num_mel_frames_per_audio_chunk`, and the model's
  `generate()` is driven chunk-by-chunk via a Python generator yielding `input_features`
  — confirming the chunked/cache-aware nature is a first-class, documented part of both
  the NeMo and Transformers APIs for this model, not an incidental implementation detail.
- No ONNX file, export script, or ONNX mention anywhere in this repo's README or configs
  — confirmed (absence noted directly).

## C. NeMo/community ONNX export support for this architecture family

**Mainline NeMo's generic cache-aware export path exists, is opt-in, and has
primary-source-documented unresolved bugs — even before touching the Nemotron/prompt
specifics:**

- The `Exportable` mixin (`nemo/core/classes/exportable.py`, fetched directly) is the
  generic interface (`input_example()`, `list_export_subnets()`, `_prepare_for_export()`,
  `set_export_config()`); it contains **no cache-specific logic itself** — that lives in
  model/encoder subclasses — confirmed.
- NVIDIA's own "Exporting NeMo Models" guide documents the opt-in knob explicitly: cache
  support for ASR is *off by default* and must be turned on via
  `model.set_export_config({'cache_support': 'True'})` before `.export()`, or
  `--export-config cache_support=True` when using `scripts/export.py` — confirmed
  ([docs.nvidia.com/nemo-framework/user-guide/24.09/nemotoolkit/core/export.html](https://docs.nvidia.com/nemo-framework/user-guide/24.09/nemotoolkit/core/export.html)).
  This confirms cache-aware streaming Conformer ONNX export is a real, NVIDIA-documented
  code path in mainline NeMo — but a non-default one.
- That opt-in path has known, still-unresolved issues, filed directly against
  NVIDIA-NeMo/NeMo:
  - **Issue #6381**, "Onnx export of cache aware conformer fails" (opened 2023): the model
    exports without error, but running the exported graph in ONNX Runtime throws
    `[ONNXRuntimeError] : 6 : RUNTIME_EXCEPTION : Non-zero status code returned while
    running Reshape node... i < input_shape.NumDimensions() was false. The dimension with
    value zero exceeds the dimension size of the input tensor.` The reporter also flagged
    unnecessary transpose ops on the cache tensors. **Closed as "not planned"** — never
    fixed upstream — confirmed:
    [github.com/NVIDIA-NeMo/NeMo/issues/6381](https://github.com/NVIDIA-NeMo/NeMo/issues/6381).
  - **Issue #5867**, "Cache-aware Conformer Encoder has high latency with ONNX runtime":
    export succeeds and produces `cache_last_channel`/`cache_last_time`-style cache
    tensors as graph I/O, but ONNX Runtime measured 2-3x slower than the PyTorch model,
    with cache latency growing linearly over time (suggesting the cache isn't being
    truncated/reset correctly at inference time in the ONNX path). Thread has no confirmed
    maintainer fix — confirmed:
    [github.com/NVIDIA-NeMo/NeMo/issues/5867](https://github.com/NVIDIA-NeMo/NeMo/issues/5867).
  - Net: even the "plain" cache-aware Conformer (no prompt, not the newer Nemotron
    variant) has multiple, primary-source-documented correctness and performance problems
    in its official ONNX export path.
- **`EncDecRNNTBPEModelWithPrompt` — the class Typhoon's checkpoint actually needs — is
  not part of mainline NVIDIA-NeMo/NeMo at all.** It's documented at
  `docs.nvidia.com/nemo/speech` (the **NVIDIA-NeMo/Speech** GitHub repo), alongside
  `EncDecHybridRNNTCTCBPEModelWithPrompt` — a distinct, newer, actively-developed toolkit
  specifically for this model family — confirmed by direct fetch of that documentation
  site's model-class listing. Its `inference.html` and `featured_models.html` pages
  contain **zero occurrences of "onnx", "export", or "TorchScript"** anywhere — confirmed
  by direct fetch and text search of both pages. This research found **no primary source,
  positive or negative, confirming whether `.export()` / `set_export_config()` even runs**
  against `EncDecRNNTBPEModelWithPrompt` — could not verify.
- **Independent, real-world confirmation that ONNX export of *this exact architecture
  family* (cache-aware, prompt-conditioned Nemotron 3.5 streaming) has been done
  successfully, more than once:**
  - HF discussion thread
    [nvidia/nemotron-3.5-asr-streaming-0.6b, discussion #1](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b/discussions/1)
    ("Can i export onnx models and use it in sherpa-onnx"): an NVIDIA staff member
    (`@Amargolin`) did not confirm or deny ONNX exportability (model was "still WIP" at
    the time). Community members did it anyway: `@altunenes` published a working ONNX
    export plus a Rust demo
    ([altunenes/parakeet-rs](https://github.com/altunenes/parakeet-rs)), and
    `@csukuangfj` (a sherpa-onnx maintainer) confirmed sherpa-onnx support landed:
    "Supported now in the master" — confirmed (direct quotes from the thread).
  - k2-fsa/sherpa-onnx ships an **official** export script,
    `scripts/nemo/nemotron-3.5-asr-streaming-0.6b/export_onnx.py`, used to produce
    cache-aware, chunk-size-specific ONNX models (e.g. a 560 ms build corresponds to
    `att_context_size=[56,6]`), consumable via sherpa-onnx's `OnlineRecognizer` as a
    `nemo_transducer` model type with a `prompt_index` runtime parameter for language
    selection — confirmed (published pre-converted models on HF, e.g.
    `Masterx/sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-2026-06-11`, and search
    results referencing the script's path and behavior).
  - [codavidgarcia/nemotron-3.5-asr-streaming-onnx](https://github.com/codavidgarcia/nemotron-3.5-asr-streaming-onnx)
    (independent, third-party): exports from the **HF Transformers checkpoint**
    (`transformers.models.nemotron3_5_asr`, `transformers>=5.13.0`) — not the `.nemo`
    file — into **three** ONNX graphs: `encoder_{ms}ms[_first].onnx`, `decoder.onnx`,
    `joiner.onnx`. Per that repo's README (fetched directly): cache state is **~96
    tensors** — "56 left-context attention K/V frames per layer (24 layers)" plus
    subsampling-Conv2d and conformer depthwise-conv left-context caches, all threaded as
    positional ONNX graph inputs/outputs; the decoder is "embedding + 2-layer LSTM"
    (matching `config.json`'s `num_decoder_layers: 2`); the joiner is
    `logits = Linear(relu(enc + dec))`; the language prompt is **baked into the graph per
    export** as a fixed 128-dim one-hot vector fused by a "prompt_projector" — i.e. this
    exporter produces one encoder graph *per language*, rather than exposing prompt
    selection as a runtime ONNX input. Self-reported WER 0.0137 vs. the original PyTorch
    model, 3.8x realtime on CPU — not independently verified by this research.
  - **All three of these confirmed, working exports start from the HF Transformers-native
    checkpoint of the base multilingual model, not from a `.nemo` file, and not from the
    Typhoon Thai-adapted checkpoint.**
- **The gap that matters most for this migration:** `typhoon-ai/typhoon-asr-streaming-nemotron-0.6b`
  ships *only* a `.nemo` file using the NeMo-Speech-toolkit-only
  `EncDecRNNTBPEModelWithPrompt` class — not the `Nemotron3_5AsrForRNNT` Transformers class
  every successful community ONNX export actually targets. This research searched for a
  NeMo `.nemo` → HF Transformers safetensors conversion script for this specific model
  pairing and **did not find one** — NVIDIA does document a generic "Community Model
  Converter Development Guide" template/process for checkpoint conversion in general, but
  no ready-made converter for this exact class pair was found — could not verify /
  genuine gap, not an oversight in this research.

---

## Verdict: Exportable with changes

Not "exportable as-is" (the current `export_onnx.py`/`decode.rs` approach doesn't apply at
all — wrong number of graphs, wrong tensor shapes, no cache/prompt handling), and not "not
practically exportable" either — real, independently-reproduced ONNX exports of this exact
architecture family exist (sherpa-onnx, two other community projects) and are runnable in
production-style streaming recognizers today. But the changes required are substantial,
not incremental, and there's a real open question this research could not resolve.

**Concrete changes needed:**

1. **Resolve the checkpoint-format gap first (the biggest unknown, and where a
   time-boxed spike should start).** Every confirmed successful ONNX export in section C
   started from the HF Transformers-native checkpoint of the *base* model
   (`nvidia/nemotron-3.5-asr-streaming-0.6b`'s `safetensors`/`config.json`), not a `.nemo`
   file, and none of them touched the Typhoon Thai-adapted checkpoint. Before any
   encoder/decoder work starts, someone needs to establish whether (a)
   `EncDecRNNTBPEModelWithPrompt.export()` (with `set_export_config({'cache_support':
   True})`) works at all directly against Typhoon's `.nemo` file — untested, no primary
   source found either way — or (b) Typhoon's `.nemo` weights can be copied into a
   `Nemotron3_5AsrForRNNT` state dict and then run through sherpa-onnx's or
   codavidgarcia's existing exporter — no such conversion script was found to exist.

2. **Rewrite `export_onnx.py`** to either call the mainline-documented
   `set_export_config({'cache_support': 'True'})` + `.export()` path (untested against
   this specific class), or reimplement a from-scratch exporter modeled on sherpa-onnx's/
   codavidgarcia's approach: 3 graphs (encoder/decoder/joiner) instead of 2, at a
   specifically chosen, baked-in chunk size (e.g. `att_context_size=[56,6]` for 560 ms).

3. **Rewrite the encoder side of `src/asr/mod.rs`/`decode.rs`.** `run_encoder` currently
   makes one call per whole VAD-segmented utterance with zero cache state
   (`src/asr/mod.rs:107-128`). The new model needs a per-chunk loop threading ~96 cache
   tensors (per-layer attention K/V left-context across 24 encoder layers, plus
   subsampling/depthwise-conv left-context caches, per codavidgarcia's report) as both
   inputs and outputs across chunks — new state-management plumbing, and probably new
   coordination with `src/vad.rs`/`src/worker.rs` since "segment a whole utterance via
   VAD, then transcribe it offline" (today's design) would need to become genuine chunked
   streaming, or the model run in a "flush the cache per utterance, replay as a
   fixed-size-chunk batch" mode.

4. **Rewrite the decoder/joint side.** LSTM state doubles from `[1, 1, 640]` to
   `[num_decoder_layers=2, 1, 640]` per `config.json`. `BLANK_INDEX` (currently the fixed
   constant `2048`) becomes `13087`; `MAX_SYMBOLS_PER_STEP` should be read from the new
   model's config rather than assumed to still be `10` by coincidence (it happens to match
   today, per `config.json`, but that's the base multilingual model's config, not a
   confirmed property of the Thai checkpoint).

5. **Add a prompt/language-ID input.** Thai = prompt id `32` in
   `processor_config.json`'s `prompt_dictionary` (base-model numbering — Typhoon's
   checkpoint, which *extends* the tokenizer, may or may not preserve this exact id;
   unconfirmed). Architecturally this fuses into the *encoder* as a one-hot vector
   concatenated + projected into the acoustic features (README's own description, section
   B) — not a decoder-side token — so it's an encoder-graph change, not a decode-loop
   change. For a Thai-only deployment, codavidgarcia's "bake the language into the graph
   at export time" approach is actually simpler than exposing it as a runtime input.

6. **Rewrite `mel.rs`'s mel-bin count** from 80 to 128 (`num_mel_bins`/`feature_size: 128`
   in the new configs); FFT/hop/window/preemphasis constants appear unchanged
   (`n_fft=512`, `hop_length=160`, `win_length=400`, `preemphasis=0.97`,
   `sampling_rate=16000` match today's `src/asr/mel.rs` constants).

**Effort estimate: multi-week research + engineering project, not a few days of
prototyping.** It is a plausible path — unlike a genuinely unexportable architecture —
because the base model has real, working, independently-reproduced ONNX exports (three
separate community efforts, one of them an official sherpa-onnx script). But none of that
prior art has touched the actual Typhoon Thai `.nemo` checkpoint, cache-aware streaming
plumbing in `decode.rs`/`worker.rs` would be substantially larger than what exists today,
and the checkpoint-format mismatch (Typhoon ships `.nemo`-only via a NeMo-Speech-toolkit
class; every working exporter found targets the sibling Transformers-format checkpoint of
the base model) is a real, unquantified risk. **Recommend a 1-2 day time-boxed spike**
specifically on "can `EncDecRNNTBPEModelWithPrompt`'s Thai `.nemo` checkpoint be exported
or converted at all" (item 1 above) before committing to the rest of this list — if that
spike fails, this migration is effectively blocked on upstream tooling that doesn't yet
exist for this specific checkpoint, regardless of how well-trodden the base model's export
path is.
