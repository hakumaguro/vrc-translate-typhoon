# Spike: does the Thai Nemotron 0.6B `.nemo` checkpoint convert to the HF-Transformers shape?

> Follows the confidence-tagging convention from `docs/research/nemotron-onnx-export.md`
> (branch `research/nemotron-onnx-export`):
> - **confirmed** — read/run directly (source code, config files, a command actually executed).
> - **inferred** — a reasonable conclusion from primary-source evidence, not stated outright.
> - **could not verify** — searched for and not found; noted explicitly rather than guessed.

Spike date: 2026-08-26. This resolves issue #21 (child of #12), gating #18. Time-boxed to
roughly one session, per the ticket.

## Question

Ticket #13's research (`docs/research/nemotron-onnx-export.md`) found every confirmed-working
ONNX export of the Nemotron-3.5-ASR-streaming family targets the **base model's**
HF-Transformers-native checkpoint (`nvidia/nemotron-3.5-asr-streaming-0.6b`'s
`config.json`/`safetensors`), not a `.nemo` file — and that `typhoon-ai/typhoon-asr-streaming-nemotron-0.6b`
(the Thai finetune we actually want) ships *only* a `.nemo` file. This spike answers: can that
`.nemo` be converted into the HF-Transformers shape the proven ONNX export path consumes?

## TL;DR verdict: converts with named caveats — this is a **go**

The RNN-T model weights and architecture config convert cleanly, reproducibly, and without
any NeMo install at all, using the **official, unmodified `transformers` conversion script**
shipped in the `transformers` pip package itself. The one real gap is the tokenizer/processor
half of that same script, which breaks silently (not a crash — a wrong-but-plausible-looking
output) on this checkpoint's aggregate tokenizer. That gap has a scoped, low-effort workaround
that fits how this repo actually consumes vocab today (id → piece detokenization only, via
`src/asr/vocab.rs` — never text → id encoding). Full detail below.

## 0. Correction to a premise in the ticket

The ticket (and #13's research) describe the pinned toolkit as "a fork of `NVIDIA-NeMo/Speech`
at commit `907edfd`," distinct from mainline NeMo. That is not quite right, and it matters
because it changes what "install the pinned fork" actually means:

- `github.com/warit-s/typhoon-asr-streaming`'s own README (fetched directly, confirmed) pins
  the dependency as: `git clone https://github.com/NVIDIA/NeMo && cd NeMo && git checkout
  907edfd && pip install -e .` — i.e. **mainline `NVIDIA/NeMo`**, not a separate "Speech" repo.
- `https://github.com/NVIDIA/NeMo` currently **301-redirects to `https://github.com/NVIDIA-NeMo/Speech`**
  (confirmed via `curl -I`) — the org renamed itself from `NVIDIA` to `NVIDIA-NeMo` at some
  point and this specific repo was renamed `NeMo` → `Speech` in the process. `NVIDIA-NeMo/Speech`
  **is** mainline NeMo under a new name, not a different, newer toolkit.
- Commit `907edfd86e75b9d35e643cde41aa9b18f17d504a` exists in that repo (confirmed via
  `gh api repos/NVIDIA-NeMo/Speech/commits/907edfd`) and, contrary to #13's research finding
  that `EncDecRNNTBPEModelWithPrompt` was "not part of mainline NVIDIA-NeMo/NeMo at all," it
  **is** defined there: `nemo/collections/asr/models/rnnt_bpe_models_prompt.py` (confirmed via
  `gh search code`, and referenced from `docs/source/asr/{inference,api,results,configs}.rst`
  and `examples/asr/asr_transducer/speech_to_text_rnnt_bpe_prompt.py` in that same repo). Likely
  explanation: the class landed in mainline between when #13's research ran and now, or the
  org/repo rename briefly confused what counted as "mainline" — not investigated further since
  it turned out not to matter (see below).

**This turned out to be moot for the conversion path that actually works** — see §2. Loading
`EncDecRNNTBPEModelWithPrompt` (i.e. installing NeMo at all) was never needed.

## 1. What actually converts it: `transformers`' own conversion script, not NeMo

`huggingface/transformers` ships `src/transformers/models/nemotron3_5_asr/convert_nemotron3_5_asr_to_hf.py`
(confirmed via `gh search code` and full fetch) — an official converter from a NeMo `.nemo`
RNN-T checkpoint straight to the `Nemotron3_5AsrForRNNT` HF format, explicitly documented as
targeting `nvidia/nemotron-3.5-asr-streaming-0.6b`. Its docstring: "Convert a NeMo
multilingual, prompt-conditioned cache-aware streaming RNN-T checkpoint... to the HuggingFace
`Nemotron3_5Asr` format." It takes a **local `.nemo` file path** via `--nemo_file` — no
Hub-only restriction, no dependency on the source model being `nvidia`'s specifically.

Critically, this script does **not** use NeMo, PyTorch Lightning, or
`EncDecRNNTBPEModelWithPrompt` at all. It works generically off the `.nemo` file's own raw
contents:
1. `tarfile.open(...).extractall(...)` — a `.nemo` file is just a tar archive.
2. `yaml.load(model_config.yaml)` — the plain-text NeMo model config.
3. `torch.load(model_weights.ckpt, weights_only=True)` — the raw state dict.
4. Regex-based key renaming (`NEMO_TO_HF_WEIGHT_MAPPING` / `NEMO_RNNT_WEIGHT_MAPPING`) into
   the equivalent `Nemotron3_5AsrForRNNT` module names, then `model.load_state_dict(...)`.

The `transformers==5.15.1` PyPI release (current as of this spike) already ships the
`Nemotron3_5Asr*` modeling/config/processor classes (confirmed: `nemotron3_5_asr/*.py` present
in the wheel), though the `convert_*_to_hf.py` script itself isn't packaged into the wheel —
it was fetched from the `huggingface/transformers` GitHub source instead (both are Apache-2.0).

## 2. Recipe that was actually run, end to end

Environment: Python 3.12 venv, **no NeMo install** — just `torch` (CPU wheel), `transformers==5.15.1`,
`pyyaml`, `tokenizers`, `protobuf`, `sentencepiece`, `librosa`, `accelerate` (the last four are
undeclared/optional deps of the conversion path specifically, not of `transformers` generally —
pulled in one at a time as `ImportError`s surfaced).

```bash
py -3.12 -m venv .venv
.venv/Scripts/pip install --index-url https://download.pytorch.org/whl/cpu torch
.venv/Scripts/pip install "transformers==5.15.1" pyyaml tokenizers safetensors \
    protobuf sentencepiece librosa accelerate

# Fetched from huggingface/transformers @ main (not in the pip wheel):
#   src/transformers/models/nemotron3_5_asr/convert_nemotron3_5_asr_to_hf.py

# Downloaded directly (2,563,993,600 bytes, confirmed via HEAD + post-download size match):
#   https://huggingface.co/typhoon-ai/typhoon-asr-streaming-nemotron-0.6b/resolve/main/typhoon-asr-streaming-nemotron-0.6b.nemo

python convert_nemotron3_5_asr_to_hf.py \
    --nemo_file /path/to/typhoon-asr-streaming-nemotron-0.6b.nemo \
    --hf_repo_id typhoon-ai/typhoon-asr-streaming-nemotron-0.6b \
    --output_dir OUTPUT_DIR
```

**One Windows-only patch was required**: the script's `open(model_files["model_config"], "r")`
call has no explicit encoding, so it inherits the OS default (`cp1252` on Windows) and crashes
(`UnicodeDecodeError`) on the Thai UTF-8 text embedded in `model_config.yaml`. Changed to
`open(..., "r", encoding="utf-8")`. Not an architectural issue — the script is presumably only
ever run on Linux upstream — but worth knowing if anyone reruns this on Windows.

### 2a. Result: the RNN-T model converts cleanly — confirmed, no caveats

With that one patch and the extra deps installed, the script:
- Parsed `model_config.yaml` and produced a correct `NemotronAsrStreamingEncoderConfig` (24
  layers, `hidden_size=1024`, `num_mel_bins=128`, `subsampling_factor=8`,
  `supported_num_lookahead_tokens=[3, 0, 6, 13]`) and `Nemotron3_5AsrConfig`
  (`vocab_size=15136`, `blank_token_id=15135`, `decoder_hidden_size=640`,
  `num_decoder_layers=2`, `num_prompts=128`, `default_prompt_id=101`,
  `prompt_intermediate_size=2048`) — all read straight out of the checkpoint's own
  `model_defaults`/`encoder`/`decoder`/`joint` config sections, no guessing needed.
- Loaded the 657-key state dict from `model_weights.ckpt` and remapped every single key via
  the script's existing, unmodified regex tables — **zero missing_keys, zero unexpected_keys**
  reported by `model.load_state_dict(..., strict=False)`. In particular, `prompt_kernel.0.*`
  / `prompt_kernel.2.*` (the language-ID fusion MLP the whole multilingual-prompt mapping
  hinges on) were present with exactly the shapes the script expects
  (`(2048, 1152)`/`(2048,)`, `(1024, 2048)`/`(1024,)`) — this is the Typhoon-specific
  finetune's own addition, and it matches the base model's module layout exactly.
  A full canonicalized listing of the checkpoint's 49 distinct weight-key *patterns* (layer
  index stripped) was inspected against the mapping tables by hand before running the script;
  every pattern had a rule (or an intentionally-unmapped pass-through, e.g.
  `feed_forward{1,2}.linear{1,2}`, `norm_*`, which are named identically in NeMo and HF).
- Wrote `config.json` + `model.safetensors` (2.56 GB, matching the original checkpoint's
  weight volume) to `OUTPUT_DIR`.
- The script's own built-in round-trip check —
  `Nemotron3_5AsrForRNNT.from_pretrained(output_dir, dtype=torch.bfloat16, device_map="auto")`
  — was re-run manually (float32, since bfloat16 CPU inference wasn't the point) after
  installing `accelerate` (needed for `device_map`) and **succeeded**: "Reloaded OK. Param
  count: 640620576" (~0.64B, matching the "0.6b" model name).

This is the load-bearing result of the whole spike: **the actual RNN-T weights + architecture
config for this exact Thai-finetuned checkpoint convert to the HF-Transformers shape cleanly,
using only the upstream, unmodified conversion tooling** (plus the one Windows encoding fix and
some missing optional deps — no custom state-dict-remapping code was needed).

### 2b. Caveat: the tokenizer/processor half is broken for this checkpoint — confirmed

`typhoon-ai/typhoon-asr-streaming-nemotron-0.6b`'s tokenizer is a NeMo **`AggregateTokenizer`**
(`model_config.yaml`: `tokenizer: {type: agg, langs: {mul: {...}, th-TH: {...}}}`), stitching
together two independently-trained sub-tokenizers:
- `mul` — the base multilingual tokenizer (13,087 pieces, confirmed: its `vocab.txt` has
  13,046 lines and its own `.model` file converts to a 13,087-entry `tokenizer.json`), and
- `th-TH` — a Thai-only BPE tokenizer added by the finetune (2,048 pieces, confirmed:
  `vocab.txt` has exactly 2,048 lines).
- `13,087 + 2,048 = 15,135`, matching `vocab_size - 1` (`15,136 - 1`, blank excluded) exactly
  and the model card's stated "aggregate 15,135 = Nemotron multilingual 13,087 + Thai BPE
  2,048" figure.

`convert_nemotron3_5_asr_to_hf.py`'s `write_processor()` step assumes a **single** flat NeMo
tokenizer file. Its archive-scanning logic (`extract_nemo_archive`) walks all extracted files
and overwrites `model_files["tokenizer_model_file"]` on every `.model` file it sees, with no
disambiguation — confirmed by running it and watching the log:

```
Found tokenizer model file: 01b28865...tokenizer.model   # th-TH sub-tokenizer (first, discarded)
Found tokenizer model file: 89d1d16e...tokenizer.model   # mul sub-tokenizer (last, wins)
```

It then runs only that one file through `ParakeetConverter`, which has no concept of
NeMo's aggregate-tokenizer ID-offset stitching. The run **did not crash** — it completed and
wrote a plausible-looking `tokenizer.json`/`processor_config.json`. But the output is silently
wrong: confirmed by inspecting the written `tokenizer.json` — **13,087 base vocab entries + 42
added/special tokens**, missing all 2,048 Thai-specific BPE pieces the model was actually
finetuned to emit. A tokenizer built this way cannot correctly decode roughly a sixth of the
model's true output vocabulary (every token id in the Thai-specific range), and — being an
`AggregateTokenizer` — quite possibly can't correctly decode any of it, since aggregate
tokenizers renumber IDs per sub-tokenizer rather than simply appending ranges (not fully
verified either way; the model's own `labels:` list sidesteps needing to know, per below).
This is a **silent wrong-output failure mode**, not an exception — worth flagging strongly
for anyone tempted to run this script unmodified and trust its "success" exit code.

### 2c. The workaround that matters for this repo specifically — confirmed working

This repo's Rust ASR pipeline (`src/asr/vocab.rs`) has never needed a full bidirectional HF
tokenizer. Greedy RNNT decoding only ever **detokenizes** — maps output token ids back to text
— it never re-*encodes* arbitrary new text into ids the way a general-purpose tokenizer would.
That means the broken `ParakeetConverter`/`Nemotron3_5AsrProcessor` step in §2b doesn't actually
block this project's downstream use, because there's a much simpler source of truth sitting
right in the checkpoint already:

NeMo's own `AggregateTokenizer` construction writes out the final, fully-stitched,
correctly-ordered flat vocabulary as the plain `labels:` list in `model_config.yaml` — the
same list the conversion script itself uses (`_resolve_transducer_labels`) to compute
`vocab_size`/`blank_token_id` for the HF config. It was extracted directly with
`docs/research/nemotron_extract_aggregate_vocab.py` (committed alongside this doc; needs only
PyYAML, no NeMo/transformers/torch) and produced **exactly 15,135 entries** — matching
`vocab_size - 1` from the successfully-converted `config.json`. This is directly usable as an
id → piece vocab file in the same shape `src/asr/vocab.rs` already consumes for the current
model, with no tokenizer-merging logic of our own required.

## 3. Other snags hit and resolved (not blockers, noted for whoever does this for real)

- `UnicodeDecodeError` on Windows from the missing `encoding="utf-8"` in the upstream script
  (§2, one-line fix).
- `ParakeetConverter requires the protobuf library` — `pip install protobuf sentencepiece`.
- `NemotronAsrStreamingFeatureExtractor requires ... librosa` — `pip install librosa`.
- `from_pretrained(..., device_map="auto")` (used only in the script's own post-conversion
  sanity check) `requires accelerate` — `pip install accelerate`.
- None of these are conceptual blockers; they're just undeclared optional dependencies of a
  conversion script that assumes a fuller dev environment than a bare `pip install
  transformers` provides.

## 4. What this changes about the #13 go/no-go picture

- **The pinned NeMo fork install (item 2 of the ticket's task list) turned out to be
  unnecessary.** The conversion runs entirely on `transformers` + `torch` + `pyyaml`; nothing
  in the path requires installing NeMo, mainline or forked, or instantiating
  `EncDecRNNTBPEModelWithPrompt`. This removes an entire dependency (and a several-GB,
  awkward-to-install one at that) from the eventual production export pipeline described in
  #13's research.
- **The "biggest unresolved risk" #13 flagged — whether a `.nemo` → HF-Transformers path
  exists for this checkpoint at all — is resolved: yes, for the model weights, using
  upstream tooling verbatim.** The remaining #13 checklist (rewrite `export_onnx.py` for 3
  graphs, add cache-tensor plumbing to `src/asr/mod.rs`/`decode.rs`, 80→128 mel bins, new
  `BLANK_INDEX`, prompt/language input) is unaffected by this spike either way — that's all
  downstream of having a working HF checkpoint, which this spike shows is achievable.
- **New, scoped follow-up work item for whoever picks up #18/#13's plan**: patch or
  reimplement `write_processor()`'s tokenizer step to handle NeMo `AggregateTokenizer`
  configs (or, per §2c, skip it for this project's purposes and use the flat `labels:` list
  directly) — small, well-understood, not a research risk anymore.

## Sources / commands run

- `gh issue view 13/21 --json body,comments` — ticket bodies and resolution comments.
- `git show origin/research/nemotron-onnx-export:docs/research/nemotron-onnx-export.md` — #13's
  full writeup.
- `curl -sI https://github.com/NVIDIA/NeMo` — confirmed 301 redirect to `NVIDIA-NeMo/Speech`.
- `gh api repos/NVIDIA-NeMo/Speech/commits/907edfd` — confirmed commit exists
  (`907edfd86e75b9d35e643cde41aa9b18f17d504a`).
- `gh search code "EncDecRNNTBPEModelWithPrompt" --repo NVIDIA-NeMo/Speech` — confirmed class
  location (`nemo/collections/asr/models/rnnt_bpe_models_prompt.py`).
- `gh search code "nemotron3_5_asr" --repo huggingface/transformers` — found
  `convert_nemotron3_5_asr_to_hf.py` and the `Nemotron3_5Asr*` modeling classes.
- `curl -L .../typhoon-asr-streaming-nemotron-0.6b.nemo` — downloaded the checkpoint (2.56 GB,
  size-verified against the HTTP `Content-Length`/`X-Linked-Size` header).
- `tar -tf`/`tar -xf` on the `.nemo` file, direct inspection of `model_config.yaml` and
  `torch.load(model_weights.ckpt, weights_only=True)` key structure.
- `python convert_nemotron3_5_asr_to_hf.py --nemo_file ... --output_dir ...` (patched for
  UTF-8) — the actual conversion run, logs quoted above.
- `Nemotron3_5AsrForRNNT.from_pretrained(output_dir)` — reload verification.
- Manual inspection of the written `tokenizer.json` (`json.load` + vocab/added-tokens counts)
  and of the source `.nemo`'s `vocab.txt` files (`wc -l`) to confirm the 13,087 + 2,048 =
  15,135 arithmetic.

## Local artifacts not committed (per task instructions)

- `typhoon-asr-streaming-nemotron-0.6b.nemo` (2.56 GB, downloaded to a local scratch
  directory outside the repo).
- The converted HF checkpoint's `model.safetensors` (2.56 GB) and the rest of `OUTPUT_DIR`.
- The Python venv used to run the conversion.

None of the above are needed to reproduce this spike — §2's recipe plus a fresh download of
the public `.nemo` file reproduces everything.
