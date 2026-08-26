"""Extract the flat id->piece vocabulary this repo's src/asr/vocab.rs needs, directly
from a NeMo .nemo archive's own model_config.yaml `labels:` list.

Why this exists: the official `transformers` conversion script
(transformers/models/nemotron3_5_asr/convert_nemotron3_5_asr_to_hf.py) rebuilds the HF
tokenizer via ParakeetConverter, which assumes a single flat NeMo tokenizer file.
Typhoon's `typhoon-asr-streaming-nemotron-0.6b.nemo` checkpoint instead uses NeMo's
AggregateTokenizer (`tokenizer.type: agg` in model_config.yaml), composing a base
multilingual sub-tokenizer (~13,087 pieces) with a separate Thai-only BPE sub-tokenizer
(2,048 pieces). The conversion script's file-discovery logic and ParakeetConverter both
silently pick one sub-tokenizer's `.model` file (in practice, the base multilingual one)
instead of erroring, producing a truncated ~13k-entry tokenizer.json/processor_config.json
that is missing all of the Thai-specific subword pieces -- even though the RNN-T model
itself converts and reloads perfectly with a full 15,136-class (15,135 + blank) output
layer. See docs/research/nemotron-checkpoint-conversion-spike.md for the full writeup.

This script sidesteps that gap entirely for our use case: this repo's Rust ASR pipeline
only ever *decodes* model output token ids to text (greedy RNNT decode -> detokenize,
see src/asr/vocab.rs) -- it never needs to re-*encode* arbitrary new text into token
ids the way a general-purpose HF tokenizer would. NeMo's own AggregateTokenizer
construction already writes out the correctly-ordered, fully-stitched flat vocabulary
as the `labels:` list in the .nemo's model_config.yaml, so we can read it directly and
skip ParakeetConverter/the HF processor altogether.

Verified against the real checkpoint (2026-08-26): produces exactly 15,135 entries,
matching `vocab_size - 1` in the converted HF config (blank_token_id = 15135 is the
implicit extra class, same "blank = vocab_size" convention src/asr/decode.rs already
uses for the current model).

Usage:
    python nemotron_extract_aggregate_vocab.py path/to/checkpoint.nemo output_vocab.txt

Requires only PyYAML (no NeMo, no transformers, no torch).
"""

import sys
import tarfile

import yaml


def extract_labels(nemo_path: str) -> list[str]:
    with tarfile.open(nemo_path, "r") as tar:
        member = next(m for m in tar.getmembers() if m.name.endswith("model_config.yaml"))
        f = tar.extractfile(member)
        assert f is not None
        config = yaml.load(f.read().decode("utf-8"), Loader=yaml.FullLoader)
    labels = config.get("labels")
    if not labels:
        labels = config.get("joint", {}).get("vocabulary")
    if not labels:
        raise ValueError("No `labels` or `joint.vocabulary` found in model_config.yaml")
    return labels


def main() -> None:
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    nemo_path, out_path = sys.argv[1], sys.argv[2]
    labels = extract_labels(nemo_path)
    with open(out_path, "w", encoding="utf-8") as out:
        for piece in labels:
            out.write(f"{piece}\n")
    print(f"Wrote {len(labels)} vocab entries to {out_path}")


if __name__ == "__main__":
    main()
