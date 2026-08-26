"""Extract the flat id->piece vocabulary directly from a NeMo .nemo archive's
own model_config.yaml `labels:` list. Copied from issue #21's spike
(docs/research/nemotron_extract_aggregate_vocab.py on branch
spike/nemotron-checkpoint-conversion) for reproducing the conversion in #18.

Usage:
    python extract_aggregate_vocab.py path/to/checkpoint.nemo output_vocab.txt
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
