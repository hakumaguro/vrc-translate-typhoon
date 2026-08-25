# Third-party notices

## Typhoon ASR (speech recognition model)

This app bundles model weights derived from **Typhoon ASR Realtime**
(`typhoon-ai/typhoon-asr-realtime`), a Thai-specialized streaming
FastConformer-Transducer speech recognition model published by
[OpenTyphoon](https://opentyphoon.ai) / SCB 10X.

- Source: https://huggingface.co/typhoon-ai/typhoon-asr-realtime
- License: [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)
- Changes made: exported from the original `.nemo` checkpoint to ONNX format
  (encoder and decoder/joint graphs) for in-process inference from Rust via
  the `ort` crate (ONNX Runtime); no changes to the model weights themselves.

Per CC-BY-4.0, this notice serves as attribution to the original creators.
