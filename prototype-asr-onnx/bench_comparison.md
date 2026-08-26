# ASR benchmark: Build A (Python/NeMo) vs Build B (in-process Rust)

Corpus: 67 real Thai clips (`prototype-asr-onnx/testclips/`, built for #3).

| | Build A (Python fallback) | Build B (in-process Rust) |
|---|---|---|
| Exact match vs. ground truth | 38/67 (56.7%) | 39/67 (58.2%) |
| CER vs. ground truth (micro / macro) | 12.61% / 23.02% | 11.63% / 20.51% |
| stt latency ms (mean / median / p95) | 355.8 / 323 / 510 | 123.0 / 93 / 260 |

Rust vs. Python transcript agreement (exact string match, not vs. ground truth): 63/67 (94.0%)

## Regressions (1) — Build A was right, Build B wasn't
- `ccost_S1_WL_34_u12`: ref=`วาง` | Rust=`ว่าง` | Python=`วาง`

## Improvements (2) — Build B was right, Build A wasn't
- `ccost_S1_INT_2_u5`: ref=`คณิตศาสตร์` | Rust=`คณิตศาสตร์` | Python=`คณิต`
- `ccost_S1_WL_34_u8`: ref=`ตาก` | Rust=`ตาก` | Python=`ต่าง`

## Other disagreements (1) — differ from each other, both wrong or both right differently
- `ccost_S1_WL_12_u3`: ref=`ป่าน` | Rust=`ปาน` | Python=``
