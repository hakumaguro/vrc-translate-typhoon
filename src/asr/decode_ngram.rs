//! Greedy RNNT decode with KenLM-ARPA n-gram shallow fusion, for the
//! wayfinder ticket #17 benchmark. A standalone copy of `decode.rs`'s
//! `greedy_decode` with LM score fusion added right before `argmax`, per
//! #14's research (docs/research/kenlm-ngram-fusion.md): combine
//! `acoustic_score + alpha * lm_score` (NeMo's own shallow-fusion formula)
//! at the point of token selection, with a per-hypothesis LM context
//! (a rolling window of the last `arpa::MAX_ORDER - 1` emitted tokens,
//! seeded with the ARPA sentence-start sentinel) advancing alongside the
//! existing decoder `(h, c)` state on non-blank emissions - exactly
//! mirroring how `h`/`c` only update on non-blank in `decode.rs`.
//!
//! Kept as a standalone file (not a parameterization of `decode.rs`) so the
//! production decode path (`src/asr.rs` -> `decode.rs`) is completely
//! unaffected by this benchmark-only code. Not wired into `src/asr/mod.rs`;
//! pulled in only by the `examples/asr_bench_115m.rs` benchmark harness via
//! `#[path = ...]`, alongside a sibling `#[path = ...] mod arpa;` (this file
//! references it as `crate::arpa`, matching whatever includes it as a
//! sibling top-level module - see the example for how the two are wired
//! together).
//!
//! ## Why only the top-K acoustic candidates get an LM score
//!
//! A mathematically "complete" shallow fusion would score every one of the
//! ~2048 vocabulary entries against the n-gram model at every decode step.
//! Measured against this benchmark's real corpus and model, that means
//! roughly `67 clips * ~2000 decode steps/clip * 2048 candidates * up to 4
//! ARPA table lookups` = billions of binary searches into multi-GB sorted
//! arrays - impractically slow for this ticket's timebox. Restricting LM
//! scoring to the acoustic model's own top-K candidates per step (`TOP_K`
//! below) is a standard, documented shallow-fusion shortcut, not a
//! correctness shortcut invented here: the Typhoon project's own
//! `SHALLOW_FUSION.md` (cited in #14's research doc) states fusion
//! "re-ranks candidates inside the streaming decoder... it cannot recover
//! sounds the model never produced" - i.e. only tokens the acoustic model
//! already considers plausible can plausibly win after a bounded log-prob
//! nudge, so pruning to the top-K before rescoring changes performance, not
//! (in practice) the decoded output, for any alpha in the documented
//! 0.3-0.7 range.

use crate::arpa::ArpaModel;
use crate::decode::{JointStep, BLANK_INDEX, MAX_SYMBOLS_PER_STEP};
use anyhow::Result;
use std::f32::consts::LN_10;

/// How many of the acoustic model's own highest-scoring non-blank
/// candidates get rescored with an LM term each decode step. See the module
/// doc for why this is bounded rather than exhaustive.
pub const TOP_K: usize = 32;

/// NeMo/Typhoon's own documented default range is 0.3 (broad domain) to 0.7
/// (tight in-domain); this benchmark's default sits at the middle of that
/// range. Applied in natural-log units (see `greedy_decode_with_lm`'s doc).
pub const DEFAULT_ALPHA: f32 = 0.5;

pub fn greedy_decode_with_lm(
    n_frames: usize,
    vocab_plus_blank: usize,
    hidden_dim: usize,
    alpha: f32,
    lm: &ArpaModel,
    mut joint_step: Box<JointStep<'_>>,
) -> Result<Vec<i64>> {
    let max_context = lm.max_order().saturating_sub(1).max(1);
    let mut h = vec![0f32; hidden_dim];
    let mut c = vec![0f32; hidden_dim];
    let mut last_token: i64 = BLANK_INDEX;
    let mut lm_context: Vec<i32> = vec![crate::arpa::BOS];

    let mut tokens = Vec::new();

    for t in 0..n_frames {
        let mut symbols_added = 0;
        loop {
            if symbols_added >= MAX_SYMBOLS_PER_STEP {
                break;
            }
            let (logits_all_frames, new_h, new_c) = joint_step(last_token, &h, &c)?;
            let frame_logits = &logits_all_frames[t * vocab_plus_blank..(t + 1) * vocab_plus_blank];

            // Normalize to real log-probabilities before additive fusion.
            // Idempotent if the joint network's ONNX output already is
            // log-softmax'd (log_softmax(log_softmax(x)) == log_softmax(x),
            // since exp(log_softmax(x)) already sums to 1), so this is safe
            // regardless of whether `outputs` is raw logits or log-probs.
            let log_probs = log_softmax(frame_logits);
            let mut combined = log_probs.clone();

            // Rank non-blank candidates by acoustic score only, then fuse
            // an LM term into just the top TOP_K (see module doc).
            let mut ranked: Vec<usize> = (0..vocab_plus_blank).filter(|&i| i as i64 != BLANK_INDEX).collect();
            ranked.sort_unstable_by(|&a, &b| {
                log_probs[b].partial_cmp(&log_probs[a]).unwrap_or(std::cmp::Ordering::Equal)
            });
            for &i in ranked.iter().take(TOP_K) {
                let lm_log10 = lm.score(&lm_context, i as i32);
                combined[i] += alpha * lm_log10 * LN_10; // log10 -> natural log
            }

            let (k, _v) = argmax(&combined);
            if k as i64 == BLANK_INDEX {
                break;
            }
            tokens.push(k as i64);
            last_token = k as i64;
            h = new_h;
            c = new_c;
            symbols_added += 1;

            lm_context.push(k as i32);
            if lm_context.len() > max_context {
                lm_context.remove(0);
            }
        }
    }
    Ok(tokens)
}

fn log_softmax(xs: &[f32]) -> Vec<f32> {
    let max = xs.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = xs.iter().map(|&x| (x - max).exp()).sum();
    let log_sum = sum.ln();
    xs.iter().map(|&x| x - max - log_sum).collect()
}

fn argmax(xs: &[f32]) -> (usize, f32) {
    let mut best_i = 0;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    (best_i, best_v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufReader, Cursor};

    const VOCAB_PLUS_BLANK: usize = (BLANK_INDEX as usize) + 1;
    const HIDDEN: usize = 2;

    fn toy_lm() -> ArpaModel {
        // Unigrams for token ids 0, 1 (chr(100), chr(101)) plus a bigram
        // that makes id 1 much more likely than id 0 after id 1 itself -
        // used below to check the LM can flip a close acoustic tie.
        let arpa = "\\data\\\nngram 1=2\nngram 2=1\n\n\\1-grams:\n-1.0\td\t0\n-1.0\te\t-0.1\n\n\\2-grams:\n-0.01\te e\n\n\\end\\\n";
        ArpaModel::parse(BufReader::new(Cursor::new(arpa.as_bytes().to_vec()))).unwrap()
    }

    #[test]
    fn all_blank_produces_no_tokens() {
        let lm = toy_lm();
        let n_frames = 3;
        let joint_step = move |_last: i64, _h: &[f32], _c: &[f32]| {
            let mut logits = vec![0f32; n_frames * VOCAB_PLUS_BLANK];
            for t in 0..n_frames {
                logits[t * VOCAB_PLUS_BLANK + BLANK_INDEX as usize] = 100.0;
            }
            Ok((logits, vec![0f32; HIDDEN], vec![0f32; HIDDEN]))
        };
        let tokens =
            greedy_decode_with_lm(n_frames, VOCAB_PLUS_BLANK, HIDDEN, DEFAULT_ALPHA, &lm, Box::new(joint_step))
                .unwrap();
        assert!(tokens.is_empty());
    }

    #[test]
    fn zero_alpha_matches_pure_acoustic_argmax() {
        let lm = toy_lm();
        let n_frames = 1;
        // token 0 clearly wins acoustically; token 1 only wins if the LM
        // term (which favors it, via the "e e" bigram) is actually applied.
        let joint_step = move |_last: i64, _h: &[f32], _c: &[f32]| {
            let mut logits = vec![-10f32; VOCAB_PLUS_BLANK];
            logits[0] = 5.0;
            logits[1] = 4.9;
            logits[BLANK_INDEX as usize] = -10.0;
            Ok((logits, vec![0f32; HIDDEN], vec![0f32; HIDDEN]))
        };
        let tokens = greedy_decode_with_lm(n_frames, VOCAB_PLUS_BLANK, HIDDEN, 0.0, &lm, Box::new(joint_step));
        // alpha=0 -> no LM influence -> token 0 (higher acoustic score)
        // wins every sub-step, capping out at MAX_SYMBOLS_PER_STEP.
        let tokens = tokens.unwrap();
        assert!(tokens.iter().all(|&t| t == 0));
    }

    #[test]
    fn lm_can_flip_a_close_acoustic_tie() {
        let lm = toy_lm();
        let n_frames = 1;
        let call = std::cell::Cell::new(0usize);
        // First call: force token 1 to be emitted (unambiguous acoustic
        // winner) to seed lm_context=[1]. Second call: 0 vs 1 are close
        // acoustically (0 slightly ahead), but the "e e" bigram (id1 -> id1)
        // has a far higher logprob than any path to id0, so a strong alpha
        // should flip the choice to token 1.
        let joint_step = move |_last: i64, _h: &[f32], _c: &[f32]| {
            let n = call.get();
            call.set(n + 1);
            let mut logits = vec![-10f32; VOCAB_PLUS_BLANK];
            logits[BLANK_INDEX as usize] = -10.0;
            if n == 0 {
                logits[1] = 5.0;
            } else {
                logits[0] = 5.0;
                logits[1] = 4.9;
            }
            Ok((logits, vec![0f32; HIDDEN], vec![0f32; HIDDEN]))
        };
        let tokens =
            greedy_decode_with_lm(n_frames, VOCAB_PLUS_BLANK, HIDDEN, 5.0, &lm, Box::new(joint_step)).unwrap();
        assert_eq!(tokens.first(), Some(&1));
        assert_eq!(tokens.get(1), Some(&1), "LM should have flipped the close tie to token 1: {tokens:?}");
    }

    #[test]
    fn joint_step_error_propagates() {
        let lm = toy_lm();
        let joint_step = move |_last: i64, _h: &[f32], _c: &[f32]| -> anyhow::Result<_> {
            anyhow::bail!("onnx runtime failure")
        };
        let result = greedy_decode_with_lm(1, VOCAB_PLUS_BLANK, HIDDEN, DEFAULT_ALPHA, &lm, Box::new(joint_step));
        assert!(result.is_err());
    }
}
