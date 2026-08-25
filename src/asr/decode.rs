//! Greedy RNNT decode loop. Algorithm ported from NeMo's own
//! `GreedyRNNTInfer._greedy_decode` (nemo/collections/asr/parts/submodules/
//! rnnt_greedy_decoding.py, read directly from the model's venv during
//! wayfinder ticket #3): blank/SOS = vocab_size (2048), max 10 symbols per
//! encoder frame, decoder state only advances on a non-blank prediction.
//! Validated at 94% exact-transcript parity vs. the Python/NeMo baseline
//! across 67 real Thai clips — see issue #3's resolution comment.
//!
//! Pure module: the joint-step is injected as a closure so this has no
//! dependency on `ort`/onnx directly.

pub const BLANK_INDEX: i64 = 2048;
pub const MAX_SYMBOLS_PER_STEP: usize = 10;

/// One decoder+joint call: given (target token, hidden state h/c), returns
/// (per-frame logits for all `n_frames` encoder steps, flattened
/// [n_frames][vocab+1], new hidden state h/c).
pub type JointStep<'a> = dyn FnMut(i64, &[f32], &[f32]) -> anyhow::Result<(Vec<f32>, Vec<f32>, Vec<f32>)> + 'a;

pub fn greedy_decode(
    n_frames: usize,
    vocab_plus_blank: usize,
    hidden_dim: usize,
    mut joint_step: Box<JointStep<'_>>,
) -> anyhow::Result<Vec<i64>> {
    let mut h = vec![0f32; hidden_dim];
    let mut c = vec![0f32; hidden_dim];
    let mut last_token: i64 = BLANK_INDEX;

    let mut tokens = Vec::new();

    for t in 0..n_frames {
        let mut symbols_added = 0;
        loop {
            if symbols_added >= MAX_SYMBOLS_PER_STEP {
                break;
            }
            let (logits_all_frames, new_h, new_c) = joint_step(last_token, &h, &c)?;
            let frame_logits = &logits_all_frames[t * vocab_plus_blank..(t + 1) * vocab_plus_blank];
            let (k, _v) = argmax(frame_logits);

            if k as i64 == BLANK_INDEX {
                break;
            }
            tokens.push(k as i64);
            last_token = k as i64;
            h = new_h;
            c = new_c;
            symbols_added += 1;
        }
    }
    Ok(tokens)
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

    // BLANK_INDEX (2048) is a fixed module constant, not `vocab_plus_blank - 1`,
    // so the mock vocab must be large enough to actually include it at that
    // position - matches the real model's shape (2048 tokens + 1 blank).
    const VOCAB_PLUS_BLANK: usize = (BLANK_INDEX as usize) + 1;
    const HIDDEN: usize = 2;

    /// logits with the blank index always highest -> always predicts blank.
    fn always_blank_logits(n_frames: usize) -> Vec<f32> {
        let mut logits = vec![0f32; n_frames * VOCAB_PLUS_BLANK];
        for t in 0..n_frames {
            logits[t * VOCAB_PLUS_BLANK + BLANK_INDEX as usize] = 100.0;
        }
        logits
    }

    #[test]
    fn all_blank_produces_no_tokens() {
        let n_frames = 3;
        let joint_step = move |_last: i64, _h: &[f32], _c: &[f32]| {
            Ok((always_blank_logits(n_frames), vec![0f32; HIDDEN], vec![0f32; HIDDEN]))
        };
        let tokens = greedy_decode(n_frames, VOCAB_PLUS_BLANK, HIDDEN, Box::new(joint_step)).unwrap();
        assert!(tokens.is_empty());
    }

    #[test]
    fn decoder_state_persists_across_frames_not_reset_per_frame() {
        // Real RNNT semantics: `last_token`/hidden state carry across the
        // whole utterance, not reset per encoder frame - only BLANK_INDEX is
        // used as the very-first-ever prediction's input. Alternate
        // token/blank by call count (not by `last`) to get one emission per
        // frame across two frames: call 1 -> token, call 2 -> blank (ends
        // frame 0), call 3 -> token, call 4 -> blank (ends frame 1).
        let n_frames = 2;
        let call = std::cell::Cell::new(0usize);
        let joint_step = move |_last: i64, _h: &[f32], _c: &[f32]| {
            let n = call.get();
            call.set(n + 1);
            let mut logits = vec![0f32; n_frames * VOCAB_PLUS_BLANK];
            let emit_token = n % 2 == 0; // calls 0, 2, ... emit; 1, 3, ... blank
            let idx = if emit_token { 2 } else { BLANK_INDEX as usize };
            for t in 0..n_frames {
                logits[t * VOCAB_PLUS_BLANK + idx] = 100.0;
            }
            Ok((logits, vec![0f32; HIDDEN], vec![0f32; HIDDEN]))
        };
        let tokens = greedy_decode(n_frames, VOCAB_PLUS_BLANK, HIDDEN, Box::new(joint_step)).unwrap();
        assert_eq!(tokens, vec![2, 2]);
    }

    #[test]
    fn never_blank_caps_at_max_symbols_per_step() {
        let n_frames = 1;
        let joint_step = move |_last: i64, _h: &[f32], _c: &[f32]| {
            let mut logits = vec![0f32; n_frames * VOCAB_PLUS_BLANK];
            logits[0] = 100.0; // token 0, never blank
            Ok((logits, vec![0f32; HIDDEN], vec![0f32; HIDDEN]))
        };
        let tokens = greedy_decode(n_frames, VOCAB_PLUS_BLANK, HIDDEN, Box::new(joint_step)).unwrap();
        assert_eq!(tokens.len(), MAX_SYMBOLS_PER_STEP);
        assert!(tokens.iter().all(|&t| t == 0));
    }

    #[test]
    fn joint_step_error_propagates() {
        let joint_step = move |_last: i64, _h: &[f32], _c: &[f32]| -> anyhow::Result<_> {
            anyhow::bail!("onnx runtime failure")
        };
        let result = greedy_decode(1, VOCAB_PLUS_BLANK, HIDDEN, Box::new(joint_step));
        assert!(result.is_err());
    }

    #[test]
    fn zero_frames_produces_no_tokens_and_no_calls() {
        let joint_step = move |_last: i64, _h: &[f32], _c: &[f32]| -> anyhow::Result<_> {
            panic!("should not be called for zero frames")
        };
        let tokens = greedy_decode(0, VOCAB_PLUS_BLANK, HIDDEN, Box::new(joint_step)).unwrap();
        assert!(tokens.is_empty());
    }
}
