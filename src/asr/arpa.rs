//! Pure-Rust ARPA-format n-gram language model scorer, for the shallow-fusion
//! benchmark in wayfinder ticket #17. Loads
//! `typhoon-ai/typhoon-asr-streaming-115m-ngram`'s KenLM ARPA export
//! (`ngram_4gram_bpe2048.arpa`, ~2.7GB text, ~104.8M n-gram lines) and answers
//! `score(context, word)` queries using KenLM's own documented query-time
//! backoff algorithm (see kheafield.com/code/kenlm) - not its training
//! algorithm, which the shipped `.arpa` file already encodes.
//!
//! Per #14's research (docs/research/kenlm-ngram-fusion.md on branch
//! `research/kenlm-ngram-fusion`): no maintained, Windows-viable Rust KenLM
//! binding exists, and pulling in real KenLM means a new CMake+C++ build step
//! this pure-Rust project doesn't have today. This hand-rolls the query side
//! only, staying pure Rust / no native build dependency.
//!
//! ## Token encoding quirk (reverse-engineered, not documented upstream)
//!
//! The exported ARPA file does *not* store literal decoded subword text as
//! its "words" - each regular subword token is encoded as a single Unicode
//! scalar value `chr(token_id + 100)`. Reverse-engineered by reading the
//! unigram section directly: it has exactly 2045 entries (`<unk>`, `<s>`,
//! `</s>` as literal KenLM-convention text, plus 2042 single-character
//! entries), and the 2042 characters' code points span exactly `[100, 2147]`
//! with 6 gaps: codepoints 101-105 (= ids 1-5, i.e. `vocab.txt`'s `<s>`,
//! `</s>`, `<pad>`, `<bos>`, `<eos>` slots - given their own literal/absent
//! treatment instead) and codepoint 2087 (id 1987, apparently pruned from
//! training - genuinely OOV for this model). `id + 100` is deliberately
//! chosen to land every mapped character at or above `chr(100)` ('d'),
//! keeping it clear of the ASCII whitespace/control range (space=0x20,
//! tab=0x09, LF=0x0A, CR=0x0D) that would otherwise break this text format's
//! own field/word separators - which is exactly the failure mode #14's
//! research doc reports for the *other* (nemotron, 15k-vocab) n-gram
//! artifact ("the aggregate vocabulary corrupts the ARPA `chr()` token
//! encoding"). This offset choice is presumably why the 115M pairing's ARPA
//! file avoids that fate and stays parseable as plain ARPA text.
//!
//! This scorer decodes ARPA words straight back to real `vocab.txt` token
//! ids (`id = codepoint - 100`) at parse time, so n-gram tables are keyed by
//! integer token id throughout; callers (`decode_ngram.rs`) never see ARPA
//! text, only ids plus the `BOS`/`EOS`/`OOV` sentinel constants for the
//! literal `<s>`/`</s>`/`<unk>` KenLM structural entries (distinct from
//! `vocab.txt` id 0's own `<unk>` subword, which *does* get a regular
//! `chr(100)` entry - two different things sharing a name).
//!
//! ## Scope
//!
//! Correct and unit-tested against small hand-built ARPA text, sized to
//! finish loading + scoring the 67-clip benchmark corpus in a reasonable
//! time on one machine - not a production-grade or perf-tuned KenLM
//! reimplementation (sorted-array binary search per order, not a trie;
//! no probing hash table; no quantization).

use anyhow::{bail, Context, Result};
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

/// Highest n-gram order this scorer supports. The 115M pairing's file is a
/// 4-gram; scoring code elsewhere (`decode_ngram.rs`) sizes its rolling
/// context window to `MAX_ORDER - 1`.
pub const MAX_ORDER: usize = 4;

/// KenLM's own sentence-start sentinel (`<s>`). Not a real `vocab.txt` id -
/// used only as the initial LM context before any real token is emitted.
pub const BOS: i32 = -1;
/// KenLM's own sentence-end sentinel (`</s>`). Not currently queried during
/// mid-utterance shallow fusion (there is no explicit "end" decode step in
/// `decode_ngram.rs`'s greedy loop), kept for completeness/parsing symmetry.
pub const EOS: i32 = -2;
/// KenLM's own out-of-vocabulary sentinel (`<unk>`) - the fallback score for
/// a token id that has no unigram entry at all (this file has exactly one:
/// id 1987, see the module doc). Distinct from `vocab.txt` id 0's `<unk>`
/// subword, which has its own real chr(100) unigram entry.
pub const OOV: i32 = -3;

const CHAR_OFFSET: i32 = 100;

#[derive(Clone, Copy, Debug, Default)]
struct Entry {
    log_prob: f32,
    backoff: f32,
}

/// One order's n-gram table: sorted by the first `order` slots of the key
/// (unused trailing slots are `i32::MIN` and never compared), enabling
/// binary-search lookup without a hashmap-per-context allocation.
type Table = Vec<([i32; MAX_ORDER], Entry)>;

pub struct ArpaModel {
    max_order: usize,
    tables: Vec<Table>, // tables[k-1] holds order-k entries
    oov_log_prob: f32,
}

fn parse_word(w: &str) -> Result<i32> {
    match w {
        "<unk>" => Ok(OOV),
        "<s>" => Ok(BOS),
        "</s>" => Ok(EOS),
        _ => {
            let mut chars = w.chars();
            let c = chars.next().context("empty ARPA word token")?;
            if chars.next().is_some() {
                bail!("ARPA word token {w:?} is not a single character (unexpected token encoding)");
            }
            Ok(c as i32 - CHAR_OFFSET)
        }
    }
}

fn parse_ngram_line(line: &str, order: usize) -> Result<([i32; MAX_ORDER], Entry)> {
    let mut parts = line.split('\t');
    let logprob_s = parts.next().context("ngram line missing logprob field")?;
    let words_s = parts.next().context("ngram line missing word field")?;
    let backoff_s = parts.next();

    let log_prob: f32 = logprob_s
        .trim()
        .parse()
        .with_context(|| format!("bad ARPA logprob {logprob_s:?} in line {line:?}"))?;
    let backoff: f32 = match backoff_s {
        Some(s) if !s.trim().is_empty() => s
            .trim()
            .parse()
            .with_context(|| format!("bad ARPA backoff {s:?} in line {line:?}"))?,
        _ => 0.0,
    };

    // Split on a literal ASCII space only - *not* `split_whitespace()`,
    // which also splits on Unicode whitespace (U+0085 NEL, U+00A0 NBSP)
    // that legitimately falls inside this file's `chr(id + 100)` token
    // range (ids 33 and 60 respectively) and would otherwise silently
    // vanish as a "separator" instead of being read as real token content.
    // A literal space (0x20) can never be a real token's character here
    // (min mapped codepoint is 100), so it's an unambiguous delimiter.
    let mut key = [i32::MIN; MAX_ORDER];
    let mut n = 0usize;
    for w in words_s.split(' ') {
        if n >= MAX_ORDER {
            bail!("ngram line has more than {MAX_ORDER} words: {line:?}");
        }
        key[n] = parse_word(w)?;
        n += 1;
    }
    if n != order {
        bail!("expected order-{order} n-gram ({order} words), got {n} in line {line:?}");
    }
    Ok((key, Entry { log_prob, backoff }))
}

impl ArpaModel {
    pub fn load(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening ARPA file {}", path.display()))?;
        Self::parse(BufReader::with_capacity(1 << 20, file))
    }

    /// Parses an ARPA-format stream (standard `\data\` header with `ngram
    /// K=N` count lines, then `\K-grams:` sections, terminated by `\end\`).
    /// Generic over `Read` so tests can parse an in-memory string via
    /// `Cursor` without touching a real file.
    pub fn parse<R: Read>(mut reader: BufReader<R>) -> Result<Self> {
        let mut line = String::new();

        // Skip everything up to and including the `\data\` marker.
        loop {
            line.clear();
            let n = reader.read_line(&mut line)?;
            if n == 0 {
                bail!("ARPA input ended before \\data\\ section");
            }
            if line.trim_end() == "\\data\\" {
                break;
            }
        }

        // Read `ngram K=N` count lines until the first `\K-grams:` marker.
        let mut counts = [0usize; MAX_ORDER];
        let first_order: usize;
        loop {
            line.clear();
            let n = reader.read_line(&mut line)?;
            if n == 0 {
                bail!("ARPA input ended while reading ngram counts");
            }
            let t = line.trim_end();
            if t.is_empty() {
                continue;
            }
            if let Some(rest) = t.strip_prefix('\\') {
                let order_s = rest
                    .strip_suffix("-grams:")
                    .with_context(|| format!("expected a '\\K-grams:' section marker, got {t:?}"))?;
                first_order = order_s.parse().with_context(|| format!("bad order in marker {t:?}"))?;
                break;
            }
            let rest = t
                .strip_prefix("ngram ")
                .with_context(|| format!("expected 'ngram K=N' or a section marker, got {t:?}"))?;
            let (k_s, n_s) = rest.split_once('=').with_context(|| format!("expected 'ngram K=N', got {t:?}"))?;
            let k: usize = k_s.trim().parse().with_context(|| format!("bad order in {t:?}"))?;
            let n: usize = n_s.trim().parse().with_context(|| format!("bad count in {t:?}"))?;
            if (1..=MAX_ORDER).contains(&k) {
                counts[k - 1] = n;
            }
        }

        let mut tables: Vec<Table> = (0..MAX_ORDER).map(|i| Vec::with_capacity(counts[i])).collect();
        let mut current_order = first_order;

        loop {
            line.clear();
            let n = reader.read_line(&mut line)?;
            if n == 0 {
                bail!("ARPA input ended without a terminating \\end\\ marker");
            }
            let t = line.trim_end_matches(['\n', '\r']);
            if t.is_empty() {
                continue;
            }
            if t == "\\end\\" {
                break;
            }
            if let Some(rest) = t.strip_prefix('\\') {
                let order_s = rest
                    .strip_suffix("-grams:")
                    .with_context(|| format!("expected a '\\K-grams:' section marker, got {t:?}"))?;
                current_order = order_s.parse().with_context(|| format!("bad order in marker {t:?}"))?;
                continue;
            }
            if current_order == 0 || current_order > MAX_ORDER {
                bail!("ngram line outside supported 1..={MAX_ORDER} order range (order={current_order}): {t:?}");
            }
            let (key, entry) = parse_ngram_line(t, current_order)?;
            tables[current_order - 1].push((key, entry));
        }

        for (i, table) in tables.iter_mut().enumerate() {
            let k = i + 1;
            table.sort_unstable_by(|a, b| a.0[..k].cmp(&b.0[..k]));
        }

        let max_order = counts.iter().rposition(|&c| c > 0).map(|i| i + 1).unwrap_or(1);
        let oov_log_prob = tables[0]
            .iter()
            .find(|(key, _)| key[0] == OOV)
            .map(|(_, e)| e.log_prob)
            .unwrap_or(-100.0);

        Ok(ArpaModel { max_order, tables, oov_log_prob })
    }

    pub fn max_order(&self) -> usize {
        self.max_order
    }

    /// KenLM's documented recursive backoff query:
    /// `score(w|h) = P(w|h)` if the full `(h, w)` n-gram was seen, else
    /// `backoff(h) + score(w|h')` where `h'` drops the oldest word of `h`,
    /// bottoming out at the `<unk>` unigram fallback if `w` was never seen
    /// at any order. `context` must be ordered oldest-to-newest and no
    /// longer than `max_order() - 1` (callers own trimming the window).
    pub fn score(&self, context: &[i32], word: i32) -> f32 {
        let order = context.len() + 1;
        if order <= self.tables.len() {
            if let Some(e) = self.lookup(order, context, word) {
                return e.log_prob;
            }
        }
        if context.is_empty() {
            return self.oov_log_prob;
        }
        self.backoff(context) + self.score(&context[1..], word)
    }

    fn key_of(context: &[i32], word: Option<i32>) -> [i32; MAX_ORDER] {
        let mut key = [i32::MIN; MAX_ORDER];
        key[..context.len()].copy_from_slice(context);
        if let Some(w) = word {
            key[context.len()] = w;
        }
        key
    }

    fn lookup(&self, order: usize, context: &[i32], word: i32) -> Option<&Entry> {
        let key = Self::key_of(context, Some(word));
        let table = &self.tables[order - 1];
        table.binary_search_by(|probe| probe.0[..order].cmp(&key[..order])).ok().map(|idx| &table[idx].1)
    }

    fn backoff(&self, context: &[i32]) -> f32 {
        let order = context.len();
        if order == 0 || order > self.tables.len() {
            return 0.0;
        }
        let key = Self::key_of(context, None);
        let table = &self.tables[order - 1];
        table
            .binary_search_by(|probe| probe.0[..order].cmp(&key[..order]))
            .ok()
            .map(|idx| table[idx].1.backoff)
            .unwrap_or(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn parse_str(s: &str) -> Result<ArpaModel> {
        ArpaModel::parse(BufReader::new(Cursor::new(s.as_bytes().to_vec())))
    }

    /// Small hand-built model: unigrams for <unk>/<s>/</s> plus three real
    /// tokens (ids 0, 1, 2 -> chr(100), chr(101), chr(102)), one bigram
    /// (id0 id1), one trigram (id0 id1 id2), matching real KenLM ARPA
    /// layout (tab-separated logprob/words/backoff, blank lines allowed).
    const TOY_ARPA: &str = "\\data\\\nngram 1=6\nngram 2=1\nngram 3=1\n\n\\1-grams:\n-1.0\t<unk>\t-0.5\n-0.1\t<s>\t-0.2\n-0.3\t</s>\t0\n-2.0\td\t-0.4\n-2.5\te\t-0.6\n-3.0\tf\t0\n\n\\2-grams:\n-0.7\td e\t-0.1\n\n\\3-grams:\n-0.05\td e f\n\n\\end\\\n";

    #[test]
    fn full_order_match_returns_stored_logprob_no_backoff() {
        let m = parse_str(TOY_ARPA).unwrap();
        // context = [id0, id1] ("d e"), word = id2 ("f") -> stored trigram.
        let s = m.score(&[0, 1], 2);
        assert!((s - (-0.05)).abs() < 1e-6, "got {s}");
    }

    #[test]
    fn missing_trigram_backs_off_through_two_orders() {
        let m = parse_str(TOY_ARPA).unwrap();
        // context = [id0, id1] ("d e"), word = id0 ("d"): no trigram "d e d"
        // exists, so this backs off using the *stored bigram's own* backoff
        // weight (backoff("d e") = -0.1), then re-queries with the
        // shortened context [id1] ("e") for word id0 ("d") - no bigram
        // "e d" either, so that recurses again through backoff("e") = -0.6
        // down to the unigram P("d") = -2.0. Exercises two chained backoff
        // hops, both with nonzero weights.
        let s = m.score(&[0, 1], 0);
        let expected = -0.1 + -0.6 + -2.0;
        assert!((s - expected).abs() < 1e-6, "got {s}, expected {expected}");
    }

    #[test]
    fn unseen_word_falls_back_to_unigram() {
        let m = parse_str(TOY_ARPA).unwrap();
        // No bigram/trigram for context [id1] ("e") + id0 ("d"); no unigram
        // backoff further needed since context shrinks to empty and the
        // word does have a unigram: backoff("e") + P("d").
        let s = m.score(&[1], 0);
        let expected = -0.6 + -2.0;
        assert!((s - expected).abs() < 1e-6, "got {s}, expected {expected}");
    }

    #[test]
    fn genuinely_unknown_word_returns_oov_unigram() {
        let m = parse_str(TOY_ARPA).unwrap();
        // Word id 999 has no unigram entry at all anywhere -> bottoms out
        // at the <unk> unigram logprob after backing off all the way down.
        let s = m.score(&[0, 1], 999);
        // backoff("d e" bigram, -0.1) + backoff("e" unigram, -0.6) + oov(-1.0)
        let expected = -0.1 + -0.6 + -1.0;
        assert!((s - expected).abs() < 1e-6, "got {s}, expected {expected}");
    }

    #[test]
    fn bos_and_eos_sentinels_parse_and_score() {
        let m = parse_str(TOY_ARPA).unwrap();
        // <s> "d" isn't a stored bigram, so this exercises backoff("<s>")
        // + P("d") - just confirming BOS/EOS keys parse and participate
        // in scoring without panicking, not a specific numeric claim
        // beyond what the toy model actually encodes.
        let s = m.score(&[BOS], 0);
        let expected = -0.2 + -2.0;
        assert!((s - expected).abs() < 1e-6, "got {s}, expected {expected}");
    }

    #[test]
    fn max_order_reflects_highest_populated_order() {
        let m = parse_str(TOY_ARPA).unwrap();
        assert_eq!(m.max_order(), 3);
    }

    #[test]
    fn rejects_malformed_word_token() {
        // A two-character "word" would mean the chr()-offset assumption
        // (module doc) is violated for this file - fail loudly rather than
        // silently truncating/mis-scoring.
        let bad = "\\data\\\nngram 1=1\n\n\\1-grams:\n-1.0\tab\t0\n\n\\end\\\n";
        assert!(parse_str(bad).is_err());
    }
}
