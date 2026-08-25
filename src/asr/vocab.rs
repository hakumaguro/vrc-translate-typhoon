//! SentencePiece vocab loading + detokenization. Vocab is extracted from the
//! model's tokenizer via `service/export_onnx.py` into
//! `service/typhoon_export/vocab.txt` (id<TAB>piece, one per line).

use anyhow::{Context, Result};
use std::collections::HashMap;
use std::path::Path;

pub struct Vocab {
    id_to_piece: HashMap<i64, String>,
}

impl Vocab {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading vocab file {}", path.display()))?;
        let mut id_to_piece = HashMap::new();
        for line in text.lines() {
            let mut parts = line.splitn(2, '\t');
            let id: i64 = parts
                .next()
                .context("vocab line missing id")?
                .parse()
                .context("vocab id is not a number")?;
            let piece = parts.next().unwrap_or("").to_string();
            id_to_piece.insert(id, piece);
        }
        Ok(Self { id_to_piece })
    }

    /// Standard SentencePiece detokenization: concatenate pieces, turn the
    /// "▁" word-boundary marker into a space, trim. Also recombines the
    /// decomposed sara-am (nikhahit U+0E4D + sara aa U+0E32) into the
    /// precomposed ำ (U+0E33), matching `service/server.py`'s `_clean_thai` -
    /// the tokenizer emits the decomposed form, which renders wrong in
    /// DeepL/VRChat otherwise.
    pub fn detokenize(&self, ids: &[i64]) -> String {
        let mut s = String::new();
        for &id in ids {
            if let Some(piece) = self.id_to_piece.get(&id) {
                s.push_str(piece);
            }
        }
        s.replace('\u{2581}', " ")
            .replace("\u{0E4D}\u{0E32}", "\u{0E33}") // ํ + า -> ำ
            .trim()
            .to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vocab_from(pairs: &[(i64, &str)]) -> Vocab {
        Vocab {
            id_to_piece: pairs.iter().map(|&(id, p)| (id, p.to_string())).collect(),
        }
    }

    #[test]
    fn detokenize_concatenates_pieces_in_order() {
        let v = vocab_from(&[(0, "เธอ"), (1, "กิน"), (2, "ปลา")]);
        assert_eq!(v.detokenize(&[0, 1, 2]), "เธอกินปลา");
    }

    #[test]
    fn detokenize_maps_word_boundary_marker_to_space_and_trims() {
        let v = vocab_from(&[(0, "\u{2581}hello"), (1, "\u{2581}world")]);
        assert_eq!(v.detokenize(&[0, 1]), "hello world");
    }

    #[test]
    fn detokenize_recombines_decomposed_sara_am() {
        // "ทํา" (ท + decomposed nikhahit + sara aa) -> "ทำ" (precomposed),
        // matching service/server.py's _clean_thai.
        let v = vocab_from(&[(0, "ท"), (1, "\u{0E4D}"), (2, "\u{0E32}")]);
        assert_eq!(v.detokenize(&[0, 1, 2]), "ทำ");
    }

    #[test]
    fn detokenize_skips_unknown_ids() {
        let v = vocab_from(&[(0, "a")]);
        assert_eq!(v.detokenize(&[0, 999, 0]), "aa");
    }

    #[test]
    fn load_parses_tab_separated_id_piece_lines() {
        // The word-boundary marker belongs on the second piece: a leading
        // marker on the very first token of the whole string gets trimmed
        // away (matches real sentencepiece detokenization - no stray leading
        // space), so it wouldn't exercise the mid-string space insertion.
        let dir = std::env::temp_dir();
        let path = dir.join(format!("vocab_test_{}.txt", std::process::id()));
        std::fs::write(&path, "0\thi\n1\t\u{2581}there\n").unwrap();
        let v = Vocab::load(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(v.detokenize(&[0, 1]), "hi there");
    }
}
