//! Machine-translation backend selector. The worker holds a `Translator` and
//! calls `translate_pair`; whether that's DeepL (two parallel calls) or Claude
//! (one call returning both languages) is chosen by `mt_backend` in config.

use crate::claude::Claude;
use crate::config::Config;
use crate::translate::DeepL;
use anyhow::Result;

pub enum Translator {
    Deepl(DeepL),
    /// Claude with a DeepL fallback used per-utterance when Claude errors
    /// (no credit, rate limit, network) — so the chatbox never goes blank.
    Claude { claude: Claude, fallback: DeepL },
}

impl Translator {
    pub fn from_config(cfg: &Config) -> Result<Translator> {
        match cfg.mt_backend.to_lowercase().as_str() {
            "deepl" => Ok(Translator::Deepl(DeepL::new(&cfg.deepl_key))),
            "claude" => {
                if cfg.anthropic_key.trim().is_empty() {
                    anyhow::bail!(
                        "mt_backend = \"claude\" but anthropic_key is empty in config.toml"
                    );
                }
                Ok(Translator::Claude {
                    claude: Claude::new(&cfg.anthropic_key, &cfg.claude_model),
                    fallback: DeepL::new(&cfg.deepl_key),
                })
            }
            other => anyhow::bail!(
                "unknown mt_backend \"{other}\" (use \"deepl\" or \"claude\" - \"nllb\" was retired)"
            ),
        }
    }

    /// Human-readable name of the active backend, for status/logging.
    pub fn name(&self) -> &'static str {
        match self {
            Translator::Deepl(_) => "DeepL",
            Translator::Claude { .. } => "Claude",
        }
    }

    /// Specific model id, when the backend has one. DeepL returns None.
    pub fn model(&self) -> Option<&str> {
        match self {
            Translator::Deepl(_) => None,
            Translator::Claude { claude, .. } => Some(claude.model()),
        }
    }

    /// Translate to both targets, returning (primary, secondary). Per-language
    /// failures degrade to an empty string rather than dropping the whole result.
    pub fn translate_pair(
        &self,
        text: &str,
        source: &str,
        primary: &str,
        secondary: &str,
        context: Option<&str>,
    ) -> (String, String) {
        match self {
            Translator::Deepl(d) => deepl_pair(d, text, source, primary, secondary, context),

            // One Claude call returns both languages; on any error fall back to
            // DeepL for this utterance so the user still gets a translation.
            Translator::Claude { claude, fallback } => {
                match claude.translate_pair(text, source, primary, secondary, context) {
                    Ok(pair) => pair,
                    Err(e) => {
                        eprintln!("claude translate error: {e} — falling back to DeepL");
                        deepl_pair(fallback, text, source, primary, secondary, context)
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg_with_backend(backend: &str) -> Config {
        let toml_str = format!(
            "deepl_key = \"\"\nmt_backend = \"{backend}\"\n"
        );
        toml::from_str(&toml_str).expect("parse test config")
    }

    #[test]
    fn nllb_backend_is_rejected_with_a_clear_error() {
        let cfg = cfg_with_backend("nllb");
        let result = Translator::from_config(&cfg);
        let msg = result.err().expect("nllb should no longer be accepted").to_string();
        assert!(msg.contains("nllb"), "error should mention nllb, got: {msg}");
        assert!(msg.contains("retired"), "error should say it was retired, got: {msg}");
    }

    #[test]
    fn deepl_backend_still_works() {
        let cfg = cfg_with_backend("deepl");
        assert!(Translator::from_config(&cfg).is_ok());
    }

    #[test]
    fn claude_backend_without_key_still_errors_clearly() {
        // Unaffected by the NLLB removal - a quick regression check that the
        // existing claude-needs-a-key validation still works.
        let cfg = cfg_with_backend("claude");
        let result = Translator::from_config(&cfg);
        let msg = result.err().expect("claude with no key should error").to_string();
        assert!(msg.contains("anthropic_key"));
    }
}

/// DeepL's two translations, run concurrently (one on a scoped thread).
fn deepl_pair(
    d: &DeepL,
    text: &str,
    source: &str,
    primary: &str,
    secondary: &str,
    context: Option<&str>,
) -> (String, String) {
    std::thread::scope(|scope| {
        let h = scope.spawn(|| d.translate(text, source, primary, context));
        let secondary_t = d
            .translate(text, source, secondary, context)
            .unwrap_or_else(|e| {
                eprintln!("translate {secondary} error: {e}");
                String::new()
            });
        let primary_t = h.join().unwrap().unwrap_or_else(|e| {
            eprintln!("translate {primary} error: {e}");
            String::new()
        });
        (primary_t, secondary_t)
    })
}
