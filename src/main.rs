// Hide the console window in release builds (GUI app); keep it in debug for logs.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

#[cfg(not(feature = "python-asr-fallback"))]
mod asr;
mod audio;
mod claude;
mod config;
mod mt;
mod nllb;
mod osc;
#[cfg(feature = "python-asr-fallback")]
mod service;
mod state;
mod translate;
#[cfg(feature = "python-asr-fallback")]
mod typhoon;
mod ui;
mod vad;
mod worker;

use anyhow::Result;
use config::Config;
use state::Shared;
use std::sync::Arc;

fn main() -> Result<()> {
    let cfg = Config::load_default()?;

    // `--headless` keeps the original console-only pipeline (no window/tray).
    if std::env::args().any(|a| a == "--headless") {
        println!("vrc-translate (Typhoon ASR) — headless mode\n");
        return worker::run_headless(cfg);
    }

    let shared = Arc::new(Shared::new());

    // Auto-launch the Python Typhoon service. Only in the python-asr-fallback
    // build - the default build runs ASR in-process (src/asr.rs) and never
    // needs this. The controller owns the process and lets the UI Start/Kill
    // it; dropping it (on exit) stops Python.
    #[cfg(feature = "python-asr-fallback")]
    let ctl = {
        let port = parse_port(&cfg.typhoon_url);
        let ctl = service::ServiceCtl::new("cpu", port);
        let shared = shared.clone();
        std::thread::spawn(move || service::monitor(shared, port));
        ctl
    };

    // The pipeline runs off the main thread; eframe must own the main thread.
    {
        let shared = shared.clone();
        std::thread::spawn(move || worker::run(cfg, shared));
    }

    // Blocks until the user quits the window.
    #[cfg(feature = "python-asr-fallback")]
    {
        ui::run(shared, ctl)
    }
    #[cfg(not(feature = "python-asr-fallback"))]
    {
        ui::run(shared)
    }
}

/// Extract the port from a `http://host:port` URL (defaults to 8765).
/// Only used by the python-asr-fallback build.
#[cfg(feature = "python-asr-fallback")]
fn parse_port(url: &str) -> u16 {
    url.trim_end_matches('/')
        .rsplit(':')
        .next()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8765)
}
