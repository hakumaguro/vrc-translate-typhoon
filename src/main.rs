// Hide the console window in release builds (GUI app); keep it in debug for logs.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod asr;
mod audio;
mod claude;
mod config;
mod mt;
mod osc;
mod state;
mod translate;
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

    let shared = Arc::new(Shared::with_gain(cfg.mic_gain_db));

    // The pipeline runs off the main thread; eframe must own the main thread.
    {
        let shared = shared.clone();
        std::thread::spawn(move || worker::run(cfg, shared));
    }

    // Blocks until the user quits the window.
    ui::run(shared)
}
