//! Native status window (egui/eframe) + system-tray icon.
//!
//! eframe owns the main thread; the audio pipeline runs on the worker thread and
//! publishes into `Shared`, which we read once per frame here. Closing the window
//! hides it to the tray; "Quit" (button or tray menu) actually exits.

use crate::state::{Health, Shared, MIC_GAIN_DB_MAX, MIC_GAIN_DB_MIN};
use anyhow::Result;
use eframe::egui::{self, Color32, RichText};
use std::sync::Arc;
use std::time::Duration;
use tray_icon::menu::{Menu, MenuEvent, MenuId, MenuItem, PredefinedMenuItem};
use tray_icon::{Icon, TrayIcon, TrayIconBuilder, TrayIconEvent};

// Anthropic-ish minimal palette.
const IVORY: Color32 = Color32::from_rgb(0xFA, 0xF9, 0xF5);
const IVORY2: Color32 = Color32::from_rgb(0xF0, 0xEE, 0xE6);
const CHAR: Color32 = Color32::from_rgb(0x19, 0x19, 0x19);
const CLAY: Color32 = Color32::from_rgb(0xCC, 0x78, 0x5C);
const GREY: Color32 = Color32::from_rgb(0x73, 0x72, 0x6C);
const OKG: Color32 = Color32::from_rgb(0x5C, 0x8A, 0x5C);
const RED: Color32 = Color32::from_rgb(0xB4, 0x45, 0x3A);
const TAN: Color32 = Color32::from_rgb(0xC9, 0x96, 0x6C);
const HAIR: Color32 = Color32::from_rgb(0xE5, 0xE2, 0xDA);

fn native_options() -> eframe::NativeOptions {
    eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([440.0, 600.0])
            .with_min_inner_size([380.0, 480.0])
            .with_title("vrc-translate"),
        ..Default::default()
    }
}

pub fn run(shared: Arc<Shared>) -> Result<()> {
    eframe::run_native(
        "vrc-translate",
        native_options(),
        Box::new(|cc| Ok(Box::new(App::new(cc, shared)))),
    )
    .map_err(|e| anyhow::anyhow!("eframe failed: {e}"))
}

struct App {
    shared: Arc<Shared>,
    _tray: Option<TrayIcon>,
    show_id: Option<MenuId>,
    mute_id: Option<MenuId>,
    quit_id: Option<MenuId>,
    visible: bool,
    quitting: bool,
    meter: f32, // smoothed mic level
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>, shared: Arc<Shared>) -> App {
        install_fonts(&cc.egui_ctx);

        let mut v = egui::Visuals::light();
        v.panel_fill = IVORY;
        v.window_fill = IVORY;
        v.override_text_color = Some(CHAR);
        cc.egui_ctx.set_visuals(v);

        let (tray, show_id, mute_id, quit_id) = match build_tray() {
            Ok((t, a, b, c)) => (Some(t), Some(a), Some(b), Some(c)),
            Err(e) => {
                eprintln!("[tray] disabled: {e}");
                (None, None, None, None)
            }
        };

        App {
            shared,
            _tray: tray,
            show_id,
            mute_id,
            quit_id,
            visible: true,
            quitting: false,
            meter: 0.0,
        }
    }

    fn toggle_visible(&mut self, ctx: &egui::Context) {
        self.visible = !self.visible;
        ctx.send_viewport_cmd(egui::ViewportCommand::Visible(self.visible));
        if self.visible {
            ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
        }
    }

    fn quit(&mut self, ctx: &egui::Context) {
        self.quitting = true;
        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Tray menu clicks.
        while let Ok(ev) = MenuEvent::receiver().try_recv() {
            if self.show_id.as_ref() == Some(&ev.id) {
                self.toggle_visible(ctx);
            } else if self.mute_id.as_ref() == Some(&ev.id) {
                self.shared.toggle_mute();
            } else if self.quit_id.as_ref() == Some(&ev.id) {
                self.quit(ctx);
            }
        }
        // Drain tray pointer events (we don't act on them, but keep the queue empty).
        while TrayIconEvent::receiver().try_recv().is_ok() {}

        // Close button → hide to tray instead of quitting.
        if ctx.input(|i| i.viewport().close_requested()) && !self.quitting {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.visible = false;
            ctx.send_viewport_cmd(egui::ViewportCommand::Visible(false));
        }

        let snap = self.shared.snapshot();
        let muted = self.shared.is_muted();

        // Smooth the meter so it doesn't jitter; scale RMS into a 0..1 bar.
        let level = (self.shared.mic_level() * 4.0).clamp(0.0, 1.0);
        self.meter = self.meter * 0.6 + level * 0.4;

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new("vrc-translate").size(22.0).color(CHAR).strong());
                ui.add_space(6.0);
                pill(ui, "TYPHOON ASR");
            });
            ui.label(RichText::new(&snap.status).size(12.0).color(GREY));
            hairline(ui);
            ui.add_space(6.0);

            // Health dots — the translate dot is labeled with the active backend.
            // Spread evenly across the row rather than clustered to the left.
            let mt_label = if snap.engine.is_empty() { "Translate" } else { snap.engine.as_str() };
            ui.columns(4, |cols| {
                dot(&mut cols[0], "Mic", snap.mic);
                dot(&mut cols[1], "STT", snap.stt);
                dot(&mut cols[2], mt_label, snap.tr);
                dot(&mut cols[3], "VRChat", snap.osc);
            });
            ui.add_space(4.0);

            // Pipeline / model line.
            let mt_detail = if !self.shared.translate_enabled() {
                "Thai only (no translation)".to_string()
            } else if snap.engine.is_empty() {
                "starting…".to_string()
            } else if snap.model.is_empty() {
                snap.engine.clone()
            } else {
                format!("{} · {}", snap.engine, snap.model)
            };
            ui.label(
                RichText::new(format!("Typhoon ASR  →  {mt_detail}"))
                    .size(11.0)
                    .color(GREY),
            );
            ui.add_space(8.0);

            // Microphone panel: level meter + gain slider grouped together, so
            // the meter gives immediate feedback on where the slider is set.
            card(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    mic_icon(ui, GREY);
                    ui.label(RichText::new("MICROPHONE").size(10.0).color(GREY).strong());
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!("{:.0}%", self.meter * 100.0))
                                .size(10.5)
                                .color(GREY),
                        );
                    });
                });
                ui.add_space(6.0);
                // Bordered track (matches the transcript/mic card's hairline
                // treatment) so the meter reads as an inset control, not a
                // bare fill.
                egui::Frame::none()
                    .stroke(egui::Stroke::new(1.0, HAIR))
                    .rounding(4.0)
                    .show(ui, |ui| {
                        let bar = egui::ProgressBar::new(self.meter)
                            .desired_height(7.0)
                            .fill(if muted { GREY } else { CLAY });
                        ui.add(bar);
                    });
                ui.add_space(10.0);

                let mut gain = self.shared.mic_gain_db();
                ui.horizontal(|ui| {
                    ui.label(RichText::new("GAIN").size(10.0).color(GREY).strong());
                    let resp = ui.add(
                        egui::Slider::new(&mut gain, MIC_GAIN_DB_MIN..=MIC_GAIN_DB_MAX)
                            .show_value(false)
                            .step_by(1.0),
                    );
                    // Center tick marking 0 dB (the range is symmetric, so the
                    // track's midpoint is the unity-gain point).
                    let x = resp.rect.center().x;
                    ui.painter().line_segment(
                        [
                            egui::pos2(x, resp.rect.top() + 1.0),
                            egui::pos2(x, resp.rect.bottom() - 1.0),
                        ],
                        egui::Stroke::new(1.2, GREY),
                    );
                    let gain_label = if gain == 0.0 {
                        "0 dB".to_string()
                    } else {
                        format!("{gain:+.0} dB")
                    };
                    ui.label(RichText::new(gain_label).size(12.0).color(CHAR).strong());
                    if resp.changed() {
                        self.shared.set_mic_gain_db(gain);
                    }
                });
                if gain != 0.0 {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
                        let reset = egui::Button::new(
                            RichText::new("reset to 0 dB").size(10.5).color(GREY),
                        )
                        .small()
                        .frame(false);
                        if ui.add(reset).clicked() {
                            self.shared.set_mic_gain_db(0.0);
                        }
                    });
                }
            });
            ui.add_space(10.0);

            // Mute toggle.
            let label = if muted { "MUTED  —  click to go live" } else { "LIVE  —  click to mute" };
            let btn = egui::Button::new(RichText::new(label).size(15.0).color(Color32::WHITE))
                .fill(if muted { RED } else { OKG })
                .min_size(egui::vec2(ui.available_width(), 38.0))
                .rounding(8.0);
            if ui.add(btn).clicked() {
                self.shared.toggle_mute();
            }
            ui.add_space(6.0);

            // Translate on/off (Thai-only mode).
            let translating = self.shared.translate_enabled();
            let tlabel = if translating {
                "Translating  →  tap for Thai-only"
            } else {
                "Thai only (ไม่แปล)  →  tap to translate"
            };
            let tbtn = egui::Button::new(
                RichText::new(tlabel)
                    .size(13.0)
                    .color(if translating { CHAR } else { Color32::WHITE }),
            )
            .fill(if translating { IVORY2 } else { CLAY })
            .stroke(egui::Stroke::new(1.0, HAIR))
            .min_size(egui::vec2(ui.available_width(), 30.0))
            .rounding(8.0);
            if ui.add(tbtn).clicked() {
                self.shared.toggle_translate();
            }
            ui.add_space(12.0);

            // Latest result card.
            card(ui, |ui| {
                if snap.thai.is_empty() {
                    ui.label(RichText::new("Waiting for speech…").italics().color(GREY));
                } else {
                    ui.label(RichText::new("TH").size(10.0).color(GREY));
                    ui.label(RichText::new(&snap.thai).size(16.0).color(CHAR));
                    ui.add_space(8.0);
                    ui.label(RichText::new(&snap.primary).size(18.0).color(CLAY).strong());
                    ui.label(RichText::new(&snap.secondary).size(15.0).color(CHAR));
                }
            });
            ui.add_space(6.0);

            // Latency line.
            if snap.total_ms > 0 {
                ui.label(
                    RichText::new(format!(
                        "transcribe {} ms · translate {} ms · total {} ms · {} utterances",
                        snap.stt_ms, snap.tr_ms, snap.total_ms, snap.utterances
                    ))
                    .size(11.0)
                    .color(GREY),
                );
            }

            // Recent log.
            ui.add_space(6.0);
            egui::CollapsingHeader::new(RichText::new("Activity").size(12.0).color(GREY))
                .default_open(false)
                .show(ui, |ui| {
                    for line in snap.log.iter().rev() {
                        ui.label(RichText::new(line).size(11.0).color(GREY));
                    }
                });

            // Footer.
            ui.with_layout(egui::Layout::bottom_up(egui::Align::Min), |ui| {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    let quit = egui::Button::new(RichText::new("Quit").size(12.0).color(GREY))
                        .small()
                        .frame(false);
                    if ui.add(quit).clicked() {
                        self.quit(ctx);
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new("✕ closes to tray")
                                .size(10.0)
                                .italics()
                                .color(GREY),
                        );
                    });
                });
                hairline(ui);
            });
        });

        // Keep the meter and transcript live without burning CPU.
        ctx.request_repaint_after(Duration::from_millis(120));
    }
}

fn dot(ui: &mut egui::Ui, label: &str, h: Health) {
    let color = match h {
        Health::Ok => OKG,
        Health::Connecting => TAN,
        Health::Warn => CLAY,
        Health::Down => RED,
    };
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        ui.label(RichText::new("●").color(color));
        ui.label(RichText::new(label).size(12.0).color(GREY));
    });
}

/// Small rounded badge, e.g. the "TYPHOON ASR" tag next to the app title.
fn pill(ui: &mut egui::Ui, text: &str) {
    egui::Frame::none()
        .fill(IVORY2)
        .stroke(egui::Stroke::new(1.0, HAIR))
        .rounding(10.0)
        .inner_margin(egui::Margin::symmetric(9.0, 3.0))
        .show(ui, |ui| {
            ui.label(
                RichText::new(text)
                    .size(10.0)
                    .color(TAN)
                    .strong(),
            );
        });
}

/// Small hand-painted mic glyph (head + stand), used next to the microphone
/// panel's label. No icon font is bundled, so this is drawn directly.
fn mic_icon(ui: &mut egui::Ui, color: Color32) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 12.0), egui::Sense::hover());
    let cx = rect.center().x;
    let top = rect.top();
    let painter = ui.painter();
    let head = egui::Rect::from_center_size(egui::pos2(cx, top + 3.5), egui::vec2(5.0, 7.0));
    painter.rect_filled(head, egui::Rounding::same(2.5), color);
    let stroke = egui::Stroke::new(1.1, color);
    painter.line_segment([egui::pos2(cx - 3.0, top + 6.0), egui::pos2(cx - 3.0, top + 8.0)], stroke);
    painter.line_segment([egui::pos2(cx + 3.0, top + 6.0), egui::pos2(cx + 3.0, top + 8.0)], stroke);
    painter.line_segment([egui::pos2(cx - 3.0, top + 8.0), egui::pos2(cx + 3.0, top + 8.0)], stroke);
    painter.line_segment([egui::pos2(cx, top + 8.0), egui::pos2(cx, rect.bottom())], stroke);
    painter.line_segment(
        [egui::pos2(cx - 2.5, rect.bottom()), egui::pos2(cx + 2.5, rect.bottom())],
        stroke,
    );
}

fn hairline(ui: &mut egui::Ui) {
    let w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(egui::vec2(w, 1.0), egui::Sense::hover());
    ui.painter().rect_filled(rect, 0.0, HAIR);
}

fn card(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::none()
        .fill(IVORY2)
        .stroke(egui::Stroke::new(1.0, HAIR))
        .rounding(9.0)
        .inner_margin(egui::Margin::same(13.0))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add(ui);
        });
}

/// egui's bundled fonts cover neither Thai nor Japanese. Load Windows system
/// fonts as fallbacks (per-glyph) so transcripts and translations render.
fn install_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    let mut names: Vec<String> = Vec::new();

    // (key, candidate file paths) — first that loads wins for that role.
    let candidates: [(&str, &[&str]); 3] = [
        ("jp", &[r"C:\Windows\Fonts\YuGothR.ttc", r"C:\Windows\Fonts\meiryo.ttc", r"C:\Windows\Fonts\msgothic.ttc"]),
        ("thai", &[r"C:\Windows\Fonts\tahoma.ttf", r"C:\Windows\Fonts\LeelaUIb.ttf"]),
        ("latin", &[r"C:\Windows\Fonts\segoeui.ttf"]),
    ];

    for (key, paths) in candidates {
        for path in paths {
            if let Ok(bytes) = std::fs::read(path) {
                fonts
                    .font_data
                    .insert(key.to_string(), egui::FontData::from_owned(bytes));
                names.push(key.to_string());
                break;
            }
        }
    }

    // Prepend our fonts (highest priority first: jp, thai, latin) so egui falls
    // back across them before its bundled Latin font.
    if let Some(fam) = fonts.families.get_mut(&egui::FontFamily::Proportional) {
        for name in names.iter().rev() {
            fam.insert(0, name.clone());
        }
    }
    if let Some(fam) = fonts.families.get_mut(&egui::FontFamily::Monospace) {
        for name in names.iter().rev() {
            fam.insert(0, name.clone());
        }
    }
    ctx.set_fonts(fonts);
}

fn build_tray() -> Result<(TrayIcon, MenuId, MenuId, MenuId)> {
    let menu = Menu::new();
    let show = MenuItem::new("Show / hide window", true, None);
    let mute = MenuItem::new("Toggle mute", true, None);
    let quit = MenuItem::new("Quit", true, None);
    menu.append_items(&[&show, &mute, &PredefinedMenuItem::separator(), &quit])
        .map_err(|e| anyhow::anyhow!("tray menu: {e}"))?;

    let tray = TrayIconBuilder::new()
        .with_tooltip("vrc-translate — Thai → JA/EN")
        .with_menu(Box::new(menu))
        .with_icon(make_icon())
        .build()
        .map_err(|e| anyhow::anyhow!("tray icon: {e}"))?;

    Ok((tray, show.id().clone(), mute.id().clone(), quit.id().clone()))
}

/// A simple clay-colored filled circle, generated at runtime (no asset file).
fn make_icon() -> Icon {
    let size: u32 = 32;
    let mut rgba = vec![0u8; (size * size * 4) as usize];
    let c = size as f32 / 2.0;
    let r = c - 1.0;
    for y in 0..size {
        for x in 0..size {
            let dx = x as f32 + 0.5 - c;
            let dy = y as f32 + 0.5 - c;
            if dx * dx + dy * dy <= r * r {
                let i = ((y * size + x) * 4) as usize;
                rgba[i] = 0xCC;
                rgba[i + 1] = 0x78;
                rgba[i + 2] = 0x5C;
                rgba[i + 3] = 0xFF;
            }
        }
    }
    Icon::from_rgba(rgba, size, size).expect("building tray icon")
}
