//! The tray app: global shortcut (XDG portal), record -> transcribe (asr: long takes are cut at pauses) -> paste.
//! All settings live in the tray menu (saved to config.toml on every change).
use std::sync::atomic::Ordering;
use std::sync::{Arc, mpsc as std_mpsc};
use std::time::{Duration, Instant};

#[cfg(target_os = "linux")]
use futures_util::StreamExt;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::mpsc;

use crate::config::{Config, KeepLoaded, Output, PasteKeys};
use crate::output::{Keyboard, Notice};
use crate::icons::Icon;
use crate::{RATE, asr, audio, models, tray};

pub const APP_ID: &str = "local.dictation.Dictation";

/// Linux/macOS: the control socket's file, in the user's own runtime/temp folder.
pub fn socket_path() -> std::path::PathBuf {
    std::env::var_os("XDG_RUNTIME_DIR").map_or_else(std::env::temp_dir, Into::into).join("dictation.sock")
}

/// Where the running app listens (interprocess "local socket"): Linux/macOS the socket file above, Windows a named
/// pipe (pipe names are machine-wide: per user).
fn socket_name() -> std::io::Result<interprocess::local_socket::Name<'static>> {
    use interprocess::local_socket::{GenericFilePath, GenericNamespaced, ToFsName, ToNsName};
    if cfg!(windows) {
        format!("dictation-{}", std::env::var("USERNAME").unwrap_or_default()).to_ns_name::<GenericNamespaced>()
    } else {
        socket_path().to_fs_name::<GenericFilePath>()
    }
}

pub enum Ev {
    /// Start or stop a take (tray menu, `dictation toggle`).
    Toggle,
    /// The global shortcut went down (when): starts or stops a take like Toggle.
    ShortcutDown(Instant),
    /// The global shortcut was released (when): if it started the take and was held down (HOLD), the take stops.
    /// Both carry the time they happened: the loop can be busy between handling the two (opening the microphone
    /// blocks it), and timing that instead made a quick tap count as held, stopping the take at once.
    ShortcutUp(Instant),
    /// The microphone of take number .0 delivers real sound (audio::Recorder::start): now show "recording".
    MicLive(u64),
    /// New settings chosen in the tray menu.
    Set(Config),
    /// config.toml edited by hand (`dictation reload`).
    Download,
    Downloaded(Result<(), String>),
    ConfigureShortcut,
    /// macOS/Windows: pick a shortcut by pressing it (true = read aloud, false = dictation).
    PickKey(bool),
    /// The key picked for it.
    KeyPicked(bool, String),
    /// Download the chosen voice model (read aloud).
    VoiceDownload,
    /// Its download ended.
    VoiceDownloaded(Result<(), String>),
    Quit,
    /// Tray "Open at login" ticked (true) or unticked.
    SetLogin(bool),
    /// Tray "Terminal command" ticked (true) or unticked.
    SetCli(bool),
    /// Periodic check for the idle unload.
    Tick,
    UnloadNow,
    /// The global shortcut now in effect ("" = none).
    Shortcut(String),
    /// Linux: the read-aloud shortcut now in effect (portal; "" = none).
    SpeakShortcut(String),
    /// macOS/Windows: the chosen shortcut could not be registered (why).
    ShortcutFailed(String),
    EngineLoaded(Result<String, String>),
    Done(Result<Take, String>),
    /// A file's audio (media::read) -> its text, or subtitles (.srt content) if `srt`, back to the sender.
    File(Vec<f32>, bool, tokio::sync::oneshot::Sender<Result<String, String>>),
    /// The take or file being transcribed: share done, 0..1 (audio over 30 s only).
    Progress(f64),
    /// A file being read (decoded) before it's transcribed: (its name, share done 0..1); None = reading ended.
    Reading(Option<(String, f64, u64)>),
    /// A file's text was sent back.
    FileDone,
    /// Tray "Transcribe a file": pick files, each one's text (or subtitles if true) saved next to it.
    PickFiles(bool),
    /// One picked file done: (file name, the .txt written) or what went wrong.
    FileSaved(Result<(String, std::path::PathBuf), String>),
    /// macOS, tray "Voice a file": pick text files, each one voiced (as Opus if true, else WAV), saved where asked.
    PickTextFiles(bool),
    /// Voice a text (file name, text) with the read-aloud model -> mono samples and their rate.
    VoiceText(String, String, tokio::sync::oneshot::Sender<Result<(Vec<f32>, u32), String>>),
    /// One text file voiced and saved: (file name, the audio file written) or what went wrong.
    VoiceSaved(Result<(String, std::path::PathBuf), String>),
    /// The one-time GPU optimization (sweep): share done, 0..1.
    SweepProgress(f64),
    /// The sweep finished; the model stays loaded. Ok = load/sweep info.
    Swept(Result<String, String>),
    /// The speak shortcut was pressed (read the selection aloud, or stop).
    Speak,
    /// Tray "Unload now" under "Keep read aloud model loaded".
    SpeakUnload,
    /// macOS: a read-aloud press handled to the end (the read finished or stopped, or nothing to read).
    SpeakDone,
    /// A text voiced (or failed): one less voicing running.
    VoiceDone,
    /// Tray "Stop transcribing" / "Stop voicing", or `dictation stop` without a take: stop the file job (a tray batch
    /// stops entirely: no further files). `keep`: save what's done (the files done and the running one's part, tray
    /// "Stop and keep the part done", `dictation stop --keep`), else nothing.
    StopFile(bool),
    /// Something the text-to-speech thread wants to tell (title, body).
    SpeakNotice(String, String),
    /// A command from the control socket (`dictation start` etc.): the reply (one JSON line) goes back on the sender.
    Command(Command, tokio::sync::oneshot::Sender<String>),
}

/// What `dictation start|stop|unload|download|get|set` asks the running app.
pub enum Command {
    Start,
    Stop { keep: bool },
    Unload,
    Download,
    Get,
    Set(String, String),
}

pub struct Take {
    audio: Vec<f32>,
    /// The whole take's text.
    text: String,
    ms: f64,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum State {
    NoModel,
    Idle,
    /// A take started, but the microphone gives no sound yet (a Bluetooth headset switching to headset mode):
    /// not shown as recording, so nobody speaks into it yet.
    Starting,
    Recording,
    Transcribing,
    /// One-time per GPU: compiling (and tuning) kernels for every take length (Job::Sweep). No takes meanwhile.
    Optimizing,
}

/// Whether the speech model is in (GPU) memory. Independent of State: a take can start while it loads.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Mem {
    Unloaded,
    Loading,
    Loaded,
}

// ---------------------------------------------------------------- engine: owns the model, runs on its own thread

enum Job {
    /// `cpu`: the encoder on the CPU (no kernel cache used). `ane`: on the Neural Engine, its CoreML models' folder.
    Load { weights: std::path::PathBuf, kernels: std::path::PathBuf, cpu: bool, ane: Option<std::path::PathBuf> },
    /// Load + sweep (asr::Asr::sweep) + mark the GPU's kernel cache as swept. Progress -> Ev::SweepProgress.
    #[cfg(gpu)]
    Sweep { weights: std::path::PathBuf, kernels: std::path::PathBuf },
    /// The Neural Engine models' first load (macOS compiles them), asr::Asr::prepare_ane; `dir`: their folder.
    /// Progress -> Ev::SweepProgress, done -> Ev::Swept, like the GPU's sweep.
    PrepareAne { weights: std::path::PathBuf, dir: std::path::PathBuf },
    Unload,
    /// A take started (true) or stopped (false): while one is recorded, the Neural Engine is kept awake.
    Recording(bool),
    Transcribe(Vec<f32>),
    /// A file: Ev::FileDone, then the text (`srt`: subtitles) goes straight back to the sender.
    File(Vec<f32>, bool, tokio::sync::oneshot::Sender<Result<String, String>>),
}

fn timing_line(what: &str, s: &asr::Timing) {
    println!("  {what}mel {:.0} ms, pauses {:.0} ms, encoder {:.0} ms, decoder {:.0} ms", s.mel, s.vad, s.enc, s.dec);
}

/// While a take is recorded, the Neural Engine runs one encode of silence after this long without work: it winds
/// down when idle and the take's own encode would pay +100-140 ms after 16+ s. One run (~130 ms) every 4 s leaves
/// ~15 ms; a stop during a run waits for its rest (~3.5% of takes, ~65 ms on average).
/// The shortcut held at least this long when starting a take = push to talk (release stops it); a shorter tap
/// leaves the take running until the next press. Taps last ~0.1-0.2 s.
const HOLD: Duration = Duration::from_millis(400);
/// Presses closer together than this while the shortcut is not released count as key repeat (key repeat runs at
/// ~30-80 ms); without release events (an old desktop) a real second press is practically always further apart.
const REPEAT_GAP: Duration = Duration::from_millis(500);

const KEEP_AWAKE: Duration = Duration::from_secs(4);

/// `f(done)` at most once per percent of progress.
fn every_percent(mut f: impl FnMut(f64)) -> impl FnMut(f64) {
    let mut sent = 0.0;
    move |done| {
        if done - sent >= 0.01 {
            sent = done;
            f(done);
        }
    }
}

/// `progress(done)` for a transcription -> Ev::Progress.
fn progress_sender(ev: &mpsc::UnboundedSender<Ev>) -> impl FnMut(f64) + '_ {
    every_percent(move |done| {
        let _ = ev.send(Ev::Progress(done));
    })
}

/// A media file -> 16 kHz audio (media::read) off the async thread, its progress shown in the tray (Ev::Reading).
async fn read_file(tx: &mpsc::UnboundedSender<Ev>, path: std::path::PathBuf) -> Result<Vec<f32>, String> {
    let name = path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned());
    let bytes = std::fs::metadata(&path).map_or(0, |m| m.len());
    let _ = tx.send(Ev::Reading(Some((name.clone(), 0.0, bytes))));
    let t = tx.clone();
    let progress = every_percent(move |done| {
        let _ = t.send(Ev::Reading(Some((name.clone(), done, bytes))));
    });
    let r = tokio::task::spawn_blocking(move || crate::media::read_progress(&path, progress)).await;
    let _ = tx.send(Ev::Reading(None));
    r.unwrap_or_else(|e| Err(e.to_string()))
}

fn engine(jobs: std_mpsc::Receiver<Job>, ev: mpsc::UnboundedSender<Ev>) {
    let mut model: Option<asr::Asr> = None;
    let mut load_err: Option<String> = None; // why the last load failed: the reason a take then gets
    let mut recording = false;
    let mut awake_runs = 0u32;
    loop {
        let job = if recording && model.is_some() {
            match jobs.recv_timeout(KEEP_AWAKE) {
                Ok(job) => job,
                Err(std_mpsc::RecvTimeoutError::Timeout) => {
                    // Not the Neural Engine: nothing to keep awake, stop asking until the next take.
                    if model.as_mut().is_some_and(|a| a.keep_awake()) {
                        awake_runs += 1;
                    } else {
                        recording = false;
                    }
                    continue;
                }
                Err(std_mpsc::RecvTimeoutError::Disconnected) => break,
            }
        } else {
            match jobs.recv() {
                Ok(job) => job,
                Err(_) => break,
            }
        };
        match job {
            Job::Recording(on) => {
                recording = on;
                if !on && awake_runs > 0 {
                    println!("  kept the Neural Engine awake: {awake_runs} runs");
                }
                awake_runs = 0;
            }
            Job::Load { weights, kernels, cpu, ane } => {
                model = None; // free the old model first (VRAM)
                let t = Instant::now();
                let r = (|| -> Result<String, String> {
                    let mut a = if let Some(dir) = ane {
                        asr::Asr::load_ane(&weights, &dir, |_| {})?
                    } else if cpu {
                        asr::Asr::load_cpu(&weights)?
                    } else {
                        #[cfg(gpu)]
                        {
                            asr::set_kernel_cache(&kernels);
                            asr::Asr::load(&weights)?
                        }
                        #[cfg(not(gpu))]
                        return Err(format!("no GPU path in this build ({})", kernels.display()));
                    };
                    a.run(&vec![0.0; RATE])?; // warm-up (the first run of new kernels compiles them, then cached)
                    model = Some(a);
                    Ok(format!("loaded in {:.1} s", t.elapsed().as_secs_f64()))
                })();
                load_err = r.as_ref().err().cloned();
                let _ = ev.send(Ev::EngineLoaded(r));
            }
            Job::PrepareAne { weights, dir } => {
                model = None;
                let t = Instant::now();
                let r = asr::Asr::prepare_ane(&weights, &dir, |done| {
                    let _ = ev.send(Ev::SweepProgress(done));
                })
                .map(|a| {
                    model = Some(a);
                    format!("prepared in {:.0} s", t.elapsed().as_secs_f64())
                });
                let _ = ev.send(Ev::Swept(r));
            }
            #[cfg(gpu)]
            Job::Sweep { weights, kernels } => {
                model = None;
                asr::set_kernel_cache(&kernels);
                let t = Instant::now();
                let r = (|| -> Result<String, String> {
                    let mut a = asr::Asr::load(&weights)?;
                    let mut sent = 0.0;
                    a.sweep(false, |done, _, _| {
                        if done - sent >= 0.01 || done >= 1.0 {
                            sent = done;
                            let _ = ev.send(Ev::SweepProgress(done));
                        }
                    })?;
                    asr::mark_swept(&kernels).map_err(|e| e.to_string())?;
                    model = Some(a);
                    Ok(format!("optimized in {:.0} s", t.elapsed().as_secs_f64()))
                })();
                let _ = ev.send(Ev::Swept(r));
            }
            Job::Unload => {
                model = None;
                #[cfg(all(target_os = "linux", target_env = "gnu"))]
                unsafe {
                    libc::malloc_trim(0); // hand freed heap back to the OS (glibc keeps it otherwise)
                }
            }
            Job::Transcribe(x) => {
                let t = Instant::now();
                let r = match model.as_mut() {
                    Some(a) => a.run_progress(&x, progress_sender(&ev)),
                    None => Err(load_err.clone().unwrap_or_else(|| "The speech model isn't loaded.".into())),
                };
                let ms = t.elapsed().as_secs_f64() * 1000.0;
                if let Ok((_, s)) = &r {
                    timing_line("", s);
                }
                let _ = ev.send(Ev::Done(r.map(|(text, _)| Take { audio: x, text, ms })));
            }
            Job::File(x, srt, reply) => {
                let t = Instant::now();
                let progress = progress_sender(&ev);
                let r = match model.as_mut() {
                    Some(a) if srt => a.run_words_progress(&x, progress).map(|(w, s)| (crate::subtitles::srt(&w), s)),
                    Some(a) => a.run_progress(&x, progress),
                    None => Err(load_err.clone().unwrap_or_else(|| "The speech model isn't loaded.".into())),
                };
                if let Ok((_, s)) = &r {
                    timing_line("", s);
                    println!("file: {:.1}s audio, {:.0} ms", x.len() as f64 / RATE as f64, t.elapsed().as_secs_f64() * 1000.0);
                }
                // Done first: a tray batch sends its next file on getting the reply, which must find this one done.
                let _ = ev.send(Ev::FileDone);
                let _ = reply.send(r.map(|(text, _)| text));
            }
        }
    }
}

// ---------------------------------------------------------------- tray (status + every setting)

struct Tray {
    state: State,
    mem: Mem,
    shortcut: String,
    /// Linux: the read-aloud shortcut in effect (portal; macOS has it in `cfg.speak_shortcut`).
    speak_shortcut: String,
    detail: String,
    cfg: Config,
    mics: Vec<(String, String)>,
    /// (percent, checking the SHA-256) while downloading the model.
    download: Option<(u32, bool)>,
    /// The voice model's download, % done.
    voice_download: Option<u32>,
    /// The GPU in use (asr::gpu) and every one there is (name, kind).
    gpu: String,
    gpus: Vec<(String, &'static str)>,
    /// While optimizing: percent done.
    sweep: u32,
    /// While a take or file over 30 s is transcribed: percent done.
    progress: Option<u32>,
    /// While a file is read before transcribing: (its name, percent done).
    reading: Option<(String, u32)>,
    /// A text file being voiced (name, % done).
    voicing: Option<(String, u32)>,
    /// Read aloud runs (a press forwarded until its read is done): the status window shows it.
    speaking: bool,
    /// A file job runs: the label of the item that stops it.
    stop_label: Option<&'static str>,
    /// Takes (not files) waiting for or being transcribed: the status window shows for those only.
    takes: usize,
    /// Permissions the system withholds (crate::perms): tray lines that open their settings page.
    missing: Vec<crate::perms::Missing>,
    /// Opens at login (crate::login); None: can't be set here (not running as Dictation.app, other systems).
    login: Option<bool>,
    /// `dictation` on the PATH runs this app (crate::cli); None: can't be offered here.
    cli: Option<bool>,
    /// How the last take ended and its number: the status window's done mark (shown once per take).
    done: Option<(crate::overlay::Outcome, u64)>,
    /// The last take's length and how long transcribing it took ("" before the first take).
    last: String,
    /// When the take being recorded started (shown as its length, live).
    rec_since: Option<Instant>,
    /// The running file job's size ("12:34 of audio", "3320 words", "4.2 MB file" while it's read).
    job_size: Option<String>,
    /// When the running file job started (shown as its time so far, live).
    job_since: Option<Instant>,
    /// The job's current phase (reading the file, transcribing, voicing) and its recent progress (when, percent), the
    /// last ETA_WINDOW of it: time left is estimated from that pace, within the phase (each counts from 0 to 100).
    phase: std::cell::RefCell<Option<(&'static str, std::collections::VecDeque<(Instant, u32)>)>>,
    tx: mpsc::UnboundedSender<Ev>,
}

impl Tray {
    fn status_text(&self) -> String {
        let key = if self.shortcut.is_empty() { String::new() } else { format!(" — {}", self.shortcut) };
        match self.download {
            Some((_, true)) => return format!("Checking and converting {}…", models::current().name),
            Some((pct, false)) => return format!("Downloading {}… {pct}%", models::current().name),
            None => {}
        }
        match self.state {
            State::NoModel => "No model yet — download it under Dictation model".into(),
            State::Idle | State::Transcribing if let Some((name, pct)) = &self.voicing => format!("Voicing {name}… {pct}%"),
            State::Idle | State::Transcribing if let Some((name, pct)) = &self.reading => format!("Reading {name}… {pct}%"),
            State::Idle => format!("Ready{key}"),
            State::Starting => "Starting the microphone…".into(),
            State::Recording => {
                let s = self.rec_since.map_or(0, |t| t.elapsed().as_secs());
                format!("● Recording {}:{:02}{key}", s / 60, s % 60)
            }
            State::Transcribing => match self.progress {
                Some(pct) => format!("Transcribing… {pct}%"),
                None => "Transcribing…".into(),
            },
            State::Optimizing if models::current().ane => format!("Preparing for the Neural Engine… {}%", self.sweep),
            State::Optimizing => {
                format!("Speeding up dictation for {}… {}%", self.gpu, self.sweep)
            }
        }
    }

    /// The line under the status while a file job runs: its time so far and, once it's under way, the time left at the
    /// pace of the last ETA_WINDOW ("0:31 elapsed, about 0:45 left"). None for a take or nothing running.
    fn job_time(&self) -> Option<String> {
        let since = self.job_since?;
        let (phase, pct) = match (&self.voicing, &self.reading, self.state, self.progress) {
            (Some((_, pct)), ..) => ("voicing", *pct),
            (_, Some((_, pct)), ..) => ("reading", *pct),
            (.., State::Transcribing, Some(pct)) => ("transcribing", pct),
            _ => ("", 0), // between phases: time so far only
        };
        let now = Instant::now();
        let mut cur = self.phase.borrow_mut();
        if cur.as_ref().is_none_or(|(p, _)| *p != phase) {
            *cur = Some((phase, Default::default()));
        }
        let seen = &mut cur.as_mut().unwrap().1;
        if seen.back().is_none_or(|&(_, p)| p != pct) {
            seen.push_back((now, pct));
        }
        // Keep one sample at or past the window's start, so the pace spans the whole window once there is that much.
        while seen.len() > 2 && now - seen[1].0 >= ETA_WINDOW {
            seen.pop_front();
        }
        let mut out = format!("{} elapsed", mmss(since.elapsed().as_secs()));
        if let Some(size) = &self.job_size {
            out = format!("{size} — {out}");
        }
        let (t0, p0) = seen[0];
        let secs = (now - t0).as_secs_f64();
        if pct < 100 && pct > p0 && secs > 0.0 {
            let left = secs / (pct - p0) as f64 * (100 - pct) as f64;
            out += &format!(", about {} left", mmss(left.round() as u64));
        }
        Some(out)
    }

    fn mem_text(&self) -> String {
        if self.state == State::Optimizing {
            return if models::current().ane { "macOS compiles the model for it" } else { "Makes dictation faster on this GPU" }.into();
        }
        match self.mem {
            Mem::Unloaded => "Model not loaded (loads when you start, ~1 s)".into(),
            Mem::Loading => "Loading model…".into(),
            Mem::Loaded => format!("Model loaded: {}", self.detail),
        }
    }
}

/// A file job stopped (main_loop's stop_files): nothing saved, or what's done saved.
pub const STOP_DROP: u8 = 1;
pub const STOP_KEEP: u8 = 2;

/// Seconds as m:ss.
fn mmss(s: u64) -> String {
    format!("{}:{:02}", s / 60, s % 60)
}

/// How much of a file job's recent progress the time left is estimated from.
const ETA_WINDOW: Duration = Duration::from_secs(30);

impl Tray {
    /// Linux: the desktop's shortcut settings (portal). macOS/Windows: pick from a list (no system place for it).
    fn shortcut_item(&self) -> tray::Item {
        if cfg!(target_os = "linux") {
            return tray::Item::Action {
                label: if self.shortcut.is_empty() { "Set shortcut…".into() } else { format!("Change shortcut ({})…", self.shortcut) },
                enabled: true,
                click: self.send(|| Ev::ConfigureShortcut),
            };
        }
        let c = &self.cfg;
        self.key_menu("Dictation shortcut", false, &c.shortcut, &self.shortcut, |c, k| c.shortcut = k)
    }

    /// "Read aloud model" (src/tts.rs): the voice model, downloaded from here.
    #[cfg(tts)]
    fn read_aloud_model_item(&self) -> tray::Item {
        use tray::Item::*;
        let chosen = crate::tts::by_id(&self.cfg.speak_model);
        let options = crate::tts::VOICES
            .into_iter()
            .map(|v| {
                let state = if v.installed() { String::new() } else { format!(" ({} MB, not downloaded)", v.size_mb()) };
                (format!("{} — {}{state}", v.name, v.runs_on), self.setting(move |c| c.speak_model = v.id.to_string()))
            })
            .collect();
        let selected = crate::tts::VOICES.iter().position(|v| v.id == chosen.id).unwrap_or(0);
        let mut items = vec![Radio { options, selected }];
        if let Some(pct) = self.voice_download {
            items.extend([Separator, Label(format!("Downloading {}… {pct}%", chosen.name))]);
        } else if !chosen.installed() {
            items.extend([
                Separator,
                Action {
                    label: format!("Download {} ({} MB)", chosen.name, chosen.size_mb()),
                    enabled: true,
                    click: self.send(|| Ev::VoiceDownload),
                },
            ]);
        }
        Sub { label: "Read aloud model".into(), items }
    }

    /// "Keep read aloud model loaded": like dictation's, for the voice model.
    #[cfg(tts)]
    fn read_aloud_keep_item(&self) -> tray::Item {
        use tray::Item::*;
        const KEEP_SPEAK: [(KeepLoaded, &str); 4] = [
            (KeepLoaded::AfterTake, "Unload right after each read"),
            (KeepLoaded::OneMinute, "1 minute after the last read"),
            (KeepLoaded::TenMinutes, "10 minutes after the last read"),
            (KeepLoaded::Always, "Always"),
        ];
        Sub {
            label: "Keep read aloud model loaded".into(),
            items: vec![
                Radio {
                    options: KEEP_SPEAK.iter().map(|&(k, l)| (l.to_string(), self.setting(move |c| c.speak_keep_loaded = k))).collect(),
                    selected: KEEP_SPEAK.iter().position(|&(k, _)| k == self.cfg.speak_keep_loaded).unwrap_or(1),
                },
                Separator,
                Action {
                    label: "Unload now".into(),
                    enabled: crate::tts::LOADED.load(Ordering::Relaxed),
                    click: self.send(|| Ev::SpeakUnload),
                },
            ],
        }
    }

    /// "Read aloud shortcut". Linux: the desktop's shortcut settings (portal), like the dictation one.
    #[cfg(tts)]
    fn read_aloud_shortcut_item(&self) -> tray::Item {
        if cfg!(target_os = "linux") {
            let s = &self.speak_shortcut;
            return tray::Item::Action {
                label: if s.is_empty() { "Set read aloud shortcut…".into() } else { format!("Change read aloud shortcut ({s})…") },
                enabled: true,
                click: self.send(|| Ev::ConfigureShortcut),
            };
        }
        let c = &self.cfg;
        self.key_menu("Read aloud shortcut", true, &c.speak_shortcut, &c.speak_shortcut, |c, k| c.speak_shortcut = k)
    }

    /// A shortcut submenu: "Press a new key…" (the key picker) and "Turn off". `speak`: the read-aloud one. `shown`:
    /// the key in effect, for the title.
    fn key_menu(&self, title: &str, speak: bool, current: &str, shown: &str, set: fn(&mut Config, String)) -> tray::Item {
        tray::Item::Sub {
            label: format!("{title} ({})", if shown.is_empty() { "none" } else { shown }),
            items: vec![
                tray::Item::Action { label: "Press a new key…".into(), enabled: true, click: self.send(move || Ev::PickKey(speak)) },
                tray::Item::Action { label: "Turn off".into(), enabled: !current.is_empty(), click: self.setting(move |c| set(c, String::new())) },
            ],
        }
    }
}

/// "Keep dictation model loaded" choices.
const KEEP: [(KeepLoaded, &str); 4] = [
    (KeepLoaded::AfterTake, "Unload right after each take"),
    (KeepLoaded::OneMinute, "1 minute after the last take"),
    (KeepLoaded::TenMinutes, "10 minutes after the last take"),
    (KeepLoaded::Always, "Always"),
];

fn output_label(o: Output, k: PasteKeys) -> &'static str {
    match (o, k) {
        (Output::Clipboard, _) => "Clipboard only",
        (Output::Paste, PasteKeys::CtrlV) => "Paste with Ctrl+V",
        (Output::Paste, PasteKeys::CtrlShiftV) => "Paste with Ctrl+Shift+V (terminals)",
        (Output::Paste, PasteKeys::ShiftInsert) => "Paste with Shift+Insert (most apps and terminals)",
    }
}

impl Tray {
    /// A menu click that sends this event.
    fn send(&self, ev: impl Fn() -> Ev + Send + Sync + 'static) -> tray::Click {
        let tx = self.tx.clone();
        tray::click(move || {
            let _ = tx.send(ev());
        })
    }

    /// A menu click that changes a setting.
    fn setting(&self, f: impl Fn(&mut Config) + Send + Sync + 'static) -> tray::Click {
        let (tx, cfg) = (self.tx.clone(), self.cfg.clone());
        tray::click(move || {
            let mut c = cfg.clone();
            f(&mut c);
            let _ = tx.send(Ev::Set(c));
        })
    }
}

impl tray::Model for Tray {
    fn icon(&self) -> Icon {
        match self.state {
            State::Recording => Icon::Recording,
            State::Starting => Icon::Starting,
            _ if self.download.is_some() || self.voice_download.is_some() => Icon::Downloading,
            State::Transcribing => Icon::Transcribing,
            _ if self.voicing.is_some() => Icon::Transcribing, // the same "busy" dots: a file being voiced
            State::Idle if self.reading.is_some() => Icon::Transcribing,
            State::Optimizing => Icon::Optimizing,
            State::NoModel => Icon::Warning,
            State::Idle if !self.missing.is_empty() => Icon::Warning, // a permission is missing: the menu says which
            State::Idle => Icon::Idle,
        }
    }
    fn attention(&self) -> bool {
        self.state == State::Recording
    }
    fn overlay(&self) -> crate::overlay::View {
        use crate::overlay::View;
        match self.state {
            _ if !self.cfg.overlay => View::Hidden,
            State::Starting => View::Starting,
            State::Recording => View::Recording,
            _ if self.speaking => View::Speaking,
            State::Transcribing if self.takes > 0 => View::Transcribing(self.progress),
            State::Idle if let Some((o, n)) = self.done => View::Done(o, n),
            _ => View::Hidden,
        }
    }
    fn tooltip(&self) -> (String, String) {
        (format!("Dictation: {}", self.status_text()), self.mem_text())
    }
    fn activate(&self) {
        let _ = self.tx.send(Ev::Toggle); // without a model: says where to download it
    }
    fn menu_opening(&mut self) {
        self.mics = audio::input_devices(); // pick up newly plugged microphones
        self.login = crate::login::enabled(); // may have been switched in the system's settings
        self.cli = crate::cli::enabled();
        self.missing = crate::perms::missing(self.cfg.microphone != audio::SYSTEM_AUDIO); // granted meanwhile?
    }
    fn hotkey(&self) -> String {
        self.cfg.shortcut.clone()
    }
    fn hotkey_pressed(&self) {
        let _ = self.tx.send(Ev::ShortcutDown(Instant::now()));
    }
    fn hotkey_released(&self) {
        let _ = self.tx.send(Ev::ShortcutUp(Instant::now()));
    }
    fn speak_hotkey(&self) -> String {
        if cfg!(all(tts, target_os = "macos")) { self.cfg.speak_shortcut.clone() } else { String::new() }
    }
    fn speak_pressed(&self) {
        let _ = self.tx.send(Ev::Speak);
    }
    fn speak_hotkey_result(&self, key: &str, result: Result<(), String>) {
        if let Err(e) = result {
            let _ = self.tx.send(Ev::ShortcutFailed(format!("Read aloud shortcut {key}: {e}")));
        }
    }
    fn hotkey_result(&self, key: &str, result: Result<(), String>) {
        match result {
            Ok(()) => {
                let _ = self.tx.send(Ev::Shortcut(key.to_string()));
            }
            Err(e) => {
                let _ = self.tx.send(Ev::Shortcut(String::new()));
                let _ = self.tx.send(Ev::ShortcutFailed(e));
            }
        }
    }
    fn menu(&self) -> Vec<tray::Item> {
        use tray::Item::*;
        let recording = matches!(self.state, State::Starting | State::Recording);

        // Model × processor in one list, only combinations that run: a GPU model on each GPU (plus "automatic" when
        // there is more than one) and on the CPU; a CPU-only model on the CPU. Picking the CPU keeps the GPU choice
        // in config.toml for when you switch back.
        let mut model_options = Vec::new();
        let mut model_selected = 0;
        let chosen = models::by_id(&self.cfg.model).id;
        for m in models::ALL {
            let this = m.id == chosen;
            // The Neural Engine model (macOS): that is its only processor.
            if m.ane {
                if cfg!(target_os = "macos") {
                    if this {
                        model_selected = model_options.len();
                    }
                    model_options.push((
                        format!("{} — Neural Engine", m.name),
                        self.setting(move |c| {
                            c.model = m.id.to_string();
                            c.cpu = false;
                        }),
                    ));
                }
                continue;
            }
            if m.gpu {
                let mut gpus: Vec<(String, String)> =
                    self.gpus.iter().map(|(n, k)| (n.clone(), format!("{} — {n} ({k})", m.name))).collect();
                if gpus.len() > 1 {
                    gpus.insert(0, (String::new(), format!("{} — Automatic", m.name)));
                }
                for (gpu, label) in gpus {
                    let matches = gpu == self.cfg.gpu || (self.cfg.gpu.is_empty() && self.gpus.len() == 1);
                    if this && !self.cfg.cpu && matches {
                        model_selected = model_options.len();
                    }
                    model_options.push((
                        label,
                        self.setting(move |c| {
                            c.model = m.id.to_string();
                            c.gpu = gpu.clone();
                            c.cpu = false;
                        }),
                    ));
                }
            }
            if this && self.cfg.cpu {
                model_selected = model_options.len();
            }
            model_options.push((
                format!("{} — CPU", m.name),
                self.setting(move |c| {
                    c.model = m.id.to_string();
                    c.cpu = true;
                }),
            ));
        }

        let outputs = [
            (Output::Paste, PasteKeys::CtrlV),
            (Output::Paste, PasteKeys::CtrlShiftV),
            (Output::Paste, PasteKeys::ShiftInsert),
            (Output::Clipboard, self.cfg.paste_keys),
        ];
        let out_selected = if self.cfg.output == Output::Clipboard {
            3
        } else {
            outputs.iter().position(|&(_, k)| k == self.cfg.paste_keys).unwrap_or(0)
        };

        let mut items = vec![Label(self.status_text())];
        items.extend(self.job_time().map(Label));
        if let Some(label) = self.stop_label {
            items.push(Action { label: label.into(), enabled: true, click: self.send(|| Ev::StopFile(false)) });
            items.push(Action { label: "Stop and keep the part done".into(), enabled: true, click: self.send(|| Ev::StopFile(true)) });
        }
        for &m in &self.missing {
            items.push(Action { label: m.label().into(), enabled: true, click: tray::click(move || m.open_settings()) });
        }
        if !self.last.is_empty() {
            items.push(Label(self.last.clone()));
        }
        if self.state == State::Optimizing {
            // Two lines: one long line made the whole menu too wide.
            items.push(Label(self.mem_text()));
            items.push(Label("Runs once; the computer may feel slow until it's done".into()));
        }
        items.extend([
            Separator,
            Action {
                label: if recording { "Stop dictation" } else { "Start dictation" }.into(),
                enabled: matches!(self.state, State::Idle | State::Starting | State::Recording | State::Transcribing),
                click: self.send(|| Ev::Toggle),
            },
            Sub {
                label: "Transcribe a file".into(),
                items: vec![
                    Action {
                        label: "As text (.txt)…".into(),
                        enabled: matches!(self.state, State::Idle | State::Starting | State::Recording | State::Transcribing),
                        click: self.send(|| Ev::PickFiles(false)),
                    },
                    Action {
                        label: "As subtitles (.srt)…".into(),
                        enabled: matches!(self.state, State::Idle | State::Starting | State::Recording | State::Transcribing),
                        click: self.send(|| Ev::PickFiles(true)),
                    },
                ],
            },
        ]);
        #[cfg(tts)]
        items.push(Sub {
            label: "Voice a file".into(),
            items: vec![
                Action { label: "As WAV (.wav)…".into(), enabled: self.voicing.is_none(), click: self.send(|| Ev::PickTextFiles(false)) },
                Action { label: "As Opus (.opus)…".into(), enabled: self.voicing.is_none(), click: self.send(|| Ev::PickTextFiles(true)) },
            ],
        });
        items.extend([
            Separator,
            Sub {
                label: "Dictation model".into(),
                items: {
                    let mut items = vec![Radio { options: model_options, selected: model_selected }];
                    if self.download.is_some() {
                        items.extend([Separator, Label(self.status_text())]); // "Downloading … n%" / "Checking and converting …"
                    } else if self.state == State::NoModel {
                        let m = models::current();
                        items.extend([
                            Separator,
                            Action { label: format!("Download {} ({} MB)", m.name, m.size_mb()), enabled: true, click: self.send(|| Ev::Download) },
                        ]);
                    }
                    items.extend([
                        Separator,
                        Label("Redux: less memory, less accurate".into()),
                        Label("Switching restarts the app; a new model is downloaded from here".into()),
                    ]);
                    items
                },
            },
        ]);
        #[cfg(tts)]
        items.extend([self.read_aloud_model_item(), self.read_aloud_keep_item()]);
        items.extend([
            Sub {
                label: "Keep dictation model loaded".into(),
                items: vec![
                    Radio {
                        options: KEEP.iter().map(|&(k, l)| (l.to_string(), self.setting(move |c| c.keep_loaded = k))).collect(),
                        selected: KEEP.iter().position(|&(k, _)| k == self.cfg.keep_loaded).unwrap_or(1),
                    },
                    Separator,
                    Action {
                        label: "Unload now".into(),
                        enabled: self.mem == Mem::Loaded && self.state == State::Idle,
                        click: self.send(|| Ev::UnloadNow),
                    },
                ],
            },
            Sub {
                label: "Source".into(),
                items: vec![Radio {
                    options: self
                        .mics
                        .iter()
                        .map(|(id, name)| {
                            let id = id.clone();
                            (name.clone(), self.setting(move |c| c.microphone = id.clone()))
                        })
                        .collect(),
                    selected: self.mics.iter().position(|(id, _)| *id == self.cfg.microphone).unwrap_or(0),
                }],
            },
            Sub {
                label: "Output".into(),
                items: vec![
                    Radio {
                        options: outputs
                            .iter()
                            .map(|&(o, k)| {
                                let set = self.setting(move |c| {
                                    c.output = o;
                                    c.paste_keys = k;
                                });
                                (output_label(o, k).to_string(), set)
                            })
                            .collect(),
                        selected: out_selected,
                    },
                ],
            },
            Check { label: "Sounds".into(), checked: self.cfg.sounds, enabled: true, click: self.setting(|c| c.sounds = !c.sounds) },
            Check { label: "Status window".into(), checked: self.cfg.overlay, enabled: true, click: self.setting(|c| c.overlay = !c.overlay) },
            Check {
                label: "Notifications".into(),
                checked: self.cfg.notifications,
                enabled: true,
                click: self.setting(|c| c.notifications = !c.notifications),
            },
            Check {
                label: "Keep recordings".into(),
                checked: self.cfg.save_recordings,
                enabled: true,
                click: self.setting(|c| c.save_recordings = !c.save_recordings),
            },
        ]);
        if let Some(on) = self.login {
            items.push(Check { label: "Open at login".into(), checked: on, enabled: true, click: self.send(move || Ev::SetLogin(!on)) });
        }
        if let Some(on) = self.cli {
            items.push(Check { label: "Terminal command “dictation”".into(), checked: on, enabled: true, click: self.send(move || Ev::SetCli(!on)) });
        }
        items.extend([
            Action {
                label: "Open app folder…".into(),
                enabled: true,
                click: tray::click(|| {
                    if let Err(e) = crate::open_root() {
                        eprintln!("{e}");
                    }
                }),
            },
            self.shortcut_item(),
        ]);
        #[cfg(tts)]
        items.push(self.read_aloud_shortcut_item());
        items.extend([
            Separator,
            Label(concat!("Dictation ", env!("CARGO_PKG_VERSION")).into()),
            Action { label: "Quit".into(), enabled: true, click: self.send(|| Ev::Quit) },
        ]);
        items
    }
}

// ---------------------------------------------------------------- global shortcut (XDG portal)

#[cfg(target_os = "linux")]
async fn shortcut_task(tx: mpsc::UnboundedSender<Ev>, mut configure: mpsc::UnboundedReceiver<()>) -> ashpd::Result<()> {
    use ashpd::desktop::global_shortcuts::{GlobalShortcuts, NewShortcut, Shortcut};
    // The portal identifies the app by its .desktop file: make sure it exists and points here.
    let written = match ensure_desktop_file() {
        Ok(w) => w,
        Err(e) => {
            eprintln!("desktop file: {e}");
            false
        }
    };
    // A just-written file may take the desktop a moment to notice: retry for a few seconds then.
    let mut tries = if written { 10 } else { 1 };
    loop {
        match ashpd::register_host_app(APP_ID.try_into()?).await {
            Ok(()) => break,
            Err(e) if tries > 1 => {
                tries -= 1;
                eprintln!("register app id: {e}; retrying");
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
            Err(e) => return Err(e),
        }
    }
    let gs = GlobalShortcuts::new().await?;
    let session = gs.create_session(Default::default()).await?;
    let wanted = [
        NewShortcut::new("toggle", "Start / stop dictation").preferred_trigger("LOGO+y"),
        #[cfg(tts)]
        NewShortcut::new("speak", "Read the selected text aloud").preferred_trigger("CTRL+ALT+r"),
    ];
    let bound = gs.bind_shortcuts(&session, &wanted, None, Default::default()).await?.response()?;
    let describe = |s: &[Shortcut], id: &str| {
        s.iter().find(|s| s.id() == id).map(|s| s.trigger_description().to_string()).unwrap_or_default()
    };
    let tell = |s: &[Shortcut]| {
        let _ = tx.send(Ev::Shortcut(describe(s, "toggle")));
        if cfg!(tts) {
            let _ = tx.send(Ev::SpeakShortcut(describe(s, "speak")));
        }
    };
    tell(bound.shortcuts());
    let mut activated = gs.receive_activated().await?;
    let mut deactivated = gs.receive_deactivated().await?;
    let mut changed = gs.receive_shortcuts_changed().await?;
    loop {
        tokio::select! {
            Some(a) = activated.next() => match a.shortcut_id() {
                "toggle" => { let _ = tx.send(Ev::ShortcutDown(Instant::now())); }
                "speak" if cfg!(tts) => { let _ = tx.send(Ev::Speak); }
                _ => {}
            },
            Some(d) = deactivated.next() => if d.shortcut_id() == "toggle" { let _ = tx.send(Ev::ShortcutUp(Instant::now())); },
            Some(c) = changed.next() => tell(c.shortcuts()),
            Some(()) = configure.recv() => {
                if gs.version() >= 2 {
                    if let Err(e) = gs.configure_shortcuts(&session, None, Default::default()).await {
                        eprintln!("configure shortcuts: {e}");
                    }
                } else {
                    eprintln!("portal too old to open the shortcut dialog; use System Settings -> Shortcuts");
                }
            },
            else => break,
        }
    }
    Ok(())
}

/// The app's `.desktop` file (`~/.local/share/applications/<APP_ID>.desktop`; the desktop's app list and what the
/// shortcut portal identifies us by), pointing at this program. Written when missing or different (e.g. the program
/// moved). -> whether it was written.
#[cfg(target_os = "linux")]
fn ensure_desktop_file() -> Result<bool, String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    // Exec: quoted, with the characters the spec wants escaped inside quotes.
    let mut quoted = String::from("\"");
    for c in exe.to_string_lossy().chars() {
        if matches!(c, '"' | '`' | '$' | '\\') {
            quoted.push('\\');
        }
        quoted.push(c);
    }
    quoted.push('"');
    let text = format!(
        "[Desktop Entry]\nType=Application\nName=Dictation\nComment=Offline speech-to-text\nExec={quoted}\n\
         Icon=audio-input-microphone\nTerminal=false\nCategories=Utility;\n"
    );
    let dir = directories::BaseDirs::new().ok_or("no home directory")?.data_dir().join("applications");
    let path = dir.join(format!("{APP_ID}.desktop"));
    if std::fs::read_to_string(&path).is_ok_and(|t| t == text) {
        return Ok(false);
    }
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
    println!("wrote {}", path.display());
    Ok(true)
}

// ---------------------------------------------------------------- control socket (`dictation toggle`; `status` = single-instance check)

async fn socket_task(tx: mpsc::UnboundedSender<Ev>, status: tokio::sync::watch::Receiver<String>) {
    use interprocess::local_socket::ListenerOptions;
    use interprocess::local_socket::tokio::prelude::*;
    // A leftover socket file from a crash is replaced (run() already checked no other copy answers).
    let listener = match socket_name().and_then(|n| ListenerOptions::new().name(n).try_overwrite(true).create_tokio()) {
        Ok(l) => l,
        Err(e) => return eprintln!("control socket: {e}"),
    };
    while let Ok(conn) = listener.accept().await {
        let (tx, status) = (tx.clone(), status.clone());
        tokio::spawn(async move {
            let mut line = String::new();
            if BufReader::new(&conn).read_line(&mut line).await.is_err() {
                return;
            }
            let reply = match line.trim() {
                "toggle" => tx.send(Ev::Toggle).map(|_| "ok".to_string()),
                "status" => Ok(status.borrow().clone()),
                l if matches!(l, "start" | "stop" | "stop-keep" | "unload" | "download" | "get") || l.starts_with("set ") => {
                    let cmd = match l {
                        "start" => Command::Start,
                        "stop" => Command::Stop { keep: false },
                        "stop-keep" => Command::Stop { keep: true },
                        "unload" => Command::Unload,
                        "download" => Command::Download,
                        "get" => Command::Get,
                        _ => {
                            let rest = &l[4..];
                            let (k, v) = rest.split_once(' ').unwrap_or((rest, ""));
                            Command::Set(k.to_string(), v.to_string())
                        }
                    };
                    let (reply, back) = tokio::sync::oneshot::channel();
                    match tx.send(Ev::Command(cmd, reply)) {
                        Ok(()) => Ok(back.await.unwrap_or_else(|_| serde_json::json!({"error": "the app stopped"}).to_string())),
                        Err(e) => Err(e),
                    }
                }
                // "transcribe <path>" / "subtitles <path>" -> {"text": ...} (.srt content for subtitles) or {"error": ...}
                l if l.starts_with("transcribe ") || l.starts_with("subtitles ") => {
                    let (cmd, path) = l.split_once(' ').unwrap();
                    let (srt, path) = (cmd == "subtitles", std::path::PathBuf::from(path));
                    let r = match read_file(&tx, path).await {
                        Ok(x) => {
                            let (reply, back) = tokio::sync::oneshot::channel();
                            match tx.send(Ev::File(x, srt, reply)) {
                                Ok(()) => back.await.unwrap_or_else(|_| Err("the app stopped".into())),
                                Err(_) => Err("the app is shutting down".into()),
                            }
                        }
                        Err(e) => Err(e),
                    };
                    Ok(match r {
                        Ok(text) => serde_json::json!({ "text": text }),
                        Err(e) => serde_json::json!({ "error": e }),
                    }
                    .to_string())
                }
                // "voice-wav <path>" / "voice-opus <path>" -> the audio written next to the text file -> {"file": ...}
                l if cfg!(tts) && (l.starts_with("voice-wav ") || l.starts_with("voice-opus ")) => {
                    let (cmd, path) = l.split_once(' ').unwrap();
                    let (opus, path) = (cmd == "voice-opus", std::path::PathBuf::from(path));
                    let name = path.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
                    let r = match read_text(&path) {
                        Ok(text) => {
                            let (reply, back) = tokio::sync::oneshot::channel();
                            match tx.send(Ev::VoiceText(name, text, reply)) {
                                Ok(()) => back.await.unwrap_or_else(|_| Err("the app stopped".into())),
                                Err(_) => Err("the app is shutting down".into()),
                            }
                        }
                        Err(e) => Err(e),
                    };
                    let r = r.and_then(|audio| {
                        let out = free_name(&path.with_extension(if opus { "opus" } else { "wav" }));
                        write_audio(&out, &audio, opus).map(|()| out)
                    });
                    Ok(match r {
                        Ok(out) => serde_json::json!({ "file": out }),
                        Err(e) => serde_json::json!({ "error": e }),
                    }
                    .to_string())
                }
                _ => Ok("unknown command".to_string()),
            }
            .unwrap_or_else(|_| "shutting down".into());
            let _ = (&conn).write_all(format!("{reply}\n").as_bytes()).await;
        });
    }
}

/// Extensions offered in the file picker (media::read reads by content; "All files" is offered too).
const MEDIA_EXT: &[&str] = &["wav", "mp3", "flac", "ogg", "oga", "opus", "m4a", "aac", "mp4", "m4v", "mov", "mkv", "webm", "aif", "aiff", "caf"];

/// Tray "Transcribe a file": the system's file picker, then each file in turn: decoded here, transcribed by the
/// engine (Ev::File, as `dictation transcribe`), saved next to it (never over an existing file): text as <name>.txt,
/// opened in the default editor; subtitles as <name>.srt (what video players look for), shown in the file manager.
/// A file dialog, waited for off the async thread. rfd's blocking dialogs, not its async ones: on macOS those attach
/// as a sheet to the app's first window, which in a tray app is an invisible one in the menu bar, so the dialog hung
/// from the top of the screen, cut off and unmovable. The blocking ones are free-standing windows (rfd shows them on
/// the main thread itself).
async fn dialog<T: Send + 'static>(show: impl FnOnce() -> Option<T> + Send + 'static) -> Option<T> {
    tokio::task::spawn_blocking(show).await.ok().flatten()
}

async fn pick_files(tx: mpsc::UnboundedSender<Ev>, srt: bool, stop: Arc<std::sync::atomic::AtomicU8>) {
    use std::path::PathBuf;
    let picker = rfd::FileDialog::new()
        .set_title(if srt { "Make subtitles for audio or video" } else { "Transcribe audio or video" })
        .add_filter("Audio and video", MEDIA_EXT)
        .add_filter("All files", &["*"]);
    let files = dialog(move || picker.pick_files()).await.unwrap_or_default();
    let ext = if srt { "srt" } else { "txt" };
    let file_name = |p: &std::path::Path| p.file_name().map_or_else(|| p.display().to_string(), |n| n.to_string_lossy().into_owned());
    // Transcribe all first; failures are reported as they happen.
    let mut done: Vec<(PathBuf, String)> = Vec::new();
    for path in files.iter().cloned() {
        let r = match read_file(&tx, path.clone()).await {
            _ if stop.load(Ordering::Relaxed) == STOP_DROP => return, // stopped: no further files, nothing saved
            _ if stop.load(Ordering::Relaxed) == STOP_KEEP => break, // stopped: save the files done
            Ok(x) => {
                let (reply, back) = tokio::sync::oneshot::channel();
                if tx.send(Ev::File(x, srt, reply)).is_err() {
                    return;
                }
                back.await.unwrap_or_else(|_| Err("the app stopped".into()))
            }
            Err(e) => Err(e),
        };
        if stop.load(Ordering::Relaxed) == STOP_DROP {
            return;
        }
        match r {
            Ok(text) => done.push((path, text)),
            Err(e) if e == crate::asr::STOPPED => {} // stopped before any of it was done
            Err(e) => {
                let _ = tx.send(Ev::FileSaved(Err(format!("{}: {e}", file_name(&path)))));
            }
        }
        if stop.load(Ordering::Relaxed) == STOP_KEEP {
            break; // this one's part is in `done`, no further files
        }
    }
    let Some((first, _)) = done.first() else { return };
    // Then where to save: the dialog popping up is also the "done" signal. One file -> a save dialog (its folder and
    // name preset; the dialog asks before replacing), several -> a folder (" (2)" added if a name is taken).
    // Cancel -> not saved.
    let start = first.parent().map(PathBuf::from).unwrap_or_default();
    let out_name = |p: &std::path::Path| file_name(&p.with_extension(ext));
    let dest: Vec<PathBuf> = if let [(one, _)] = done.as_slice() {
        let saver = rfd::FileDialog::new()
            .set_title(if srt { "Subtitles ready: save as" } else { "Text ready: save as" })
            .set_directory(&start)
            .set_file_name(out_name(one))
            .add_filter(if srt { "Subtitles" } else { "Text" }, &[ext]);
        match dialog(move || saver.save_file()).await {
            Some(t) => vec![t],
            None => return eprintln!("file: not saved (cancelled)"),
        }
    } else {
        let folder = rfd::FileDialog::new()
            .set_title(format!("{} {} ready: choose a folder", done.len(), if srt { "subtitle files" } else { "texts" }))
            .set_directory(&start);
        let Some(dir) = dialog(move || folder.pick_folder()).await else { return eprintln!("file: not saved (cancelled)") };
        done.iter().map(|(p, _)| free_name(&dir.join(out_name(p)))).collect()
    };
    for ((path, text), out) in done.into_iter().zip(dest) {
        let name = file_name(&path);
        let body = if srt { text } else { format!("{text}\n") };
        let r = std::fs::write(&out, body).map_err(|e| format!("{name}: {}: {e}", out.display()));
        if r.is_ok() {
            if let Err(e) = if srt { reveal(&out) } else { open::that_detached(&out) } {
                eprintln!("open {}: {e}", out.display());
            }
        }
        let _ = tx.send(Ev::FileSaved(r.map(|_| (name, out))));
    }
}

/// The text of a file to voice (UTF-8; invalid bytes replaced).
fn read_text(path: &std::path::Path) -> Result<String, String> {
    let b = std::fs::read(path).map_err(|e| e.to_string())?;
    Ok(String::from_utf8_lossy(&b).into_owned())
}

/// The voiced audio into `out`: Opus if `opus`, else WAV.
fn write_audio(out: &std::path::Path, (pcm, rate): &(Vec<f32>, u32), opus: bool) -> Result<(), String> {
    if opus { crate::media::write_opus(out, pcm, *rate) } else { crate::media::write_wav(out, pcm, *rate) }
}

/// Tray "Voice a file", like pick_files the other way: pick text files, voice them all (failures reported as they
/// happen), then one save dialog (several files: a folder); each saved file is shown in the file manager.
async fn pick_text_files(tx: mpsc::UnboundedSender<Ev>, opus: bool, stop: Arc<std::sync::atomic::AtomicU8>) {
    use std::path::PathBuf;
    let picker = rfd::FileDialog::new()
        .set_title("Voice text files")
        .add_filter("Text", &["txt", "md", "text"])
        .add_filter("All files", &["*"]);
    let files = dialog(move || picker.pick_files()).await.unwrap_or_default();
    let ext = if opus { "opus" } else { "wav" };
    let file_name = |p: &std::path::Path| p.file_name().map_or_else(|| p.display().to_string(), |n| n.to_string_lossy().into_owned());
    let mut done: Vec<(PathBuf, (Vec<f32>, u32))> = Vec::new();
    for path in files {
        let name = file_name(&path);
        let r = match read_text(&path) {
            _ if stop.load(Ordering::Relaxed) == STOP_DROP => return, // stopped: no further files, nothing saved
            _ if stop.load(Ordering::Relaxed) == STOP_KEEP => break, // stopped: save the files done
            Ok(text) => {
                let (reply, back) = tokio::sync::oneshot::channel();
                if tx.send(Ev::VoiceText(name.clone(), text, reply)).is_err() {
                    return;
                }
                back.await.unwrap_or_else(|_| Err("the app stopped".into()))
            }
            Err(e) => Err(e),
        };
        if stop.load(Ordering::Relaxed) == STOP_DROP {
            return;
        }
        match r {
            Ok(audio) => done.push((path, audio)),
            #[cfg(tts)]
            Err(e) if e == crate::tts::STOPPED => {} // stopped before any of it was done
            Err(e) => {
                let _ = tx.send(Ev::VoiceSaved(Err(format!("{name}: {e}"))));
            }
        }
        if stop.load(Ordering::Relaxed) == STOP_KEEP {
            break; // this one's part is in `done`, no further files
        }
    }
    let Some((first, _)) = done.first() else { return };
    let start = first.parent().map(PathBuf::from).unwrap_or_default();
    let out_name = |p: &std::path::Path| file_name(&p.with_extension(ext));
    let dest: Vec<PathBuf> = if let [(one, _)] = done.as_slice() {
        let saver = rfd::FileDialog::new()
            .set_title("Audio ready: save as")
            .set_directory(&start)
            .set_file_name(out_name(one))
            .add_filter(if opus { "Opus audio" } else { "WAV audio" }, &[ext]);
        match dialog(move || saver.save_file()).await {
            Some(t) => vec![t],
            None => return eprintln!("voice: not saved (cancelled)"),
        }
    } else {
        let folder = rfd::FileDialog::new().set_title(format!("{} audio files ready: choose a folder", done.len())).set_directory(&start);
        let Some(dir) = dialog(move || folder.pick_folder()).await else { return eprintln!("voice: not saved (cancelled)") };
        done.iter().map(|(p, _)| free_name(&dir.join(out_name(p)))).collect()
    };
    for ((path, audio), out) in done.into_iter().zip(dest) {
        let name = file_name(&path);
        let r = write_audio(&out, &audio, opus).map_err(|e| format!("{name}: {}: {e}", out.display()));
        if r.is_ok() {
            if let Err(e) = reveal(&out) {
                eprintln!("open {}: {e}", out.display());
            }
        }
        let _ = tx.send(Ev::VoiceSaved(r.map(|_| (name, out))));
    }
}

/// Show a file in the file manager (selected where the OS can: macOS Finder, Windows Explorer; Linux: its folder).
fn reveal(p: &std::path::Path) -> std::io::Result<()> {
    #[cfg(target_os = "macos")]
    return std::process::Command::new("/usr/bin/open").arg("-R").arg(p).spawn().map(drop);
    #[cfg(windows)]
    return std::process::Command::new("explorer").arg(format!("/select,{}", p.display())).spawn().map(drop);
    #[cfg(not(any(target_os = "macos", windows)))]
    open::that_detached(p.parent().unwrap_or(p))
}

/// `p`, or "<stem> (2).txt", "(3)", ... if taken.
pub fn free_name(p: &std::path::Path) -> std::path::PathBuf {
    let stem = p.file_stem().map_or_else(String::new, |s| s.to_string_lossy().into_owned());
    let ext = p.extension().map_or_else(String::new, |e| format!(".{}", e.to_string_lossy()));
    let mut n = 1;
    let mut q = p.to_path_buf();
    while q.exists() {
        n += 1;
        q = p.with_file_name(format!("{stem} ({n}){ext}"));
    }
    q
}

/// Send one command to a running app. -> reply line.
pub fn send(cmd: &str) -> std::io::Result<String> {
    request(cmd, Some(Duration::from_secs(2)))
}

/// `send` with a chosen reply timeout (None: wait as long as it takes, e.g. a long file).
pub fn request(cmd: &str, timeout: Option<Duration>) -> std::io::Result<String> {
    use interprocess::local_socket::{Stream, prelude::*};
    use std::io::{BufRead, Write};
    let s = Stream::connect(socket_name()?)?;
    s.set_recv_timeout(timeout)?;
    let mut s = std::io::BufReader::new(s);
    s.get_mut().write_all(format!("{cmd}\n").as_bytes())?;
    let mut line = String::new();
    s.read_line(&mut line)?;
    Ok(line.trim().to_string())
}

/// Press the paste keys, making the virtual keyboard first if it isn't there yet (e.g. permission granted since).
fn press_paste(kb: &mut Option<Keyboard>, keys: PasteKeys) -> Result<(), String> {
    if kb.is_none() {
        *kb = Some(Keyboard::new(false).map_err(|e| e.to_string())?);
    }
    let r = kb.as_mut().map_or(Ok(()), |k| k.paste(keys)).map_err(|e| e.to_string());
    if r.is_err() {
        *kb = None;
    }
    r
}

// ---------------------------------------------------------------- recordings (opus + one JSON line per take)

/// `full`: the microphone's own audio, saved as Opus (`opus`, `opus_rate` in the log line; also voice data, e.g. for
/// a voice model), and the recorded device's name (`device`: which microphone, for sorting takes by mic later)
/// + the take's log line. On a thread: encoding a long take takes a moment.
fn save_take(t: Take, full: Option<(Vec<f32>, u32, String)>) {
    let name = unique_name(&time_name(), &crate::root().join("recordings"));
    std::thread::spawn(move || {
        if let Err(e) = write_take(&name, &t, full) {
            eprintln!("save recording: {e}");
        }
    });
}

fn write_take(name: &str, t: &Take, full: Option<(Vec<f32>, u32, String)>) -> std::io::Result<()> {
    let dir = crate::root().join("recordings");
    std::fs::create_dir_all(&dir)?;
    // Only the Opus copy (no 16 kHz wav since 2026-11-26: the opus, decoded and resampled, is what asr heard, to
    // within Opus' loss). Without the full-rate audio (shouldn't happen): the 16 kHz take itself.
    let (x, rate, device) = full.unwrap_or_else(|| (t.audio.clone(), RATE as u32, String::new()));
    crate::media::write_opus(&dir.join(format!("{name}.opus")), &x, rate).map_err(std::io::Error::other)?;
    let line = serde_json::json!({"opus": format!("{name}.opus"), "opus_rate": rate, "device": device,
        "seconds": (t.audio.len() as f64 / RATE as f64 * 100.0).round() / 100.0, "text": t.text, "ms": t.ms.round()});
    use std::io::Write;
    writeln!(std::fs::OpenOptions::new().create(true).append(true).open(dir.join("log.jsonl"))?, "{line}")
}

/// Local time as YYYYMMDD-HHMMSS.
fn time_name() -> String {
    jiff::ZonedDateTime::now().strftime("%Y%m%d-%H%M%S").to_string()
}

/// `base`, or `base-2`, `base-3`, ... if that name was already given out in this run or its .opus is in `dir`. Two
/// takes saved within the same second got the same name, and the second file replaced the first one's audio (3 of
/// 1030 takes by 2026-11-28; the log kept both lines). Names are given out here, on the caller's thread, so the
/// files written later on their own threads can't collide.
fn unique_name(base: &str, dir: &std::path::Path) -> String {
    static GIVEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let mut given = GIVEN.lock().unwrap_or_else(|e| e.into_inner());
    let mut name = base.to_string();
    let mut n = 1;
    while given.contains(&name) || dir.join(format!("{name}.opus")).exists() {
        n += 1;
        name = format!("{base}-{n}");
    }
    given.push(name.clone());
    name
}

// ---------------------------------------------------------------- main loop

/// `log` messages (wgpu and other crates) -> stderr, warnings and errors only, prefixed with their source.
struct StderrLog;
impl log::Log for StderrLog {
    fn enabled(&self, m: &log::Metadata) -> bool {
        m.level() <= log::Level::Warn
    }
    fn log(&self, r: &log::Record) {
        // The PulseAudio client logs its normal close as an error: each device listing (cpal, audio::unplugged)
        // opens and drops a connection.
        let closed = r.target() == "pulseaudio::client::reactor" && r.args().to_string().contains("Client disconnected");
        if self.enabled(r.metadata()) && !closed {
            eprintln!("{} {}: {}", r.target(), r.level(), r.args());
        }
    }
    fn flush(&self) {}
}

/// Set on the new process when the app restarts itself (another GPU / the CPU chosen).
const RESTARTED: &str = "DICTATION_RESTARTED";

pub fn run() -> Result<(), Box<dyn std::error::Error>> {
    static LOG: StderrLog = StderrLog;
    if log::set_logger(&LOG).is_ok() {
        log::set_max_level(log::LevelFilter::Warn);
    }
    crate::login::refresh(); // an autostart entry follows the binary if it moved (Linux)
    crate::cli::refresh(); // so does the terminal command's link
    if std::env::var_os(RESTARTED).is_some() {
        // Started by the old instance as it quits (see the end of `run`): give it time to go.
        // SAFETY: still single-threaded here (main thread, before the tray and runtime start).
        unsafe { std::env::remove_var(RESTARTED) };
        let t = Instant::now();
        while send("status").is_ok() && t.elapsed() < std::time::Duration::from_secs(10) {
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    }
    if send("status").is_ok() {
        return Err("Dictation is already running (see the tray).".into());
    }
    let cfg = Config::load();
    let (tx, rx) = mpsc::unbounded_channel::<Ev>();
    let state = if models::current().installed() { State::Idle } else { State::NoModel };
    let model = Tray {
        state,
        mem: Mem::Unloaded,
        shortcut: String::new(),
        speak_shortcut: String::new(),
        detail: String::new(),
        cfg: cfg.clone(),
        mics: audio::input_devices(),
        download: None,
        voice_download: None,
        gpu: asr::gpu().to_string(),
        gpus: asr::gpus().into_iter().map(|g| (g.name, g.kind)).collect(),
        sweep: 0,
        progress: None,
        reading: None,
        voicing: None,
        stop_label: None,
        speaking: false,
        takes: 0,
        login: crate::login::enabled(),
        cli: crate::cli::enabled(),
        missing: crate::perms::missing(cfg.microphone != audio::SYSTEM_AUDIO),
        done: None,
        last: String::new(),
        rec_since: None,
        job_since: None,
        job_size: None,
        phase: Default::default(),
        tx: tx.clone(),
    };
    // The tray on this (main) thread, everything else on the app thread's runtime.
    let restart = tray::run(model, move |tray| -> Result<bool, String> {
        let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().map_err(|e| e.to_string())?;
        let r = rt.block_on(main_loop(cfg, state, tx, rx, tray)).map_err(|e| e.to_string());
        rt.shutdown_background();
        r
    })??;
    if restart {
        // Another GPU: CubeCL picks the GPU and its kernel cache once per process, so start over.
        let exe = std::env::current_exe().ok().filter(|p| p.exists()).unwrap_or_else(|| std::env::args().next().unwrap_or_default().into());
        let mut cmd = std::process::Command::new(exe);
        // The GPU we chose (asr::choose_gpu) is in our environment; without this, "Automatic" after a named GPU
        // would inherit it and stay on that GPU. The new process picks again from config.toml.
        cmd.env_remove("CUBECL_WGPU_DEFAULT_DEVICE");
        // Linux: replace this process. Elsewhere a new process (it waits for this one to quit): on macOS an exec'd
        // process got no menu-bar icon back (2026-11-21), Windows has no exec.
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::process::CommandExt;
            return Err(format!("restart: {}", cmd.exec()).into());
        }
        #[cfg(not(target_os = "linux"))]
        cmd.env(RESTARTED, "1").spawn()?;
    }
    Ok(())
}

/// Where to get the missing dictation model (downloads start only from there, or `dictation download`).
fn need_model() -> String {
    let m = models::current();
    format!("Download {} ({} MB) in the tray menu: Dictation model.", m.name, m.size_mb())
}

fn start_download(tx: &mpsc::UnboundedSender<Ev>, tray: &tray::Handle<Tray>) {
    let p = Arc::new(models::Progress::default());
    {
        let (p, tx) = (p.clone(), tx.clone());
        std::thread::spawn(move || {
            let _ = tx.send(Ev::Downloaded(models::download(models::current(), &p)));
        });
    }
    let tray = tray.clone();
    tokio::spawn(async move {
        loop {
            let (done, total) = (p.done.load(Ordering::Relaxed), p.total.load(Ordering::Relaxed));
            let pct = if total > 0 { (done * 100 / total) as u32 } else { 0 };
            let verifying = p.verifying.load(Ordering::Relaxed);
            let alive = tray.update(move |t: &mut Tray| {
                if t.download.is_some() {
                    t.download = Some((pct, verifying));
                }
                t.download.is_some()
            });
            if !alive.await.unwrap_or(false) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    });
}

/// The app's state for `dictation status` and as the reply to commands (one JSON object).
struct Status<'a> {
    state: State,
    mem: Mem,
    downloading: bool,
    cfg: &'a Config,
    cpu: bool,
    shortcut: &'a str,
    /// Takes finished (transcribed or failed) since the app started, and those still waiting to be transcribed.
    takes_done: u64,
    takes_pending: usize,
    files_pending: usize,
    last_text: &'a str,
    last_error: &'a str,
    last_notice: &'a str,
}

impl Status<'_> {
    fn json(&self) -> serde_json::Value {
        let state = match self.state {
            State::NoModel => "no-model",
            State::Idle => "idle",
            State::Starting => "starting",
            State::Recording => "recording",
            State::Transcribing => "transcribing",
            State::Optimizing => "preparing",
        };
        let mem = match self.mem {
            Mem::Unloaded => "unloaded",
            Mem::Loading => "loading",
            Mem::Loaded => "loaded",
        };
        let m = models::current();
        let processor = if m.ane { "neural-engine".to_string() } else if self.cpu { "cpu".to_string() } else { format!("gpu: {}", asr::gpu()) };
        serde_json::json!({
            "version": env!("CARGO_PKG_VERSION"),
            "state": state,
            "model": m.id,
            "processor": processor,
            "model_memory": mem,
            "downloading": self.downloading,
            "microphone": self.cfg.microphone,
            "output": self.cfg.output,
            "shortcut": self.shortcut,
            "takes_done": self.takes_done,
            "takes_pending": self.takes_pending,
            "files_pending": self.files_pending,
            "last_text": self.last_text,
            "last_error": self.last_error,
            "last_notice": self.last_notice,
        })
    }
}

/// -> whether to restart (another GPU was chosen).
async fn main_loop(
    mut cfg: Config,
    mut state: State,
    tx: mpsc::UnboundedSender<Ev>,
    mut rx: mpsc::UnboundedReceiver<Ev>,
    tray: tray::Handle<Tray>,
) -> Result<bool, Box<dyn std::error::Error>> {
    let (jobs, jobs_rx) = std_mpsc::channel::<Job>();
    {
        let tx = tx.clone();
        std::thread::Builder::new().name("engine".into()).spawn(move || engine(jobs_rx, tx))?;
    }
    let ane = models::current().ane; // fixed for this run: switching restarts the app
    let installed = || models::current().installed();
    let (status_tx, status_rx) = tokio::sync::watch::channel(String::new());
    tokio::spawn(socket_task(tx.clone(), status_rx));
    let (configure_tx, configure_rx) = mpsc::unbounded_channel();
    // Linux: the portal. macOS/Windows: the tray backend registers `cfg.shortcut` (tray::Model::hotkey).
    #[cfg(not(target_os = "linux"))]
    drop(configure_rx);
    #[cfg(target_os = "linux")]
    {
        let tx = tx.clone();
        tokio::spawn(async move {
            if let Err(e) = shortcut_task(tx, configure_rx).await {
                eprintln!("global shortcut unavailable ({e}); bind `dictation toggle` in System Settings -> Shortcuts");
            }
        });
    }
    {
        let tx = tx.clone();
        tokio::spawn(async move {
            let _ = tokio::signal::ctrl_c().await;
            let _ = tx.send(Ev::Quit);
        });
    }
    {
        let tx = tx.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(10)).await;
                if tx.send(Ev::Tick).is_err() {
                    break;
                }
            }
        });
    }
    {
        // While recording or a file job runs: redraw every second for the time in the status line.
        let tray = tray.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(1)).await;
                if tray.update(|t: &mut Tray| t.rec_since.is_some() || t.job_since.is_some()).await.is_none() {
                    break;
                }
            }
        });
    }
    let mut clipboard = crate::output::Clipboard::default();
    // Without it the app still works, the text just stays on the clipboard (press_paste retries, notices say why).
    let mut kb = Keyboard::new(true).map_err(|e| eprintln!("virtual keyboard: {e}")).ok();
    let mut notice = Notice { enabled: cfg.notifications, ..Default::default() };
    let mut rec: Option<audio::Recorder> = None;
    let mut held: Option<Instant> = None; // when the shortcut press that started the current take went down
    let mut key_down: Option<Instant> = None; // the shortcut's last press (or key repeat), until released
    let mut take_no = 0u64; // numbers takes, so a late Ev::MicLive of a stopped take is ignored
    let mut shortcut = String::new();
    let mut busy = 0usize; // takes queued in the engine
    let mut done_no = 0u64; // numbers finished takes for the status window's done mark
    let mut files = 0usize; // files queued in the engine (also counted in `busy`)
    let mut reading = false; // a file is being read before it's transcribed
    // One thing at a time: dictation, read aloud, voicing a file, transcribing a file (busy_with!).
    let mut speaking = false; // read aloud: a press forwarded, not yet SpeakDone
    let mut voicing = 0usize; // texts being voiced (a file, from the tray or `dictation voice`)
    // Stop the running file job (Ev::StopFile): voicing checks it per chunk, a tray batch before each file; the
    // speech model has its own flag (asr::STOP). Cleared when a new job starts with nothing running.
    let stop_files = Arc::new(std::sync::atomic::AtomicU8::new(0)); // 0, STOP_DROP or STOP_KEEP
    // What runs now (None: nothing), as a notification line.
    macro_rules! busy_with {
        () => {
            if rec.is_some() {
                Some("Dictation is recording")
            } else if busy > files {
                Some("Dictation is transcribing a take")
            } else if files > 0 || reading {
                Some("A file is being transcribed")
            } else if speaking {
                Some("Reading aloud")
            } else if voicing > 0 {
                Some("A file is being voiced")
            } else {
                None
            }
        };
    }
    // Their audio at the microphone's own rate (with that rate), for the full-quality copy saved with the take.
    let mut full: std::collections::VecDeque<(Vec<f32>, u32, String)> = Default::default();
    let mut downloading = false;
    let mut mem = Mem::Unloaded;
    let mut last_used = Instant::now();
    let mut load_failed = false; // stops "Always" from retrying a broken load every tick; a take or settings change retries
    let mut sweep_tried = false; // once per run: a failed sweep is not retried (takes still work, first ones slower)
    let mut restart = false; // another GPU chosen: restart once no take is running
    let cpu = cfg.cpu; // fixed for this run: switching restarts the app
    #[cfg(tts)]
    let speak = {
        let tx = tx.clone();
        let done = tx.clone();
        crate::tts::spawn(
            move |title, body| {
                let _ = tx.send(Ev::SpeakNotice(title.into(), body.into()));
            },
            move || {
                let _ = done.send(Ev::SpeakDone);
            },
        )
    };
    #[cfg(tts)]
    let speak_keep = |cfg: &Config| crate::tts::Msg::Keep(crate::tts::by_id(&cfg.speak_model), cfg.speak_keep_loaded);
    #[cfg(tts)]
    let _ = speak.send(speak_keep(&cfg)); // "always": loads it now
    let mut last_text = String::new(); // the last take's text (`dictation status`, `dictation stop`)
    let mut last_error = String::new(); // why the last take failed ("" = it didn't)
    // A command waiting for its reply (sent after the command's event is handled): the reply channel, the notice
    // count before it (a notice shown meanwhile is the command's error) and extra fields for the reply.
    let mut answer: Option<(tokio::sync::oneshot::Sender<String>, u64, serde_json::Value)> = None;

    // Queue a (re)load of the configured model on the engine thread. Takes queued after it wait for it.
    let load = |mem: &mut Mem| {
        let m = models::current();
        let _ = jobs.send(Job::Load { weights: m.weights(), kernels: m.kernel_cache(), cpu, ane: ane.then(|| m.ane_dir()) });
        *mem = Mem::Loading;
    };
    if state == State::NoModel {
        notice.show("Dictation needs a model", &need_model(), "dialog-information").await;
    }
    let _ = tx.send(Ev::Tick); // first pass of the checks below: optimizing for the GPU, "Always" loading

    macro_rules! status {
        () => {
            Status {
                state,
                mem,
                downloading,
                cfg: &cfg,
                cpu,
                shortcut: &shortcut,
                takes_done: done_no,
                takes_pending: busy.saturating_sub(files),
                files_pending: files,
                last_text: &last_text,
                last_error: &last_error,
                last_notice: &notice.last,
            }
            .json()
        };
    }
    // Answer the waiting command: the status now, its own fields, and "notice" if one was shown while handling it.
    macro_rules! answer {
        () => {
            if let Some((reply, count, extra)) = answer.take() {
                let mut v = status!();
                if notice.count > count {
                    v["notice"] = notice.last.clone().into();
                }
                if let (Some(v), Some(extra)) = (v.as_object_mut(), extra.as_object()) {
                    v.extend(extra.clone());
                }
                let _ = reply.send(v.to_string());
            }
        };
    }
    let _ = status_tx.send(status!().to_string());
    loop {
        let Some(ev) = rx.recv().await else { break };
        // Sweep progress changes no state shown in the tray: handled here, without the bookkeeping below.
        let ev = match ev {
            // Tap = toggle, hold = push to talk: a take starts on the press either way; releasing after HOLD stops
            // it. A press repeated while held (key repeat, if a desktop sends it) is not a new press.
            Ev::ShortcutDown(at) => {
                let repeat = key_down.is_some_and(|t| at.duration_since(t) < REPEAT_GAP);
                key_down = Some(at);
                if repeat {
                    continue;
                }
                held = rec.is_none().then_some(at);
                Ev::Toggle
            }
            Ev::ShortcutUp(at) => {
                key_down = None;
                match held.take() {
                    Some(t) if rec.is_some() && at.duration_since(t) >= HOLD => Ev::Toggle,
                    _ => continue,
                }
            }
            Ev::SweepProgress(done) => {
                tray.update(move |t: &mut Tray| t.sweep = (done * 100.0) as u32).await;
                continue;
            }
            Ev::Reading(r) => {
                reading = r.is_some();
                tray.update(move |t: &mut Tray| {
                    if let Some((_, _, bytes)) = &r {
                        t.job_size = Some(format!("{:.1} MB file", *bytes as f64 / 1e6));
                    }
                    t.reading = r.map(|(name, done, _)| (name, (done * 100.0) as u32));
                })
                .await;
                continue;
            }
            Ev::Progress(done) => {
                tray.update(move |t: &mut Tray| t.progress = Some((done * 100.0) as u32)).await;
                continue;
            }
            Ev::Command(c, reply) => {
                let mut extra = serde_json::json!({});
                let ev = match c {
                    Command::Start if rec.is_some() => Ev::Tick,
                    Command::Start => {
                        held = None; // not started by the shortcut: its release must not stop it
                        Ev::Toggle
                    }
                    Command::Stop { keep } => {
                        let file = rec.is_none() && (files > 0 || reading || voicing > 0);
                        extra = serde_json::json!({"stopped": rec.is_some() || file});
                        if rec.is_some() {
                            Ev::Toggle
                        } else if file {
                            Ev::StopFile(keep) // no take: the file job
                        } else {
                            Ev::Tick
                        }
                    }
                    Command::Unload => Ev::UnloadNow,
                    Command::Download if installed() => Ev::Tick,
                    Command::Download => Ev::Download,
                    Command::Get => {
                        let _ = reply.send(crate::control::get(&cfg).to_string());
                        continue;
                    }
                    Command::Set(key, value) => match crate::control::set(&cfg, &key, &value) {
                        Ok(new) => {
                            extra = serde_json::json!({"restart": crate::control::restarts(&cfg, &new)});
                            Ev::Set(new)
                        }
                        Err(e) => {
                            let _ = reply.send(serde_json::json!({"error": e}).to_string());
                            continue;
                        }
                    },
                };
                answer = Some((reply, notice.count, extra));
                ev
            }
            ev => ev,
        };
        match ev {
            // A take during a file would wait in the queue behind it, its text pasted minutes later wherever the
            // focus is then: no takes until the file is done.
            Ev::Toggle if rec.is_none() && busy == files && let Some(what) = busy_with!() => {
                notice.show(what, "Dictation is available again when it's done; progress is in the tray menu.", "dialog-information").await
            }
            Ev::Toggle => match (state, rec.take()) {
                (State::Idle | State::Transcribing, None) if cfg.microphone != audio::SYSTEM_AUDIO && !crate::perms::microphone_allowed() => {
                    let missing = crate::perms::missing(true);
                    tray.update(move |t: &mut Tray| t.missing = missing).await;
                    notice.show("Microphone not allowed", "Allow Dictation in System Settings → Privacy & Security → Microphone (the tray menu links there).", "dialog-error").await
                }
                (State::Idle | State::Transcribing, None) => match {
                    // Show the click at once: opening the microphone can take a moment (blocks this loop).
                    tray.update(|t: &mut Tray| t.state = State::Starting).await;
                    audio::Recorder::start(&cfg.microphone, {
                    take_no += 1;
                    let (tx, n) = (tx.clone(), take_no);
                    move || {
                        let _ = tx.send(Ev::MicLive(n));
                    }
                })
                } {
                    Ok(r) => {
                        rec = Some(r);
                        state = State::Starting;
                        last_used = Instant::now();
                        if mem == Mem::Unloaded {
                            load_failed = false;
                            load(&mut mem); // loads while you speak
                        }
                        let _ = jobs.send(Job::Recording(true));
                    }
                    Err(e) => {
                        eprintln!("recording error: {e}");
                        notice.show("Recording error", &e, "dialog-error").await
                    }
                },
                (_, Some(r)) => {
                    let _ = jobs.send(Job::Recording(false));
                    if cfg.sounds {
                        audio::play(audio::Cue::Stop);
                    }
                    state = if busy > 0 { State::Transcribing } else { State::Idle };
                    match r.stop() {
                        // Denied in the system's prompt during this take (the first take asks): it recorded silence.
                        Ok(_) if cfg.microphone != audio::SYSTEM_AUDIO && crate::perms::microphone_denied() => {
                            let missing = crate::perms::missing(true);
                            tray.update(move |t: &mut Tray| t.missing = missing).await;
                            notice.show("Microphone not allowed", "Allow Dictation in System Settings → Privacy & Security → Microphone (the tray menu links there).", "dialog-error").await
                        }
                        Ok(c) if cfg.microphone == audio::SYSTEM_AUDIO && c.audio.iter().all(|&v| v == 0.0) => {
                            notice
                                .show(
                                    "System audio was silent",
                                    if cfg!(target_os = "macos") {
                                        "Nothing was playing, or the app may not record system audio: System Settings → Privacy & Security → Screen & System Audio Recording."
                                    } else {
                                        "Nothing was playing on the current sound output."
                                    },
                                    "dialog-information",
                                )
                                .await
                        }
                        Ok(c) if c.audio.len() >= RATE / 4 => {
                            busy += 1;
                            let _ = jobs.send(Job::Transcribe(c.audio));
                            full.push_back((c.full, c.rate, c.device));
                            state = State::Transcribing;
                        }
                        Ok(_) => notice.show("Too short, skipped", "", "dialog-information").await,
                        Err(e) => {
                        eprintln!("recording error: {e}");
                        notice.show("Recording error", &e, "dialog-error").await
                    }
                    }
                    last_used = Instant::now();
                }
                (State::Optimizing, None) if ane => {
                    notice
                        .show("Still preparing for the Neural Engine", "One-time. Dictation is available when it's done; progress is in the tray menu.", "dialog-information")
                        .await
                }
                (State::Optimizing, None) => {
                    notice
                        .show("Still speeding up dictation for your GPU", "One-time tuning. Dictation is available when it's done; progress is in the tray menu.", "dialog-information")
                        .await
                }
                (State::NoModel, None) if !downloading => notice.show("Dictation needs a model", &need_model(), "dialog-information").await,
                _ => {}
            },
            Ev::MicLive(n) => {
                if n == take_no && state == State::Starting && rec.is_some() {
                    state = State::Recording;
                    if cfg.sounds {
                        audio::play(audio::Cue::Start);
                    }
                }
            }
            Ev::Done(r) => {
                tray.update(|t: &mut Tray| t.progress = None).await;
                busy = busy.saturating_sub(1);
                let full = full.pop_front(); // the engine runs takes in order
                last_used = Instant::now();
                if state == State::Transcribing && busy == 0 {
                    state = State::Idle;
                }
                use crate::overlay::Outcome;
                let outcome = match r {
                    Ok(t) => {
                        // (title, body) of a notice about what went wrong.
                        let mut problem: Option<(&str, String)> = None;
                        let mut copied_only = false;
                        if !t.text.is_empty() {
                            if let Err(e) = clipboard.set(&t.text) {
                                eprintln!("clipboard: {e}");
                                problem = Some(("Couldn't copy the text", e.to_string()));
                            } else if cfg.output == Output::Paste {
                                if let Err(e) = press_paste(&mut kb, cfg.paste_keys) {
                                    eprintln!("paste: {e}");
                                    copied_only = true;
                                    problem = Some(("Not pasted: the text is on the clipboard", crate::output::PASTE_HELP.into()));
                                }
                            }
                        }
                        // Only when something needs attention: a working take shows its result by itself (pasted or
                        // on the clipboard), a notification on every take was just noise (user, 2026-11-20).
                        let outcome = if copied_only {
                            Outcome::Copied
                        } else if problem.is_some() {
                            Outcome::Failed
                        } else if t.text.is_empty() {
                            Outcome::Empty
                        } else {
                            Outcome::Text
                        };
                        if let Some((title, body)) = problem {
                            notice.show(title, &body, "dialog-error").await;
                        } else if t.text.is_empty() && !matches!(state, State::Starting | State::Recording) {
                            notice.show("Nothing recognized", "", "dialog-information").await;
                        }
                        println!("{:.1}s audio, {:.0} ms: {}", t.audio.len() as f64 / RATE as f64, t.ms, t.text);
                        let took = if t.ms < 1000.0 { format!("{:.0} ms", t.ms) } else { format!("{:.1} s", t.ms / 1000.0) };
                        last_text = t.text.clone();
                        last_error.clear();
                        let last = format!("Last take: {:.1} s, transcribed in {took}", t.audio.len() as f64 / RATE as f64);
                        tray.update(move |tr: &mut Tray| tr.last = last).await;
                        if cfg.save_recordings {
                            save_take(t, full);
                        }
                        outcome
                    }
                    Err(e) => {
                        last_text.clear();
                        last_error = e.clone();
                        notice.show("Transcription failed", &e, "dialog-error").await;
                        Outcome::Failed
                    }
                };
                done_no += 1;
                let n = done_no;
                let missing = crate::perms::missing(cfg.microphone != audio::SYSTEM_AUDIO); // a failed paste: say why
                tray.update(move |t: &mut Tray| {
                    t.done = Some((outcome, n));
                    t.missing = missing;
                })
                .await;
            }
            // Also a second file: one at a time (a tray batch sends the next when the last is done, after Ev::FileDone).
            Ev::File(_, _, reply) if busy_with!().is_some() => {
                let _ = reply.send(Err(format!("{}; try again when it's done", busy_with!().unwrap_or_default())));
            }
            Ev::File(x, srt, reply) => {
                if matches!(state, State::NoModel | State::Optimizing) {
                    let why = if state == State::NoModel { "no model yet: download it from the tray menu" } else { if ane { "still preparing for the Neural Engine (see the tray menu); try again when it's done" } else { "still tuning for the GPU (see the tray menu); try again when it's done" } };
                    let _ = reply.send(Err(why.into()));
                } else {
                    if mem == Mem::Unloaded {
                        load_failed = false;
                        load(&mut mem);
                    }
                    if files == 0 {
                        crate::asr::STOP.store(false, Ordering::Relaxed); // a new job, not one stopped before
                        crate::asr::KEEP.store(false, Ordering::Relaxed);
                    }
                    busy += 1;
                    files += 1;
                    let size = format!("{} of audio", mmss((x.len() / crate::RATE) as u64));
                    tray.update(move |t: &mut Tray| t.job_size = Some(size)).await;
                    let _ = jobs.send(Job::File(x, srt, reply));
                    if state == State::Idle {
                        state = State::Transcribing;
                    }
                    last_used = Instant::now();
                }
            }
            Ev::PickFiles(srt) => match busy_with!() {
                None => {
                    stop_files.store(0, Ordering::Relaxed);
                    tokio::spawn(pick_files(tx.clone(), srt, stop_files.clone()));
                }
                Some(what) => notice.show(what, "Transcribing a file is available again when it's done.", "dialog-information").await,
            },
            Ev::PickTextFiles(opus) => match busy_with!() {
                None => {
                    stop_files.store(0, Ordering::Relaxed);
                    tokio::spawn(pick_text_files(tx.clone(), opus, stop_files.clone()));
                }
                Some(what) => notice.show(what, "Voicing a file is available again when it's done.", "dialog-information").await,
            },
            // Also a second voicing: one file at a time (a tray batch sends the next when the last is done).
            Ev::VoiceText(_, _, reply) if busy_with!().is_some() => {
                let _ = reply.send(Err(format!("{}; try again when it's done", busy_with!().unwrap_or_default())));
            }
            Ev::VoiceText(name, text, reply) => {
                #[cfg(tts)]
                {
                    if voicing == 0 {
                        stop_files.store(0, Ordering::Relaxed); // a new job, not one stopped before
                    }
                    voicing += 1;
                    let size = format!("{} words", text.split_whitespace().count());
                    tray.update(move |t: &mut Tray| t.job_size = Some(size)).await;
                    let progress = Arc::new(std::sync::atomic::AtomicU32::new(0));
                    let (job_reply, back) = tokio::sync::oneshot::channel();
                    let voice = crate::tts::by_id(&cfg.speak_model);
                    let job = crate::tts::TextJob { voice, text, progress: progress.clone(), stop: stop_files.clone(), reply: job_reply };
                    if speak.send(crate::tts::Msg::Text(job)).is_err() {
                        voicing -= 1;
                        let _ = reply.send(Err("the voice thread stopped".into()));
                    } else {
                        // Progress in the tray until it's done, then the result goes back.
                        let (tray, tx) = (tray.clone(), tx.clone());
                        tokio::spawn(async move {
                            let mut back = back;
                            let r = loop {
                                let pct = progress.load(Ordering::Relaxed) / 10;
                                let n = name.clone();
                                tray.update(move |t: &mut Tray| t.voicing = Some((n, pct))).await;
                                tokio::select! {
                                    r = &mut back => break r.unwrap_or_else(|_| Err("the voice thread stopped".into())),
                                    _ = tokio::time::sleep(Duration::from_millis(500)) => {}
                                }
                            };
                            tray.update(|t: &mut Tray| t.voicing = None).await;
                            let _ = tx.send(Ev::VoiceDone);
                            let _ = reply.send(r);
                        });
                    }
                }
                #[cfg(not(tts))]
                let _ = (name, text, reply.send(Err("voicing files is macOS and Linux only for now".into())));
            }
            Ev::VoiceSaved(r) => match r {
                Ok((name, out)) => {
                    println!("voice: {name} -> {}", out.display());
                    let shown = out.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
                    notice.show(&format!("Voiced {name}"), &format!("Saved as {shown}"), "dialog-ok").await;
                }
                Err(e) => {
                    eprintln!("voice: {e}");
                    notice.show("File not voiced", &e, "dialog-error").await
                }
            },
            Ev::FileSaved(r) => match r {
                Ok((name, txt)) => {
                    println!("file: {name} -> {}", txt.display());
                    let shown = txt.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
                    notice.show(&format!("Transcribed {name}"), &format!("Saved as {shown}"), "dialog-ok").await;
                }
                Err(e) => {
                    eprintln!("file: {e}");
                    notice.show("File not transcribed", &e, "dialog-error").await
                }
            },
            Ev::FileDone => {
                tray.update(|t: &mut Tray| t.progress = None).await;
                busy = busy.saturating_sub(1);
                files = files.saturating_sub(1);
                last_used = Instant::now();
                if state == State::Transcribing && busy == 0 {
                    state = State::Idle;
                }
            }
            Ev::EngineLoaded(r) => match r {
                Ok(info) => {
                    println!("model loaded ({info})");
                    mem = Mem::Loaded;
                    let detail = format!("{}, {info}", models::current().name);
                    tray.update(move |t: &mut Tray| t.detail = detail).await;
                }
                Err(e) => {
                    eprintln!("model load failed: {e}");
                    mem = Mem::Unloaded; // the next take tries again
                    load_failed = true;
                    if let Some(r) = rec.take() {
                        // Loads while you speak: the take can't be transcribed, so end it now rather than let you
                        // talk on into it (user, 2026-12-01). What it recorded so far (about a second) is dropped.
                        let _ = r.stop();
                        let _ = jobs.send(Job::Recording(false));
                        held = None;
                        if cfg.sounds {
                            audio::play(audio::Cue::Stop);
                        }
                        state = if busy > 0 { State::Transcribing } else { State::Idle };
                        last_text.clear();
                        last_error = e.clone();
                        notice.show("Recording stopped", &e, "dialog-error").await;
                        done_no += 1;
                        let n = done_no;
                        tray.update(move |t: &mut Tray| t.done = Some((crate::overlay::Outcome::Failed, n))).await;
                    } else if busy == 0 {
                        // A take or file already waiting for the model fails with this reason in its own notification.
                        notice.show("Model failed to load", &e, "dialog-error").await;
                    }
                }
            },
            Ev::Swept(r) if ane => {
                state = State::Idle;
                last_used = Instant::now();
                match r {
                    Ok(info) => {
                        println!("Neural Engine prepared, {info}");
                        mem = Mem::Loaded;
                        let detail = format!("{}, Neural Engine, {info}", models::current().name);
                        tray.update(move |t: &mut Tray| t.detail = detail).await;
                        notice.show("Dictation is ready", "Prepared for the Neural Engine. This won't be needed again.", "dialog-ok").await;
                    }
                    Err(e) => {
                        eprintln!("Neural Engine preparation failed: {e}");
                        mem = Mem::Unloaded;
                        notice.show("Preparing for the Neural Engine failed", &format!("{e}\nChoose another processor in the tray menu (Model)."), "dialog-error").await;
                    }
                }
            }
            Ev::Swept(r) => {
                state = State::Idle;
                last_used = Instant::now();
                let gpu = asr::gpu();
                match r {
                    Ok(info) => {
                        println!("GPU optimized: {gpu}, {info}");
                        mem = Mem::Loaded;
                        let detail = format!("{}, {info}", models::current().name);
                        tray.update(move |t: &mut Tray| t.detail = detail).await;
                        notice.show("Dictation is ready", &format!("Tuned for {gpu}. This won't be needed again."), "dialog-ok").await;
                    }
                    Err(e) => {
                        eprintln!("GPU optimization failed: {e}");
                        mem = Mem::Unloaded;
                        notice.show("GPU optimization failed", &format!("{e}\nDictation still works; the first takes may be slow."), "dialog-error").await;
                    }
                }
            }
            Ev::Tick => {}
            Ev::Speak => match busy_with!() {
                // The read itself: the shortcut stops or switches it (src/tts.rs).
                None | Some("Reading aloud") => {
                    speaking = true;
                    #[cfg(tts)]
                    let _ = speak.send(crate::tts::Msg::Press(crate::tts::by_id(&cfg.speak_model)));
                }
                Some(what) => notice.show(what, "Read aloud is available again when it's done.", "dialog-information").await,
            },
            Ev::SpeakDone => speaking = false,
            Ev::SpeakUnload => {
                #[cfg(tts)]
                let _ = speak.send(crate::tts::Msg::Unload);
            }
            Ev::StopFile(keep) => {
                let what = if files > 0 || reading {
                    crate::asr::KEEP.store(keep, Ordering::Relaxed);
                    crate::asr::STOP.store(true, Ordering::Relaxed);
                    "transcribing"
                } else if voicing > 0 {
                    "voicing"
                } else {
                    ""
                };
                if !what.is_empty() {
                    stop_files.store(if keep { STOP_KEEP } else { STOP_DROP }, Ordering::Relaxed);
                    println!("file: stopped {what}{}", if keep { ", keeping the part done" } else { "" });
                    let body = if keep { "Saving the part done." } else { "Nothing was saved." };
                    notice.show(&format!("Stopped {what}"), body, "dialog-information").await;
                }
            }
            Ev::VoiceDone => voicing = voicing.saturating_sub(1),
            Ev::SpeakNotice(title, body) => notice.show(&title, &body, "dialog-information").await,
            Ev::UnloadNow => {
                if rec.is_none() && busy == 0 && mem == Mem::Loaded {
                    let _ = jobs.send(Job::Unload);
                    mem = Mem::Unloaded;
                    println!("model unloaded");
                }
            }
            Ev::Download => {
                if !downloading {
                    downloading = true;
                    start_download(&tx, &tray);
                    tray.update(|t: &mut Tray| t.download = Some((0, false))).await;
                }
            }
            Ev::Downloaded(r) => {
                downloading = false;
                tray.update(|t: &mut Tray| t.download = None).await;
                match r {
                    Ok(()) => notice.show("Model downloaded", models::current().name, "dialog-ok").await,
                    Err(e) => notice.show("Download failed", &e, "dialog-error").await,
                }
            }
            Ev::Set(mut new) => {
                if let Some(note) = new.free_moved_key(&cfg) {
                    println!("shortcuts: {note}");
                    notice.show("Shortcut moved", &note, "dialog-information").await;
                }
                if let Err(e) = new.save() {
                    eprintln!("save config: {e}");
                }
                restart |= new.gpu != cfg.gpu || new.cpu != cfg.cpu || models::by_id(&new.model).id != models::current().id;
                cfg = new;
                load_failed = false;
                #[cfg(tts)]
                let _ = speak.send(speak_keep(&cfg));
            }
            Ev::Shortcut(s) => {
                println!("shortcut: {s}");
                shortcut = s.clone();
                tray.update(move |t: &mut Tray| t.shortcut = s).await;
            }
            Ev::SpeakShortcut(s) => {
                println!("read-aloud shortcut: {s}");
                tray.update(move |t: &mut Tray| t.speak_shortcut = s).await;
            }
            Ev::ConfigureShortcut => {
                let _ = configure_tx.send(());
            }
            Ev::PickKey(speak) => {
                let tx = tx.clone();
                let title = if speak { "Press the new read-aloud shortcut" } else { "Press the new dictation shortcut" };
                tray.pick_key(title.into(), move |key| {
                    if let Some(key) = key {
                        let _ = tx.send(Ev::KeyPicked(speak, key));
                    }
                });
            }
            Ev::VoiceDownload => {
                #[cfg(tts)]
                if tray.update(|t: &mut Tray| t.voice_download.replace(0)).await.flatten().is_none() {
                    let voice = crate::tts::by_id(&cfg.speak_model);
                    let p = Arc::new(models::Progress::default());
                    {
                        let (p, tx) = (p.clone(), tx.clone());
                        std::thread::spawn(move || {
                            let _ = tx.send(Ev::VoiceDownloaded(voice.download(&p)));
                        });
                    }
                    let tray = tray.clone();
                    tokio::spawn(async move {
                        loop {
                            let (done, total) = (p.done.load(Ordering::Relaxed), p.total.load(Ordering::Relaxed));
                            let pct = if total > 0 { (done * 100 / total) as u32 } else { 0 };
                            let alive = tray.update(move |t: &mut Tray| t.voice_download.as_mut().map(|d| *d = pct).is_some());
                            if !alive.await.unwrap_or(false) {
                                break;
                            }
                            tokio::time::sleep(Duration::from_millis(500)).await;
                        }
                    });
                }
            }
            Ev::VoiceDownloaded(r) => {
                tray.update(|t: &mut Tray| t.voice_download = None).await;
                match r {
                    Ok(()) => {
                        #[cfg(tts)]
                        let _ = speak.send(speak_keep(&cfg)); // "always": load it now
                        notice.show("Voice model downloaded", "Select text and press the read-aloud shortcut.", "dialog-ok").await
                    }
                    Err(e) => notice.show("Voice model download failed", &e, "dialog-error").await,
                }
            }
            Ev::KeyPicked(speak, key) => {
                println!("picked {} shortcut: {key}", if speak { "read-aloud" } else { "dictation" });
                let mut new = cfg.clone();
                if speak {
                    new.speak_shortcut = key;
                } else {
                    new.shortcut = key;
                }
                let _ = tx.send(Ev::Set(new));
            }
            Ev::ShortcutFailed(e) => notice.show("Shortcut not set", &format!("{e}. Pick another in the tray menu."), "dialog-error").await,
            Ev::Quit => break,
            Ev::SetLogin(on) => {
                match crate::login::set(on) {
                    Ok(None) => println!("open at login: {on}"),
                    Ok(Some(note)) => notice.show("Open at login", &note, "dialog-information").await,
                    Err(e) => {
                        eprintln!("open at login: {e}");
                        notice.show("Open at login: couldn't change it", &e, "dialog-error").await
                    }
                }
                let now = crate::login::enabled();
                tray.update(move |t: &mut Tray| t.login = now).await;
            }
            Ev::SetCli(on) => {
                match crate::cli::set(on) {
                    Ok(None) => println!("terminal command: {on}"),
                    Ok(Some(note)) => notice.show("Terminal command", &note, "dialog-information").await,
                    Err(e) => {
                        eprintln!("terminal command: {e}");
                        notice.show("Terminal command: couldn't change it", &e, "dialog-error").await
                    }
                }
                let now = crate::cli::enabled();
                tray.update(move |t: &mut Tray| t.cli = now).await;
            }
            Ev::SweepProgress(_) | Ev::Progress(_) | Ev::Reading(_) | Ev::ShortcutDown(_) | Ev::ShortcutUp(_) | Ev::Command(..) => {
                unreachable!("handled above")
            }
        }
        notice.enabled = cfg.notifications;
        if state == State::NoModel && installed() {
            state = State::Idle;
        } else if state == State::Idle && busy == 0 && !installed() {
            // Deleted from the models folder: offer the download again.
            state = State::NoModel;
            if mem != Mem::Unloaded {
                let _ = jobs.send(Job::Unload);
                mem = Mem::Unloaded;
            }
            println!("model file missing: {}", models::current().weights().display());
        }
        // A GPU change applies once the current take is pasted.
        if restart && rec.is_none() && busy == 0 {
            println!("model or processor changed ({}, {:?}): restarting", models::by_id(&cfg.model).id, if models::by_id(&cfg.model).ane { "Neural Engine" } else if cfg.cpu { "CPU" } else if cfg.gpu.is_empty() { "automatic" } else { &cfg.gpu });
            answer!();
            break;
        }
        // Once per GPU (and build): compile/tune kernels for every take length before the first take, so no take
        // waits for that. Takes are blocked meanwhile; the tray shows progress.
        if state == State::Idle && rec.is_none() && busy == 0 && !sweep_tried && ane && !asr::ane_prepared(&models::current().ane_dir()) {
            sweep_tried = true;
            let m = models::current();
            let _ = jobs.send(Job::PrepareAne { weights: m.weights(), dir: m.ane_dir() });
            state = State::Optimizing;
            mem = Mem::Loading;
            tray.update(|t: &mut Tray| t.sweep = 0).await;
            println!("preparing for the Neural Engine");
            notice.show("Preparing dictation for the Neural Engine", "macOS compiles the model for the Neural Engine. This runs only once and takes 1-2 minutes. Progress is in the tray menu.", "dialog-information").await;
        }
        #[cfg(gpu)]
        if state == State::Idle && rec.is_none() && busy == 0 && !sweep_tried && !cpu && !ane && models::current().gpu && !asr::swept(&models::current().kernel_cache()) {
            sweep_tried = true;
            let m = models::current();
            let _ = jobs.send(Job::Sweep { weights: m.weights(), kernels: m.kernel_cache() });
            state = State::Optimizing;
            mem = Mem::Loading;
            tray.update(|t: &mut Tray| t.sweep = 0).await;
            println!("optimizing for {}", asr::gpu());
            let body = format!(
                "Tuning for {} so every dictation runs faster. This runs only once and can take a few minutes, \
                 longer on integrated graphics. It works the GPU much harder than dictation does, so the computer \
                 may feel slow until it's done. Progress is in the tray menu.",
                asr::gpu()
            );
            notice.show("Speeding up dictation for your GPU", &body, "dialog-information").await;
        }
        if rec.is_none() && busy == 0 && !matches!(state, State::NoModel | State::Optimizing) {
            if cfg.keep_loaded == KeepLoaded::Always && mem == Mem::Unloaded && !load_failed {
                load(&mut mem);
            }
            // Idle unload: checked after every event (a pasted take, a 10 s tick, a settings change).
            if let Some(limit) = cfg.keep_loaded.idle() {
                if mem == Mem::Loaded && last_used.elapsed() >= limit {
                    let _ = jobs.send(Job::Unload);
                    mem = Mem::Unloaded;
                    println!("model unloaded ({:?})", cfg.keep_loaded);
                }
            }
        }
        let (s, m, c, takes) = (state, mem, cfg.clone(), busy.saturating_sub(files));
        if files == 0 && !reading {
            // No file being transcribed: a stop meant for one must not reach a take (or the model's load) after it.
            crate::asr::STOP.store(false, Ordering::Relaxed);
            crate::asr::KEEP.store(false, Ordering::Relaxed);
        }
        let stop_label = if files > 0 || reading {
            Some("Stop transcribing")
        } else if voicing > 0 {
            Some("Stop voicing")
        } else {
            None
        };
        // Permissions granted (or taken away) in the system's settings show up within a tick (10 s) or the next event.
        let missing = crate::perms::missing(cfg.microphone != audio::SYSTEM_AUDIO);
        tray.update(move |t: &mut Tray| {
            t.takes = takes;
            t.missing = missing;
            if !matches!(s, State::Starting | State::Recording) {
                t.rec_since = None;
            } else if t.rec_since.is_none() {
                t.rec_since = Some(Instant::now());
            }
            t.state = s;
            t.mem = m;
            t.cfg = c;
            if stop_label.is_none() {
                t.job_since = None;
                t.job_size = None;
                t.phase.replace(None);
            } else if t.job_since.is_none() {
                t.job_since = Some(Instant::now());
            }
            t.stop_label = stop_label;
            t.speaking = speaking;
        })
        .await;
        let _ = status_tx.send(status!().to_string());
        answer!();
    }
    if let Some(r) = rec {
        let _ = r.stop();
    }
    #[cfg(unix)]
    let _ = std::fs::remove_file(socket_path());
    Ok(restart)
}

#[cfg(test)]
mod tests {
    #[test]
    #[cfg(unix)] // compares with `date`
    fn time_name_is_local_yyyymmdd_hhmmss() {
        let n = super::time_name();
        let date = std::process::Command::new("date").arg("+%Y%m%d-%H%M").output().unwrap();
        assert!(n.starts_with(String::from_utf8_lossy(&date.stdout).trim()), "{n}");
        assert_eq!(n.len(), 15);
    }

    #[test]
    fn unique_name_adds_a_number_when_taken() {
        let dir = std::env::temp_dir().join(format!("dictation-names-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let base = "20991231-235959";
        assert_eq!(super::unique_name(base, &dir), base);
        assert_eq!(super::unique_name(base, &dir), format!("{base}-2")); // same second, same run
        std::fs::write(dir.join("20991231-235958.opus"), b"").unwrap(); // from an earlier run
        assert_eq!(super::unique_name("20991231-235958", &dir), "20991231-235958-2");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
