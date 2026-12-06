//! Read selection aloud (macOS, Linux): select text anywhere, press the read-aloud shortcut (macOS: config
//! `speak_shortcut`; Linux: the desktop's shortcut settings, portal), the voice model (config `speak_model`, VOICES)
//! reads it. A press during a read stops it, or with other text selected reads that. macOS: the selection comes from
//! the focused element through Accessibility, else from a simulated Cmd+C (the clipboard's text is put back after).
//! Linux: the primary selection (the text last selected, clipboard untouched).
//! How long the model stays loaded is a setting (config `speak_keep_loaded`, like dictation's): after each read, 1 or
//! 10 minutes after the last, or always (then also loaded at start). The sound output closes after a minute without a
//! read whatever that setting is. The voice model is downloaded only when asked (tray menu "Read
//! aloud model"), into `models/<id>/`; it's loaded on a press and freed after a minute without one.
use crate::config::KeepLoaded;
use crate::models::{self, File};
use std::path::PathBuf;
use std::sync::Arc;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::time::{Duration, Instant};

/// gradium/phonon-31m-en and the Harper voice (gradium/phonon-voices, id 4SZHfMpw-p46Ywgs), pinned to one revision each.
const FILES: [File; 4] = [
    File {
        name: "config.json",
        url: "https://huggingface.co/gradium/phonon-31m-en/resolve/92741c5b07d085ff840e26fea8ce43110b87852f/config.json",
        size: 4634,
        sha256: "b5d0f88353638370d94035b7d73d7d6577c0554d78f8d7ecfd40490aae39ae85",
    },
    File {
        name: "tokenizer.json",
        url: "https://huggingface.co/gradium/phonon-31m-en/resolve/92741c5b07d085ff840e26fea8ce43110b87852f/tokenizer.json",
        size: 277_967,
        sha256: "691a00068fa7b989f2f3e5ae5daa2d1a5bb319f2d5360deafcfb19a8bb6e7936",
    },
    File {
        name: "model.q8.gguf",
        url: "https://huggingface.co/gradium/phonon-31m-en/resolve/92741c5b07d085ff840e26fea8ce43110b87852f/model.q8.gguf",
        size: 64_512_352,
        sha256: "a7d9aad2cd6dc66473f24a08bc6d2939030ef4d751ef82349361fbef3272dbae",
    },
    File {
        name: "harper.safetensors",
        url: "https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/4SZHfMpw-p46Ywgs.safetensors",
        size: 256_136,
        sha256: "6b3da6e2d796a20c51af892c482bd6509fb88267a221aff83c870843dee2a123",
    },
];

/// A voice model: its files (the model + one voice) and how it's shown.
pub struct Voice {
    pub id: &'static str,
    pub name: &'static str,
    files: &'static [File],
    /// The voice among `files` (a ptts voice embedding).
    voice_file: &'static str,
    /// Where it runs, as the menu shows it ("CPU", "GPU", "Neural Engine").
    pub runs_on: &'static str,
    /// Seconds of speech per character of text, roughly: for the progress of voicing a file.
    secs_per_char: f64,
}

/// Phonon 31m (gradium, Apache-2.0; runtime `ptts`, CPU, q8), English, Harper voice.
/// 0.051 s per character: 3320 chars of English -> 169.6 s.
pub const PHONON_31M_EN: Voice = Voice {
    id: "phonon-31m-en",
    name: "Phonon 31m, English",
    files: &FILES,
    voice_file: "harper.safetensors",
    runs_on: "CPU",
    secs_per_char: 0.051,
};

pub const VOICES: [&Voice; 1] = [&PHONON_31M_EN];

/// The voice model with this id (config.toml `speak_model`); unknown or "": the first.
pub fn by_id(id: &str) -> &'static Voice {
    VOICES.into_iter().find(|v| v.id == id).unwrap_or(VOICES[0])
}

impl Voice {
    pub fn folder(&self) -> PathBuf {
        models::dir().join(self.id)
    }
    /// Download size, MB.
    pub fn size_mb(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum::<u64>() / 1_000_000
    }
    /// Every file is there in full (checked by size; the SHA-256 was checked when it was downloaded).
    pub fn installed(&self) -> bool {
        self.files.iter().all(|f| std::fs::metadata(self.folder().join(f.name)).is_ok_and(|m| m.len() == f.size))
    }
    /// Download the missing files (resumable `.part`, SHA-256 checked). Blocking; run it in a thread.
    pub fn download(&self, p: &Arc<models::Progress>) -> Result<(), String> {
        let dir = self.folder();
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        p.total.store(self.files.iter().map(|f| f.size).sum(), Ordering::Relaxed);
        let mut before = 0;
        for f in self.files {
            let done = dir.join(f.name);
            if !std::fs::metadata(&done).is_ok_and(|m| m.len() == f.size) {
                let part = dir.join(format!("{}.part", f.name));
                models::fetch(f, &part, before, p)?;
                std::fs::rename(&part, &done).map_err(|e| e.to_string())?;
            }
            before += f.size;
            p.done.store(before, Ordering::Relaxed);
        }
        Ok(())
    }
}

/// Close the sound output after this long without a read, whatever `speak_keep_loaded` says: an open output can keep
/// Bluetooth headphones from sleeping or switching to another device. Reopening costs 30-300 ms.
const OUT_IDLE: Duration = Duration::from_secs(60);

/// A voice model is loaded (the tray's "Unload now").
pub static LOADED: AtomicBool = AtomicBool::new(false);

/// What the reader thread is asked to do.
pub enum Msg {
    /// The read-aloud shortcut was pressed (read in this voice model).
    Press(&'static Voice),
    /// Voice a whole text into audio (voicing a file).
    Text(TextJob),
    /// The chosen voice model and how long to keep it loaded: sent at start, on every settings change and after a
    /// download. With "always" the model is loaded now (if downloaded).
    Keep(&'static Voice, KeepLoaded),
    /// Free the model now (tray "Unload now"); after the read if one runs.
    Unload,
}

pub struct TextJob {
    pub voice: &'static Voice,
    pub text: String,
    /// Per mille done.
    pub progress: Arc<AtomicU32>,
    /// daemon::STOP_DROP: stop, the reply is Err(STOPPED); daemon::STOP_KEEP: stop, the reply is the audio made so far.
    pub stop: Arc<std::sync::atomic::AtomicU8>,
    /// -> mono samples and their rate.
    pub reply: tokio::sync::oneshot::Sender<Result<(Vec<f32>, u32), String>>,
}

/// Start the reader thread. -> where to send presses and texts to voice. `report(title, body)`: something to tell the
/// user.
/// `done()`: a press has been handled to the end (read finished or stopped, or nothing to read).
pub fn spawn(report: impl Fn(&str, &str) + Send + 'static, done: impl Fn() + Send + 'static) -> Sender<Msg> {
    let (tx, rx) = channel();
    let inbox = Inbox { rx, jobs: VecDeque::new(), keep: KeepLoaded::OneMinute, preload: None, unload: false };
    std::thread::Builder::new().name("tts".into()).spawn(move || reader(inbox, report, done)).expect("tts thread");
    tx
}

/// The reader's messages: texts to voice that arrive during a read wait in `jobs` until it's over; settings and
/// unload requests are noted here and acted on when the reader is idle.
struct Inbox {
    rx: Receiver<Msg>,
    jobs: VecDeque<TextJob>,
    keep: KeepLoaded,
    /// The model to load now ("always").
    preload: Option<&'static Voice>,
    unload: bool,
}

impl Inbox {
    /// Note a setting or unload request; presses and texts are handed back.
    fn file(&mut self, m: Msg) -> Option<Msg> {
        match m {
            Msg::Keep(voice, keep) => {
                self.keep = keep;
                self.preload = (keep == KeepLoaded::Always).then_some(voice);
                None
            }
            Msg::Unload => {
                self.unload = true;
                None
            }
            m => Some(m),
        }
    }
    /// Presses waiting (all taken; texts set aside).
    fn pressed(&mut self) -> bool {
        let mut pressed = false;
        while let Ok(m) = self.rx.try_recv() {
            match self.file(m) {
                Some(Msg::Press(_)) => pressed = true,
                Some(Msg::Text(j)) => self.jobs.push_back(j),
                _ => {}
            }
        }
        pressed
    }
    /// A press within `d`.
    fn press_within(&mut self, d: Duration) -> bool {
        let Ok(m) = self.rx.recv_timeout(d) else { return false };
        match self.file(m) {
            Some(Msg::Press(_)) => {
                self.pressed();
                true
            }
            Some(Msg::Text(j)) => {
                self.jobs.push_back(j);
                false
            }
            _ => false,
        }
    }
}

fn not_downloaded(voice: &Voice) -> String {
    format!("Download {} ({} MB) in the tray menu: Read aloud model.", voice.name, voice.size_mb())
}

/// A text job's error when it was stopped.
pub const STOPPED: &str = "stopped";

/// `text` as audio, line by line (each line's own start and end are the pause between them; lines without letters or
/// digits are skipped). `progress`: per mille of the text done; within a line estimated from the audio made so far
/// (`secs_per_char`), never past that line's share.
fn voice_text(
    tts: &ptts::synth::Synth,
    voice: &Voice,
    text: &str,
    progress: &AtomicU32,
    stop: &std::sync::atomic::AtomicU8,
) -> Result<Vec<f32>, String> {
    let total = text.len().max(1) as f64;
    let rate = tts.sample_rate() as f64;
    let (mut done, mut pcm) = (0usize, Vec::new());
    'lines: for line in text.split_inclusive('\n') {
        let words = line.trim();
        if words.chars().any(char::is_alphanumeric) {
            let start = pcm.len();
            for chunk in tts.stream(words).map_err(|e| e.to_string())? {
                match stop.load(Ordering::Relaxed) {
                    0 => {}
                    crate::daemon::STOP_KEEP if !pcm.is_empty() => break 'lines,
                    _ => return Err(STOPPED.into()),
                }
                pcm.extend(chunk.map_err(|e| e.to_string())?);
                let made = (pcm.len() - start) as f64 / rate / voice.secs_per_char;
                let here = made.min(line.len() as f64 * 0.99);
                progress.store(((done as f64 + here) * 1000.0 / total) as u32, Ordering::Relaxed);
            }
        }
        done += line.len();
        progress.store((done as f64 * 1000.0 / total) as u32, Ordering::Relaxed);
    }
    if pcm.is_empty() {
        return Err("no text to voice".into());
    }
    Ok(pcm)
}

/// Load `voice` unless it's the one loaded.
fn ensure(tts: &mut Option<(&'static Voice, ptts::synth::Synth)>, voice: &'static Voice) -> Result<(), String> {
    if tts.as_ref().is_none_or(|(v, _)| v.id != voice.id) {
        unload(tts); // another voice model chosen: free the old one first
        *tts = Some((voice, load(voice)?));
        LOADED.store(true, Ordering::Relaxed);
    }
    Ok(())
}

fn unload(tts: &mut Option<(&'static Voice, ptts::synth::Synth)>) {
    if let Some((v, _)) = tts.take() {
        LOADED.store(false, Ordering::Relaxed);
        println!("tts: {} unloaded", v.name);
    }
}

fn reader(mut inbox: Inbox, report: impl Fn(&str, &str), done: impl Fn()) {
    let mut tts: Option<(&'static Voice, ptts::synth::Synth)> = None;
    // The sound output, kept open while the model is loaded: opening it took 280-320 ms per read on Bluetooth
    // headphones. Reopened when the default output device changes.
    let mut out: Option<(cpal::DeviceId, rodio::MixerDeviceSink)> = None;
    // A press during a read with other text selected: read that next (text, when pressed, ms to get it).
    let mut next: Option<(String, Instant, f64)> = None;
    let mut press = false; // the last message handled was a press: say when it's all done
    let mut idle_since = Instant::now(); // the end of the last read or voiced text
    let mut used = false; // the last turn read or voiced something (or tried to)
    loop {
        let mut sink_ms = 0.0;
        if next.is_none() && press {
            press = false;
            done();
        }
        if std::mem::take(&mut used) {
            idle_since = Instant::now();
        }
        let (text, t, copy_ms) = match next.take() {
            Some(n) => {
                used = true;
                n
            }
            None => {
                let msg = match inbox.jobs.pop_front() {
                    Some(j) => Ok(Msg::Text(j)),
                    None => {
                        // Idle: settings and timers first, then wait for the next message or timer.
                        if std::mem::take(&mut inbox.unload) {
                            out = None;
                            unload(&mut tts);
                        }
                        if let Some(v) = inbox.preload.take().filter(|v| v.installed()) {
                            if let Err(e) = ensure(&mut tts, v) {
                                eprintln!("tts: {e}");
                            }
                        }
                        let idle = idle_since.elapsed();
                        if out.is_some() && idle >= OUT_IDLE {
                            out = None;
                        }
                        let model_idle = inbox.keep.idle();
                        if tts.is_some() && model_idle.is_some_and(|d| idle >= d) {
                            unload(&mut tts);
                        }
                        let mut wait = out.as_ref().map(|_| OUT_IDLE.saturating_sub(idle));
                        if let (Some(_), Some(d)) = (&tts, model_idle) {
                            let d = d.saturating_sub(idle);
                            wait = Some(wait.map_or(d, |w| w.min(d)));
                        }
                        match wait {
                            Some(w) => inbox.rx.recv_timeout(w),
                            None => inbox.rx.recv().map_err(|_| RecvTimeoutError::Disconnected),
                        }
                    }
                };
                let msg = match msg {
                    Ok(m) => match inbox.file(m) {
                        Some(m) => Ok(m),
                        None => continue, // a setting or unload: acted on at the top
                    },
                    Err(e) => Err(e),
                };
                used = matches!(msg, Ok(Msg::Press(_) | Msg::Text(_)));
                let voice = match msg {
                    Ok(Msg::Press(v)) => {
                        press = true;
                        v
                    }
                    Ok(Msg::Text(j)) => {
                        let t = Instant::now();
                        let r = ensure(&mut tts, j.voice).and_then(|()| {
                            let (_, s) = tts.as_ref().unwrap();
                            Ok((voice_text(s, j.voice, &j.text, &j.progress, &j.stop)?, s.sample_rate()))
                        });
                        if let Ok((pcm, rate)) = &r {
                            let secs = pcm.len() as f64 / *rate as f64;
                            println!("tts: voiced {} chars, {secs:.1} s audio in {:.1} s", j.text.chars().count(), t.elapsed().as_secs_f64());
                        }
                        let _ = j.reply.send(r);
                        continue;
                    }
                    Ok(_) | Err(RecvTimeoutError::Timeout) => continue, // a timer: acted on at the top
                    Err(RecvTimeoutError::Disconnected) => return,
                };
                inbox.pressed(); // presses queued meanwhile
                if !voice.installed() {
                    report("Read aloud needs a voice model", &not_downloaded(voice));
                    continue;
                }
                let t = Instant::now();
                // Getting the selection can wait on the other app (and Cmd+C on the shortcut's keys being let go);
                // load the model and open the sound output meanwhile.
                let copy = std::thread::spawn(|| {
                    let t = Instant::now();
                    (selection(), t.elapsed().as_secs_f64() * 1e3)
                });
                if let Err(e) = ensure(&mut tts, voice) {
                    let _ = copy.join();
                    eprintln!("tts: {e}");
                    report("Read aloud failed", &e);
                    continue;
                }
                let t_sink = Instant::now();
                let _ = output(&mut out); // an error shows below
                sink_ms = t_sink.elapsed().as_secs_f64() * 1e3;
                let (text, copy_ms) = copy.join().unwrap_or((None, 0.0));
                let Some(text) = text else {
                    println!("tts: nothing copied ({copy_ms:.0} ms)");
                    report("Nothing to read", NOTHING_SELECTED);
                    continue;
                };
                (text, t, copy_ms)
            }
        };
        let (_, tts) = tts.as_ref().unwrap();
        match output(&mut out).and_then(|sink| speak(tts, sink, &text, &mut inbox, t, copy_ms, sink_ms)) {
            Ok(n) => next = n,
            Err(e) => {
                out = None;
                eprintln!("tts: {e}");
                report("Read aloud failed", &e);
            }
        }
    }
}

/// Audio for the player that hands each sample to the status window's bars as the sound output takes it.
struct Metered<S>(S);

impl<S: rodio::Source> Iterator for Metered<S> {
    type Item = rodio::Sample;
    fn next(&mut self) -> Option<rodio::Sample> {
        let v = self.0.next()?;
        crate::overlay::level(v);
        Some(v)
    }
}

impl<S: rodio::Source> rodio::Source for Metered<S> {
    fn current_span_len(&self) -> Option<usize> {
        self.0.current_span_len()
    }
    fn channels(&self) -> rodio::ChannelCount {
        self.0.channels()
    }
    fn sample_rate(&self) -> rodio::SampleRate {
        self.0.sample_rate()
    }
    fn total_duration(&self) -> Option<Duration> {
        self.0.total_duration()
    }
}

/// Load a downloaded voice model.
fn load(voice: &Voice) -> Result<ptts::synth::Synth, String> {
    // One thread for the voice: xn (ptts's tensor library) then starts no workers and runs everything on this thread
    // (the reader). Measured on a 6-core Ryzen (346 chars, 19.4 s of audio): 1 thread 5.6-6.2 s (~3.3x real time,
    // still well ahead of playback), 4 threads 2.8-3.9 s, all 12 threads 4.3-6.5 s, and those took every core from
    // the status window and the desktop while a read was made. xn sizes its pool from RAYON_NUM_THREADS once, at its
    // first operation (in this load): set for that only. The app's own rayon pool (dictation on the CPU) is built
    // before, at full width, so it doesn't see it.
    static ONE_THREAD: std::sync::Once = std::sync::Once::new();
    let mut r = None;
    ONE_THREAD.call_once(|| {
        let _ = rayon::current_num_threads(); // builds the app's global rayon pool now, if not yet
        let before = std::env::var_os("RAYON_NUM_THREADS");
        unsafe { std::env::set_var("RAYON_NUM_THREADS", "1") };
        r = Some(load_model(voice));
        match before {
            Some(v) => unsafe { std::env::set_var("RAYON_NUM_THREADS", v) },
            None => unsafe { std::env::remove_var("RAYON_NUM_THREADS") },
        }
    });
    r.unwrap_or_else(|| load_model(voice))
}

fn load_model(voice: &Voice) -> Result<ptts::synth::Synth, String> {
    use ptts::checkpoint::{Checkpoint, ResolveOptions};
    use ptts::synth::{DeviceKind, Quant};
    let dir = voice.folder();
    let t = Instant::now();
    let ck = Checkpoint::resolve(&dir, ResolveOptions { quant: Quant::Q80, weights: None }).map_err(|e| e.to_string())?;
    let s = ck
        .builder(ptts::preprocess::Lang::En)
        .device(DeviceKind::Cpu)
        .add_voice("voice", dir.join(voice.voice_file))
        .voice("voice")
        .build()
        .map_err(|e| e.to_string())?;
    // Run the voice prompt now (ptts keeps it), not in the first read: ~100-180 ms less to the first sound.
    s.session_default(&ptts::synth::SpeechOptions::default()).map_err(|e| e.to_string())?;
    eprintln!("tts: model loaded in {:.2} s", t.elapsed().as_secs_f64());
    Ok(s)
}

/// The open sound output for the current default device, opened if there is none or the default changed.
fn output(out: &mut Option<(cpal::DeviceId, rodio::MixerDeviceSink)>) -> Result<&rodio::MixerDeviceSink, String> {
    use cpal::traits::{DeviceTrait, HostTrait};
    let device = cpal::default_host().default_output_device().ok_or("sound output: no output device")?;
    let id = device.id().map_err(|e| format!("sound output: {e}"))?;
    if out.as_ref().is_none_or(|(open, _)| *open != id) {
        *out = None; // close the old one first
        let mut sink = rodio::DeviceSinkBuilder::from_device(device.clone())
            .and_then(|b| b.open_stream())
            .or_else(|_| rodio::DeviceSinkBuilder::from_device(device)?.with_buffer_size(cpal::BufferSize::Default).open_stream())
            .map_err(|e| format!("sound output: {e}"))?;
        sink.log_on_drop(false);
        *out = Some((id, sink));
    }
    Ok(&out.as_ref().unwrap().1)
}

/// Stream `text` to the speakers. A press meanwhile stops it, or with other text selected -> that text, to read next.
#[allow(clippy::too_many_arguments)]
fn speak(
    tts: &ptts::synth::Synth,
    sink: &rodio::MixerDeviceSink,
    text: &str,
    inbox: &mut Inbox,
    t: Instant,
    copy_ms: f64,
    sink_ms: f64,
) -> Result<Option<(String, Instant, f64)>, String> {
    // A press: the selection decides. Same text or none = stop; other text = read that instead.
    let pressed = |inbox: &mut Inbox| -> Option<(String, Instant, f64)> {
        let t = Instant::now();
        let sel = selection().filter(|s| s.trim() != text.trim());
        inbox.pressed();
        sel.map(|s| (s, t, t.elapsed().as_secs_f64() * 1e3))
    };
    let player = rodio::Player::connect_new(sink.mixer());
    let rate = std::num::NonZero::new(tts.sample_rate()).ok_or("sample rate 0")?;
    let mut stop: Option<Option<(String, Instant, f64)>> = None;
    let mut first = true;
    let mut audio = 0usize;
    let t_gen = Instant::now();
    for chunk in tts.stream(text).map_err(|e| e.to_string())? {
        if inbox.pressed() {
            stop = Some(pressed(inbox));
            break;
        }
        let pcm = chunk.map_err(|e| e.to_string())?;
        if first {
            first = false;
            println!(
                "tts: copy {copy_ms:.0} ms, sink {sink_ms:.0} ms, first chunk {:.0} ms, first audio after {:.0} ms",
                t_gen.elapsed().as_secs_f64() * 1e3,
                t.elapsed().as_secs_f64() * 1e3
            );
        }
        audio += pcm.len();
        player.append(Metered(rodio::buffer::SamplesBuffer::new(std::num::NonZero::<u16>::MIN, rate, pcm)));
    }
    if stop.is_none() {
        println!(
            "tts: {} chars, {:.1} s audio made in {:.2} s",
            text.chars().count(),
            audio as f64 / rate.get() as f64,
            t.elapsed().as_secs_f64()
        );
    }
    while stop.is_none() && !player.empty() {
        if inbox.press_within(Duration::from_millis(50)) {
            stop = Some(pressed(inbox));
        }
    }
    player.stop();
    match stop {
        Some(Some(n)) => {
            println!("tts: other text selected, reading that");
            Ok(Some(n))
        }
        Some(None) => {
            println!("tts: stopped");
            Ok(None)
        }
        None => Ok(None),
    }
}

/// The notice when no selected text was found.
#[cfg(target_os = "macos")]
const NOTHING_SELECTED: &str = "Select some text first (Dictation needs Accessibility to copy it).";
#[cfg(not(target_os = "macos"))]
const NOTHING_SELECTED: &str = "Select some text first.";

/// The selected text: the primary selection (the text last selected anywhere; the clipboard is untouched).
#[cfg(target_os = "linux")]
fn selection() -> Option<String> {
    use arboard::{GetExtLinux, LinuxClipboardKind};
    let t = Instant::now();
    let text = arboard::Clipboard::new()
        .and_then(|mut cb| cb.get().clipboard(LinuxClipboardKind::Primary).text())
        .map_err(|e| eprintln!("tts: primary selection: {e}"))
        .ok()
        .filter(|s| !s.trim().is_empty());
    println!("tts: primary selection in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    text
}

#[cfg(target_os = "macos")]
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGEventSourceFlagsState(state: i32) -> u64;
    fn CGEventSourceKeyState(state: i32, key: u16) -> bool;
}

/// The selected text: asked from the focused element through Accessibility, else copied with Cmd+C.
#[cfg(target_os = "macos")]
fn selection() -> Option<String> {
    let t = Instant::now();
    if let Some(text) = selected_text() {
        println!("tts: selection via accessibility in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        return Some(text);
    }
    let text = copy_selection();
    println!("tts: selection via Cmd+C in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    text
}

#[cfg(target_os = "macos")]
#[link(name = "ApplicationServices", kind = "framework")]
unsafe extern "C" {
    fn AXUIElementCreateSystemWide() -> *const std::ffi::c_void;
    fn AXUIElementSetMessagingTimeout(element: *const std::ffi::c_void, seconds: f32) -> i32;
    fn AXUIElementCopyAttributeValue(
        element: *const std::ffi::c_void,
        attribute: *const std::ffi::c_void,
        value: *mut *const std::ffi::c_void,
    ) -> i32;
}

#[cfg(target_os = "macos")]
#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFGetTypeID(cf: *const std::ffi::c_void) -> usize;
    fn CFStringGetTypeID() -> usize;
    fn CFRelease(cf: *const std::ffi::c_void);
}

/// The focused element's selected text (kAXSelectedTextAttribute), None if the app doesn't offer it or nothing is
/// selected. Works while the shortcut's keys are still held.
#[cfg(target_os = "macos")]
fn selected_text() -> Option<String> {
    use objc2_foundation::NSString;
    // The returned object, released when dropped.
    struct Cf(*const std::ffi::c_void);
    impl Drop for Cf {
        fn drop(&mut self) {
            unsafe { CFRelease(self.0) }
        }
    }
    fn attr(element: &Cf, name: &str) -> Option<Cf> {
        let name = NSString::from_str(name); // toll-free bridged to CFString
        let mut value = std::ptr::null();
        let err = unsafe { AXUIElementCopyAttributeValue(element.0, (&*name as *const NSString).cast(), &mut value) };
        (err == 0 && !value.is_null()).then(|| Cf(value))
    }
    let system = Cf(unsafe { AXUIElementCreateSystemWide() });
    // An app that doesn't answer: give up soon and copy instead (the default timeout is 6 s).
    unsafe { AXUIElementSetMessagingTimeout(system.0, 0.25) };
    let focused = attr(&system, "AXFocusedUIElement")?;
    let text = attr(&focused, "AXSelectedText")?;
    if unsafe { CFGetTypeID(text.0) != CFStringGetTypeID() } {
        return None;
    }
    let text = unsafe { &*(text.0 as *const NSString) }.to_string();
    (!text.trim().is_empty()).then_some(text)
}

/// The selected text via Cmd+C; the clipboard's text is put back after (other clipboard content is lost). Waits until
/// the shortcut's keys are let go first, else the app would get Ctrl+Option+Cmd+C (Cmd+C with only the Command flag
/// set, from a private-state event source, still didn't copy while they were held).
#[cfg(target_os = "macos")]
fn copy_selection() -> Option<String> {
    use enigo::{Direction, Enigo, Key, Keyboard, Settings};
    let mut kb = Enigo::new(&Settings { open_prompt_to_get_permissions: false, ..Default::default() }).ok()?;
    let mut cb = arboard::Clipboard::new().ok()?;
    let t = Instant::now();
    // shift, control, option, command (kCGEventFlagMask*); state 0 = combined session
    // ... and C itself (the shortcut may be Ctrl+Option+C): pressed again while still down, it doesn't copy.
    while unsafe { CGEventSourceFlagsState(0) & 0x1e_0000 != 0 || CGEventSourceKeyState(0, 8) } && t.elapsed() < Duration::from_secs(2) {
        std::thread::sleep(Duration::from_millis(10));
    }
    let old = cb.get_text().ok();
    let _ = cb.clear();
    // C as the raw key code (kVK_ANSI_C = 8), like the app's Cmd+V: no layout lookup off the main thread.
    kb.key(Key::Meta, Direction::Press).ok()?;
    kb.key(Key::Other(8), Direction::Press).ok()?;
    std::thread::sleep(Duration::from_millis(20));
    kb.key(Key::Other(8), Direction::Release).ok()?;
    kb.key(Key::Meta, Direction::Release).ok()?;
    let t = Instant::now();
    let mut text = None;
    while text.is_none() && t.elapsed() < Duration::from_millis(500) {
        std::thread::sleep(Duration::from_millis(20));
        text = cb.get_text().ok().filter(|s| !s.trim().is_empty());
    }
    if let Some(o) = old {
        let _ = cb.set_text(o);
    }
    text
}
