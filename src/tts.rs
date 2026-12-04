//! Read selection aloud (macOS only): select text anywhere, press the read-aloud shortcut (config `speak_shortcut`),
//! the voice model (config `speak_model`, VOICES) reads it. A press during a read stops it, or with other text
//! selected reads that. The selection comes from the focused element through Accessibility, else from a simulated
//! Cmd+C (the clipboard's text is put back after). The voice model is downloaded only when asked (tray menu "Read
//! aloud model"), into `models/<id>/`; it's loaded on a press and freed after a minute without one.
use crate::models::{self, File};
use enigo::{Direction, Enigo, Key, Keyboard, Settings};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;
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
}

/// Phonon 31m (gradium, Apache-2.0; runtime `ptts`, CPU, q8), English, Harper voice.
pub const PHONON_31M_EN: Voice =
    Voice { id: "phonon-31m-en", name: "Phonon 31m, English", files: &FILES, voice_file: "harper.safetensors", runs_on: "CPU" };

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

/// Unload the model after this long without a press.
const IDLE: Duration = Duration::from_secs(60);

/// Start the reader thread. -> where to send shortcut presses (with the voice model to read in). `report(title,
/// body)`: something to tell the user.
pub fn spawn(report: impl Fn(&str, &str) + Send + 'static) -> Sender<&'static Voice> {
    let (tx, rx) = channel();
    std::thread::Builder::new().name("tts".into()).spawn(move || reader(rx, report)).expect("tts thread");
    tx
}

fn reader(rx: Receiver<&'static Voice>, report: impl Fn(&str, &str)) {
    let mut tts: Option<(&'static Voice, ptts::synth::Synth)> = None;
    // The sound output, kept open while the model is loaded: opening it took 280-320 ms per read on Bluetooth
    // headphones. Reopened when the default output device changes.
    let mut out: Option<(cpal::DeviceId, rodio::MixerDeviceSink)> = None;
    // A press during a read with other text selected: read that next (text, when pressed, ms to get it).
    let mut next: Option<(String, Instant, f64)> = None;
    loop {
        let mut sink_ms = 0.0;
        let (text, t, copy_ms) = match next.take() {
            Some(n) => n,
            None => {
                let voice = match rx.recv_timeout(IDLE) {
                    Ok(v) => v,
                    Err(RecvTimeoutError::Timeout) => {
                        out = None;
                        if tts.take().is_some() {
                            println!("tts: model unloaded");
                        }
                        continue;
                    }
                    Err(RecvTimeoutError::Disconnected) => return,
                };
                while rx.try_recv().is_ok() {}
                if !voice.installed() {
                    let body = format!("Download {} ({} MB) in the tray menu: Read aloud model.", voice.name, voice.size_mb());
                    report("Read aloud needs a voice model", &body);
                    continue;
                }
                let t = Instant::now();
                // Getting the selection can wait on the other app (and Cmd+C on the shortcut's keys being let go);
                // load the model and open the sound output meanwhile.
                let copy = std::thread::spawn(|| {
                    let t = Instant::now();
                    (selection(), t.elapsed().as_secs_f64() * 1e3)
                });
                if tts.as_ref().is_none_or(|(v, _)| v.id != voice.id) {
                    tts = None; // another voice model chosen: free the old one first
                    match load(voice) {
                        Ok(s) => tts = Some((voice, s)),
                        Err(e) => {
                            let _ = copy.join();
                            eprintln!("tts: {e}");
                            report("Read aloud failed", &e);
                            continue;
                        }
                    }
                }
                let t_sink = Instant::now();
                let _ = output(&mut out); // an error shows below
                sink_ms = t_sink.elapsed().as_secs_f64() * 1e3;
                let (text, copy_ms) = copy.join().unwrap_or((None, 0.0));
                let Some(text) = text else {
                    println!("tts: nothing copied ({copy_ms:.0} ms)");
                    report("Nothing to read", "Select some text first (Dictation needs Accessibility to copy it).");
                    continue;
                };
                (text, t, copy_ms)
            }
        };
        let (_, tts) = tts.as_ref().unwrap();
        match output(&mut out).and_then(|sink| speak(tts, sink, &text, &rx, t, copy_ms, sink_ms)) {
            Ok(n) => next = n,
            Err(e) => {
                out = None;
                eprintln!("tts: {e}");
                report("Read aloud failed", &e);
            }
        }
    }
}

/// Load a downloaded voice model.
fn load(voice: &Voice) -> Result<ptts::synth::Synth, String> {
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
    println!("tts: model loaded in {:.2} s", t.elapsed().as_secs_f64());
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
    rx: &Receiver<&'static Voice>,
    t: Instant,
    copy_ms: f64,
    sink_ms: f64,
) -> Result<Option<(String, Instant, f64)>, String> {
    // A press: the selection decides. Same text or none = stop; other text = read that instead.
    let pressed = || -> Option<(String, Instant, f64)> {
        let t = Instant::now();
        let sel = selection().filter(|s| s.trim() != text.trim());
        while rx.try_recv().is_ok() {}
        sel.map(|s| (s, t, t.elapsed().as_secs_f64() * 1e3))
    };
    let player = rodio::Player::connect_new(sink.mixer());
    let rate = std::num::NonZero::new(tts.sample_rate()).ok_or("sample rate 0")?;
    let mut stop: Option<Option<(String, Instant, f64)>> = None;
    let mut first = true;
    let mut audio = 0usize;
    let t_gen = Instant::now();
    for chunk in tts.stream(text).map_err(|e| e.to_string())? {
        if rx.try_recv().is_ok() {
            stop = Some(pressed());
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
        player.append(rodio::buffer::SamplesBuffer::new(std::num::NonZero::<u16>::MIN, rate, pcm));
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
        if rx.recv_timeout(Duration::from_millis(50)).is_ok() {
            stop = Some(pressed());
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

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGEventSourceFlagsState(state: i32) -> u64;
    fn CGEventSourceKeyState(state: i32, key: u16) -> bool;
}

/// The selected text: asked from the focused element through Accessibility, else copied with Cmd+C.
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

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFGetTypeID(cf: *const std::ffi::c_void) -> usize;
    fn CFStringGetTypeID() -> usize;
    fn CFRelease(cf: *const std::ffi::c_void);
}

/// The focused element's selected text (kAXSelectedTextAttribute), None if the app doesn't offer it or nothing is
/// selected. Works while the shortcut's keys are still held.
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
fn copy_selection() -> Option<String> {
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
