//! dictation — offline dictation (Parakeet Ultra, own Rust port: GPU via burn/Vulkan on Linux and Windows, Neural Engine
//! on macOS, or the CPU). Settings are in the tray menu.
//!   dictation            run the tray app
//!   dictation --version  the app's version
//!   dictation toggle     start / stop a take in the running app (for a custom shortcut or scripts)
//!   dictation status|start|stop|unload|download|get|set   control the running app (JSON replies, for scripts and
//!                        AI agents; get/set work on config.toml when the app isn't running), see HELP
//!   dictation transcribe [--srt] <file>...   text (or subtitles, .srt format) of audio/video files on stdout (by
//!                        the running app if there is one, else loads the model itself)
//!   dictation voice [--opus] <file>...   macOS: text files read aloud into .wav (.opus) files next to them
//!   dictation sweep      compile (and tune, if enabled) GPU kernels for every take length ahead of time. The tray
//!                        app does this by itself (once per GPU, again only after Cargo.lock or rustc change).
//!                        Not on macOS (no GPU path).
// Windows: a tray app, not a console program (no black console window next to it; closing that would kill the app).
#![cfg_attr(windows, windows_subsystem = "windows")]
use dictation::{RATE, asr, config::Config, daemon, media, models};
use std::path::{Path, PathBuf};

/// `full`: the old exhaustive sweep (every 80 ms to 30 s, full takes to 120 s), to check the short one misses nothing.
#[cfg(gpu)]
fn sweep(full: bool) -> Result<(), String> {
    let m = models::current();
    if !m.installed() {
        return Err("model not installed: start the app and download it first".into());
    }
    asr::set_kernel_cache(&m.kernel_cache());
    let t = std::time::Instant::now();
    let mut a = asr::Asr::load(&m.weights())?;
    eprintln!("model loaded in {:.1} s, sweeping on {}", t.elapsed().as_secs_f64(), asr::gpu());
    a.sweep(full, |done, s, ms| eprintln!("{:3.0}% {s:6.2} s audio: {ms:6.0} ms", done * 100.0))?;
    if !full {
        asr::mark_swept(&m.kernel_cache()).map_err(|e| e.to_string())?;
    }
    eprintln!("done in {:.0} s", t.elapsed().as_secs_f64());
    Ok(())
}

/// Each file's text on stdout (a `# name` line before each if there are several); progress and errors on stderr.
/// The running app does the work if it's there (its model, maybe loaded already; no second copy in memory).
fn transcribe(files: &[&str], srt: bool) -> Result<(), String> {
    let mut paths = Vec::new();
    for f in files {
        let p = Path::new(f).canonicalize().map_err(|e| format!("{f}: {e}"))?;
        if p.to_string_lossy().contains('\n') {
            return Err(format!("{f}: file names with line breaks are not supported"));
        }
        paths.push(p);
    }
    let mut local: Option<asr::Asr> = None;
    let mut failed = false;
    for (p, f) in paths.iter().zip(files) {
        if files.len() > 1 {
            println!("# {f}");
        }
        let cmd = if srt { "subtitles" } else { "transcribe" };
        let r = match daemon::request(&format!("{cmd} {}", p.display()), None) {
            Ok(line) => serde_json::from_str::<serde_json::Value>(&line).map_err(|e| e.to_string()).and_then(|v| match v["text"].as_str() {
                Some(t) => Ok(t.to_string()),
                None => Err(v["error"].as_str().unwrap_or(&line).to_string()),
            }),
            Err(_) => run_here(p, srt, &mut local),
        };
        match r {
            Ok(t) if srt => print!("{t}"),
            Ok(t) => println!("{t}"),
            Err(e) => {
                eprintln!("{e}");
                failed = true;
            }
        }
    }
    match (failed, files.len()) {
        (false, _) => Ok(()),
        (true, 1) => Err(String::new()), // its error is printed already
        (true, _) => Err("some files were not transcribed".into()),
    }
}

/// The app isn't running: decode and transcribe in this process (model loaded on the first file).
fn run_here(p: &PathBuf, srt: bool, local: &mut Option<asr::Asr>) -> Result<String, String> {
    let x = media::read(p)?;
    let a = match local {
        Some(a) => a,
        None => {
            let m = models::current();
            if !m.installed() {
                return Err("model not installed: start the app (`dictation`) and download it first".into());
            }
            let cfg = Config::load();
            if m.ane {
                local.insert(asr::Asr::load_ane(&m.weights(), &m.ane_dir(), |_| {})?)
            } else if cfg.cpu {
                local.insert(asr::Asr::load_cpu(&m.weights())?)
            } else {
                #[cfg(gpu)]
                {
                    asr::set_kernel_cache(&m.kernel_cache());
                    local.insert(asr::Asr::load(&m.weights())?)
                }
                #[cfg(not(gpu))]
                return Err("no GPU path in this build: choose the Neural Engine or the CPU in the tray menu".into());
            }
        }
    };
    let t = std::time::Instant::now();
    let text = if srt { dictation::subtitles::srt(&a.run_words(&x)?.0) } else { a.run(&x)?.0 };
    eprintln!("{:.1} s of audio in {:.1} s", x.len() as f64 / RATE as f64, t.elapsed().as_secs_f64());
    Ok(text)
}

/// Voice text files with the read-aloud model: each one's audio written next to it (WAV, or Opus), its path printed.
/// The running app does the work if it's there, else this process loads the voice model (macOS only).
fn voice(files: &[&str], opus: bool) -> Result<(), String> {
    let mut failed = false;
    for f in files {
        let r = Path::new(f).canonicalize().map_err(|e| format!("{f}: {e}")).and_then(|p| {
            let cmd = if opus { "voice-opus" } else { "voice-wav" };
            match daemon::request(&format!("{cmd} {}", p.display()), None) {
                Ok(line) => {
                    let v: serde_json::Value = serde_json::from_str(&line).map_err(|e| e.to_string())?;
                    match v["file"].as_str() {
                        Some(out) => Ok(out.to_string()),
                        None => Err(format!("{f}: {}", v["error"].as_str().unwrap_or(&line))),
                    }
                }
                #[cfg(target_os = "macos")]
                Err(_) => voice_here(&p, opus).map_err(|e| format!("{f}: {e}")),
                #[cfg(not(target_os = "macos"))]
                Err(_) => Err("voicing files is macOS only for now".to_string()),
            }
        });
        match r {
            Ok(out) => println!("{out}"),
            Err(e) => {
                eprintln!("{e}");
                failed = true;
            }
        }
    }
    match (failed, files.len()) {
        (false, _) => Ok(()),
        (true, 1) => Err(String::new()), // its error is printed already
        (true, _) => Err("some files were not voiced".into()),
    }
}

/// The app isn't running: voice in this process (the model loads for each file; files are usually few).
#[cfg(target_os = "macos")]
fn voice_here(p: &Path, opus: bool) -> Result<String, String> {
    let text = String::from_utf8_lossy(&std::fs::read(p).map_err(|e| e.to_string())?).into_owned();
    let voice = dictation::tts::by_id(&Config::load().speak_model);
    let t = std::time::Instant::now();
    let (pcm, rate) = dictation::tts::voice_here(voice, &text, &std::sync::atomic::AtomicU32::new(0))?;
    eprintln!("{:.1} s of audio in {:.1} s", pcm.len() as f64 / rate as f64, t.elapsed().as_secs_f64());
    let out = dictation::daemon::free_name(&p.with_extension(if opus { "opus" } else { "wav" }));
    if opus { media::write_opus(&out, &pcm, rate) } else { media::write_wav(&out, &pcm, rate) }?;
    Ok(out.display().to_string())
}

const NOT_RUNNING: &str = "Dictation is not running (start it with `dictation`).";

/// A command to the running app -> its JSON reply; an {"error": ...} reply -> Err.
fn ask(cmd: &str, timeout: std::time::Duration) -> Result<serde_json::Value, String> {
    let line = daemon::request(cmd, Some(timeout)).map_err(|_| NOT_RUNNING.to_string())?;
    let v: serde_json::Value = serde_json::from_str(&line).map_err(|_| format!("unexpected reply: {line}"))?;
    match v["error"].as_str() {
        Some(e) => Err(e.to_string()),
        None => Ok(v),
    }
}

fn print_json(v: &serde_json::Value) {
    println!("{}", serde_json::to_string_pretty(v).unwrap_or_default());
}

/// `dictation status`: the running app's state; {"running": false} if it isn't running (exit 0 either way).
fn status() -> Result<(), String> {
    let mut v = match daemon::send("status") {
        Ok(line) if line.is_empty() => serde_json::json!({"state": "launching"}), // its loop not started yet
        Ok(line) => serde_json::from_str(&line).map_err(|_| format!("unexpected reply: {line}"))?,
        Err(_) => serde_json::json!({}),
    };
    let running = v.as_object().is_some_and(|o| !o.is_empty());
    v["running"] = running.into();
    print_json(&v);
    Ok(())
}

/// `dictation start`: a take starts (the reply says "starting", or "recording" once the microphone delivers sound).
/// Not started (a file being transcribed, no microphone permission, ...) -> why, exit 1.
fn start() -> Result<(), String> {
    let v = ask("start", std::time::Duration::from_secs(15))?;
    print_json(&v);
    match v["state"].as_str() {
        Some("starting" | "recording") => Ok(()),
        _ if v["downloading"] == true => Err("no model yet: downloading it now (see `dictation status`)".into()),
        _ => Err(format!("not started{}", v["notice"].as_str().map(|n| format!(": {n}")).unwrap_or_default())),
    }
}

/// `dictation stop`: the take stops; waits until it is transcribed and prints its text (also pasted / copied as
/// set in the app). `wait` false: print the reply (status) and return at once.
fn stop(wait: bool) -> Result<(), String> {
    let v = ask("stop", std::time::Duration::from_secs(15))?;
    if v["stopped"] != true {
        return Err("not recording".into());
    }
    if let Some(n) = v["notice"].as_str() {
        return Err(n.to_string()); // e.g. too short, skipped
    }
    if !wait {
        print_json(&v);
        return Ok(());
    }
    // The engine transcribes takes in order: ours is done when every take queued up to it is.
    let target = v["takes_done"].as_u64().unwrap_or(0) + v["takes_pending"].as_u64().unwrap_or(0);
    loop {
        std::thread::sleep(std::time::Duration::from_millis(100));
        let line = daemon::send("status").map_err(|_| "the app stopped".to_string())?;
        let s: serde_json::Value = serde_json::from_str(&line).map_err(|_| format!("unexpected reply: {line}"))?;
        if s["takes_done"].as_u64().unwrap_or(0) >= target {
            return match s["last_error"].as_str() {
                Some(e) if !e.is_empty() => Err(e.to_string()),
                _ => {
                    println!("{}", s["last_text"].as_str().unwrap_or(""));
                    Ok(())
                }
            };
        }
    }
}

/// `dictation unload`: free the model's memory now (it loads again with the next take).
fn unload() -> Result<(), String> {
    let v = ask("unload", std::time::Duration::from_secs(15))?;
    print_json(&v);
    match v["model_memory"].as_str() {
        Some("unloaded") => Ok(()),
        _ => Err("not unloaded: a take or file is being transcribed, or the model is still loading; try again when the app is idle".into()),
    }
}

/// `dictation get [key]`: every setting and its choices, or one setting's value. From the running app, else from
/// config.toml.
fn get(key: Option<&str>) -> Result<(), String> {
    let v = match ask("get", std::time::Duration::from_secs(15)) {
        Ok(v) => v,
        Err(e) if e == NOT_RUNNING => dictation::control::get(&Config::load()),
        Err(e) => return Err(e),
    };
    match key {
        None => print_json(&v),
        Some(k) => match v["settings"].get(k) {
            Some(serde_json::Value::String(s)) => println!("{s}"),
            Some(x) => println!("{x}"),
            None => return Err(format!("unknown setting \"{k}\"; `dictation get` lists them")),
        },
    }
    Ok(())
}

/// `dictation set <key> <value>`: applied by the running app at once (a model or processor change restarts it),
/// else saved to config.toml for its next start.
fn set(key: &str, value: &str) -> Result<(), String> {
    if key.contains(char::is_whitespace) || value.contains('\n') {
        return Err("set: the key has no spaces, the value no line breaks".into());
    }
    match ask(&format!("set {key} {value}"), std::time::Duration::from_secs(15)) {
        Ok(v) => {
            let restart = v["restart"] == true;
            print_json(&serde_json::json!({"saved": true, "restart": restart}));
            if restart {
                eprintln!("the app restarts with the new model or processor (after the current take, if any)");
            }
            Ok(())
        }
        Err(e) if e == NOT_RUNNING => {
            let old = Config::load();
            let mut new = dictation::control::set(&old, key, value)?;
            if let Some(note) = new.free_moved_key(&old) {
                eprintln!("{note}");
            }
            new.save().map_err(|e| format!("config.toml: {e}"))?;
            print_json(&serde_json::json!({"saved": true, "running": false}));
            Ok(())
        }
        Err(e) => Err(e),
    }
}

const HELP: &str = "\
dictation - offline speech-to-text (Parakeet; 25 European languages, detected by itself). Nothing leaves this computer.

usage:
  dictation                      run the tray app (record with the shortcut, the text is pasted where you type)
  dictation transcribe <file>... print the text of audio/video files ('# <file>' before each if there
                                 are several). Audio: wav, mp3, flac, ogg, opus, m4a/aac, aiff, caf; video:
                                 mp4, mov, mkv, webm (the sound track). Uses the running app if there is one, else
                                 loads the model itself. Progress and errors go to stderr, the text to stdout.
  dictation transcribe --srt <file>...   the same as subtitles (.srt) with timings
  dictation voice <file>...      macOS: read text files aloud into audio files with the read-aloud voice model,
                                 each one's .wav written next to it (\" (2)\" added if the name is taken), its path
                                 printed. Uses the running app if there is one, else loads the voice model itself
  dictation voice --opus <file>...   the same as Opus (.opus; ~8x smaller, QuickTime can't play it)
  dictation toggle               start / stop a take in the running app (for a custom shortcut)

controlling the running app (replies are JSON on stdout; errors on stderr with exit code 1):
  dictation status               state (idle, starting, recording, transcribing, preparing, no-model), model,
                                 processor, whether the model is in memory, the last take's text or error.
                                 {\"running\": false} if the app isn't running
  dictation start                start a take (recording from the chosen microphone)
  dictation stop                 stop the take, wait for its text and print it (the app also pastes or copies
                                 it, as set in `output`)
  dictation stop --no-wait       stop the take, print the status at once (the text: `status`, last_text)
  dictation unload               free the model's memory now (it loads again with the next take, ~1 s)
  dictation download             download the model if it isn't there yet (progress: `status`)
  dictation get [<key>]          every setting with its possible values, or one setting's value
  dictation set <key> <value>    change a setting, e.g. `set output clipboard`, `set sounds false`,
                                 `set microphone \"\"` (system default). Applied at once; a model or processor
                                 change restarts the app. Without the app running: saved for its next start
  dictation sweep                compile GPU kernels ahead of time (the app does this by itself; not on macOS)
  dictation --version            the app's version
  dictation --help               this text

The model is downloaded by the tray app on its first start; settings are in its tray menu (or `get`/`set`).
";

/// Windows: the app is a GUI program (no console window next to the tray), which also means it has no console when
/// run from a terminal: printed text went nowhere unless piped. With arguments (a command, not the tray app) it uses
/// the console of the terminal it was started from, if any. Piped or redirected output is left as it is.
/// Caveat: cmd/PowerShell don't wait for a GUI program, so the prompt can come back before the output.
#[cfg(windows)]
fn attach_console() {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn AttachConsole(process_id: u32) -> i32;
    }
    const ATTACH_PARENT_PROCESS: u32 = u32::MAX;
    // SAFETY: plain Win32 call; failing (no parent console) leaves things as they were.
    unsafe { AttachConsole(ATTACH_PARENT_PROCESS) };
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    #[cfg(windows)]
    if !args.is_empty() {
        attach_console();
    }
    if args.is_empty() || args.first().is_some_and(|a| a == "sweep" || a == "transcribe") {
        asr::choose_gpu(&Config::load().gpu); // first: sets the environment while single-threaded
    }
    let r = match args.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
        [] => daemon::run(),
        ["--version" | "-V" | "version"] => {
            println!("dictation {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        ["--help" | "-h" | "help"] => {
            print!("{HELP}");
            Ok(())
        }
        [cmd @ "toggle"] => match daemon::send(cmd) {
            Ok(_) => Ok(()),
            Err(_) => Err(NOT_RUNNING.into()),
        },
        ["status"] => status().map_err(Into::into),
        ["start"] => start().map_err(Into::into),
        ["stop"] => stop(true).map_err(Into::into),
        ["stop", "--no-wait"] => stop(false).map_err(Into::into),
        ["unload"] => unload().map_err(Into::into),
        ["download"] => ask("download", std::time::Duration::from_secs(15)).map(|v| print_json(&v)).map_err(Into::into),
        ["get"] => get(None).map_err(Into::into),
        ["get", key] => get(Some(key)).map_err(Into::into),
        ["set", key, value @ ..] if !value.is_empty() => set(key, &value.join(" ")).map_err(Into::into), // unquoted spaces ok
        #[cfg(gpu)]
        ["sweep"] => sweep(false).map_err(Into::into),
        #[cfg(gpu)]
        ["sweep", "full"] => sweep(true).map_err(Into::into),
        ["transcribe", "--srt", files @ ..] if !files.is_empty() => transcribe(files, true).map_err(Into::into),
        ["transcribe", files @ ..] if !files.is_empty() => transcribe(files, false).map_err(Into::into),
        ["voice", "--opus", files @ ..] if !files.is_empty() => voice(files, true).map_err(Into::into),
        ["voice", files @ ..] if !files.is_empty() => voice(files, false).map_err(Into::into),
        _ => Err(format!("{HELP}\n(unknown arguments: {})", args.join(" ")).into()),
    };
    if let Err(e) = r {
        if !e.to_string().is_empty() {
            eprintln!("{e}");
        }
        std::process::exit(1);
    }
}
