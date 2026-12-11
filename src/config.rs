//! Settings, stored as TOML in the app folder (`config.toml` next to models/ and recordings/, see `crate::root`).
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Serialize, Deserialize, Clone, PartialEq, Debug)]
#[serde(default)]
pub struct Config {
    /// GPU (adapter name), or "" for the default: the fastest one ("high performance").
    pub gpu: String,
    /// Run the speech model on the CPU instead of the GPU (src/asr/cpu.rs): no GPU needed, nothing to tune.
    pub cpu: bool,
    /// Speech model id (models.rs), "" = the default (Parakeet Ultra).
    pub model: String,
    /// Microphone: cpal device id, or "" for the system default.
    pub microphone: String,
    /// What happens with the text.
    pub output: Output,
    /// Keys pressed to paste.
    pub paste_keys: PasteKeys,
    /// Start / stop sounds.
    pub sounds: bool,
    /// The small window at the bottom of the screen while recording / transcribing a take (src/overlay).
    pub overlay: bool,
    /// Desktop notifications (recording, transcribing, result).
    pub notifications: bool,
    /// Keep every take as wav + a line in recordings/log.jsonl (off by default: it stores the user's voice).
    pub save_recordings: bool,
    /// When to free the speech model (~0.7 GB VRAM). It is loaded again when the next take starts, while you speak
    /// (~1 s).
    pub keep_loaded: KeepLoaded,
    /// macOS/Windows: the dictation shortcut, e.g. "Ctrl+Alt+Space" ("" = none). Linux: set in the desktop's settings
    /// (portal), so not written to config.toml there.
    #[cfg_attr(target_os = "linux", serde(skip_serializing))]
    pub shortcut: String,
    /// macOS: the read-aloud shortcut, reads the selected text aloud (src/tts.rs; "" = off).
    #[cfg_attr(not(target_os = "macos"), serde(skip_serializing))]
    pub speak_shortcut: String,
    /// macOS, Linux: the voice model that reads aloud (tts::VOICES id), downloaded from the tray menu.
    #[cfg_attr(not(tts), serde(skip_serializing))]
    pub speak_model: String,
    /// macOS, Linux: when to free the voice model (src/tts.rs); "always" also loads it at start.
    #[cfg_attr(not(tts), serde(skip_serializing))]
    pub speak_keep_loaded: KeepLoaded,
}

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Debug)]
#[serde(rename_all = "kebab-case")]
pub enum KeepLoaded {
    /// Unload as soon as the take is pasted.
    AfterTake,
    OneMinute,
    TenMinutes,
    Always,
}

impl KeepLoaded {
    /// Idle time before unloading; None = never.
    pub fn idle(self) -> Option<std::time::Duration> {
        match self {
            KeepLoaded::AfterTake => Some(std::time::Duration::ZERO),
            KeepLoaded::OneMinute => Some(std::time::Duration::from_secs(60)),
            KeepLoaded::TenMinutes => Some(std::time::Duration::from_secs(600)),
            KeepLoaded::Always => None,
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Debug)]
#[serde(rename_all = "lowercase")]
pub enum Output {
    /// Put on the clipboard and press the paste keys.
    Paste,
    /// Only put on the clipboard.
    Clipboard,
}

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Debug)]
#[serde(rename_all = "kebab-case")]
pub enum PasteKeys {
    CtrlV,
    /// Terminals (Konsole etc.) paste with Ctrl+Shift+V.
    CtrlShiftV,
    /// Also pastes in most terminals and most other apps.
    ShiftInsert,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            gpu: String::new(),
            cpu: false,
            model: String::new(),
            microphone: String::new(),
            output: Output::Paste,
            paste_keys: PasteKeys::CtrlV,
            sounds: true,
            overlay: true,
            notifications: true,
            save_recordings: false,
            keep_loaded: KeepLoaded::OneMinute,
            shortcut: "Ctrl+Alt+Space".into(),
            speak_shortcut: "Ctrl+Alt+R".into(),
            speak_model: "phonon-31m-en".into(),
            speak_keep_loaded: KeepLoaded::OneMinute,
        }
    }
}

pub fn path() -> PathBuf {
    crate::root().join("config.toml")
}

impl Config {
    /// One key for both shortcuts: the one just set (compared with `before`) keeps it, the other is cleared.
    /// -> a note saying which was cleared.
    pub fn free_moved_key(&mut self, before: &Config) -> Option<String> {
        if !cfg!(tts) || self.shortcut.is_empty() || self.shortcut != self.speak_shortcut {
            return None;
        }
        let key = self.shortcut.clone();
        if self.speak_shortcut != before.speak_shortcut {
            self.shortcut.clear();
            Some(format!("{key} now reads aloud, so dictation has no shortcut. Pick one in the tray menu."))
        } else {
            self.speak_shortcut.clear();
            Some(format!("{key} now starts dictation, so read aloud has no shortcut. Pick one in the tray menu."))
        }
    }

    /// Missing file -> defaults (and writes them, so there is something to look at). A CPU-only model set to run on
    /// the GPU (e.g. an older menu allowed it) is moved to the CPU and saved; on macOS a GPU choice to the Neural
    /// Engine.
    pub fn load() -> Config {
        match std::fs::read_to_string(path()) {
            Ok(s) => {
                let mut c: Config = toml::from_str(&s).unwrap_or_else(|e| {
                    eprintln!("config.toml: {e}; using defaults");
                    Config::default()
                });
                let m = crate::models::by_id(&c.model);
                if !c.cpu && !m.gpu && !m.ane {
                    c.cpu = true;
                    let _ = c.save();
                }
                // Linux: a "Monitor of …" source picked in an older version (no longer listed) -> System audio.
                if cfg!(target_os = "linux") && c.microphone.ends_with(".monitor") {
                    c.microphone = crate::audio::SYSTEM_AUDIO.to_string();
                    let _ = c.save();
                }
                // macOS has no GPU path (since 2026-11-25): a GPU choice from an older version -> the Neural Engine.
                if cfg!(target_os = "macos") && !c.cpu && !m.ane {
                    c.model = crate::models::default().id.to_string();
                    let _ = c.save();
                }
                c
            }
            Err(_) => {
                let c = Config::default();
                let _ = c.save();
                c
            }
        }
    }

    pub fn save(&self) -> std::io::Result<()> {
        std::fs::create_dir_all(crate::root())?;
        let tmp = path().with_extension("toml.tmp");
        std::fs::write(&tmp, toml::to_string_pretty(self).expect("serialize config"))?;
        std::fs::rename(tmp, path())
    }
}
