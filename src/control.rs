//! Settings from the command line (`dictation get` / `dictation set <key> <value>`): the same keys as config.toml,
//! checked like the tray menu checks its choices. Used by the running app (applied at once, like a tray click) and,
//! when the app isn't running, on config.toml directly.
use crate::config::Config;
use crate::{audio, models};
use serde_json::{Value, json};

/// Every setting and what it can be set to: {"settings": {...}, "choices": {...}}.
pub fn get(cfg: &Config) -> Value {
    let models: Vec<Value> = models::ALL
        .iter()
        .filter(|m| !m.ane || cfg!(target_os = "macos"))
        .map(|m| {
            let mut on = Vec::new();
            if m.ane {
                on.push("neural-engine");
            } else {
                if m.gpu && cfg!(gpu) {
                    on.push("gpu");
                }
                on.push("cpu");
            }
            json!({"id": m.id, "name": m.name, "runs_on": on, "installed": m.installed(), "download_mb": m.size_mb()})
        })
        .collect();
    let sources: Vec<Value> = audio::input_devices().into_iter().map(|(id, name)| json!({"id": id, "name": name})).collect();
    let gpus: Vec<String> = crate::asr::gpus().into_iter().map(|g| g.name).collect();
    let mut choices = json!({
        "model": models,
        "cpu": "true: run the model on the CPU; false: on the GPU (Linux/Windows) or the Neural Engine (macOS)",
        "microphone": {"values": sources, "note": "the id (or the name); \"\" = system default"},
        "output": ["paste", "clipboard"],
        "paste_keys": ["ctrl-v", "ctrl-shift-v", "shift-insert"],
        "keep_loaded": ["after-take", "one-minute", "ten-minutes", "always"],
        "sounds": "true / false",
        "overlay": "true / false (the status window)",
        "notifications": "true / false",
        "save_recordings": "true / false (keep every take in the app folder's recordings/)",
    });
    if cfg!(gpu) {
        choices["gpu"] = json!({"values": gpus, "note": "\"\" = automatic (the fastest)"});
    }
    if cfg!(all(tts, target_os = "macos")) {
        choices["speak_shortcut"] = json!("reads the selected text aloud, e.g. \"Ctrl+Alt+R\"; \"\" = off");
    }
    #[cfg(tts)]
    {
        let voices: Vec<Value> = crate::tts::VOICES
            .iter()
            .map(|v| json!({"id": v.id, "name": v.name, "runs_on": v.runs_on, "downloaded": v.installed(), "size_mb": v.size_mb()}))
            .collect();
        choices["speak_model"] = json!({"values": voices, "note": "download it from the tray menu (Read aloud model)"});
        choices["speak_keep_loaded"] = json!(["after-take", "one-minute", "ten-minutes", "always"]);
    }
    if !cfg!(target_os = "linux") {
        choices["shortcut"] = json!("e.g. \"Ctrl+Alt+Space\", \"F9\"; \"\" = none");
    }
    json!({"settings": settings(cfg), "choices": choices})
}

/// The settings exposed by the running app.
fn settings(cfg: &Config) -> Value {
    let mut v = serde_json::to_value(cfg).expect("config as json");
    let fields = v.as_object_mut().expect("config fields");
    if cfg!(target_os = "linux") {
        fields.remove("shortcut");
    }
    if !cfg!(all(tts, target_os = "macos")) {
        fields.remove("speak_shortcut");
    }
    if !cfg!(tts) {
        fields.remove("speak_model");
        fields.remove("speak_keep_loaded");
    }
    v
}

/// `cfg` with `key` set to `value`, or why not. A change of model or processor restarts the running app.
pub fn set(cfg: &Config, key: &str, value: &str) -> Result<Config, String> {
    let visible = settings(cfg);
    let old = visible.get(key).ok_or_else(|| {
        let keys = visible.as_object().expect("config fields").keys().cloned().collect::<Vec<_>>();
        format!("unknown setting \"{key}\"; settings: {}", keys.join(", "))
    })?;
    let new = match old {
        Value::Bool(_) => match value {
            "true" | "on" | "yes" | "1" => Value::Bool(true),
            "false" | "off" | "no" | "0" => Value::Bool(false),
            _ => return Err(format!("{key}: true or false, not \"{value}\"")),
        },
        _ => Value::String(value.to_string()),
    };
    // Updating a visible setting must preserve saved settings for disabled features.
    let mut v = serde_json::to_value(cfg).expect("config as json");
    v[key] = new;
    let mut c: Config = serde_json::from_value(v).map_err(|e| {
        // An enum value out of its list: serde says which ones it expected.
        format!("{key}: {}", e.to_string().replace('`', "\""))
    })?;
    match key {
        "model" => {
            let m = models::ALL
                .into_iter()
                .find(|m| m.id == value && (!m.ane || cfg!(target_os = "macos")))
                .ok_or_else(|| format!("model: one of {}", model_ids()))?;
            // Like the tray: the processor follows the model where it has only one.
            if m.ane {
                c.cpu = false;
            } else if !m.gpu || !cfg!(gpu) {
                c.cpu = true;
            }
        }
        "cpu" => {
            let m = models::by_id(&c.model);
            if c.cpu && m.ane {
                return Err(format!("{} runs on the Neural Engine only; choose another model for the CPU", m.name));
            }
            if !c.cpu && !m.ane && !(m.gpu && cfg!(gpu)) {
                return Err(format!("{} runs on the CPU only here", m.name));
            }
        }
        #[cfg(tts)]
        "speak_model" => {
            if !crate::tts::VOICES.iter().any(|v| v.id == value) {
                let ids: Vec<&str> = crate::tts::VOICES.iter().map(|v| v.id).collect();
                return Err(format!("speak_model: one of {ids:?}"));
            }
        }
        "gpu" if !value.is_empty() => {
            let gpus: Vec<String> = crate::asr::gpus().into_iter().map(|g| g.name).collect();
            if !gpus.iter().any(|g| g == value) {
                return Err(format!("gpu: \"\" (automatic) or one of {gpus:?}"));
            }
        }
        "microphone" if !value.is_empty() => {
            let devs = audio::input_devices();
            match devs.iter().find(|(id, name)| id == value || name == value) {
                Some((id, _)) => c.microphone = id.clone(),
                None => {
                    let list: Vec<String> = devs.iter().map(|(id, name)| format!("{id:?} ({name})")).collect();
                    return Err(format!("microphone: not found; sources: {}", list.join(", ")));
                }
            }
        }
        _ => {}
    }
    Ok(c)
}

fn model_ids() -> String {
    models::ALL.iter().filter(|m| !m.ane || cfg!(target_os = "macos")).map(|m| m.id).collect::<Vec<_>>().join(", ")
}

/// Whether going from `old` to `new` restarts the app (model or processor: fixed per run).
pub fn restarts(old: &Config, new: &Config) -> bool {
    new.gpu != old.gpu || new.cpu != old.cpu || models::by_id(&new.model).id != models::by_id(&old.model).id
}
