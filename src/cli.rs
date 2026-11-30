//! "Terminal command" (tray checkbox): `dictation` on the PATH, so a terminal (or an AI agent with a shell) finds
//! `dictation transcribe <file>`, `dictation --help` etc. Opt-in like "Open at login"; unticking removes what ticking
//! added. The box shows the real state, read from the system each time the menu opens (not a config.toml setting).
//! Linux: symlink `~/.local/bin/dictation` (XDG_BIN_HOME) -> this binary. No admin; that folder is on PATH on most
//! distros, else the app says so. At start a link of ours whose target is gone (the app moved) is pointed here.
//! macOS: symlink `/usr/local/bin/dictation` (on PATH by default). The folder is root's: macOS asks for an admin
//! password (osascript), unless it is writable already.
//! Windows: this binary's folder added to the user's Path (HKCU\Environment, no admin); terminals opened afterwards
//! see it.
//! A `dictation` there that isn't ours (a file, or a link to some other program) is left alone. Not offered when the
//! binary already sits in a PATH folder as `dictation` (Linux/macOS).

/// Whether `dictation` on the PATH runs this binary; None where it can't be offered.
pub fn enabled() -> Option<bool> {
    imp::enabled()
}

/// Add or remove the command. Ok(note): done, `note` (if any) is what the user still has to know or do.
pub fn set(on: bool) -> Result<Option<String>, String> {
    imp::set(on)
}

/// At start: a link of ours left pointing at a moved binary is pointed here again (Linux; nothing elsewhere).
pub fn refresh() {
    #[cfg(target_os = "linux")]
    imp::refresh();
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod link {
    use std::path::{Path, PathBuf};

    /// This binary, symlinks resolved (what a link should point at).
    pub fn exe() -> Result<PathBuf, String> {
        let e = std::env::current_exe().map_err(|e| e.to_string())?;
        Ok(e.canonicalize().unwrap_or(e))
    }

    /// Where the symlink at `path` points, if it is a link to a program named `dictation` (ours: this app or
    /// another copy of it). None: nothing there, or something else.
    pub fn target(path: &Path) -> Option<PathBuf> {
        let t = std::fs::read_link(path).ok()?;
        let t = if t.is_relative() { path.parent()?.join(t) } else { t };
        (t.file_name()? == "dictation").then_some(t)
    }

    pub fn points_here(path: &Path, exe: &Path) -> bool {
        target(path).is_some_and(|t| t.canonicalize().unwrap_or(t) == exe)
    }

    /// Nothing at `path`, or a link of ours (may be replaced).
    pub fn free(path: &Path) -> bool {
        std::fs::symlink_metadata(path).is_err() || target(path).is_some()
    }

    /// Make `path` a link to `exe` (`path` checked free), creating its folder.
    pub fn make(path: &Path, exe: &Path) -> std::io::Result<()> {
        std::fs::create_dir_all(path.parent().unwrap())?;
        if std::fs::symlink_metadata(path).is_ok() {
            std::fs::remove_file(path)?;
        }
        std::os::unix::fs::symlink(exe, path)
    }

    pub fn on_path(dir: &Path) -> bool {
        std::env::var_os("PATH").is_some_and(|v| std::env::split_paths(&v).any(|d| d == dir))
    }

    /// The binary itself sits in a PATH folder under its own name (e.g. put in ~/.local/bin, or installed by a
    /// package): it is a command already, no link to offer.
    pub fn is_command(exe: &Path) -> bool {
        exe.file_name().is_some_and(|n| n == "dictation") && exe.parent().is_some_and(on_path)
    }

    pub fn taken(path: &Path) -> String {
        format!("{} exists and isn't Dictation's, so it was left alone.", path.display())
    }
}

#[cfg(target_os = "linux")]
mod imp {
    use super::link;
    use std::path::PathBuf;

    fn path() -> Option<PathBuf> {
        Some(directories::BaseDirs::new()?.executable_dir()?.join("dictation"))
    }

    pub fn enabled() -> Option<bool> {
        let exe = link::exe().ok().filter(|e| !link::is_command(e))?;
        Some(link::points_here(&path()?, &exe))
    }

    pub fn set(on: bool) -> Result<Option<String>, String> {
        let p = path().ok_or("no home folder")?;
        if !on {
            if link::target(&p).is_some() {
                std::fs::remove_file(&p).map_err(|e| format!("{}: {e}", p.display()))?;
            }
            return Ok(None);
        }
        if !link::free(&p) {
            return Err(link::taken(&p));
        }
        link::make(&p, &link::exe()?).map_err(|e| format!("{}: {e}", p.display()))?;
        let dir = p.parent().unwrap();
        Ok((!link::on_path(dir)).then(|| {
            format!("{} isn't on PATH here: add it in your shell's settings, then `dictation` works in a terminal.", dir.display())
        }))
    }

    pub fn refresh() {
        let (Some(p), Ok(exe)) = (path(), link::exe()) else { return };
        if link::target(&p).is_some_and(|t| !t.exists()) && link::make(&p, &exe).is_ok() {
            println!("terminal command: {} now points at {}", p.display(), exe.display());
        }
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use super::link;
    use std::path::Path;

    const LINK: &str = "/usr/local/bin/dictation";

    pub fn enabled() -> Option<bool> {
        let exe = link::exe().ok().filter(|e| !link::is_command(e))?;
        Some(link::points_here(Path::new(LINK), &exe))
    }

    pub fn set(on: bool) -> Result<Option<String>, String> {
        let p = Path::new(LINK);
        let exe = link::exe()?;
        if on && !link::free(p) {
            return Err(link::taken(p));
        }
        if !on && link::target(p).is_none() {
            return Ok(None);
        }
        // Without a password if the folder lets us (e.g. made writable by an Intel Homebrew).
        match if on { link::make(p, &exe) } else { std::fs::remove_file(p) } {
            Ok(()) => return Ok(None),
            Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {}
            Err(e) => return Err(format!("{LINK}: {e}")),
        }
        let q = |s: &str| format!("'{}'", s.replace('\'', r"'\''")); // shell single quotes
        let (sh, why) = if on {
            (format!("mkdir -p /usr/local/bin && rm -f {l} && ln -s {e} {l}", e = q(&exe.to_string_lossy()), l = q(LINK)), "add")
        } else {
            (format!("rm -f {}", q(LINK)), "remove")
        };
        let applescript = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"");
        let script = format!(
            "do shell script \"{}\" with prompt \"Dictation wants to {why} the terminal command “dictation” ({LINK}).\" with administrator privileges",
            applescript(&sh)
        );
        let out = std::process::Command::new("/usr/bin/osascript").arg("-e").arg(script).output().map_err(|e| e.to_string())?;
        if out.status.success() {
            return Ok(None);
        }
        let err = String::from_utf8_lossy(&out.stderr);
        if err.contains("-128") {
            return Ok(None); // the user cancelled the password dialog: nothing changed, the box shows that
        }
        Err(err.trim().to_string())
    }
}

#[cfg(windows)]
mod imp {
    use std::os::windows::process::CommandExt;
    use std::process::Command;

    const NO_WINDOW: u32 = 0x0800_0000; // CREATE_NO_WINDOW: no console flashing up from the tray app

    /// This binary's folder, as it would stand in Path (no trailing backslash).
    fn dir() -> Option<String> {
        let exe = std::env::current_exe().ok()?;
        Some(exe.parent()?.to_string_lossy().trim_end_matches('\\').to_string())
    }

    /// The user's Path as stored (unexpanded), "" if there is none.
    fn user_path() -> Option<String> {
        let out = Command::new("reg").args(["query", r"HKCU\Environment", "/v", "Path"]).creation_flags(NO_WINDOW).output().ok()?;
        let text = String::from_utf8_lossy(&out.stdout);
        // "    Path    REG_EXPAND_SZ    C:\a;C:\b"
        Some(
            text.lines()
                .find_map(|l| {
                    let mut w = l.split_whitespace();
                    (w.next()?.eq_ignore_ascii_case("path") && w.next()?.starts_with("REG_"))
                        .then(|| l.splitn(2, "REG_").nth(1).and_then(|r| r.split_once(char::is_whitespace)).map(|r| r.1.trim().to_string()))
                        .flatten()
                })
                .unwrap_or_default(),
        )
    }

    pub fn enabled() -> Option<bool> {
        let d = dir()?;
        Some(user_path()?.split(';').any(|e| e.trim_end_matches('\\').eq_ignore_ascii_case(&d)))
    }

    pub fn set(on: bool) -> Result<Option<String>, String> {
        let d = dir().ok_or("no program folder")?;
        // Registry kept as REG_EXPAND_SZ with %VARS% unexpanded ([Environment]::SetEnvironmentVariable would expand
        // them); setting and clearing a dummy variable makes Windows tell running programs (Explorer) about it.
        let script = r"
$d = $env:DICTATION_DIR
$k = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey('Environment')
$p = $k.GetValue('Path', '', [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
$l = @($p -split ';' | Where-Object { $_ -ne '' -and $_.TrimEnd('\') -ine $d })
if ($env:DICTATION_ON -eq '1') { $l += $d }
$k.SetValue('Path', ($l -join ';'), [Microsoft.Win32.RegistryValueKind]::ExpandString)
$k.Close()
[Environment]::SetEnvironmentVariable('DICTATION_PATH_CHANGED', '1', 'User')
[Environment]::SetEnvironmentVariable('DICTATION_PATH_CHANGED', $null, 'User')
";
        let out = Command::new("powershell")
            .args(["-NoProfile", "-NonInteractive", "-Command", script])
            .env("DICTATION_DIR", &d)
            .env("DICTATION_ON", if on { "1" } else { "0" })
            .creation_flags(NO_WINDOW)
            .output()
            .map_err(|e| format!("powershell: {e}"))?;
        if !out.status.success() {
            return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
        }
        Ok(on.then(|| "Terminals opened from now on know the `dictation` command.".to_string()))
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
mod imp {
    pub fn enabled() -> Option<bool> {
        None
    }

    pub fn set(_: bool) -> Result<Option<String>, String> {
        Err("not available on this system".into())
    }
}
