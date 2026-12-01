//! Linux (Wayland): the overlay as a layer-shell surface (wlr-layer-shell, KWin has it): the desktop's own kind of
//! surface for panels and popups. Anchored to the bottom middle, above windows, never gets keyboard focus, clicks
//! pass through. A normal window can't do that on Wayland (no positioning, no "always on top", and a new window
//! takes focus, so the paste would land in it). Own thread with its own connection; frames are drawn into shared
//! memory (wl_shm, premultiplied ARGB), one per frame callback (the compositor says when the screen wants the next frame,
//! like the display link on macOS; a 16 ms timer drifted against the 16.67 ms refresh and skipped a frame every ~0.4 s).
//! Each frame shows the moment it will be on screen, not when it was drawn: KWin's callbacks come at uneven times
//! (at 144 Hz two frames drawn 1 ms apart were shown a refresh apart), and drawing for "now" made the bars jerk. The
//! moment: the latest frame the compositor reports shown (presentation-time feedback) plus one refresh for each frame
//! still on its way. Measured (DICTATION_PILL_TRACE, experiments/pill.rs): jerks 94 -> 6 of 1082 frames at 144 Hz,
//! the same 2-6 of ~440 as before at 60 Hz (the rest are refreshes KWin skipped itself).
//! No layer shell (GNOME) or no Wayland (X11): no overlay, said once in the log.
use super::{BOTTOM, HEIGHT, Painter, View, WIDTH};
use smithay_client_toolkit::compositor::{CompositorHandler, CompositorState, FrameCallbackData, Region};
use smithay_client_toolkit::output::{OutputHandler, OutputState};
use smithay_client_toolkit::registry::{ProvidesRegistryState, RegistryState};
use smithay_client_toolkit::shell::WaylandSurface;
use smithay_client_toolkit::shell::wlr_layer::{
    Anchor, KeyboardInteractivity, Layer, LayerShell, LayerShellHandler, LayerSurface, LayerSurfaceConfigure,
};
use smithay_client_toolkit::shm::slot::SlotPool;
use smithay_client_toolkit::shm::{Shm, ShmHandler};
use smithay_client_toolkit::{delegate_dispatch2, delegate_registry, registry_handlers};
use std::os::fd::AsRawFd;
use std::sync::Mutex;
use std::time::{Duration, Instant};
use wayland_client::globals::registry_queue_init;
use smithay_client_toolkit::dispatch2::Dispatch2;
use smithay_client_toolkit::reexports::protocols::wp::presentation_time::client::{wp_presentation, wp_presentation_feedback};
use std::io::Write;
use wayland_client::protocol::{wl_output, wl_shm, wl_surface};
use wayland_client::{Connection, QueueHandle};

/// What to show, set from the app; the overlay thread picks it up. None until the thread is started.
static WANT: Mutex<Option<View>> = Mutex::new(None);

/// Show `v` (Hidden = hide). The thread starts on the first call.
pub fn show(v: View) {
    let mut want = WANT.lock().unwrap();
    if want.is_none() && v != View::Hidden {
        let started = std::thread::Builder::new().name("overlay".into()).spawn(|| {
            if let Err(e) = run() {
                eprintln!("overlay: {e}");
            }
        });
        if started.is_err() {
            return;
        }
    }
    if want.is_some() || v != View::Hidden {
        *want = Some(v);
    }
}

fn wanted() -> View {
    WANT.lock().unwrap().unwrap_or(View::Hidden)
}

struct State {
    registry: RegistryState,
    outputs: OutputState,
    compositor: CompositorState,
    layer_shell: LayerShell,
    shm: Shm,
    pool: SlotPool,
    /// While shown.
    layer: Option<LayerSurface>,
    /// The compositor sent the first configure: frames may be attached.
    configured: bool,
    /// Pixels per point of the screen it's on.
    scale: u32,
    painter: Painter,
    /// A frame was committed and its frame callback hasn't come yet: wait for it before drawing the next.
    waiting: bool,
    /// When the last frame was drawn.
    drawn: Instant,
    /// Presentation-time feedback (None: the compositor hasn't it; frames then show when they were drawn).
    presentation: Option<wp_presentation::WpPresentation>,
    /// The latest frame on screen: when (CLOCK_MONOTONIC ns) and the refresh period (ns).
    shown: Option<(u64, u64)>,
    /// Frames committed and not shown yet, nor older than the latest shown one (their draw times, ns), oldest first.
    on_way: std::collections::VecDeque<u64>,
    /// DICTATION_PILL_TRACE=<file>: timing trace (each frame's draw and target time, frame callbacks, when it reached
    /// the screen); experiments/pill.rs.
    trace: Option<std::fs::File>,
}

/// CLOCK_MONOTONIC in ns (the presentation clock here; Instant uses it too).
fn mono_ns() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

impl State {
    fn log(&mut self, line: std::fmt::Arguments) {
        if let Some(f) = &mut self.trace {
            let _ = writeln!(f, "{line}");
        }
    }
}

struct Presentation;
impl Dispatch2<wp_presentation::WpPresentation, State> for Presentation {
    fn event(&self, _: &mut State, _: &wp_presentation::WpPresentation, _: wp_presentation::Event, _: &Connection, _: &QueueHandle<State>) {}
}
/// Feedback for the frame drawn at this time (ns).
struct Shown(u64);
impl Dispatch2<wp_presentation_feedback::WpPresentationFeedback, State> for Shown {
    fn event(&self, s: &mut State, _: &wp_presentation_feedback::WpPresentationFeedback, e: wp_presentation_feedback::Event, _: &Connection, _: &QueueHandle<State>) {
        match e {
            wp_presentation_feedback::Event::Presented { tv_sec_hi, tv_sec_lo, tv_nsec, refresh, flags, .. } => {
                let t = (((tv_sec_hi as u64) << 32) | tv_sec_lo as u64) * 1_000_000_000 + tv_nsec as u64;
                if refresh > 0 {
                    s.shown = Some((t, refresh as u64));
                }
                s.on_way.retain(|&d| d > self.0); // this one and any older (shown in order)
                let flags = flags.into_result().map(|f| f.bits()).unwrap_or(0);
                s.log(format_args!("P {} {t} {refresh} {flags}", self.0));
            }
            // Still counts in `on_way` until a later frame is shown: here a discarded frame meant a refresh that showed
            // nothing new from us (measured), so it took a slot all the same.
            wp_presentation_feedback::Event::Discarded => s.log(format_args!("X {}", self.0)),
            _ => {}
        }
    }
}

/// No frame callback for this long (the compositor holds them back while the surface isn't shown): draw anyway.
const CALLBACK_WAIT: Duration = Duration::from_millis(250);

fn run() -> Result<(), String> {
    let conn = Connection::connect_to_env().map_err(|e| format!("no Wayland ({e}); no recording window"))?;
    let (globals, mut queue) = registry_queue_init::<State>(&conn).map_err(|e| e.to_string())?;
    let qh = queue.handle();
    let compositor = CompositorState::bind(&globals, &qh).map_err(|e| e.to_string())?;
    let layer_shell =
        LayerShell::bind(&globals, &qh).map_err(|_| "the desktop has no layer shell (GNOME?); no recording window".to_string())?;
    let shm = Shm::bind(&globals, &qh).map_err(|e| e.to_string())?;
    let pool = SlotPool::new((WIDTH * HEIGHT * 4.0 * 4.0) as usize, &shm).map_err(|e| e.to_string())?;
    let mut s = State {
        registry: RegistryState::new(&globals),
        outputs: OutputState::new(&globals, &qh),
        compositor,
        layer_shell,
        shm,
        pool,
        layer: None,
        configured: false,
        scale: 1,
        painter: Painter::default(),
        waiting: false,
        drawn: Instant::now(),
        presentation: globals.bind::<wp_presentation::WpPresentation, _, _>(&qh, 1..=1, Presentation).ok(),
        shown: None,
        on_way: Default::default(),
        trace: None,
    };
    if let Some(path) = std::env::var_os("DICTATION_PILL_TRACE") {
        s.trace = Some(std::fs::File::create(path).map_err(|e| e.to_string())?);
    }
    queue.roundtrip(&mut s).map_err(|e| e.to_string())?; // the screens' names (DICTATION_PILL_OUTPUT)
    loop {
        // What the painter shows, not what was asked: it may turn a done mark into Hidden (paint.rs, `set`). Going
        // by the request left the window open with nothing drawn and this loop spinning (frozen pill, 2026-12-01).
        if s.painter.set(wanted()) {
            if !s.painter.visible() {
                s.layer = None; // destroys the surface
                s.configured = false;
            } else if s.layer.is_none() {
                s.open(&qh);
            }
        }
        if s.painter.expire() {
            s.layer = None; // the done mark's time is up
            s.configured = false;
        }
        if s.configured && s.painter.visible() && (!s.waiting || s.drawn.elapsed() >= CALLBACK_WAIT) {
            s.draw(&qh);
        }
        // Wait for Wayland events (the frame callback among them), at most a short while to notice a new view.
        queue.flush().map_err(|e| e.to_string())?;
        if let Some(guard) = queue.prepare_read() {
            let wait = Duration::from_millis(if s.layer.is_some() && s.configured && !s.waiting { 0 } else { 20 });
            let mut fd = libc::pollfd { fd: guard.connection_fd().as_raw_fd(), events: libc::POLLIN, revents: 0 };
            let n = unsafe { libc::poll(&mut fd, 1, wait.as_millis().min(1000) as i32) };
            if n > 0 {
                guard.read().map_err(|e| e.to_string())?;
            }
        }
        queue.dispatch_pending(&mut s).map_err(|e| e.to_string())?;
    }
}

impl State {
    /// When a frame drawn at `t` (ns) will be on screen: one refresh after each frame before it (the compositor shows
    /// at most one per refresh, in order). `t` itself while that isn't known (no feedback yet, or none for a while).
    fn target(&self, t: u64) -> u64 {
        match self.shown {
            Some((shown, refresh)) if t.saturating_sub(shown) < CALLBACK_WAIT.as_nanos() as u64 => {
                shown + (self.on_way.len() as u64 + 1) * refresh
            }
            _ => t,
        }
    }

    fn open(&mut self, qh: &QueueHandle<State>) {
        let surface = self.compositor.create_surface(qh);
        // DICTATION_PILL_OUTPUT=<name> (e.g. HDMI-A-1): that screen, for timing traces; otherwise the compositor picks.
        let output = std::env::var("DICTATION_PILL_OUTPUT").ok().and_then(|want| {
            self.outputs.outputs().find(|o| self.outputs.info(o).and_then(|i| i.name).as_deref() == Some(&want))
        });
        let layer = self.layer_shell.create_layer_surface(qh, surface, Layer::Overlay, Some("dictation"), output.as_ref());
        layer.set_anchor(Anchor::BOTTOM);
        layer.set_margin(0, 0, BOTTOM as i32, 0);
        layer.set_size(WIDTH as u32, HEIGHT as u32);
        layer.set_keyboard_interactivity(KeyboardInteractivity::None);
        if let Ok(r) = Region::new(&self.compositor) {
            layer.set_input_region(Some(r.wl_region())); // empty: clicks go to what's below
        }
        let _ = layer.set_buffer_scale(self.scale);
        layer.commit(); // no buffer yet: asks for the first configure
        self.shown = None;
        self.on_way.clear();
        self.layer = Some(layer);
        self.configured = false;
    }

    fn draw(&mut self, qh: &QueueHandle<State>) {
        self.drawn = Instant::now();
        let t = mono_ns();
        let target = self.target(t);
        let Some(layer) = &self.layer else { return };
        let at = self.drawn + Duration::from_nanos(target.saturating_sub(t));
        let Some(px) = self.painter.frame_at(self.scale as f32, at) else { return };
        let (w, h) = (px.width() as i32, px.height() as i32);
        let Ok((buffer, canvas)) = self.pool.create_buffer(w, h, w * 4, wl_shm::Format::Argb8888) else { return };
        // RGBA (tiny-skia) -> ARGB8888 little-endian = B, G, R, A in memory; both premultiplied.
        for (d, s) in canvas.chunks_exact_mut(4).zip(px.data().chunks_exact(4)) {
            d.copy_from_slice(&[s[2], s[1], s[0], s[3]]);
        }
        let surface = layer.wl_surface();
        let _ = layer.set_buffer_scale(self.scale);
        surface.damage_buffer(0, 0, w, h);
        if buffer.attach_to(surface).is_ok() {
            surface.frame(qh, FrameCallbackData(surface.clone()));
            if let Some(p) = &self.presentation {
                p.feedback(surface, qh, Shown(t));
                self.on_way.push_back(t);
            }
            if let Some(f) = &mut self.trace {
                let _ = writeln!(f, "D {t} {target}");
            }
            self.waiting = true;
            layer.commit();
        }
    }
}

impl CompositorHandler for State {
    fn scale_factor_changed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, factor: i32) {
        self.scale = factor.max(1) as u32;
        self.waiting = false; // redraw at the new scale
    }
    fn transform_changed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: wl_output::Transform) {}
    fn frame(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: u32) {
        self.waiting = false; // the screen wants the next frame
        let t = mono_ns();
        self.log(format_args!("C {t}"));
    }
    fn surface_enter(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: &wl_output::WlOutput) {}
    fn surface_leave(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: &wl_output::WlOutput) {}
}

impl OutputHandler for State {
    fn output_state(&mut self) -> &mut OutputState {
        &mut self.outputs
    }
    fn new_output(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {}
    fn update_output(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {}
    fn output_destroyed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {}
}

impl LayerShellHandler for State {
    fn closed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &LayerSurface) {
        // The compositor removed it (e.g. its screen went away): open a new one on the next show.
        self.layer = None;
        self.configured = false;
        self.painter.set(View::Hidden);
    }
    fn configure(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &LayerSurface, _: LayerSurfaceConfigure, _: u32) {
        self.configured = true;
        self.waiting = false; // draw now
    }
}

impl ShmHandler for State {
    fn shm_state(&mut self) -> &mut Shm {
        &mut self.shm
    }
}

impl ProvidesRegistryState for State {
    fn registry(&mut self) -> &mut RegistryState {
        &mut self.registry
    }
    registry_handlers![OutputState];
}

delegate_registry!(State);
delegate_dispatch2!(State);
