//! Shows the recording pill with a fake mic level for N seconds (no mic, no model): for timing traces.
use dictation::overlay::{self, View};
use std::time::{Duration, Instant};
fn main() {
    let secs: f32 = std::env::args().nth(1).and_then(|a| a.parse().ok()).unwrap_or(6.0);
    overlay::show(View::Recording);
    let t0 = Instant::now();
    while t0.elapsed().as_secs_f32() < secs {
        let t = t0.elapsed().as_secs_f32();
        overlay::level(0.02 + 0.3 * (0.5 + 0.5 * (t * 7.0).sin()) * (0.5 + 0.5 * (t * 1.3).sin()));
        std::thread::sleep(Duration::from_millis(10)); // like 512-sample mic blocks
    }
    overlay::show(View::Hidden);
    std::thread::sleep(Duration::from_millis(200));
}
