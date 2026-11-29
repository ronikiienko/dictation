//! The app's own audio input for a take, for comparing with the Python (transformers) path used for fine-tuning:
//! writes <out>/<name>.pcm (16 kHz mono f32, media::read as the app reads files) and <name>.mel (f32, frame-major
//! [frames][n_mels], the app's log-mel with the model's frontend settings). One line per file on stdout.
//! usage: cargo run --release --example meldump -- <out dir> <audio>...   (settings from the app's current model file)
use dictation::*;
use std::io::Write;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let out = std::path::PathBuf::from(args.next().ok_or("usage: meldump <out dir> <audio>...")?);
    std::fs::create_dir_all(&out)?;
    let g = asr::Weights::open(&models::current().weights())?; // frontend settings: the same in every Ultra file
    let hop = g.int("stt.frontend.hop_length") as usize;
    let mel = asr::mel::Mel::new(
        g.int("stt.frontend.sample_rate") as usize,
        g.int("stt.frontend.n_fft") as usize,
        g.int("stt.frontend.win_length") as usize,
        hop,
        g.int("stt.frontend.num_mels") as usize,
        g.float("stt.frontend.f_min"),
        g.float("stt.frontend.f_max"),
        g.float("stt.frontend.pre_emphasis") as f32 as f64,
    );
    eprintln!("sr {} n_fft {} win {} hop {hop} mels {} fmin {} fmax {} preemph {}", g.int("stt.frontend.sample_rate"),
        g.int("stt.frontend.n_fft"), g.int("stt.frontend.win_length"), mel.n_mels, g.float("stt.frontend.f_min"),
        g.float("stt.frontend.f_max"), g.float("stt.frontend.pre_emphasis"));
    for a in args {
        let p = std::path::Path::new(&a);
        let pcm = media::read(p)?;
        let m = mel.compute(&pcm);
        let stem = p.file_stem().unwrap().to_string_lossy();
        let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        std::fs::File::create(out.join(format!("{stem}.pcm")))?.write_all(&bytes(&pcm))?;
        std::fs::File::create(out.join(format!("{stem}.mel")))?.write_all(&bytes(&m))?;
        println!("{stem} samples {} frames {}", pcm.len(), m.len() / mel.n_mels);
    }
    Ok(())
}
