//! LIVE TEST: speak into the microphone and watch the text appear while you
//! talk (feature `streaming`, Nemotron streaming backend).
//!
//! Usage:
//!   cargo run --release --example mic_stream --features "streaming resample" -- \
//!       [nemotron_dir] [language]
//!
//! `nemotron_dir` defaults to `models/nemotron35-stream`; `language` is a code
//! such as `fr`, `en` or `fr-FR`, or `auto` (default). Press Enter to stop:
//! the last words are decoded and the full text is printed.

use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

use dictata_engine::engines::NemotronEngine;
use dictata_engine::resample::to_engine_audio;
use dictata_engine::streaming::StreamingEngine;
use dictata_engine::{DevicePreference, EngineConfig, SAMPLE_RATE};

fn main() {
    let mut args = std::env::args().skip(1);
    let dir = args.next().unwrap_or_else(|| "models/nemotron35-stream".to_string());
    let language = args.next().filter(|l| l != "auto");

    let config = EngineConfig {
        model_path: dir.into(),
        device: DevicePreference::Cpu,
        default_language: language,
        crash_marker: None,
    };
    let t0 = Instant::now();
    let mut engine = NemotronEngine::load(&config).expect("loading Nemotron streaming model");
    println!("model loaded in {:.1} s", t0.elapsed().as_secs_f32());

    let host = cpal::default_host();
    let device = host.default_input_device().expect("no default microphone");
    let cfg = device.default_input_config().expect("microphone configuration unavailable");
    let (rate, channels) = (cfg.sample_rate(), cfg.channels());
    let format = cfg.sample_format();

    // Raw interleaved samples at the device rate, drained by the main loop.
    let buffer: Arc<Mutex<Vec<f32>>> = Arc::new(Mutex::new(Vec::new()));
    let cb = buffer.clone();
    let push = move |data: &[f32]| cb.lock().unwrap_or_else(|p| p.into_inner()).extend_from_slice(data);
    let err_fn = |e| eprintln!("audio stream error: {e}");
    let stream_cfg: cpal::StreamConfig = cfg.into();
    let stream = match format {
        cpal::SampleFormat::F32 => {
            device.build_input_stream(stream_cfg, move |d: &[f32], _| push(d), err_fn, None)
        }
        cpal::SampleFormat::I16 => device.build_input_stream(
            stream_cfg,
            move |d: &[i16], _| push(&d.iter().map(|&s| s as f32 / 32768.0).collect::<Vec<_>>()),
            err_fn,
            None,
        ),
        other => panic!("unsupported audio format: {other:?}"),
    }
    .expect("opening the microphone stream");

    let stop = Arc::new(AtomicBool::new(false));
    let stop_reader = stop.clone();
    std::thread::spawn(move || {
        let _ = std::io::stdin().lock().read_line(&mut String::new());
        stop_reader.store(true, Ordering::Relaxed);
    });

    stream.play().expect("starting the microphone stream");
    println!(">>> Speak now ({rate} Hz, {channels} ch). Press Enter to stop.\n");

    let mut text = String::new();
    let mut audio_secs = 0.0f32;
    let mut compute = Duration::ZERO;
    loop {
        if stop.load(Ordering::Relaxed) {
            drop(stream);
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
        let raw = std::mem::take(&mut *buffer.lock().unwrap_or_else(|p| p.into_inner()));
        let block = to_engine_audio(&raw, rate, channels);
        audio_secs += block.len() as f32 / SAMPLE_RATE as f32;
        let t = Instant::now();
        let piece = engine.push(&block).expect("streaming transcription");
        compute += t.elapsed();
        print!("{piece}");
        let _ = std::io::stdout().flush();
        text.push_str(&piece);
    }
    let raw = std::mem::take(&mut *buffer.lock().unwrap_or_else(|p| p.into_inner()));
    let mut tail = engine.push(&to_engine_audio(&raw, rate, channels)).expect("streaming");
    tail.push_str(&engine.finish().expect("finishing the stream"));
    println!("{tail}");
    text.push_str(&tail);

    println!("\n--- full text ---\n{}", text.trim());
    if audio_secs > 0.0 {
        println!(
            "\n{audio_secs:.1} s of audio, compute {:.2} s (real-time factor {:.2})",
            compute.as_secs_f32(),
            compute.as_secs_f32() / audio_secs
        );
    }
}
