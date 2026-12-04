//! Manual smoke test of speaker diarization (feature `diarize`).
//!
//! Usage:
//!   cargo run --example diarize_smoke --features diarize -- <diar.onnx> <audio.wav>
//!
//! `<diar.onnx>` is the Nemotron-3 Diarization ONNX file made for parakeet-rs
//! (`nemotron3_diar_v3.onnx`, in the `nemotron-3-diarization/` folder of the
//! altunenes/parakeet-rs HF repo; Sortformer v2 exports are no longer accepted). `audio.wav` must be
//! 16-bit mono PCM at 16 kHz. Prints the detected speaker turns; set `EXPECT_SPEAKERS` to assert on the distinct-speaker count.

use dictata_engine::diarize::{DiarizeConfig, Diarizer};

fn main() {
    let mut args = std::env::args().skip(1);
    let model = args.next().expect("usage: <diar.onnx> <audio.wav>");
    let wav = args.next().expect("usage: <diar.onnx> <audio.wav>");

    let audio = read_wav_mono_16k_f32(&wav);
    println!(
        "audio: {} samples ({:.2} s @ 16 kHz)",
        audio.len(),
        audio.len() as f32 / 16_000.0
    );

    let t0 = std::time::Instant::now();
    let mut diarizer = Diarizer::load(&model, DiarizeConfig::default()).expect("loading diarization model");
    println!("model loaded in {:.2} s", t0.elapsed().as_secs_f32());

    let t1 = std::time::Instant::now();
    let segments = diarizer.diarize(&audio).expect("diarization");
    println!("diarized in {:.2} s", t1.elapsed().as_secs_f32());

    let sr = 16_000.0;
    println!("segments ({}):", segments.len());
    for s in &segments {
        println!(
            "  [{:6.2}s -> {:6.2}s] speaker {}",
            s.start as f32 / sr,
            s.end as f32 / sr,
            s.speaker
        );
    }

    let mut speakers: Vec<usize> = segments.iter().map(|s| s.speaker).collect();
    speakers.sort_unstable();
    speakers.dedup();
    println!("distinct speakers: {} -> {:?}", speakers.len(), speakers);

    if let Ok(expect) = std::env::var("EXPECT_SPEAKERS")
        && let Ok(n) = expect.trim().parse::<usize>()
    {
        if speakers.len() == n {
            println!("assertion OK: {n} distinct speaker(s)");
        } else {
            eprintln!("assertion FAILED: expected {n} speakers, got {}", speakers.len());
            std::process::exit(1);
        }
    }
}

/// Reads a 16-bit mono 16 kHz PCM WAV file into a `Vec<f32>` without external dependencies.
fn read_wav_mono_16k_f32(path: &str) -> Vec<f32> {
    let bytes = std::fs::read(path).expect("reading WAV file");
    assert!(bytes.len() > 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE");

    let mut channels = 1u16;
    let mut sample_rate = 16_000u32;
    let mut bits = 16u16;
    let mut pos = 12;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]])
            as usize;
        let body = pos + 8;
        match id {
            b"fmt " => {
                channels = u16::from_le_bytes([bytes[body + 2], bytes[body + 3]]);
                sample_rate = u32::from_le_bytes([
                    bytes[body + 4],
                    bytes[body + 5],
                    bytes[body + 6],
                    bytes[body + 7],
                ]);
                bits = u16::from_le_bytes([bytes[body + 14], bytes[body + 15]]);
            }
            b"data" => {
                assert_eq!(bits, 16, "this smoke test only supports 16-bit PCM");
                let end = (body + size).min(bytes.len());
                let samples: Vec<f32> = bytes[body..end]
                    .chunks_exact(2)
                    .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
                    .collect();
                let mono = if channels > 1 {
                    samples
                        .chunks(channels as usize)
                        .map(|f| f.iter().sum::<f32>() / channels as f32)
                        .collect()
                } else {
                    samples
                };
                assert_eq!(
                    sample_rate, 16_000,
                    "this smoke test expects 16 kHz (got {sample_rate})"
                );
                return mono;
            }
            _ => {}
        }
        pos = body + size + (size & 1);
    }
    panic!("chunk `data` not found in {path}");
}
