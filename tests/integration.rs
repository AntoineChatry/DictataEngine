//! Integration tests on real audio with small, real models.
//!
//! Models are not shipped with the crate. Each test looks for its files under
//! `models/` at the crate root (override the folder with `DICTATA_TEST_MODELS`)
//! and **skips** (passes with a note on stderr) when one is missing. Set
//! `DICTATA_REQUIRE_MODELS=1` to make a missing file a failure instead (CI).
//!
//! Expected layout:
//!
//! ```text
//! models/jfk.wav                      16-bit mono 16 kHz (whisper.cpp samples/jfk.wav)
//! models/ggml-tiny.bin                whisper tiny (multilingual)
//! models/silero-v5/silero_vad.onnx    Silero VAD v5
//! models/silero-v6/silero_vad.onnx    Silero VAD v6
//! models/parakeet-tdt-v3-int8/        Parakeet TDT v3 (encoder/decoder_joint + vocab.txt)
//! models/nemotron35-stream/           Nemotron 3.5 streaming (altunenes/parakeet-rs export)
//! models/ggml-silero-v5.1.2.bin       Silero VAD for whisper.cpp (ggml-org/whisper-vad)
//! models/zipformer-gigaspeech-int8/   int8 encoder/decoder/joiner + tokens.txt of
//!                                     k2-fsa/sherpa-onnx-zipformer-gigaspeech-2023-12-12
//! ```
//!
//! Run with the features of the backends to cover, e.g.
//! `cargo test --test integration --features "whisper,parakeet,vad"`.

#![allow(dead_code)]

use std::path::PathBuf;

/// JFK clip duration (176 000 samples at 16 kHz).
const JFK_SECS: f32 = 11.0;

/// The phrase every backend must recover from the JFK clip.
const JFK_PHRASE: &str = "ask not what your country can do for you";

fn models_dir() -> PathBuf {
    std::env::var_os("DICTATA_TEST_MODELS")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models"))
}

/// Path to `rel` under the models folder, or `None` (test skipped) when absent.
/// Panics instead when `DICTATA_REQUIRE_MODELS=1`.
fn model(rel: &str) -> Option<PathBuf> {
    let path = models_dir().join(rel);
    if path.exists() {
        return Some(path);
    }
    if std::env::var("DICTATA_REQUIRE_MODELS").is_ok_and(|v| v == "1") {
        panic!("required test model missing: {}", path.display());
    }
    eprintln!("skipped: {} not found", path.display());
    None
}

/// Lowercase, letters/digits only, single spaces: compares text across
/// backends regardless of casing and punctuation.
fn normalize(text: &str) -> String {
    let cleaned: String = text
        .chars()
        .map(|c| if c.is_alphanumeric() { c.to_ascii_lowercase() } else { ' ' })
        .collect();
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn assert_jfk_text(text: &str) {
    let norm = normalize(text);
    assert!(norm.contains(JFK_PHRASE), "JFK phrase missing from {text:?}");
}

/// Segments must be ordered, well-formed and inside the clip.
fn assert_segments_in_clip(segments: &[dictata_engine::Segment], clip_secs: f32) {
    assert!(!segments.is_empty(), "no segments");
    let mut prev_end = 0.0f32;
    for s in segments {
        assert!(s.start <= s.end, "start after end: {s:?}");
        assert!(s.end <= clip_secs + 0.01, "segment past clip end ({clip_secs} s): {s:?}");
        assert!(s.start + 0.01 >= prev_end, "segments overlap or go backwards: {s:?}");
        prev_end = s.end;
    }
}

/// Reads a 16-bit mono 16 kHz PCM WAV file into `f32` samples.
fn read_wav(path: &std::path::Path) -> Vec<f32> {
    let bytes = std::fs::read(path).expect("reading WAV file");
    assert!(bytes.len() > 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE");
    let (mut channels, mut rate, mut bits) = (0u16, 0u32, 0u16);
    let mut pos = 12;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body = pos + 8;
        match id {
            b"fmt " => {
                channels = u16::from_le_bytes([bytes[body + 2], bytes[body + 3]]);
                rate = u32::from_le_bytes(bytes[body + 4..body + 8].try_into().unwrap());
                bits = u16::from_le_bytes([bytes[body + 14], bytes[body + 15]]);
            }
            b"data" => {
                assert_eq!((channels, rate, bits), (1, 16_000, 16), "expects mono 16 kHz 16-bit");
                let end = (body + size).min(bytes.len());
                return bytes[body..end]
                    .chunks_exact(2)
                    .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
                    .collect();
            }
            _ => {}
        }
        pos = body + size + (size & 1);
    }
    panic!("chunk `data` not found in {}", path.display());
}

#[cfg(any(feature = "whisper", feature = "parakeet", feature = "zipformer"))]
fn load(kind: dictata_engine::EngineKind, path: PathBuf) -> Box<dyn dictata_engine::AsrEngine> {
    let config = dictata_engine::EngineConfig {
        model_path: path,
        device: dictata_engine::DevicePreference::Cpu,
        default_language: None,
        crash_marker: None,
    };
    dictata_engine::load_engine(kind, &config).expect("loading engine")
}

#[cfg(any(feature = "whisper", feature = "parakeet", feature = "zipformer"))]
fn transcribe(
    engine: &mut dyn dictata_engine::AsrEngine,
    audio: &[f32],
) -> dictata_engine::TranscriptionResult {
    let opts = dictata_engine::TranscribeOptions {
        language: Some("en".into()),
        ..Default::default()
    };
    engine
        .transcribe(audio, &opts, &dictata_engine::TranscribeControl::none())
        .expect("transcription")
}

#[cfg(feature = "whisper")]
#[test]
fn whisper_tiny_transcribes_jfk() {
    let (Some(wav), Some(bin)) = (model("jfk.wav"), model("ggml-tiny.bin")) else { return };
    let audio = read_wav(&wav);
    let mut engine = load(dictata_engine::EngineKind::Whisper, bin);
    let out = transcribe(engine.as_mut(), &audio);
    assert_jfk_text(&out.text);
    // Regression: on clips <= 28 s whisper.cpp reported the 30 s window end.
    assert_segments_in_clip(&out.segments, JFK_SECS);
}

#[cfg(feature = "parakeet")]
#[test]
fn parakeet_transcribes_jfk() {
    let (Some(wav), Some(dir)) = (model("jfk.wav"), model("parakeet-tdt-v3-int8")) else {
        return;
    };
    let audio = read_wav(&wav);
    let mut engine = load(dictata_engine::EngineKind::Parakeet, dir);
    let out = transcribe(engine.as_mut(), &audio);
    assert_jfk_text(&out.text);
    assert_segments_in_clip(&out.segments, JFK_SECS);
}

/// Occurrences of the JFK phrase in `text` (normalized).
fn jfk_count(text: &str) -> usize {
    normalize(text).matches(JFK_PHRASE).count()
}

#[cfg(feature = "zipformer")]
#[test]
fn zipformer_transcribes_clips_past_its_encoder_limit() {
    let (Some(wav), Some(dir)) = (model("jfk.wav"), model("zipformer-gigaspeech-int8")) else {
        return;
    };
    let jfk = read_wav(&wav);
    let mut engine = load(dictata_engine::EngineKind::Zipformer, dir);
    // Regression: the encoder failed (Reshape node) past ~40 s, losing the whole
    // transcript. 4 x JFK = 44 s, 12 x JFK = 132 s.
    for reps in [1, 4, 12] {
        let audio = jfk.repeat(reps);
        let out = transcribe(engine.as_mut(), &audio);
        let found = jfk_count(&out.text);
        // A window cut can land inside one occurrence; all others must survive.
        assert!(found + 1 >= reps && found >= 1, "{reps} x JFK -> {found}: {:?}", out.text);
    }
}

#[cfg(feature = "whisper")]
fn whisper_with_vad(audio: &[f32]) -> Option<dictata_engine::TranscriptionResult> {
    let (Some(bin), Some(vad)) = (model("ggml-tiny.bin"), model("ggml-silero-v5.1.2.bin")) else {
        return None;
    };
    let mut engine = load(dictata_engine::EngineKind::Whisper, bin);
    let opts = dictata_engine::TranscribeOptions {
        language: Some("en".into()),
        vad_model: Some(vad),
        ..Default::default()
    };
    let out = engine
        .transcribe(audio, &opts, &dictata_engine::TranscribeControl::none())
        .expect("transcription");
    Some(out)
}

#[cfg(feature = "whisper")]
#[test]
fn whisper_vad_returns_nothing_on_silence() {
    // Regression: the VAD flag was ignored by whisper_full_with_state.
    let Some(out) = whisper_with_vad(&vec![0.0; 12 * 16_000]) else { return };
    assert!(out.text.is_empty(), "{:?}", out.text);
    assert!(out.segments.is_empty());
}

#[cfg(feature = "whisper")]
#[test]
fn whisper_vad_keeps_a_quiet_voice_and_maps_times_back() {
    let Some(wav) = model("jfk.wav") else { return };
    let jfk = read_wav(&wav);
    let quiet: Vec<f32> = jfk.iter().map(|s| s * 0.05).collect();
    // Loud JFK, 10 s of silence (dropped by the VAD), then quiet JFK.
    let mut audio = jfk.clone();
    audio.extend(std::iter::repeat_n(0.0, 10 * 16_000));
    audio.extend_from_slice(&quiet);
    let Some(out) = whisper_with_vad(&audio) else { return };
    assert_eq!(jfk_count(&out.text), 2, "{:?}", out.text);
    let clip = audio.len() as f32 / 16_000.0;
    assert_segments_in_clip(&out.segments, clip);
    // The second JFK starts at 21 s in the original clip, not at ~11 s.
    let last = out.segments.last().unwrap();
    assert!(last.end > 2.0 * JFK_SECS, "times not mapped back: {:?}", out.segments);

    let Some(out) = whisper_with_vad(&quiet) else { return };
    assert_jfk_text(&out.text);
}

#[cfg(feature = "whisper")]
#[test]
fn whisper_vad_rejects_an_invalid_model_file() {
    let (Some(wav), Some(bin)) = (model("jfk.wav"), model("ggml-tiny.bin")) else { return };
    let bogus = std::env::temp_dir().join("dictata-bogus-vad.bin");
    std::fs::write(&bogus, b"not a ggml model").unwrap();
    let mut engine = load(dictata_engine::EngineKind::Whisper, bin);
    let opts = dictata_engine::TranscribeOptions {
        vad_model: Some(bogus.clone()),
        ..Default::default()
    };
    let res = engine.transcribe(&read_wav(&wav), &opts, &dictata_engine::TranscribeControl::none());
    let _ = std::fs::remove_file(&bogus);
    assert!(matches!(res, Err(dictata_engine::AsrError::Load(_))), "accepted a bogus VAD file");
}

#[cfg(feature = "vad")]
fn vad_finds_speech_in_jfk(silero: &str) {
    use dictata_engine::vad::{SileroVad, VadConfig};
    let (Some(wav), Some(onnx)) = (model("jfk.wav"), model(silero)) else { return };
    let audio = read_wav(&wav);
    let mut vad = SileroVad::load(&onnx, VadConfig::default()).expect("loading Silero");
    let spans = vad.segments(&audio).expect("VAD");
    assert!(!spans.is_empty(), "no speech found");
    let speech: usize = spans.iter().map(|s| s.len()).sum();
    // JFK is mostly speech, with clear pauses: neither empty nor the whole clip.
    assert!(speech > audio.len() / 2 && speech < audio.len(), "speech = {speech} samples");
    for w in spans.windows(2) {
        assert!(w[0].end <= w[1].start, "spans overlap: {w:?}");
    }
    assert!(spans.last().unwrap().end <= audio.len());
}

#[cfg(feature = "vad")]
#[test]
fn silero_v5_finds_speech_in_jfk() {
    vad_finds_speech_in_jfk("silero-v5/silero_vad.onnx");
}

#[cfg(feature = "vad")]
#[test]
fn silero_v6_finds_speech_in_jfk() {
    vad_finds_speech_in_jfk("silero-v6/silero_vad.onnx");
}

#[cfg(all(feature = "vad", any(feature = "whisper", feature = "parakeet")))]
fn vad_pipeline_on_jfk(kind: dictata_engine::EngineKind, model_rel: &str) {
    use dictata_engine::pipeline::transcribe_with_vad;
    use dictata_engine::vad::{SileroVad, VadConfig};
    let (Some(wav), Some(path), Some(onnx)) =
        (model("jfk.wav"), model(model_rel), model("silero-v5/silero_vad.onnx"))
    else {
        return;
    };
    let audio = read_wav(&wav);
    let mut engine = load(kind, path);
    let mut vad = SileroVad::load(&onnx, VadConfig::default()).expect("loading Silero");
    let opts = dictata_engine::TranscribeOptions {
        language: Some("en".into()),
        ..Default::default()
    };
    let out = transcribe_with_vad(
        engine.as_mut(),
        &mut vad,
        &audio,
        &opts,
        &dictata_engine::TranscribeControl::none(),
    )
    .expect("VAD pipeline");
    // Regression: isolated sub-second spans turned "ask" into "Yes.".
    assert_jfk_text(&out.text);
    assert_segments_in_clip(&out.segments, JFK_SECS);
}

#[cfg(all(feature = "vad", feature = "whisper"))]
#[test]
fn vad_pipeline_whisper_on_jfk() {
    vad_pipeline_on_jfk(dictata_engine::EngineKind::Whisper, "ggml-tiny.bin");
}

#[cfg(all(feature = "vad", feature = "parakeet"))]
#[test]
fn vad_pipeline_parakeet_on_jfk() {
    vad_pipeline_on_jfk(dictata_engine::EngineKind::Parakeet, "parakeet-tdt-v3-int8");
}

#[cfg(feature = "streaming")]
#[test]
fn nemotron_streams_jfk() {
    use dictata_engine::streaming::StreamingEngine;
    let (Some(wav), Some(dir)) = (model("jfk.wav"), model("nemotron35-stream")) else {
        return;
    };
    let mut audio = read_wav(&wav);
    // Cut the clip at 10.3 s, ~100 ms after "country" (speech ends near 10.2 s,
    // then a noise floor): as when the user stops dictating right after the
    // last word, only `finish` can then decode the end.
    audio.truncate(164_800);
    let config = dictata_engine::EngineConfig {
        model_path: dir,
        device: dictata_engine::DevicePreference::Cpu,
        default_language: Some("en".into()),
        crash_marker: None,
    };
    let mut engine = dictata_engine::engines::NemotronEngine::load(&config).expect("loading");
    // Two passes over the same clip: the second proves `finish` left a clean
    // state. 100 ms blocks, as a microphone delivers them, not chunk-aligned.
    for _ in 0..2 {
        let mut text = String::new();
        let mut pieces = 0;
        for block in audio.chunks(1_600) {
            let piece = engine.push(block).expect("push");
            pieces += usize::from(!piece.is_empty());
            text.push_str(&piece);
        }
        text.push_str(&engine.finish().expect("finish"));
        // Text must come out while audio is fed, not only at the end.
        assert!(pieces >= 5, "only {pieces} incremental pieces: {text:?}");
        assert_jfk_text(&text);
        assert!(normalize(&text).ends_with("what you can do for your country"), "{text:?}");
    }
}
