<div align="center">

# dictata-engine

**Multi-backend, offline, on-device speech-to-text for Rust.**

One trait. Several ASR engines behind it. No cloud, no network — everything runs locally.

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![ASR](https://img.shields.io/badge/ASR-offline%20%7C%20on--device-brightgreen.svg)

</div>

---

`dictata-engine` puts a single, minimal trait — [`AsrEngine`](#the-trait) — in front of
interchangeable transcription backends:

- **whisper.cpp** via [`whisper-rs`](https://crates.io/crates/whisper-rs) — broad language
  coverage, prompting, translation, internal VAD.
- **NVIDIA Parakeet TDT** via [`parakeet-rs`](https://crates.io/crates/parakeet-rs) / ONNX
  Runtime — fast, punctuated, 25-language transducer decoding.
- **SenseVoice** via ONNX Runtime — multilingual CTC (zh / en / ja / ko / yue) with a pure-Rust
  kaldi-fbank front-end.
- **Moonshine** via ONNX Runtime — a compact English encoder-decoder for short-form speech.
- **Zipformer** via ONNX Runtime — an offline RNN-T (transducer) with a pure-Rust kaldi-fbank
  front-end; language coverage follows whatever model you load (English, multilingual, …).

Pick a backend with a Cargo feature, load a model, hand it audio, get text. The heavy native
dependency of each backend is gated behind its feature, so the base crate pulls neither
whisper.cpp nor ONNX Runtime.

```rust
use dictata_engine::{
    load_engine, EngineKind, EngineConfig, DevicePreference, TranscribeOptions, TranscribeControl,
};

let mut engine = load_engine(EngineKind::Parakeet, &EngineConfig {
    model_path: "models/parakeet-tdt-v3".into(), // directory name is yours to choose
    device: DevicePreference::Auto,
    default_language: None,
    crash_marker: None,
})?;

let result = engine.transcribe(
    &audio, // mono 16 kHz f32
    &TranscribeOptions::default(),
    &TranscribeControl::none(), // no cancellation, no progress
)?;
println!("{}", result.text);
# Ok::<(), dictata_engine::AsrError>(())
```

The whole point of the abstraction: the code above is **identical** whether
`EngineKind::Whisper` or `EngineKind::Parakeet` is running. Swap backends at runtime by
reassigning a single `Box<dyn AsrEngine>` — see [`examples/switch.rs`](examples/switch.rs).

---

## At a glance

- 🦀 **Pure-Rust core** — native backends only build when you ask for them.
- 🔌 **Runtime backend swap** — everything hides behind `Box<dyn AsrEngine>`.
- 🧭 **Honest capabilities** — `engine.capabilities()` says what a backend actually honours,
  so the app can grey out unsupported options instead of guessing.
- 🧱 **Stateless between calls** — an `AsrEngine` carries no transcription state from one call
  to the next (whisper.cpp only caches its VAD model), so one instance is safely shared between
  one-shot use and pause-chunked dictation.
- 🛡️ **Defensive input** — the audio buffer is sanitized (NaN/Inf → silence, clamped to range)
  before it reaches native code that could otherwise crash or produce garbage.
- 🧠 **Bounded memory on long clips** — the Parakeet, SenseVoice, Moonshine and Zipformer paths
  window internally (≤ 32 s per window, cut on the lowest-energy point) so ONNX Runtime's arena
  never balloons on a multi-minute file.
- ⏱️ **Timestamps** — every result carries timed `segments` (seconds) for subtitles, alignment
  or click-to-seek; ignore them and read `text` when you only want the words.
- 🛑 **Cancellable with progress** — pass a `TranscribeControl` to cancel a long transcription
  cooperatively (returns `AsrError::Cancelled`) and receive `0..=100` progress; whisper.cpp
  reports through its native callbacks, Parakeet between its internal windows.
- 🗣️ **Shared VAD** — an optional Silero voice-activity detector (feature `vad`) every backend
  can reuse to find speech regions and skip silence, independent of whisper.cpp's internal VAD.
- 👥 **Speaker diarization** — an optional Nemotron-3 Diarization pass (feature `diarize`, which
  also enables `parakeet`) that labels *who spoke when* as speaker-tagged time spans, beside the
  trait — compose it with `transcribe` on any backend for speaker-attributed text.
- 🎙️ **Live streaming** — an optional `StreamingEngine` (feature `streaming`, which also
  enables `parakeet`) fed audio as it is captured, returning text while the user speaks, on
  NVIDIA's Nemotron streaming models (40 languages, ~0.7 s latency, faster than real time on CPU).

---

## Backends & features

| Feature             | Backend                        | Pulls in                  | Acceleration                |
| ------------------- | ------------------------------ | ------------------------- | --------------------------- |
| *(none)*            | `MockEngine` only              | nothing                   | —                           |
| `whisper`           | whisper.cpp via `whisper-rs`   | whisper.cpp (C/C++ build) | CPU                         |
| `vulkan`            | whisper.cpp + Vulkan           | whisper.cpp, Vulkan       | Vulkan (AMD/NVIDIA/Intel)   |
| `parakeet`          | Parakeet TDT via `parakeet-rs` | ONNX Runtime (`ort`)      | CPU                         |
| `parakeet-directml` | Parakeet + DirectML            | ONNX Runtime, DirectML    | DirectML (any Windows GPU)  |
| `sensevoice`        | SenseVoice CTC via `ort`       | ONNX Runtime (`ort`)      | CPU                         |
| `moonshine`         | Moonshine (EN) via `ort`       | ONNX Runtime (`ort`)      | CPU                         |
| `zipformer`         | Zipformer RNN-T via `ort`      | ONNX Runtime (`ort`)      | CPU                         |
| `diarize`           | Nemotron-3 diarization         | `parakeet-rs`, ONNX Runtime (implies `parakeet`) | CPU  |
| `streaming`         | Nemotron streaming (live)      | `parakeet-rs`, ONNX Runtime (implies `parakeet`) | CPU  |

Features are **additive** — build with `whisper` and `parakeet` at once if you want both.
`MockEngine` is always available and needs no feature; it is the reference implementation and
the test double.

```toml
[dependencies]
dictata-engine = { git = "https://github.com/AntoineChatry/dictataengine", features = ["parakeet"] }
# or pin a release: add `tag = "v0.3.1"` (or `tag = "v0.2.1"` to stay on the previous line)
```

### What each backend honours

`TranscribeOptions` is a superset; a backend cleanly ignores what it does not support. Query
`capabilities()` up front to know which is which.

| Capability                | whisper.cpp        | Parakeet TDT           | SenseVoice          | Moonshine           | Zipformer               |
| ------------------------- | :----------------: | :--------------------: | :-----------------: | :-----------------: | :---------------------: |
| Languages                 | any (auto-detect)  | 25 (fixed set)         | 5 (fixed set)       | English only        | per model               |
| Initial prompt            | ✅                 | ❌                     | ❌                  | ❌                  | ❌                      |
| Beam search               | ✅                 | ❌                     | ❌                  | ❌                  | ❌                      |
| Translate → English       | ✅                 | ❌                     | ❌                  | ❌                  | ❌                      |
| Internal VAD              | ✅ *(ggml Silero)* | ❌                     | ❌                  | ❌                  | ❌                      |
| Word/segment timestamps   | ✅                 | ✅                     | ❌                  | ❌                  | ❌                      |
| Detected language         | ✅                 | ❌                     | ✅                  | ✅ *(fixed EN)*     | ❌                      |
| Cancellation + progress   | ✅ *(per step)*    | ✅ *(per ~30 s window)*| ✅ *(per call)*     | ✅ *(per token)*    | ✅ *(per ~30 s window)*|

---

## Build requirements

The base crate is pure Rust. **The heavy toolchains only kick in when you enable a backend
feature.**

### `whisper` / `vulkan`
`whisper-rs` compiles whisper.cpp from source, so you need a C/C++ toolchain:

- **CMake**
- A C/C++ compiler: MSVC (Windows), clang or gcc (Linux/macOS)
- **`libclang`** (bindgen) — usually part of the LLVM install
- For `vulkan`: the **Vulkan SDK** present at build time

whisper.cpp/ggml's own C log output is routed into the [`log`](https://crates.io/crates/log)
crate rather than raw stderr, so it stays quiet unless you install a `log` subscriber (install
one to see it — the level is then yours to filter).

### `parakeet` / `parakeet-directml`
`parakeet-rs` uses ONNX Runtime through `ort`. By default `ort` downloads a prebuilt ONNX
Runtime binary; to use a system install, follow the [`ort` docs](https://ort.pyke.io/).
`parakeet-directml` targets Windows and runs on any Direct3D 12 GPU (AMD/NVIDIA/Intel), falling
back to CPU when no suitable device is present.

### Shared ONNX Runtime environment (all `ort` features)
Every `ort`-based feature (`parakeet`, `diarize`, `streaming`, `vad`, `sensevoice`, `moonshine`, `zipformer`)
pins `ort = "=2.0.0-rc.15"` and creates the process's ONNX Runtime *environment* on the first
model load, then keeps it for the process lifetime. Since rc.15, `ort` allows **only one
environment per process**: whichever side builds a second one gets an error. So if your
application also uses `ort` directly:

- depend on exactly `ort = "=2.0.0-rc.15"` (another version will not resolve alongside ours);
- do **not** build your own environment (`ort::init().build()`): if you do it first, the engine's
  loaders fail with `AsrError::Load` whose message contains `onnx runtime environment:`; if the
  engine loads first, your call fails instead.

Sharing the engine's environment with your own `ort` sessions is **not supported** yet.

> **Platform note.** Development and testing target Windows, but the CPU paths (`whisper`,
> `parakeet`) are portable. The only Windows-specific code is the `MAX_PATH` guard in the
> loaders and the DirectML feature.

---

## Audio contract

Every backend consumes the **same** input:

> **mono**, **16 kHz**, **`f32`** samples in `[-1.0, 1.0]`.

The engine does **not** resample on its own — that stays the caller's job (typically the capture
stage or an ffmpeg decode). For convenience, the optional **`resample`** feature ships a
dependency-free helper that converts arbitrary-rate, multi-channel PCM to the contract:

```rust
# #[cfg(feature = "resample")]
let audio = dictata_engine::resample::to_engine_audio(&interleaved, 48_000, 2); // -> mono 16 kHz
```

It uses channel averaging + linear interpolation (negligible CPU, no extra crate); good enough
for 16 kHz ASR. Bring your own resampler (e.g. `rubato`) if you need windowed-sinc quality.

Out-of-contract input is defended against, not silently trusted: `transcribe` sanitizes the
buffer first (`NaN`/`±Inf` → silence, out-of-range clamped), because a single bad sample can
otherwise make whisper.cpp `abort()` the process or poison Parakeet's feature extraction.

---

## Voice activity detection (VAD)

Optional, behind the **`vad`** feature: a **Silero** VAD that any backend can share. Parakeet has
no VAD of its own and whisper's is buried in whisper.cpp — this is the one detector both can use
to locate speech and skip silence before transcribing. It pulls ONNX Runtime directly, pinned to
the same `ort` version as Parakeet, so a `parakeet` + `vad` build links a single ONNX Runtime
library (and, like every `ort` feature, uses the crate's shared environment — see
[Shared ONNX Runtime environment](#shared-onnx-runtime-environment-all-ort-features)).

> **whisper.cpp's internal VAD** is separate: set `TranscribeOptions::vad_model` to the **ggml**
> Silero file (`ggml-silero-v5.1.2.bin` from
> [ggml-org/whisper-vad](https://huggingface.co/ggml-org/whisper-vad), not the ONNX one). Silences
> longer than 3 s are dropped before decoding and timestamps stay on the original timeline; audio
> with no speech returns an empty result. An unreadable model fails the call with
> `AsrError::Load`. Do not combine it with `transcribe_with_vad`: the speech would go through two
> detectors.

```rust
# #[cfg(feature = "vad")]
# fn demo(audio: &[f32]) -> Result<(), dictata_engine::AsrError> {
use dictata_engine::vad::{SileroVad, VadConfig};

let mut vad = SileroVad::load("models/silero_vad.onnx", VadConfig::default())?;
for seg in vad.segments(audio)? {           // sample indices into `audio`, end-exclusive
    let (start, end) = (seg.start, seg.end); // ÷ SAMPLE_RATE for seconds
    println!("speech {start}..{end}");
}
let speech_only = vad.collect_speech(audio)?; // silence dropped, ready for transcribe
# Ok(()) }
```

For the common case — *run the VAD in front of a backend, transcribe only the speech, keep the
original timeline* — the crate wires the two together for you with `pipeline::transcribe_with_vad`,
so you don't re-implement the offset bookkeeping. It transcribes each speech span, drops the
silence, and stitches every segment back onto the **original** timeline; backends that emit no
timestamps (Zipformer, SenseVoice, Moonshine) get one segment synthesized per span, so the result
always carries a coherent timeline. Cancellation and progress work as usual (progress tracks the
fraction of *speech* already transcribed).

```rust
# #[cfg(feature = "vad")]
# fn demo(engine: &mut dyn dictata_engine::AsrEngine, audio: &[f32]) -> Result<(), dictata_engine::AsrError> {
use dictata_engine::pipeline::transcribe_with_vad;
use dictata_engine::vad::{SileroVad, VadConfig};
use dictata_engine::{TranscribeOptions, TranscribeControl};

let mut vad = SileroVad::load("models/silero_vad.onnx", VadConfig::default())?;
let result = transcribe_with_vad(
    engine, &mut vad, audio,
    &TranscribeOptions::default(),
    &TranscribeControl::none(),
)?;
println!("{}", result.text);
# Ok(()) }
```

Bring a **Silero v5 or v6** ONNX model (`silero_vad.onnx`, ~2 MB, from
[snakers4/silero-vad](https://github.com/snakers4/silero-vad); v6 keeps the v5 interface) — not bundled, like the ASR
models. `VadConfig` exposes the usual knobs (`threshold`, `min_speech_ms`, `min_silence_ms`,
`speech_pad_ms`); the defaults match Silero's own reference.

---

## Speaker diarization

Optional, behind the **`diarize`** feature: *who spoke when*, as a standalone pass —
deliberately **outside** the `AsrEngine` trait, since it produces speaker-labelled spans, not
text. Like the shared VAD it lives beside the trait; compose the two — diarize to get the spans,
then transcribe each with **any** backend — when you want speaker-attributed text. It runs
NVIDIA's **Nemotron-3 Diarization** (up to 8 speakers) through `parakeet-rs`, so enabling
`diarize` also enables the `parakeet` feature and shares its ONNX Runtime. The model is a
Streaming Sortformer v3, but this crate runs it **offline** over a whole buffer: there is no
incremental/streaming diarization API.

```rust
# #[cfg(feature = "diarize")]
# fn demo(audio: &[f32]) -> Result<(), dictata_engine::AsrError> {
use dictata_engine::diarize::{Diarizer, DiarizeConfig};

let mut diarizer = Diarizer::load("models/nemotron3_diar_v3.onnx", DiarizeConfig::default())?;
for seg in diarizer.diarize(audio)? {        // sample indices into `audio`, end-exclusive
    let (start, end) = (seg.start, seg.end); // ÷ SAMPLE_RATE for seconds
    println!("speaker {} {start}..{end}", seg.speaker);
}
# Ok(()) }
```

**Model.** Download the single file `nemotron3_diar_v3.onnx` (~400 MB, no companion files) from
the `nemotron-3-diarization/` folder of the [altunenes/parakeet-rs](https://huggingface.co/altunenes/parakeet-rs)
Hugging Face repo — [direct link](https://huggingface.co/altunenes/parakeet-rs/resolve/main/nemotron-3-diarization/nemotron3_diar_v3.onnx).
Put it anywhere and pass its path to `Diarizer::load`; the local name is yours. It is an ONNX
conversion of [nvidia/Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization)
(OpenMDW-1.1 license), made for `parakeet-rs`; NVIDIA's own files (`.nemo`, `.safetensors`,
`.gguf`) are not ONNX and will not load. Not bundled, like the ASR models.

**Output.** Speaker ids range over **0–7** (at most 8 distinct speakers). They are local to one
`diarize` call: the same person may get a different id in another call.

**Tuning.** `DiarizeConfig` exposes the segmentation knobs (`onset`, `offset`, `min_speech_ms`,
`min_gap_ms`). The defaults are the post-processing thresholds NVIDIA tuned on the CallHome
telephone-conversation benchmark for Sortformer v2; they have not been re-tuned for Nemotron-3,
but spot checks on 2- and 3-speaker clips matched or beat Sortformer v2 with them. This pass is
tuned for **turn-taking** speech (meetings, interviews, multi-speaker dictation), not heavy
cross-talk.

> **Upgrading from 0.2.x to 0.3.0.**
> - **Diarization model.** Sortformer v2 (`diar_streaming_sortformer_4spk-v2`) exports are no
>   longer accepted: `parakeet-rs` 0.4 dropped them, and `Diarizer::load` fails with
>   `AsrError::Load` (the message mentions a "Sortformer v2 export"). Download the Nemotron-3
>   file above instead.
> - **Results, not signatures, change.** Types and function signatures are the same, but speaker
>   ids now range 0–7 (was 0–3), so code that sizes palettes or arrays for 4 speakers must handle
>   up to 8; segment boundaries also differ, since the model changed.
> - **Apps that use `ort` themselves.** 0.3.0 pins `ort = "=2.0.0-rc.15"` and owns the process's
>   only ONNX Runtime environment — see
>   [Shared ONNX Runtime environment](#shared-onnx-runtime-environment-all-ort-features).
> - To defer the migration, pin `tag = "v0.2.1"`.

---

## Models

Models are **not** bundled (they are hundreds of MB to several GB, with their own licenses).
Download them separately. The paths below are examples — the file/directory name is yours.

**whisper** — a single ggml `.bin` **file**, e.g. from
[`ggerganov/whisper.cpp`](https://huggingface.co/ggerganov/whisper.cpp):

```
models/ggml-base.bin
```

**Parakeet** — a **directory** (a HuggingFace bundle) containing at least:

```
models/parakeet-tdt-v3/
├── encoder-model.onnx
├── decoder_joint-model.onnx
└── vocab.txt
```

**SenseVoice** — a **directory** (a sherpa-onnx export) containing:

```
models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue/
├── model.int8.onnx   (or model.onnx)
└── tokens.txt
```

**Moonshine** — a **directory** (a sherpa-onnx "v1" export, e.g.
[`csukuangfj/sherpa-onnx-moonshine-base-en-int8`](https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-base-en-int8))
containing the four split graphs plus the SentencePiece vocabulary (`.int8.onnx`
variants are preferred, plain `.onnx` also works):

```
models/sherpa-onnx-moonshine-base-en-int8/
├── preprocess.onnx
├── encode.int8.onnx          (or encode.onnx)
├── uncached_decode.int8.onnx (or uncached_decode.onnx)
├── cached_decode.int8.onnx   (or cached_decode.onnx)
└── tokens.txt
```

**Zipformer** — a **directory** (a sherpa-onnx offline zipformer transducer export, e.g.
[`k2-fsa/sherpa-onnx-zipformer-gigaspeech-2023-12-12`](https://huggingface.co/csukuangfj/sherpa-onnx-zipformer-gigaspeech-2023-12-12))
containing the three transducer graphs plus `tokens.txt`. File names vary between exports, so the
loader matches by substring (`encoder` / `decoder` / `joiner`) and prefers the `int8` variant:

```
models/sherpa-onnx-zipformer-gigaspeech-2023-12-12/
├── encoder-epoch-30-avg-1.int8.onnx (or the plain .onnx)
├── decoder-epoch-30-avg-1.int8.onnx
├── joiner-epoch-30-avg-1.int8.onnx
└── tokens.txt
```

**Nemotron streaming** (feature `streaming`) — a **directory** exported for `parakeet-rs`, from
the [altunenes/parakeet-rs](https://huggingface.co/altunenes/parakeet-rs) Hugging Face repo:
`nemotron-3.5-asr-streaming-0.6b-onnx/` (40 languages, punctuation and casing) or
`nemotron-speech-streaming-en-0.6b/` (English only, verbatim). Both weigh ~2.6 GB (fp32, no int8
export) and need ~2.5 GB of RAM; NVIDIA's weights are under the OpenMDW-1.1 license.

```
models/nemotron-3.5-asr-streaming-0.6b-onnx/
├── encoder.onnx
├── encoder.onnx.data
├── decoder_joint.onnx
└── tokenizer.model
```

`EngineConfig::model_path` points at the **file** (whisper) or the **directory** (Parakeet,
SenseVoice, Moonshine, Zipformer, Nemotron streaming).

---

## Usage

### The trait

```rust
pub trait AsrEngine: Send {
    fn transcribe(
        &mut self,
        audio: &[f32],
        opts: &TranscribeOptions,
        control: &TranscribeControl,
    ) -> Result<TranscriptionResult, AsrError>;
    fn capabilities(&self) -> &EngineCapabilities;
}
```

`TranscriptionResult` carries the `text`, the backend-`detected_language` (when available), and
timed `segments` (`{ text, start, end }` in seconds) for subtitles or alignment.

`TranscribeControl` carries an optional `cancel` flag (`Arc<AtomicBool>` — share the one your
app already uses) and an optional `on_progress` sink (`Fn(u8)`, `0..=100`). Pass
`&TranscribeControl::none()` for a plain call; a requested cancellation returns
`AsrError::Cancelled`, never a partial `Ok`. Cancellation is **cooperative**: whisper.cpp checks
between decode steps, Parakeet between its ~30 s windows.

Engines are **stateless between calls**: every `transcribe` is independent. Any continuity
(custom vocabulary, already-emitted text) travels through `TranscribeOptions::initial_prompt`,
never through state carried on the engine — so one instance can be shared between a one-shot
path and a streaming path. The trait is **synchronous**; run it on a worker thread (there is no
async runtime).

### Loading

Use the `load_engine` factory for dynamic dispatch, or a concrete type (`WhisperEngine::load`,
`ParakeetEngine::load`) when you know the backend at compile time.

```rust
let engine: Box<dyn AsrEngine> = load_engine(EngineKind::Whisper, &config)?;
```

### Streaming

Two ways to transcribe while the user speaks:

- **Pause-chunked, any backend.** Cut the audio into chunks (e.g. on speech pauses, with the
  shared VAD) and call `transcribe` per chunk. Text arrives once per chunk.
- **Live, feature `streaming`.** A `StreamingEngine` keeps its decoder state between calls:
  `push` it audio blocks of any size as they are captured, and it returns the text decoded so
  far, mostly word by word. `finish` decodes the end of the utterance and readies the engine
  for the next one. The backend is `NemotronEngine` (NVIDIA Nemotron streaming, 560 ms chunks,
  ~0.7 s latency; about 0.2 × real time on a desktop CPU).

```rust
# #[cfg(feature = "streaming")]
# fn demo(config: &dictata_engine::EngineConfig, blocks: Vec<Vec<f32>>) -> Result<(), dictata_engine::AsrError> {
use dictata_engine::engines::NemotronEngine;
use dictata_engine::streaming::StreamingEngine;

let mut engine = NemotronEngine::load(config)?; // default_language: Some("fr"), or None = auto
let mut text = String::new();
for block in blocks {                           // e.g. 100 ms from the microphone
    text.push_str(&engine.push(&block)?);       // show it now: the user sees words appear
}
text.push_str(&engine.finish()?);               // the user stopped: decode the last words
println!("{}", text.trim());
# Ok(()) }
```

Pieces carry their own leading spaces: append them as-is and trim the final text. Use one
`StreamingEngine` per concurrent audio stream.

On a long **one-shot**
clip the Parakeet, SenseVoice and Moonshine backends also window internally (≤ 32 s per window,
cutting on the lowest-energy point) and free each window between passes, so ONNX Runtime's arena
stays bounded to a single window's peak instead of growing with the whole clip.

---

## Examples

The smoke examples read the WAV themselves (16-bit PCM, mono, 16 kHz), so they carry no
audio-crate dependency.

```bash
# Parakeet smoke test — model directory + a mono 16 kHz WAV (+ optional "gpu")
cargo run --example parakeet_smoke --features parakeet -- models/parakeet-tdt-v3 audio.wav

# whisper smoke test — ggml .bin + WAV
cargo run --example whisper_smoke --features whisper -- models/ggml-base.bin audio.wav

# Zipformer smoke test — model directory + a mono 16 kHz WAV
cargo run --example zipformer_smoke --features zipformer -- models/sherpa-onnx-zipformer-gigaspeech-2023-12-12 audio.wav

# VAD-gated transcription — Silero in front of any backend (here Zipformer), speech only
cargo run --example vad_transcribe --features "vad,zipformer" -- zipformer models/sherpa-onnx-zipformer-gigaspeech-2023-12-12 models/silero_vad.onnx audio.wav

# Speaker diarization — who spoke when (Nemotron-3 Diarization .onnx + WAV)
cargo run --example diarize_smoke --features diarize -- models/nemotron3_diar_v3.onnx audio.wav

# Swap both backends behind one Box<dyn AsrEngine>, on the same audio
cargo run --example switch --features "whisper parakeet" -- audio.wav models/ggml-tiny.bin models/parakeet-tdt-v3

# Live microphone: record between two Enter presses, then transcribe with BOTH backends
# (uses the cpal dev-dependency; args optional)
cargo run --example mic --features "whisper parakeet" -- models/ggml-tiny.bin models/parakeet-tdt-v3

# Live dictation: text appears while you speak; Enter stops (model dir + optional language)
cargo run --release --example mic_stream --features "streaming resample" -- models/nemotron-3.5-asr-streaming-0.6b-onnx fr
```

---

## Testing

```bash
cargo test --features "whisper parakeet"
```

Unit tests cover the trait, the `load_engine` factory, audio sanitizing, the Parakeet
windowing math, and the VAD pipeline's segment placement and span grouping. They do **not**
require a model.

Integration tests (`tests/integration.rs`) run real models on the JFK clip: whisper tiny,
Parakeet TDT v3, Silero v5/v6, the VAD pipeline on both engines, and Nemotron streaming.

```bash
cargo test --release --test integration --features "whisper parakeet vad streaming"
```

They look for their files under `models/` (`jfk.wav`, `ggml-tiny.bin`,
`silero-v5/silero_vad.onnx`, `silero-v6/silero_vad.onnx`, `parakeet-tdt-v3-int8/`,
`nemotron35-stream/`; the exact layout is in the file header), or under the folder named by
`DICTATA_TEST_MODELS`. A test whose model is missing is skipped with a note on stderr; set
`DICTATA_REQUIRE_MODELS=1` to make it fail instead.

---

## License

Licensed under the **MIT License**. See [LICENSE](LICENSE).

Models are **not** covered by this license; each carries its own terms (check the model card
before redistributing).
