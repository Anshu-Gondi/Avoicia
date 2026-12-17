# Avoicia

**A bounded-memory, local-first, multilingual voice-processing and intent-control subsystem for Kinetib.**

Avoicia separates low-level audio capture and DSP from application-level interpretation and offline model/codebook preparation. The native C core (`c_core`) owns performance-sensitive DSP, feature extraction, vector quantization, and fixed-capacity primitives; the Rust workspace coordinates lifecycle, ASR backend integration, audio gain/pre-filtering, transcript cleanup, deterministic intent and slot extraction, prompt drafting, and bounded communication between workers. The offline builder prepares datasets and generates artifacts that can be packaged with the runtime.

The runtime is split across two processes: **`avoicia-kernel`** owns the ASR model, audio capture, `VoiceEngine` (C DSP/VQ), and the deterministic intent chain; **`avoicia-ui`** is the Slint front end and communicates with the kernel over **`avoicia-ipc`** (fipc on supported desktop targets, Unix domain sockets elsewhere). License verification and model-pack installation run in the UI through **`avoicia-packs`** and **Zakanto**.

> **Financial safety rule:** classifying a request is not authorization to perform it. Money-moving requests must be reviewed through an explicit approval path. Negated, ambiguous, incomplete, invalid, or unsupported requests must not authorize a financial mutation. The voice smoke harness, live E2E example, and benchmarks do not execute financial operations.

## Contents

- [Selected models and input/output profile](#selected-models-and-inputoutput-profile)
- [Goals and design principles](#goals-and-design-principles)
- [Architecture at a glance](#architecture-at-a-glance)
- [Repository layout](#repository-layout)
- [Runtime data flow](#runtime-data-flow)
- [Process and threading model](#process-and-threading-model)          <!-- NEW -->
- [IPC transport (`avoicia-ipc`)](#ipc-transport-avoicia-ipc)          <!-- NEW -->
- [Licensing (Zakanto)](#licensing-zakanto)                            <!-- NEW -->
- [Model installation and caches](#model-installation-and-caches)      <!-- NEW -->
- [Codebooks and offline artifacts](#codebooks-and-offline-artifacts)
- [Memory, real-time, and cache constraints](#memory-real-time-and-cache-constraints)
- [Testing strategy](#testing-strategy)
- [Benchmarks and profiling](#benchmarks-and-profiling)
- [Build and development commands](#build-and-development-commands)
- [Data and generated files](#data-and-generated-files)
- [Dependency policy](#dependency-policy)
- [Current boundaries and future work](#current-boundaries-and-future-work)

## Selected models and input/output profile

### Recommended active model choices

- **English (`en`) — Streaming Zipformer (`f32`):** Uses the non-quantized `f32` ONNX files from `sherpa-onnx-streaming-zipformer-en-2023-06-26` (`encoder-epoch-99-avg-1-chunk-16-left-128.onnx`, `decoder-epoch-99-avg-1-chunk-16-left-128.onnx`, `joiner-epoch-99-avg-1-chunk-16-left-128.onnx`, `tokens.txt`). The earlier `2023-02-21` asset is no longer published in the k2-fsa `asr-models` release; `2023-06-26` is the current streaming English model. Non-quantized `f32` avoids extra quantization/dequantization graph overhead and gives cleaner recognition on soft speech.
- **French (`fr`) — Streaming Zipformer (`f32`):** Uses the non-quantized `f32` ONNX files (`encoder-epoch-29-avg-9-with-averaged-model.onnx`, `decoder-…`, `joiner-…`, `tokens.txt`) from `sherpa-onnx-streaming-zipformer-fr-2023-04-14`. Delivers clean French command transcripts (such as `"DONNE CINQ MILLE DOLLARS À MON AMI LÉON"`).
- **Hindi (`hi`) & Code-Mixed Speech — Offline `dolphin` (`model.int8.onnx`):** Uses `sherpa_onnx_asr_model/dolphin/model.int8.onnx` and `tokens.txt`, from the k2-fsa `sherpa-onnx-dolphin-small-ctc-multi-lang-int8-2025-04-02` release. Sub-second offline inference (`~925–987 ms`) and strong Hindi + code-mixed command recognition (reaching `TransferMoney` at `0.940` confidence on `"मेरे दोस्त को पांच हजाररुप भेज दो।"`).
- **Alternative Offline `hi` / Hinglish Option — `nemo-ctc` (`indicconformer-hi.int8.onnx`):** The AI4Bharat IndicConformer int8 sherpa-onnx packaging. Captures Indian/Hinglish phonetics well (transcribing English loanwords into Devanagari), but is heavier (`2554.37 ms` inference, `983.09 MiB` peak HWM). Keep it as an optional/heavyweight alternative rather than the default low-footprint path.

### Microphone input and pre-processing notes

- **Windows + WSL capture path:** On laptops using `Intel® Smart Sound` digital microphone arrays forwarded into WSL, low input gain or distance from the array can keep signal RMS very low (`~0.00001–0.00003`).
- **Input & filter tuning:** Set Windows input level high (`~90–100%` with boost where appropriate), speak closer to the mic array, and apply a controlled pre-filter stage (`highpass=f=80,volume=+18dB,alimiter=limit=0.85`) rather than aggressive dynamic pumping during quiet pauses.
- **Downstream normalization considerations:** Offline `dolphin` and `nemo-ctc` can emit Devanagari or mixed Latin/Devanagari tokens, and `en`/`fr` transcripts require normalized transfer/number/currency rules so phrases in English, French, and Hindi map consistently to structured intents instead of falling back to `Unknown`.

## Goals and design principles

The project aims to provide a local-first voice-processing path that is measurable, predictable under bounded workloads, and safe to integrate with financial application workflows.

1. **Deterministic logic before model assistance.** Transcript cleanup, intent classification, slot extraction, validation, and approval gates should have deterministic rules. A language model may help phrase or interpret a draft, but must not become the authority that approves a financial action.
2. **Bounded resource use.** Fixed-capacity text, bounded queues, validated input sizes, explicit audio-frame contracts, and a documented runtime memory budget help avoid unbounded allocation in sensitive paths.
3. **Measure before optimizing.** Benchmark an existing implementation, identify the actual bottleneck, make a focused change, then run the same benchmark and correctness tests again.
4. **Separate build-time work from runtime work.** Dataset decoding, feature extraction, codebook training, validation, and export belong in `offline_builder`; they must not be pulled into the latency-sensitive runtime path.
5. **Use C where it provides a measurable benefit.** C provides the native DSP and kernel layer. Rust owns orchestration, ownership boundaries, state handling, and most application logic. Native code should not be added merely for stylistic reasons.
6. **Fail closed.** Invalid input, insufficient slots, competing intents, backend failures, queue pressure, or uncertain interpretation must not accidentally authorize a financial mutation.
7. **Keep modules focused.** Each Rust source file should remain below the project's 1,000-line limit. Split oversized files by responsibility rather than by arbitrary line ranges.
8. **Isolate the ASR model.** The ASR model (400–980 MiB) lives in a separate process (`avoicia-kernel`) so a model failure, OOM, or crash does not take down the UI, and so the UI's memory budget is independent of the model.        <!-- NEW -->

## Architecture at a glance

```mermaid
flowchart TD
    A[Audio frames / recognized transcript] --> B[avoicia-kernel: Rust runtime + lifecycle]
    B --> C[ASR backend: Sherpa-ONNX]
    C --> D[Transcript cleanup]
    D --> E[Deterministic intent classification and slot extraction]
    E --> F[Decision and safety checks]
    F --> G[Bounded prompt draft / model control plane]
    G --> H[avoicia-ipc: EngineEvent frames]
    H --> I[avoicia-ui: Slint bridge, display draft, collect explicit approval]
    I --> J{Explicit approval received?}
    J -- No / unclear / rejected --> K[No financial mutation]
    J -- Yes --> L[Return an approval command to the application integration]

    B <--> M[C core via FFI]
    M --> N[DSP, audio features, native pipeline, fixed-capacity primitives]

    O[Offline datasets] --> P[offline_builder: decode, prepare, extract features, train, validate]
    P --> Q[Exported codebook artifact and manifest]
    Q --> R[Packaged runtime codebooks]
    R --> M

    S[Tests and benchmarks] -. verify and measure .-> B
    S -. verify and measure .-> M
```

The kernel runs the pipeline up to `EngineEvent`; the UI renders it and collects explicit approval. Exact call ordering and any downstream approval executor are determined by the implementation and its integration in the parent Kinetib application.

## Repository layout

```text
Avoicia/
├── Cargo.toml                    # Workspace manifest
├── crates/
│   ├── avoicia-core/             # Core Rust runtime, DSP FFI, ASR backends, intent engine, examples/benches/tests
│   ├── avoicia-ipc/              # IPC transport: fipc on desktop, UDS on mobile/fallback, postcard codec, shared protocol
│   ├── avoicia-kernel/           # Headless kernel process: VoiceEngine, ASR, capture, intent chain, telemetry
│   ├── avoicia-packs/            # Model packs, HTTP download, tar extraction, Zakanto license verification
│   └── avoicia-ui/               # Slint front end, Arc-swap shared state, event batcher, IPC client
├── c_core/                       # Native C23 DSP, VQ, and real-time primitives
├── offline_builder/              # Offline dataset preparation and codebook training
├── scripts/                      # Dataset, validation, benchmark, and profiling helpers
├── sherpa_onnx_asr_model/        # Model download CLI + installed model directories
└── benchmark-results/            # Local benchmark output; normally not committed
```

### `crates/avoicia-core` (`src/`) — normal Rust runtime

This is the core runtime library. It runs inside `avoicia-kernel` and coordinates the components that process a transcript or audio frame.

| Path | Responsibility | Why it is separate |
| --- | --- | --- |
| `src/lib.rs` | Crate entry point and public module surface | Provides a controlled API to examples, tests, and other crates. |
| `src/engine.rs`, `src/engine/` | Runtime lifecycle, engine types, and event contracts | Keeps state transitions and runtime contracts explicit. |
| `src/ffi.rs` | Rust-to-C foreign-function interface | Centralizes the boundary between Rust ownership and native C calls. |
| `src/event.rs` | Event representation and bounded text/payload handling | Defines the data carried between processing stages. |
| `src/asr/` | ASR backend setup and recognizer integration | Isolates speech-recognition dependencies and audio/session contracts from intent logic. |
| `src/transcript/` | Transcript cleanup and normalization | Protects downstream parsing from uncontrolled whitespace, filler handling, oversized text, and invalid input. Cleanup must preserve meaningful financial values, payees, and negation. |
| `src/intent/` | Intent classification, rules, and slot extraction | Keeps deterministic request interpretation separate from prompt generation and execution. |
| `src/prompt/` | Bounded prompt drafting and response validation | Constrains model-assisted text and validates the expected workflow/status. It is not an approval authority. |
| `src/threads/` | Worker coordination, queues, producer/consumer paths, UI bridge, and control-plane transport | Isolates concurrency, backpressure, and ownership transfer from the classifier. |
| `src/codebooks/` | Packaged runtime codebook binary | Stores the artifact used by runtime code; it is not the dataset or training workspace. |
| `src/fin_voice_codebooks.rs` | Rust-side codebook integration/loading definitions | Connects runtime code to the exported codebook representation. |

### `crates/avoicia-ipc` — IPC transport                                                                                        <!-- NEW -->

A dedicated transport crate shared by `avoicia-ui` and `avoicia-kernel`.

| Path | Responsibility |
| --- | --- |
| `src/lib.rs` | Facade: constants (`CHANNEL_NAME`, `RING_CAPACITY`, `STARTUP_TIMEOUT`, `MAX_FRAME_SIZE`), `IpcError`, and the compile-time backend selection |
| `src/protocol.rs` | Shared `UiCommand`, `EngineEvent`, `TransportKind` types (one definition on the wire) |
| `src/codec.rs` | postcard encode/decode with a frame-size cap |
| `src/fipc_impl.rs` | `Listener`/`Conn` over FastIPC shared-memory streams (desktop, supported targets) |
| `src/uds_impl.rs` | `Listener`/`Conn` over `std::os::unix::net::UnixStream` (Android, iOS, unsupported desktop) |

Backend selection is a compile-time `#[cfg]`: fipc on **x86-64 / ARM64 Linux, x86-64 Windows, ARM64 macOS**; UDS everywhere else (Android, iOS, Intel macOS, 32-bit, musl, non-AVX2 x86-64). There is no runtime trait; the selected backend's `Conn`/`Listener` are re-exported at the crate root. See [IPC transport](#ipc-transport-avoicia-ipc).

### `crates/avoicia-kernel` — headless kernel process                                                                          <!-- NEW -->

The kernel owns the ASR model, the audio capture path, and `VoiceEngine` (`!Send + !Sync`, constructed on its own thread).

| Path | Responsibility |
| --- | --- |
| `src/main.rs` | Entry point: create listener, accept UI, spawn threads, IPC command loop |
| `src/messages.rs` | `EngineMsg`, `AsrMsg`, `CaptureMsg` and channel type aliases |
| `src/engine_thread.rs` | Owns `VoiceEngine`; consumes PCM frames; drains DSP/VQ events |
| `src/asr_thread.rs` | Owns the Sherpa-ONNX backend; runs `avoicia-core`'s transcript → intent → prompt chain on final text |
| `src/capture_thread.rs` | Spawns ffmpeg, reads 16 kHz mono PCM16 frames, forwards to engine, sends utterance PCM to ASR |
| `src/telemetry.rs` | Periodic `/proc/self/status` RSS/HWM reporting |
| `src/ipc.rs` | `send_event` helper (postcard encode + `Conn::send`) |

Threading: IPC thread, VoiceEngine thread, ASR thread, capture I/O thread, telemetry I/O thread. `VoiceEngine` is never moved off its thread. See [Process and threading model](#process-and-threading-model).

### `crates/avoicia-packs` — model packs and license                                                     <!-- CHANGED -->

| Responsibility |
| --- |
| `default_model_sources()` — tier-gated download specs for `zipformer-en-streaming`, `zipformer-fr-streaming`, `nemo-ctc-hi`, `dolphin-hi` |
| `download_with_resume` — HTTP Range resume via `reqwest::blocking` |
| `install_tar_pack` — tar/tar.bz2/tar.gz extraction with `flatten_single_subdir` |
| `download_and_install_model` — tier check, checksum verify, install with `dest_filename`/`tokens_dest_filename` overrides |
| `default_models_dir()` — honours `AVOICIA_MODEL_DIR` first, then the OS data dir |
| Zakanto license functions: `activate_product_license`, `verify_product_startup`, `recover_product_binding`, `deactivate_product_machine` |

### `crates/avoicia-ui` — Slint front end                                                              <!-- CHANGED -->

| Path | Responsibility |
| --- | --- |
| `src/lib.rs` | `run_app`: license gate, model sync, kernel spawn + connect, event batcher, command callbacks |
| `src/models.rs` | `ModelCatalog`: model specs, installed-state refresh, download wrapper with progress callback |
| `src/shared.rs` | `UiShared`: `ArcSwap<PersistedPrefs>`, `ArcSwap<LicenseGateState>`, `ArcSwap<CatalogSnapshot>`, `AtomicBool licensed`, `Metrics` |
| `src/prefs_io.rs` | Debounced off-thread prefs writer (250 ms coalesce, atomic temp+rename) |
| `src/transport.rs` | IPC client: spawns kernel, connects over `avoicia-ipc`, receive thread, `send_command`, `event_sender` |
| `src/download.rs` | Model download worker: `spawn_model_download` calls `ModelCatalog::download_model` and emits `ModelProgress` |

The UI uses the Slint **software renderer** (`renderer-software`) — no OpenGL, no Mesa/LLVM stack. Shared state is `Arc` + `ArcSwap`/`Atomic*`; no `Rc`/`RefCell`/`Mutex` on the hot path. See [Memory](#memory-real-time-and-cache-constraints).

### `c_core/` — native C processing core

The C core contains low-level routines where tight control over data layout, fixed-capacity storage, SIMD dispatch, or per-frame processing is useful. (Layout unchanged from the original description: `include/`, `src/{acoustic_dsp,mfcc,energy_zcr,lpc_formants,pitch_f0,vq_quantize,voice_pipeline,event_queue,spsc_ring,language_fsm,platform_profile,thermal_policy}.c`, `kernel/simd_*.c`, `ffi/`, `tests/`, `benchmarks/`, `cmake/`.)

### `offline_builder/` — build-time data and model-artifact pipeline

The offline builder is a separate Cargo package for preparing data and producing codebook artifacts. It is not part of normal per-frame runtime processing. (Layout unchanged: `src/main.rs`, `src/{audio,dataset,features,kmeans.rs,gpu,validation,export}`, `ffi/`, `output/`, `build.rs`.)

### `sherpa_onnx_asr_model/` — model CLI + installed models                                             <!-- CHANGED -->

A standalone crate whose CLI downloads and inspects model packs. It resolves its root via `AVOICIA_MODEL_DIR` first, then `CARGO_MANIFEST_DIR`. The directory also holds the installed model subdirs (`sherpa-onnx-streaming-zipformer-en-2023-06-26/`, `sherpa-onnx-streaming-zipformer-fr-2023-04-14/`, `nemo-ctc/`, `dolphin/`).

### `crates/avoicia-core/benches/` — Rust benchmark targets

* `benches/voice_runtime.rs` measures selected Rust/runtime operations and timing distributions.
* `benches/voice_allocations.rs` measures Rust allocator activity separately from timing runs.

### `crates/avoicia-core/examples/` — executable examples

* `examples/live_voice_e2e.rs` exercises live microphone capture (or `.mp3` input), C DSP/VQ frame extraction, streaming or offline Sherpa-ONNX ASR, transcript cleanup, intent classification, and `/proc/self/status` memory stage logging.
* `examples/run_voice_engine.rs` — smoke harness for ABI init, cleanup, intent/slot output, prompt drafting, safe review.
* `examples/voice_engine_only.rs` — `VoiceEngine` (C DSP + VQ) without ASR, to measure the low-memory floor.

### `crates/avoicia-core/tests/` — Rust integration tests

`intent_classification.rs`, `prompt_review_flow.rs`, `control_plane.rs`, `engine_lifecycle.rs`, `ffi_abi.rs`, `transcript_cleanup.rs`, `transcript_cleanup_conservative.rs`.

## Runtime data flow

1. **Acquire a frame or transcript.** `avoicia-kernel`'s capture thread spawns ffmpeg, reads 16 kHz mono PCM16 frames, and forwards them to the VoiceEngine thread; the utterance PCM goes to the ASR thread on stop.
2. **Clean the transcript conservatively.** `clean_transcript` in the ASR thread — must not erase amounts, names, account identifiers, dates, currencies, or negation.
3. **Classify the intent and extract slots.** `classify_intent` — deterministic rules; incomplete or competing requests remain unresolved.
4. **Apply decision gates.** Negation, ambiguity, missing required fields, unsupported requests, and validation errors must not reach a normal confirmation or execution path.
5. **Draft and validate a review prompt.** `build_prompt_draft` — bounded; model output must not overwrite the deterministic safety policy.
6. **Present structured details to the user.** The UI shows the actual action, amount, payee, and relevant account details.
7. **Require an explicit approval command.** Approval/rejection is a separate, validated event; execution remains in the parent application's authorized financial service.

Steps 2–5 run in **`avoicia-kernel`**; steps 6–7 in **`avoicia-ui`**. The boundary is `EngineEvent` / `UiCommand` over `avoicia-ipc`.

## Process and threading model                                                                                              <!-- NEW -->

### Processes

| Process | Owns | Exits when |
| --- | --- | --- |
| **`avoicia-ui`** | Slint window, `UiShared`, `TransportClient`, `ModelCatalog`, prefs writer, download workers | User closes the window |
| **`avoicia-kernel`** | `VoiceEngine`, Sherpa-ONNX backend, ffmpeg child, telemetry | UI disconnects (`IpcError::Disconnected`) → sends `Shutdown` to all threads → returns `Ok(())` |

`avoicia-ui` spawns `avoicia-kernel` at startup via `Command::new("avoicia-kernel")` and connects with `STARTUP_TIMEOUT` (5 s). If the kernel does not connect in time, the UI shows an error and waits for user action — **no auto-restart**. The kernel is found on `PATH` (or next to the UI; see [Build and development commands](#build-and-development-commands)).

### Kernel threads

| Thread | Owns | Receives | Sends |
| --- | --- | --- | --- |
| **IPC** (main) | `Conn` | `UiCommand` frames | `EngineEvent` frames, `EngineMsg`/`AsrMsg`/`CaptureMsg` |
| **VoiceEngine** | `VoiceEngine` (`!Send + !Sync`) | `EngineMsg`, PCM frames (`pcm_rx`) | `CaptureMsg`, `EngineEvent` via `ev_tx` |
| **ASR** | `Box<dyn AsrBackend>` + its 400–980 MiB | `AsrMsg` | `EngineEvent` via `ev_tx` |
| **capture I/O** | ffmpeg `Child` + utterance buffer | `CaptureMsg` | PCM frames (`pcm_tx`), `AsrMsg::Transcribe` |
| **telemetry I/O** | — | — | `EngineEvent::Telemetry` (Linux `/proc/self/status`, 2 s) |

Threads exchange owned messages over `crossbeam_channel`. The native pipeline is never shared across threads.

### Lazy model load

`asr_thread_main` creates the ASR backend on the **first `AsrMsg::Transcribe`**, not at startup. The kernel idle footprint before any capture is ~23 MB. After a capture the backend is retained (only `SetLanguage` / `Shutdown` drop it), so the steady state with a model loaded is ~362 MB. This is by design — reloading the model on every utterance would cost seconds of I/O and memory.

### UI threads

| Thread | Owns | Role |
| --- | --- | --- |
| **Slint event loop** (main) | `MainWindow` | Renders; `apply_batch` runs here via `invoke_from_event_loop` |
| **IPC receive** (`avoicia-ui-ipc`) | `Conn` (moved in) | Drains `cmd_rx` → `Conn::send`; polls `Conn::try_recv` → `event_tx` |
| **event batcher** (`avoicia-events`) | `Receiver<EngineEvent>` | Coalesces up to 64 events / 4 ms, flushes one `apply_batch` |
| **prefs writer** (`avoicia-prefs`) | — | Debounced 250 ms atomic write |
| **download worker** (`avoicia-dl-<id>`) | `reqwest::blocking::Client` | Calls `ModelCatalog::download_model`, emits `ModelProgress` |

The UI's receive thread polls `Conn::try_recv` every 200 µs (`POLL_INTERVAL`), so a queued `UiCommand` is sent within one poll interval. This keeps `send_command` latency well under the 200–300 µs budget.

## IPC transport (`avoicia-ipc`)                                                                                            <!-- NEW -->

### Frame format

`postcard` (compact Serde, varint encoding). The wire types are defined once in `avoicia-ipc/src/protocol.rs`:

- `UiCommand` — `StartCapture{lang}`, `StopCapture`, `SelectLanguage{lang}`, `RequestModelDownload{model_id}`, `CancelModelDownload{model_id}`, `ApproveIntent`, `RejectIntent`
- `EngineEvent` — `TransportConnected{kind}`, `PartialTranscript{text}`, `FinalTranscript{text, elapsed_ms}`, `IntentResult{kind, decision, confidence, requires_approval}`, `ModelProgress{model_id, progress, status, installed}`, `Telemetry{rss_mib, hwm_mib}`, `KernelError{message}`
- `TransportKind` — `IpcKernel`, `WebSocket` (the UI only emits `IpcKernel` now)

`MAX_FRAME_SIZE = 64 KiB` — structured messages never approach this; the cap prevents accidental oversized payloads.

### Backends

| Backend | Targets | Notes |
| --- | --- | --- |
| **fipc** (FastIPC) | x86-64 Linux, ARM64 Linux, x86-64 Windows, ARM64 macOS | Shared-memory streams, 64 KiB ring per direction, immediate `Disconnected` on peer death, no heartbeat |
| **UDS** | Android, iOS, Intel macOS, 32-bit, musl, non-AVX2 x86-64 | `std::os::unix::net::UnixStream`, 4-byte LE length prefix + payload, no Java/Swift bridging |

Backend selection is compile-time `#[cfg]` in `lib.rs`; the `fipc` dependency is gated on the exact supported target set in `Cargo.toml`. There is no trait — the selected backend's `Listener`/`Conn` are re-exported at the crate root.

### `Conn` API

```rust
impl Conn {
    pub fn connect(timeout: Duration) -> Result<Self>;
    pub fn send(&self, frame: &[u8]) -> Result<()>;
    pub fn try_recv(&self) -> Result<Option<Vec<u8>>>;     // non-blocking
    pub fn recv_timeout(&self, timeout: Duration) -> Result<Vec<u8>>;
    pub fn kind(&self) -> BackendKind;
}
impl Listener {
    pub fn create() -> Result<Self>;
    pub fn accept(&mut self, timeout: Duration) -> Result<Conn>;
}
```

Channel name is fixed (`"avoicia_ipc"`). `libfastipc.so` is linked dynamically on desktop — see [Build and development commands](#build-and-development-commands) for the rpath / `LD_LIBRARY_PATH` handling.

## Licensing (Zakanto)                                                                                                    <!-- NEW -->

Avoicia uses **Zakanto** (ed25519 license tokens with hardware-bound activation) for tier gating and startup verification. Integration lives in `avoicia-packs` behind the `native-integrity` feature; the UI calls it at startup and on the License tab.

### Build-time inputs

| Env var | Feature | Purpose |
| --- | --- | --- |
| `AVOICIA_VERIFYING_KEY_PATH` | `embed-verifying-key` | 32-byte ed25519 public key, `include_bytes!`-ed into `AVOICIA_VERIFYING_KEY` |
| `AVOICIA_LICENSE_TOKEN_PATH` (resolved to `AVOICIA_RESOLVED_LICENSE_TOKEN_PATH`) | `embed-license-token` + `has_embedded_license` | signed license token, `include_bytes!`-ed into `AVOICIA_EMBEDDED_LICENSE` |

Without `embed-verifying-key`, `AVOICIA_VERIFYING_KEY` is `[0u8; 32]` and `ensure_verifying_key_configured()` returns `PackError::Config`. Without `embed-license-token`/`has_embedded_license`, `AVOICIA_EMBEDDED_LICENSE` is `&[]`.

### Runtime flow

1. **Startup** — `check_startup_license()` calls `verify_product_startup(state_dir)`. On success → `LicenseGateState::Licensed { tier, max_devices, expires_unix }`. On `KeyMismatch` → `NeedsRecovery`. On other failure → `NeedsActivation` or `Unconfigured`.
2. **First activation** — if the embedded token is present and startup verification failed, `activate_product_license(state_dir, AVOICIA_EMBEDDED_LICENSE)` verifies the token and binds `first_run.bin` + `coded_key.bin` to this machine.
3. **Recovery** — `recover_product_binding(state_dir)` re-binds hardware files when `verify_product_startup` returns `KeyMismatch` while `license.bin` is still valid.
4. **Deactivation** — `deactivate_product_machine(state_dir)` lets the user move `license.bin` to another device.

`state_dir` is `default_product_state_dir()` → `<OS data dir>/Avoicia/license/`. Files: `first_run.bin`, `coded_key.bin`, `license.bin`.

### Tier gating

`ModelDownloadSpec.min_tier` is checked by `download_and_install_model`; `license_tier < min_tier` → `PackError::InsufficientTier`. The UI reads `tier` from `shared.license.load()` (`LicenseGateState::Licensed { tier, .. }`) before spawning a download worker.

### Key/token generation

`build-release.sh` generates the keypair and signs a token with `zakanto-keygen` (from the Zakanto repo) if the artifacts are missing or `AVOICIA_FORCE_RESIGN=1`. `AVOICIA_CLEANUP_KEYGEN=1` removes `zakanto-keygen` after the build. The token embeds `LICENSE_ID`, `LICENSE_TIER`, `LICENSE_MAX_DEVICES`, `LICENSE_EXPIRES` (defaults: `release-auto`, `1`, `1`, `0`).

## Model installation and caches                                                                                         <!-- NEW -->

### Download sources (`avoicia-packs::default_model_sources`)

| `id` | `lang` | URL | `target_subdir` | Installed as |
| --- | --- | --- | --- | --- |
| `zipformer-en-streaming` | `en` | `https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2` | `sherpa-onnx-streaming-zipformer-en-2023-06-26` | flat: `encoder-…-chunk-16-left-128.onnx`, `decoder-…`, `joiner-…`, `tokens.txt` (via `install_tar_pack` + `flatten_single_subdir`) |
| `zipformer-fr-streaming` | `fr` | `https://huggingface.co/shaojieli/sherpa-onnx-streaming-zipformer-fr-2023-04-14/resolve/main/sherpa-onnx-streaming-zipformer-fr-2023-04-14.tar.bz2` | `sherpa-onnx-streaming-zipformer-fr-2023-04-14` | flat: `encoder-epoch-29-avg-9-with-averaged-model.onnx`, `decoder-…`, `joiner-…`, `tokens.txt` |
| `nemo-ctc-hi` | `hi` | `https://huggingface.co/udyogmandir/indicconformer-sherpa-onnx/resolve/main/hi/model.int8.onnx` + `tokens.txt` | `nemo-ctc` | `indicconformer-hi.int8.onnx` + `indicconformer-tokens.txt` (via `dest_filename` / `tokens_dest_filename`) |
| `dolphin-hi` | `hi` | `https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-dolphin-small-ctc-multi-lang-int8-2025-04-02.tar.bz2` | `dolphin` | flat: `model.int8.onnx`, `tokens.txt` (via `install_tar_pack` + `flatten_single_subdir`) |

`hi_dolphin_int8` in `models.rs` has `download_spec: take_source("dolphin-hi")` — the earlier "no download source configured" error is fixed by adding the `dolphin-hi` spec.

### Model directory resolution

`avoicia-packs::default_models_dir()` returns `AVOICIA_MODEL_DIR` if set, else `<OS data dir>/Avoicia/models`. `avoicia-ui`'s `lib.rs` uses `avoicia_packs::default_models_dir()` (fallback `./sherpa_onnx_asr_model`). `avoicia-kernel`'s `create_backend_for` uses `AVOICIA_MODEL_DIR` (fallback `./sherpa_onnx_asr_model`). The `sherpa_onnx_asr_model` CLI uses `AVOICIA_MODEL_DIR` first, then `CARGO_MANIFEST_DIR`. **For all three to agree, either set `AVOICIA_MODEL_DIR` or run from a CWD where `./sherpa_onnx_asr_model` exists.**

### Cache and staging

- **Download cache** — `$AVOICIA_MODEL_DIR/.download_cache/<spec.id>/<url-filename>` and `<url-filename>.part` (resumable via HTTP `Range`).
- **Tar staging** — `<parent>/.avoicia_stage_<dest_dir-name>/`, extracted, flattened, then atomically renamed to `dest_dir`.
- **Install** — tar archives via `install_tar_pack`; non-archive assets via `fs::copy` to `dest_dir/<dest_filename-or-url-name>`.

### Flat-layout guarantee

`install_tar_pack`
