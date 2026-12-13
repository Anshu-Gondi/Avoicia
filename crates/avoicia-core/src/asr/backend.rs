//! ASR backend contract and the optional Sherpa-ONNX streaming and offline backends.
//!
//! Designed for a 4-thread runtime (1 DSP, 1 ASR worker, 2 I/O threads):
//! - The dedicated ASR worker owns the backend and constructs it locally so native
//!   model/session handles never cross thread boundaries.
//! - Supports CPU and GPU/NPU targets across vendors (`cuda`, `directml`, `coreml`,
//!   `openvino`, or auto-selected accelerator) without hardcoding NVIDIA-only paths.
//! - Minimizes Host-to-Device (H2D) traffic via 64-byte aligned frame batching into
//!   `accept_waveform`, single-pass `i16 -> f32` conversion, and bounded decode steps.

use std::path::PathBuf;
use thiserror::Error;

pub const ASR_SAMPLE_RATE_HZ: u32 = 16_000;
pub const ASR_FRAME_SAMPLES: usize = 320; // 20 ms at 16 kHz
pub const MAX_TRANSCRIPT_BYTES: usize = 512;
pub const SHERPA_MAX_THREADS: i32 = 4;
pub const MAX_OFFLINE_UTTERANCE_SECONDS: usize = 15;
pub const MAX_OFFLINE_UTTERANCE_SAMPLES: usize =
    (ASR_SAMPLE_RATE_HZ as usize) * MAX_OFFLINE_UTTERANCE_SECONDS;

/// Hardware / power-vs-accuracy profile for runtime adaptation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HardwareTier {
    /// Low-power / edge / battery-first: minimal threads, smaller batching, lower memory.
    LowPower,
    /// Balanced default for consumer CPUs/laptops.
    Balanced,
    /// Higher-throughput profile (e.g., GPU/NPU or AC power) with larger H2D batching.
    HighThroughput,
}

/// Target compute device for ASR inference (CPU or non-NVIDIA/NVIDIA accelerators).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeTarget {
    Cpu,
    /// Selects the preferred non-CPU accelerator provider for the current OS target.
    AutoAccelerator,
    NvidiaCuda,
    DirectMl,
    AppleCoreMl,
    OpenVino,
}

impl ComputeTarget {
    /// Resolve target to a Sherpa-ONNX / ONNX Runtime provider string.
    /// Actual execution on GPU/NPU requires a matching `sherpa-onnx` / ONNX Runtime
    /// build and available runtime drivers/libraries.
    pub fn provider_name(self, target_os: &str) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::NvidiaCuda => "cuda",
            Self::DirectMl => "directml",
            Self::AppleCoreMl => "coreml",
            Self::OpenVino => "openvino",
            Self::AutoAccelerator => match target_os {
                "macos" | "ios" => "coreml",
                "windows" => "directml",
                // Explicit hardware selection is safer on Linux than assuming CUDA.
                _ => "cpu",
            },
        }
    }

    pub fn is_accelerated(self, target_os: &str) -> bool {
        self.provider_name(target_os) != "cpu"
    }
}

#[derive(Debug, Error)]
pub enum AsrError {
    #[error("invalid ASR configuration: {0}")]
    InvalidConfig(&'static str),
    #[error("ASR backend feature is disabled; enable `asr-sherpa-onnx`")]
    BackendFeatureDisabled,
    #[error("required ASR model file does not exist: {0:?}")]
    ModelFileMissing(PathBuf),
    #[error("failed to create the Sherpa-ONNX recognizer")]
    BackendCreateFailed,
    #[error("unsupported sample rate {actual}; this pipeline requires {expected} Hz")]
    UnsupportedSampleRate { expected: u32, actual: u32 },
    #[error("audio frame has {actual} samples; expected exactly {expected}")]
    InvalidFrameLength { expected: usize, actual: usize },
    #[error("ASR runtime estimate {estimated} bytes exceeds budget {budget} bytes")]
    MemoryBudgetExceeded { estimated: usize, budget: usize },
    #[error("ASR worker channel is disconnected")]
    ChannelDisconnected,
    #[error("ASR worker is stopping")]
    WorkerStopping,
    #[error("ASR worker thread failed: {0}")]
    WorkerThread(String),
    #[error("transcript has {actual} UTF-8 bytes; fixed output capacity is {capacity}")]
    TranscriptTooLong { actual: usize, capacity: usize },
    #[error("Sherpa-ONNX did not accept the configured model")]
    ModelRejected,
    #[error("streaming decoder exceeded its bounded decode-step budget")]
    DecodeStepLimitExceeded,
}

/// Streaming decode update kind. Final means endpointed or explicitly flushed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TranscriptKind {
    Partial,
    Final,
}

/// Borrowed, short-lived result passed from a backend into the bounded event sink.
/// Consumers must copy it before returning from the callback.
#[derive(Debug, Clone, Copy)]
pub struct BackendTranscript<'a> {
    pub text: &'a str,
    pub kind: TranscriptKind,
}

/// Object-safe callback used to move transcript updates into the runtime's
/// fixed-capacity output event. It is invoked on the ASR worker, never the audio
/// capture/DSP thread.
pub type UpdateSink<'a> =
    dyn for<'text> FnMut(BackendTranscript<'text>) -> Result<(), AsrError> + 'a;

/// All methods are called by one ASR worker thread. No Send/Sync promise is made
/// for backend implementations because native model/session ownership is local.
pub trait AsrBackend: 'static {
    /// Accept exactly one bounded PCM16 frame and perform a bounded number of
    /// incremental decode steps.
    fn push_audio(
        &mut self,
        pcm16: &[i16],
        sample_rate_hz: u32,
        sink: &mut UpdateSink<'_>,
    ) -> Result<(), AsrError>;

    /// Discard the active utterance and reset decoder state.
    fn cancel(&mut self) -> Result<(), AsrError>;

    /// Flush trailing context and emit any remaining transcript as final.
    fn finish(&mut self, sink: &mut UpdateSink<'_>) -> Result<(), AsrError>;
}

#[derive(Debug, Clone)]
pub enum AsrBackendConfig {
    SherpaOnnxOnlineTransducer(SherpaOnlineTransducerConfig),
    SherpaOnnxOfflineNemoCtc(SherpaOfflineNemoCtcConfig),
    SherpaOnnxOfflineDolphin(SherpaOfflineDolphinConfig),
}

fn resolve_provider(
    compute_target: ComputeTarget,
    provider_override: Option<&str>,
) -> Result<String, AsrError> {
    if let Some(custom) = provider_override {
        let trimmed = custom.trim();
        if trimmed.is_empty() {
            return Err(AsrError::InvalidConfig(
                "provider_override cannot be empty when Some(...)",
            ));
        }
        return Ok(trimmed.to_owned());
    }
    Ok(compute_target
        .provider_name(std::env::consts::OS)
        .to_owned())
}

fn resolve_runtime_tuning(
    compute_target: ComputeTarget,
    provider_override: Option<&str>,
    hardware_tier: HardwareTier,
    requested_threads: Option<i32>,
    requested_batch_frames: Option<usize>,
    max_batch_frames: usize,
) -> Result<(String, i32, usize), AsrError> {
    let provider = resolve_provider(compute_target, provider_override)?;
    let effective_accelerated = provider != "cpu";

    let default_threads = match (effective_accelerated, hardware_tier) {
        (true, _) => 1,
        (false, HardwareTier::LowPower) => 1,
        (false, HardwareTier::Balanced) => 2,
        (false, HardwareTier::HighThroughput) => SHERPA_MAX_THREADS,
    };
    let num_threads = requested_threads.unwrap_or(default_threads);
    if num_threads < 1 || num_threads > SHERPA_MAX_THREADS {
        return Err(AsrError::InvalidConfig(
            "Sherpa-ONNX num_threads must be in 1..=4 for the constrained profile",
        ));
    }

    let default_batch = match (effective_accelerated, hardware_tier) {
        (true, HardwareTier::HighThroughput) => 8,
        (true, _) => 4,
        (false, HardwareTier::LowPower) => 2,
        (false, HardwareTier::Balanced) => 4,
        (false, HardwareTier::HighThroughput) => 6,
    };
    let batch_frames = requested_batch_frames.unwrap_or(default_batch);
    if batch_frames == 0 || batch_frames > max_batch_frames {
        return Err(AsrError::InvalidConfig(
            "batch_frames must be in 1..=max_batch_frames",
        ));
    }

    Ok((provider, num_threads, batch_frames))
}

/// Configuration for a Sherpa-ONNX streaming transducer (encoder/decoder/joiner).
/// The model must be compatible with the 16 kHz input contract.
#[derive(Debug, Clone)]
pub struct SherpaOnlineTransducerConfig {
    pub encoder: PathBuf,
    pub decoder: PathBuf,
    pub joiner: PathBuf,
    pub tokens: PathBuf,
    pub compute_target: ComputeTarget,
    pub provider_override: Option<String>,
    pub hardware_tier: HardwareTier,
    pub provider: String,
    pub num_threads: i32,
    pub batch_frames: usize,
    pub enable_endpoint: bool,
    pub decoding_method: String,
}

impl SherpaOnlineTransducerConfig {
    pub fn new(
        encoder: impl Into<PathBuf>,
        decoder: impl Into<PathBuf>,
        joiner: impl Into<PathBuf>,
        tokens: impl Into<PathBuf>,
    ) -> Self {
        Self::with_target(
            encoder,
            decoder,
            joiner,
            tokens,
            ComputeTarget::Cpu,
            HardwareTier::Balanced,
        )
    }

    pub fn with_target(
        encoder: impl Into<PathBuf>,
        decoder: impl Into<PathBuf>,
        joiner: impl Into<PathBuf>,
        tokens: impl Into<PathBuf>,
        compute_target: ComputeTarget,
        hardware_tier: HardwareTier,
    ) -> Self {
        let (provider, num_threads, batch_frames) = resolve_runtime_tuning(
            compute_target,
            None,
            hardware_tier,
            None,
            None,
            MAX_BATCH_FRAMES,
        )
        .unwrap_or_else(|_| ("cpu".to_owned(), 1, 4));

        Self {
            encoder: encoder.into(),
            decoder: decoder.into(),
            joiner: joiner.into(),
            tokens: tokens.into(),
            compute_target,
            provider_override: None,
            hardware_tier,
            provider,
            num_threads,
            batch_frames,
            enable_endpoint: true,
            decoding_method: "greedy_search".to_owned(),
        }
    }

    pub fn validate(&self) -> Result<(), AsrError> {
        let _ = resolve_runtime_tuning(
            self.compute_target,
            self.provider_override.as_deref(),
            self.hardware_tier,
            Some(self.num_threads),
            Some(self.batch_frames),
            MAX_BATCH_FRAMES,
        )?;
        if self.provider.trim().is_empty() {
            return Err(AsrError::InvalidConfig(
                "Sherpa-ONNX provider cannot be empty",
            ));
        }
        if !matches!(
            self.decoding_method.as_str(),
            "greedy_search" | "modified_beam_search"
        ) {
            return Err(AsrError::InvalidConfig(
                "decoding_method must be greedy_search or modified_beam_search",
            ));
        }
        for path in [&self.encoder, &self.decoder, &self.joiner, &self.tokens] {
            if !path.is_file() {
                return Err(AsrError::ModelFileMissing(path.clone()));
            }
        }
        Ok(())
    }
}

/// Configuration for a Sherpa-ONNX offline NeMo CTC model (such as IndicConformer).
#[derive(Debug, Clone)]
pub struct SherpaOfflineNemoCtcConfig {
    pub model: PathBuf,
    pub tokens: PathBuf,
    pub compute_target: ComputeTarget,
    pub provider_override: Option<String>,
    pub hardware_tier: HardwareTier,
    pub provider: String,
    pub num_threads: i32,
    pub max_utterance_samples: usize,
}

impl SherpaOfflineNemoCtcConfig {
    pub fn new(model: impl Into<PathBuf>, tokens: impl Into<PathBuf>) -> Self {
        Self::with_target(model, tokens, ComputeTarget::Cpu, HardwareTier::Balanced)
    }

    pub fn with_target(
        model: impl Into<PathBuf>,
        tokens: impl Into<PathBuf>,
        compute_target: ComputeTarget,
        hardware_tier: HardwareTier,
    ) -> Self {
        let (provider, num_threads, _) = resolve_runtime_tuning(
            compute_target,
            None,
            hardware_tier,
            None,
            None,
            MAX_BATCH_FRAMES,
        )
        .unwrap_or_else(|_| ("cpu".to_owned(), 1, 4));

        Self {
            model: model.into(),
            tokens: tokens.into(),
            compute_target,
            provider_override: None,
            hardware_tier,
            provider,
            num_threads,
            max_utterance_samples: MAX_OFFLINE_UTTERANCE_SAMPLES,
        }
    }

    pub fn validate(&self) -> Result<(), AsrError> {
        let _ = resolve_runtime_tuning(
            self.compute_target,
            self.provider_override.as_deref(),
            self.hardware_tier,
            Some(self.num_threads),
            None,
            MAX_BATCH_FRAMES,
        )?;
        if self.provider.trim().is_empty() {
            return Err(AsrError::InvalidConfig(
                "Sherpa-ONNX provider cannot be empty",
            ));
        }
        if self.max_utterance_samples == 0
            || self.max_utterance_samples > MAX_OFFLINE_UTTERANCE_SAMPLES
        {
            return Err(AsrError::InvalidConfig(
                "max_utterance_samples must be in 1..=MAX_OFFLINE_UTTERANCE_SAMPLES",
            ));
        }
        for path in [&self.model, &self.tokens] {
            if !path.is_file() {
                return Err(AsrError::ModelFileMissing(path.clone()));
            }
        }
        Ok(())
    }
}

/// Configuration for a Sherpa-ONNX offline Dolphin model.
#[derive(Debug, Clone)]
pub struct SherpaOfflineDolphinConfig {
    pub model: PathBuf,
    pub tokens: PathBuf,
    pub compute_target: ComputeTarget,
    pub provider_override: Option<String>,
    pub hardware_tier: HardwareTier,
    pub provider: String,
    pub num_threads: i32,
    pub max_utterance_samples: usize,
}

impl SherpaOfflineDolphinConfig {
    pub fn new(model: impl Into<PathBuf>, tokens: impl Into<PathBuf>) -> Self {
        Self::with_target(model, tokens, ComputeTarget::Cpu, HardwareTier::Balanced)
    }

    pub fn with_target(
        model: impl Into<PathBuf>,
        tokens: impl Into<PathBuf>,
        compute_target: ComputeTarget,
        hardware_tier: HardwareTier,
    ) -> Self {
        let (provider, num_threads, _) = resolve_runtime_tuning(
            compute_target,
            None,
            hardware_tier,
            None,
            None,
            MAX_BATCH_FRAMES,
        )
        .unwrap_or_else(|_| ("cpu".to_owned(), 1, 4));

        Self {
            model: model.into(),
            tokens: tokens.into(),
            compute_target,
            provider_override: None,
            hardware_tier,
            provider,
            num_threads,
            max_utterance_samples: MAX_OFFLINE_UTTERANCE_SAMPLES,
        }
    }

    pub fn validate(&self) -> Result<(), AsrError> {
        let _ = resolve_runtime_tuning(
            self.compute_target,
            self.provider_override.as_deref(),
            self.hardware_tier,
            Some(self.num_threads),
            None,
            MAX_BATCH_FRAMES,
        )?;
        if self.provider.trim().is_empty() {
            return Err(AsrError::InvalidConfig(
                "Sherpa-ONNX provider cannot be empty",
            ));
        }
        if self.max_utterance_samples == 0
            || self.max_utterance_samples > MAX_OFFLINE_UTTERANCE_SAMPLES
        {
            return Err(AsrError::InvalidConfig(
                "max_utterance_samples must be in 1..=MAX_OFFLINE_UTTERANCE_SAMPLES",
            ));
        }
        for path in [&self.model, &self.tokens] {
            if !path.is_file() {
                return Err(AsrError::ModelFileMissing(path.clone()));
            }
        }
        Ok(())
    }
}

/// Construct a backend. The caller should invoke this from the dedicated ASR
/// worker, not from the audio capture or native DSP thread.
pub fn create_backend(config: AsrBackendConfig) -> Result<Box<dyn AsrBackend>, AsrError> {
    #[cfg(feature = "asr-sherpa-onnx")]
    {
        match config {
            AsrBackendConfig::SherpaOnnxOnlineTransducer(config) => {
                Ok(Box::new(SherpaOnlineTransducer::create(config)?))
            }
            AsrBackendConfig::SherpaOnnxOfflineNemoCtc(config) => {
                Ok(Box::new(SherpaOfflineCtc::create_nemo_ctc(config)?))
            }
            AsrBackendConfig::SherpaOnnxOfflineDolphin(config) => {
                Ok(Box::new(SherpaOfflineCtc::create_dolphin(config)?))
            }
        }
    }

    #[cfg(not(feature = "asr-sherpa-onnx"))]
    {
        let _ = config;
        Err(AsrError::BackendFeatureDisabled)
    }
}

#[cfg(feature = "asr-sherpa-onnx")]
const MAX_DECODE_STEPS_PER_FRAME: usize = 32;
#[cfg(feature = "asr-sherpa-onnx")]
const MAX_FINISH_DECODE_STEPS: usize = 256;
#[cfg(feature = "asr-sherpa-onnx")]
const TAIL_PADDING_FRAMES: usize = 15; // 300 ms
#[allow(dead_code)]
pub const MAX_BATCH_FRAMES: usize = 8; // up to 160 ms per H2D waveform push
#[cfg(feature = "asr-sherpa-onnx")]
const MAX_BATCH_SAMPLES: usize = ASR_FRAME_SAMPLES * MAX_BATCH_FRAMES;

#[cfg(feature = "asr-sherpa-onnx")]
#[repr(align(64))]
struct AlignedBatchBuffer([f32; MAX_BATCH_SAMPLES]);

#[cfg(feature = "asr-sherpa-onnx")]
#[repr(align(64))]
struct AlignedSilenceTail([f32; ASR_FRAME_SAMPLES * TAIL_PADDING_FRAMES]);

#[cfg(feature = "asr-sherpa-onnx")]
struct SherpaOnlineTransducer {
    recognizer: sherpa_onnx::OnlineRecognizer,
    stream: sherpa_onnx::OnlineStream,
    sample_rate_hz: u32,
    batch_buf: AlignedBatchBuffer,
    batch_frames: usize,
    queued_frames: usize,
    silence_tail: AlignedSilenceTail,
    last_hash: u64,
    last_len: usize,
    has_last: bool,
}

#[cfg(feature = "asr-sherpa-onnx")]
impl SherpaOnlineTransducer {
    fn create(config: SherpaOnlineTransducerConfig) -> Result<Self, AsrError> {
        config.validate()?;
        let provider =
            resolve_provider(config.compute_target, config.provider_override.as_deref())?;

        let mut recognizer_config = sherpa_onnx::OnlineRecognizerConfig::default();
        recognizer_config.model_config.transducer.encoder =
            Some(config.encoder.to_string_lossy().into_owned());
        recognizer_config.model_config.transducer.decoder =
            Some(config.decoder.to_string_lossy().into_owned());
        recognizer_config.model_config.transducer.joiner =
            Some(config.joiner.to_string_lossy().into_owned());
        recognizer_config.model_config.tokens = Some(config.tokens.to_string_lossy().into_owned());
        recognizer_config.model_config.provider = Some(provider);
        recognizer_config.model_config.num_threads = config.num_threads;
        recognizer_config.enable_endpoint = config.enable_endpoint;
        recognizer_config.decoding_method = Some(config.decoding_method);

        let recognizer = sherpa_onnx::OnlineRecognizer::create(&recognizer_config)
            .ok_or(AsrError::BackendCreateFailed)?;
        let stream = recognizer.create_stream();

        Ok(Self {
            recognizer,
            stream,
            sample_rate_hz: ASR_SAMPLE_RATE_HZ,
            batch_buf: AlignedBatchBuffer([0.0; MAX_BATCH_SAMPLES]),
            batch_frames: config.batch_frames,
            queued_frames: 0,
            silence_tail: AlignedSilenceTail([0.0; ASR_FRAME_SAMPLES * TAIL_PADDING_FRAMES]),
            last_hash: 0,
            last_len: 0,
            has_last: false,
        })
    }

    fn flush_batch(&mut self) {
        if self.queued_frames == 0 {
            return;
        }
        let samples = self.queued_frames * ASR_FRAME_SAMPLES;
        // Single batched transfer per `batch_frames` window rather than per-frame calls.
        self.stream
            .accept_waveform(self.sample_rate_hz as i32, &self.batch_buf.0[..samples]);
        self.queued_frames = 0;
    }

    fn clear_hypothesis(&mut self) {
        self.last_hash = 0;
        self.last_len = 0;
        self.has_last = false;
    }

    fn remember_hypothesis(&mut self, text: &str) {
        self.last_hash = Self::hash_text(text.as_bytes());
        self.last_len = text.len();
        self.has_last = true;
    }

    fn hash_text(bytes: &[u8]) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for byte in bytes {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        hash
    }

    fn emit_current(
        &mut self,
        kind: TranscriptKind,
        sink: &mut UpdateSink<'_>,
    ) -> Result<(), AsrError> {
        let Some(result) = self.recognizer.get_result(&self.stream) else {
            return Ok(());
        };
        let text = result.text.as_str();
        if text.is_empty() {
            return Ok(());
        }

        let hash = Self::hash_text(text.as_bytes());
        let changed = !self.has_last || self.last_hash != hash || self.last_len != text.len();
        if kind == TranscriptKind::Final || changed {
            sink(BackendTranscript { text, kind })?;
            self.remember_hypothesis(text);
        }
        Ok(())
    }

    fn drain_ready(
        &mut self,
        max_steps: usize,
        sink: &mut UpdateSink<'_>,
    ) -> Result<usize, AsrError> {
        let mut steps = 0;
        while steps < max_steps && self.recognizer.is_ready(&self.stream) {
            self.recognizer.decode(&self.stream);
            steps += 1;
        }

        if steps > 0 {
            if self.recognizer.is_endpoint(&self.stream) {
                self.emit_current(TranscriptKind::Final, sink)?;
                self.recognizer.reset(&self.stream);
                self.clear_hypothesis();
            } else {
                self.emit_current(TranscriptKind::Partial, sink)?;
            }
        }
        Ok(steps)
    }
}

#[cfg(feature = "asr-sherpa-onnx")]
impl AsrBackend for SherpaOnlineTransducer {
    fn push_audio(
        &mut self,
        pcm16: &[i16],
        sample_rate_hz: u32,
        sink: &mut UpdateSink<'_>,
    ) -> Result<(), AsrError> {
        if sample_rate_hz != self.sample_rate_hz {
            return Err(AsrError::UnsupportedSampleRate {
                expected: self.sample_rate_hz,
                actual: sample_rate_hz,
            });
        }
        if pcm16.len() != ASR_FRAME_SAMPLES {
            return Err(AsrError::InvalidFrameLength {
                expected: ASR_FRAME_SAMPLES,
                actual: pcm16.len(),
            });
        }

        let start = self.queued_frames * ASR_FRAME_SAMPLES;
        let end = start + ASR_FRAME_SAMPLES;
        for (out, sample) in self.batch_buf.0[start..end]
            .iter_mut()
            .zip(pcm16.iter().copied())
        {
            *out = f32::from(sample) / 32_768.0;
        }
        self.queued_frames += 1;

        if self.queued_frames == self.batch_frames {
            self.flush_batch();
            self.drain_ready(MAX_DECODE_STEPS_PER_FRAME, sink)?;
        }
        Ok(())
    }

    fn cancel(&mut self) -> Result<(), AsrError> {
        self.queued_frames = 0;
        self.recognizer.reset(&self.stream);
        self.clear_hypothesis();
        Ok(())
    }

    fn finish(&mut self, sink: &mut UpdateSink<'_>) -> Result<(), AsrError> {
        self.flush_batch();
        self.stream
            .accept_waveform(self.sample_rate_hz as i32, &self.silence_tail.0);
        self.drain_ready(MAX_FINISH_DECODE_STEPS, sink)?;

        self.stream.input_finished();
        self.drain_ready(MAX_FINISH_DECODE_STEPS, sink)?;
        if self.recognizer.is_ready(&self.stream) {
            return Err(AsrError::DecodeStepLimitExceeded);
        }
        self.emit_current(TranscriptKind::Final, sink)?;
        self.recognizer.reset(&self.stream);
        self.clear_hypothesis();
        Ok(())
    }
}

#[cfg(feature = "asr-sherpa-onnx")]
enum OfflineModelKind {
    NemoCtc {
        model: PathBuf,
        tokens: PathBuf,
        compute_target: ComputeTarget,
        provider_override: Option<String>,
        provider: String,
        num_threads: i32,
    },
    Dolphin {
        model: PathBuf,
        tokens: PathBuf,
        compute_target: ComputeTarget,
        provider_override: Option<String>,
        provider: String,
        num_threads: i32,
    },
}

#[cfg(feature = "asr-sherpa-onnx")]
struct SherpaOfflineCtc {
    kind: OfflineModelKind,
    sample_rate_hz: u32,
    max_samples: usize,
    samples: Vec<f32>,
}

#[cfg(feature = "asr-sherpa-onnx")]
impl SherpaOfflineCtc {
    fn create_nemo_ctc(config: SherpaOfflineNemoCtcConfig) -> Result<Self, AsrError> {
        config.validate()?;
        let provider =
            resolve_provider(config.compute_target, config.provider_override.as_deref())?;
        Ok(Self {
            kind: OfflineModelKind::NemoCtc {
                model: config.model,
                tokens: config.tokens,
                compute_target: config.compute_target,
                provider_override: config.provider_override,
                provider,
                num_threads: config.num_threads,
            },
            sample_rate_hz: ASR_SAMPLE_RATE_HZ,
            max_samples: config.max_utterance_samples,
            samples: Vec::with_capacity(
                config
                    .max_utterance_samples
                    .min((ASR_SAMPLE_RATE_HZ as usize) * 5),
            ),
        })
    }

    fn create_dolphin(config: SherpaOfflineDolphinConfig) -> Result<Self, AsrError> {
        config.validate()?;
        let provider =
            resolve_provider(config.compute_target, config.provider_override.as_deref())?;
        Ok(Self {
            kind: OfflineModelKind::Dolphin {
                model: config.model,
                tokens: config.tokens,
                compute_target: config.compute_target,
                provider_override: config.provider_override,
                provider,
                num_threads: config.num_threads,
            },
            sample_rate_hz: ASR_SAMPLE_RATE_HZ,
            max_samples: config.max_utterance_samples,
            samples: Vec::with_capacity(
                config
                    .max_utterance_samples
                    .min((ASR_SAMPLE_RATE_HZ as usize) * 5),
            ),
        })
    }

    fn build_recognizer(&self) -> Result<sherpa_onnx::OfflineRecognizer, AsrError> {
        let mut cfg = sherpa_onnx::OfflineRecognizerConfig::default();
        match &self.kind {
            OfflineModelKind::NemoCtc {
                model,
                tokens,
                compute_target,
                provider_override,
                provider,
                num_threads,
            } => {
                let resolved = resolve_provider(*compute_target, provider_override.as_deref())
                    .unwrap_or_else(|_| provider.clone());
                cfg.model_config.nemo_ctc.model = Some(model.to_string_lossy().into_owned());
                cfg.model_config.tokens = Some(tokens.to_string_lossy().into_owned());
                cfg.model_config.provider = Some(resolved);
                cfg.model_config.num_threads = *num_threads;
            }
            OfflineModelKind::Dolphin {
                model,
                tokens,
                compute_target,
                provider_override,
                provider,
                num_threads,
            } => {
                let resolved = resolve_provider(*compute_target, provider_override.as_deref())
                    .unwrap_or_else(|_| provider.clone());
                cfg.model_config.dolphin.model = Some(model.to_string_lossy().into_owned());
                cfg.model_config.tokens = Some(tokens.to_string_lossy().into_owned());
                cfg.model_config.provider = Some(resolved);
                cfg.model_config.num_threads = *num_threads;
            }
        }

        sherpa_onnx::OfflineRecognizer::create(&cfg).ok_or(AsrError::BackendCreateFailed)
    }
}

#[cfg(feature = "asr-sherpa-onnx")]
impl AsrBackend for SherpaOfflineCtc {
    fn push_audio(
        &mut self,
        pcm16: &[i16],
        sample_rate_hz: u32,
        _sink: &mut UpdateSink<'_>,
    ) -> Result<(), AsrError> {
        if sample_rate_hz != self.sample_rate_hz {
            return Err(AsrError::UnsupportedSampleRate {
                expected: self.sample_rate_hz,
                actual: sample_rate_hz,
            });
        }
        if pcm16.len() != ASR_FRAME_SAMPLES {
            return Err(AsrError::InvalidFrameLength {
                expected: ASR_FRAME_SAMPLES,
                actual: pcm16.len(),
            });
        }
        if self.samples.len().saturating_add(pcm16.len()) > self.max_samples {
            return Err(AsrError::MemoryBudgetExceeded {
                estimated: (self.samples.len() + pcm16.len()) * std::mem::size_of::<f32>(),
                budget: self.max_samples * std::mem::size_of::<f32>(),
            });
        }

        // Convert once into pre-reserved host buffer; decode happens once in `finish()`.
        self.samples.extend(
            pcm16
                .iter()
                .copied()
                .map(|sample| f32::from(sample) / 32_768.0),
        );
        Ok(())
    }

    fn cancel(&mut self) -> Result<(), AsrError> {
        self.samples.clear();
        Ok(())
    }

    fn finish(&mut self, sink: &mut UpdateSink<'_>) -> Result<(), AsrError> {
        if self.samples.is_empty() {
            return Ok(());
        }

        let recognizer = self.build_recognizer()?;
        let stream = recognizer.create_stream();
        stream.accept_waveform(self.sample_rate_hz as i32, &self.samples);
        recognizer.decode(&stream);

        if let Some(result) = stream.get_result() {
            let text = result.text.trim();
            if !text.is_empty() {
                sink(BackendTranscript {
                    text,
                    kind: TranscriptKind::Final,
                })?;
            }
        }

        self.samples.clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_sherpa_config_uses_constrained_cpu_settings() {
        let config =
            SherpaOnlineTransducerConfig::new("enc.onnx", "dec.onnx", "join.onnx", "tokens.txt");
        assert_eq!(config.provider, "cpu");
        assert_eq!(config.num_threads, 2);
        assert_eq!(config.batch_frames, 4);
        assert!(config.enable_endpoint);
        assert_eq!(config.decoding_method, "greedy_search");
    }

    #[test]
    fn accelerated_high_throughput_keeps_single_thread_and_larger_batch() {
        let config = SherpaOnlineTransducerConfig::with_target(
            "enc.onnx",
            "dec.onnx",
            "join.onnx",
            "tokens.txt",
            ComputeTarget::DirectMl,
            HardwareTier::HighThroughput,
        );
        assert_eq!(config.provider, "directml");
        assert_eq!(config.num_threads, 1);
        assert_eq!(config.batch_frames, 8);
    }

    #[test]
    fn rejects_excessive_backend_threads_before_loading_models() {
        let mut config = SherpaOnlineTransducerConfig::new("enc", "dec", "join", "tokens");
        config.num_threads = SHERPA_MAX_THREADS + 1;
        assert!(matches!(config.validate(), Err(AsrError::InvalidConfig(_))));
    }

    #[test]
    fn sample_rate_and_frame_contract_are_explicit() {
        assert_eq!(ASR_SAMPLE_RATE_HZ, 16_000);
        assert_eq!(ASR_FRAME_SAMPLES, 320);
        assert_eq!(MAX_TRANSCRIPT_BYTES, 512);
    }
}
