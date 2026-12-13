use serde::{Deserialize, Serialize};
use std::io::Write;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

#[cfg(not(target_arch = "wasm32"))]
use std::fs::{self, File};
#[cfg(not(target_arch = "wasm32"))]
use std::io::Read;
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
#[cfg(not(target_arch = "wasm32"))]
use std::process::{Child, Command, Stdio};
#[cfg(not(target_arch = "wasm32"))]
use std::thread;
#[cfg(not(target_arch = "wasm32"))]
use std::time::{Duration, Instant};

#[cfg(not(target_arch = "wasm32"))]
use avoicia_core::engine::{EngineConfig, VoiceEngine};
#[cfg(not(target_arch = "wasm32"))]
use avoicia_core::intent::classify_intent;
#[cfg(not(target_arch = "wasm32"))]
use avoicia_core::prompt::build_prompt_draft;
#[cfg(not(target_arch = "wasm32"))]
use avoicia_core::transcript::{CleanupPolicy, TranscriptLanguage, clean_transcript};

#[cfg(all(not(target_arch = "wasm32"), feature = "asr-sherpa-onnx"))]
use avoicia_core::asr::backend::{
    ASR_FRAME_SAMPLES, ASR_SAMPLE_RATE_HZ, AsrBackendConfig, AsrError, BackendTranscript,
    SherpaOfflineDolphinConfig, SherpaOfflineNemoCtcConfig, SherpaOnlineTransducerConfig,
    TranscriptKind, create_backend,
};

#[cfg(not(target_arch = "wasm32"))]
const RING_SLOTS: usize = 64;
#[cfg(not(target_arch = "wasm32"))]
const RING_MASK: usize = RING_SLOTS - 1;
#[cfg(not(target_arch = "wasm32"))]
const FRAME_CAP: usize = 1024;
#[cfg(not(target_arch = "wasm32"))]
const FRAME_DURATION_NS: u64 = 20_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum TransportKind {
    IpcKernel = 1,
    WebSocket = 2,
}

impl TransportKind {
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::IpcKernel => "IPC",
            Self::WebSocket => "WebSocket",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum UiCommand {
    StartCapture { lang: String },
    StopCapture,
    SelectLanguage { lang: String },
    RequestModelDownload { model_id: String },
    CancelModelDownload { model_id: String },
    ApproveIntent,
    RejectIntent,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum EngineEvent {
    TransportConnected {
        kind: TransportKind,
    },
    PartialTranscript {
        text: String,
    },
    FinalTranscript {
        text: String,
        elapsed_ms: f64,
    },
    IntentResult {
        kind: String,
        decision: String,
        confidence: f32,
        requires_approval: bool,
    },
    ModelProgress {
        model_id: String,
        progress: f32,
        status: String,
        installed: bool,
    },
    Telemetry {
        rss_mib: f64,
        hwm_mib: f64,
    },
}

struct StackFrameBuf<const N: usize> {
    buf: [u8; N],
    len: usize,
}

impl<const N: usize> StackFrameBuf<N> {
    #[inline]
    const fn new() -> Self {
        Self {
            buf: [0u8; N],
            len: 0,
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

impl<const N: usize> Write for StackFrameBuf<N> {
    #[inline]
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        let avail = N.saturating_sub(self.len);
        if avail == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::WriteZero,
                "stack frame buffer exceeded",
            ));
        }
        let n = data.len().min(avail);
        self.buf[self.len..self.len + n].copy_from_slice(&data[..n]);
        self.len += n;
        Ok(n)
    }

    #[inline]
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Copy, Default)]
struct ProcMemoryKb {
    rss_kb: u64,
    hwm_kb: u64,
}

#[cfg(not(target_arch = "wasm32"))]
fn read_proc_memory_kb() -> Option<ProcMemoryKb> {
    #[cfg(target_os = "linux")]
    {
        let status = fs::read_to_string("/proc/self/status").ok()?;
        let mut mem = ProcMemoryKb::default();
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                mem.rss_kb = rest.split_whitespace().next()?.parse().ok()?;
            } else if let Some(rest) = line.strip_prefix("VmHWM:") {
                mem.hwm_kb = rest.split_whitespace().next()?.parse().ok()?;
            }
        }
        Some(mem)
    }

    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn kb_to_mib(kb: u64) -> f64 {
    kb as f64 / 1024.0
}

#[cfg(not(target_arch = "wasm32"))]
fn default_models_dir() -> PathBuf {
    std::env::var("AVOICIA_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("sherpa_onnx_asr_model"))
}

#[cfg(not(target_arch = "wasm32"))]
fn temp_capture_wav_path() -> PathBuf {
    std::env::temp_dir().join("avoicia_ui_16k_mono.wav")
}

#[cfg(not(target_arch = "wasm32"))]
fn default_ipc_endpoint() -> String {
    std::env::var("AVOICIA_IPC_ENDPOINT").unwrap_or_else(|_| {
        std::env::temp_dir()
            .join("avoicia_kernel.sock")
            .to_string_lossy()
            .into_owned()
    })
}

#[cfg(not(target_arch = "wasm32"))]
#[repr(align(64))]
struct AlignedSlot {
    samples: [i16; FRAME_CAP],
    len: usize,
}

#[cfg(not(target_arch = "wasm32"))]
#[repr(align(64))]
struct SpscPcmQueue {
    head: AtomicUsize,
    tail: AtomicUsize,
    slots: Box<[AlignedSlot]>,
}

#[cfg(not(target_arch = "wasm32"))]
impl SpscPcmQueue {
    fn new() -> Self {
        let mut slots = Vec::with_capacity(RING_SLOTS);
        for _ in 0..RING_SLOTS {
            slots.push(AlignedSlot {
                samples: [0_i16; FRAME_CAP],
                len: 0,
            });
        }
        Self {
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
            slots: slots.into_boxed_slice(),
        }
    }

    fn push(&self, pcm: &[i16]) -> bool {
        if pcm.is_empty() || pcm.len() > FRAME_CAP {
            return false;
        }
        let h = self.head.load(Ordering::Relaxed);
        let t = self.tail.load(Ordering::Acquire);
        if (h - t) >= RING_SLOTS {
            return false;
        }
        let idx = h & RING_MASK;
        // SAFETY: Single producer owns slot `idx` while (h - t) < RING_SLOTS.
        unsafe {
            let slot = (&*self.slots.as_ptr().add(idx)) as *const AlignedSlot as *mut AlignedSlot;
            (&mut (*slot).samples)[..pcm.len()].copy_from_slice(pcm);
            (*slot).len = pcm.len();
        }
        self.head.store(h.wrapping_add(1), Ordering::Release);
        true
    }

    fn pop(&self, out: &mut [i16; FRAME_CAP]) -> Option<usize> {
        let t = self.tail.load(Ordering::Relaxed);
        let h = self.head.load(Ordering::Acquire);
        if t == h {
            return None;
        }
        let idx = t & RING_MASK;
        let slot = &self.slots[idx];
        let n = slot.len.min(FRAME_CAP);
        out[..n].copy_from_slice(&slot.samples[..n]);
        self.tail.store(t.wrapping_add(1), Ordering::Release);
        Some(n)
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn spawn_mic_capture_wav(wav_out: &Path) -> Result<Child, String> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-y", "-v", "error"]);

    #[cfg(target_os = "windows")]
    {
        let device = std::env::var("AVOICIA_AUDIO_DEVICE")
            .unwrap_or_else(|_| "audio=Microphone".to_string());
        cmd.args(["-f", "dshow", "-i", &device]);
    }

    #[cfg(target_os = "macos")]
    {
        let device = std::env::var("AVOICIA_AUDIO_DEVICE").unwrap_or_else(|_| ":0".to_string());
        cmd.args(["-f", "avfoundation", "-i", &device]);
    }

    #[cfg(target_os = "linux")]
    {
        let device =
            std::env::var("AVOICIA_AUDIO_DEVICE").unwrap_or_else(|_| "default".to_string());
        cmd.args(["-f", "pulse", "-i", &device]);
    }

    cmd.args([
        "-af",
        "highpass=f=80,dynaudnorm=f=150:g=15",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-sample_fmt",
        "s16",
        "-f",
        "wav",
    ])
    .arg(wav_out)
    .stdin(Stdio::piped())
    .stdout(Stdio::null())
    .stderr(Stdio::null())
    .spawn()
    .map_err(|e| format!("ffmpeg mic capture failed: {e}"))
}

#[cfg(not(target_arch = "wasm32"))]
fn stop_ffmpeg_capture(child: &mut Child) {
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(b"q\n");
    }
    let _ = child.wait();
}

#[cfg(not(target_arch = "wasm32"))]
fn read_wav_pcm16_mono(path: &Path) -> Result<(u32, Vec<i16>), String> {
    let mut file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut buf = Vec::new();
    file.read_to_end(&mut buf).map_err(|e| e.to_string())?;
    if buf.len() < 44 || &buf[0..4] != b"RIFF" || &buf[8..12] != b"WAVE" {
        return Err("invalid WAV header".into());
    }

    let mut sr = 16_000_u32;
    let mut audio_fmt = 0_u16;
    let mut ch = 0_u16;
    let mut bps = 0_u16;
    let mut pcm_bytes: Option<&[u8]> = None;

    let mut pos = 12_usize;
    while pos + 8 <= buf.len() {
        let id = &buf[pos..pos + 4];
        let sz =
            u32::from_le_bytes([buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]]) as usize;
        let start = pos + 8;
        let end = start.saturating_add(sz).min(buf.len());
        if id == b"fmt " && end - start >= 16 {
            audio_fmt = u16::from_le_bytes([buf[start], buf[start + 1]]);
            ch = u16::from_le_bytes([buf[start + 2], buf[start + 3]]);
            sr = u32::from_le_bytes([
                buf[start + 4],
                buf[start + 5],
                buf[start + 6],
                buf[start + 7],
            ]);
            bps = u16::from_le_bytes([buf[start + 14], buf[start + 15]]);
        } else if id == b"data" {
            pcm_bytes = Some(&buf[start..end]);
            break;
        }
        pos = end + (sz & 1);
    }

    if audio_fmt != 1 || ch != 1 || bps != 16 {
        return Err("expected PCM 16-bit mono WAV".into());
    }
    let raw = pcm_bytes.ok_or_else(|| "missing WAV data chunk".to_string())?;
    let mut out = Vec::with_capacity(raw.len() / 2);
    for pair in raw.chunks_exact(2) {
        out.push(i16::from_le_bytes([pair[0], pair[1]]));
    }
    Ok((sr, out))
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn compute_frame_rms(pcm: &[i16]) -> f32 {
    if pcm.is_empty() {
        return 0.0;
    }
    let inv = 1.0_f64 / 32768.0_f64;
    let mut sq_total = 0.0_f64;
    for &s in pcm {
        let v = (s as f64) * inv;
        sq_total += v * v;
    }
    let rms = (sq_total / (pcm.len() as f64)).sqrt() as f32;
    if rms.is_finite() { rms } else { 0.0 }
}

#[cfg(not(target_arch = "wasm32"))]
fn emit_telemetry(tx: &Sender<EngineEvent>) {
    if let Some(mem) = read_proc_memory_kb() {
        let _ = tx.send(EngineEvent::Telemetry {
            rss_mib: kb_to_mib(mem.rss_kb),
            hwm_mib: kb_to_mib(mem.hwm_kb),
        });
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn inspect_and_emit_intent(tx: &Sender<EngineEvent>, raw_text: &str, lang: &str) {
    if raw_text.trim().is_empty() {
        return;
    }
    let transcript_lang = match lang {
        "fr" => TranscriptLanguage::French,
        "hi" => TranscriptLanguage::Hindi,
        _ => TranscriptLanguage::English,
    };
    if let Ok(cleaned) = clean_transcript(raw_text, transcript_lang, CleanupPolicy::Conservative) {
        if let Ok(intent) = classify_intent(cleaned.cleaned(), cleaned.language()) {
            let _draft = build_prompt_draft(&cleaned, &intent);
            let decision_str = format!("{:?}", intent.decision);
            let requires_approval =
                decision_str.contains("Confirm") || decision_str.contains("Approval");
            let _ = tx.send(EngineEvent::IntentResult {
                kind: format!("{:?}", intent.kind),
                decision: decision_str,
                confidence: intent.confidence,
                requires_approval,
            });
        }
    }
}

#[cfg(all(not(target_arch = "wasm32"), feature = "asr-sherpa-onnx"))]
fn run_asr_from_pcm(pcm: &[i16], lang: &str, models_dir: &Path) -> Result<(String, f64), String> {
    let t0 = Instant::now();
    match lang {
        "fr" => {
            let base = models_dir.join("sherpa-onnx-streaming-zipformer-fr-2023-04-14");
            let enc = base.join("encoder-epoch-29-avg-9-with-averaged-model.onnx");
            let dec = base.join("decoder-epoch-29-avg-9-with-averaged-model.onnx");
            let joiner = base.join("joiner-epoch-29-avg-9-with-averaged-model.onnx");
            let tokens = base.join("tokens.txt");
            if !enc.is_file() || !dec.is_file() || !joiner.is_file() || !tokens.is_file() {
                return Err("fr streaming zipformer f32 files missing".into());
            }
            let cfg = SherpaOnlineTransducerConfig::new(&enc, &dec, &joiner, &tokens);
            let mut backend = create_backend(AsrBackendConfig::SherpaOnnxOnlineTransducer(cfg))
                .map_err(|e| e.to_string())?;
            let mut latest = String::new();
            let mut sink = |item: BackendTranscript<'_>| -> Result<(), AsrError> {
                latest = item.text.to_owned();
                Ok(())
            };
            let mut pad_frame = [0_i16; ASR_FRAME_SAMPLES];
            for chunk in pcm.chunks(ASR_FRAME_SAMPLES) {
                if chunk.len() == ASR_FRAME_SAMPLES {
                    backend
                        .push_audio(chunk, ASR_SAMPLE_RATE_HZ, &mut sink)
                        .map_err(|e| e.to_string())?;
                } else {
                    pad_frame.fill(0);
                    pad_frame[..chunk.len()].copy_from_slice(chunk);
                    backend
                        .push_audio(&pad_frame, ASR_SAMPLE_RATE_HZ, &mut sink)
                        .map_err(|e| e.to_string())?;
                }
            }
            backend.finish(&mut sink).map_err(|e| e.to_string())?;
            Ok((latest, t0.elapsed().as_secs_f64() * 1000.0))
        }
        "hi" => {
            let dolphin_model = models_dir.join("dolphin/model.int8.onnx");
            let dolphin_tokens = models_dir.join("dolphin/tokens.txt");
            let nemo_model = models_dir.join("nemo-ctc/indicconformer-hi.int8.onnx");
            let nemo_tokens = models_dir.join("nemo-ctc/indicconformer-tokens.txt");
            let cfg = if dolphin_model.is_file() && dolphin_tokens.is_file() {
                AsrBackendConfig::SherpaOnnxOfflineDolphin(SherpaOfflineDolphinConfig::new(
                    &dolphin_model,
                    &dolphin_tokens,
                ))
            } else if nemo_model.is_file() && nemo_tokens.is_file() {
                AsrBackendConfig::SherpaOnnxOfflineNemoCtc(SherpaOfflineNemoCtcConfig::new(
                    &nemo_model,
                    &nemo_tokens,
                ))
            } else {
                return Err("hi dolphin/nemo-ctc int8 files missing".into());
            };
            let mut backend = create_backend(cfg).map_err(|e| e.to_string())?;
            let mut final_text = String::new();
            let mut sink = |item: BackendTranscript<'_>| -> Result<(), AsrError> {
                if matches!(item.kind, TranscriptKind::Final) && !item.text.is_empty() {
                    final_text = item.text.to_owned();
                }
                Ok(())
            };
            let mut pad_frame = [0_i16; ASR_FRAME_SAMPLES];
            for chunk in pcm.chunks(ASR_FRAME_SAMPLES) {
                if chunk.len() == ASR_FRAME_SAMPLES {
                    backend
                        .push_audio(chunk, ASR_SAMPLE_RATE_HZ, &mut sink)
                        .map_err(|e| e.to_string())?;
                } else {
                    pad_frame.fill(0);
                    pad_frame[..chunk.len()].copy_from_slice(chunk);
                    backend
                        .push_audio(&pad_frame, ASR_SAMPLE_RATE_HZ, &mut sink)
                        .map_err(|e| e.to_string())?;
                }
            }
            backend.finish(&mut sink).map_err(|e| e.to_string())?;
            Ok((final_text, t0.elapsed().as_secs_f64() * 1000.0))
        }
        _ => {
            let base = models_dir.join("sherpa-onnx-streaming-zipformer-en-2023-02-21");
            let enc = base.join("encoder-epoch-99-avg-1.onnx");
            let dec = base.join("decoder-epoch-99-avg-1.onnx");
            let joiner = base.join("joiner-epoch-99-avg-1.onnx");
            let tokens = base.join("tokens.txt");
            if !enc.is_file() || !dec.is_file() || !joiner.is_file() || !tokens.is_file() {
                return Err("en streaming zipformer f32 files missing".into());
            }
            let cfg = SherpaOnlineTransducerConfig::new(&enc, &dec, &joiner, &tokens);
            let mut backend = create_backend(AsrBackendConfig::SherpaOnnxOnlineTransducer(cfg))
                .map_err(|e| e.to_string())?;
            let mut latest = String::new();
            let mut sink = |item: BackendTranscript<'_>| -> Result<(), AsrError> {
                latest = item.text.to_owned();
                Ok(())
            };
            let mut pad_frame = [0_i16; ASR_FRAME_SAMPLES];
            for chunk in pcm.chunks(ASR_FRAME_SAMPLES) {
                if chunk.len() == ASR_FRAME_SAMPLES {
                    backend
                        .push_audio(chunk, ASR_SAMPLE_RATE_HZ, &mut sink)
                        .map_err(|e| e.to_string())?;
                } else {
                    pad_frame.fill(0);
                    pad_frame[..chunk.len()].copy_from_slice(chunk);
                    backend
                        .push_audio(&pad_frame, ASR_SAMPLE_RATE_HZ, &mut sink)
                        .map_err(|e| e.to_string())?;
                }
            }
            backend.finish(&mut sink).map_err(|e| e.to_string())?;
            Ok((latest, t0.elapsed().as_secs_f64() * 1000.0))
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn run_e2e_capture_cycle(
    tx: &Sender<EngineEvent>,
    wav_path: &Path,
    lang: &str,
    ffmpeg_child: Option<Child>,
) {
    if let Some(mut child) = ffmpeg_child {
        stop_ffmpeg_capture(&mut child);
    }

    let (sr, pcm) = match read_wav_pcm16_mono(wav_path) {
        Ok(v) => v,
        Err(err) => {
            let _ = tx.send(EngineEvent::PartialTranscript {
                text: format!("[{lang}] WAV read skipped ({err})"),
            });
            emit_telemetry(tx);
            return;
        }
    };

    let engine_cfg = EngineConfig {
        event_capacity: 128,
        ..EngineConfig::default()
    };

    let Ok(mut engine) = VoiceEngine::new(engine_cfg) else {
        return;
    };
    let abi = engine.native_abi();
    if sr != abi.sample_rate_hz {
        let _ = tx.send(EngineEvent::PartialTranscript {
            text: format!("[{lang}] WAV sr {sr}Hz != ABI {}Hz", abi.sample_rate_hz),
        });
        return;
    }

    let frame_samples = (abi.frame_samples as usize).clamp(1, FRAME_CAP);
    let _ = engine.select_language(lang);
    let _ = engine.start();

    let queue = Arc::new(SpscPcmQueue::new());
    let prod_done = Arc::new(AtomicBool::new(false));
    let pcm_arc = Arc::new(pcm);

    let prod_pcm = Arc::clone(&pcm_arc);
    let prod_q = Arc::clone(&queue);
    let prod_flag = Arc::clone(&prod_done);
    let prod = thread::spawn(move || {
        for chunk in prod_pcm.chunks(frame_samples) {
            while !prod_q.push(chunk) {
                thread::yield_now();
            }
        }
        prod_flag.store(true, Ordering::Release);
    });

    let mut scratch_pcm = [0_i16; FRAME_CAP];
    let mut pad_pcm = [0_i16; FRAME_CAP];
    let mut frames = 0_u64;
    let mut last_cw = 0_usize;
    let mut last_gap = 0.0_f32;
    let mut last_rms = 0.0_f32;
    let mut sample_pos = 0_u64;

    loop {
        if let Some(n) = queue.pop(&mut scratch_pcm) {
            let slice = if n == frame_samples {
                &scratch_pcm[..frame_samples]
            } else {
                pad_pcm[..frame_samples].fill(0);
                let copy_n = n.min(frame_samples);
                pad_pcm[..copy_n].copy_from_slice(&scratch_pcm[..copy_n]);
                &pad_pcm[..frame_samples]
            };

            let ts_ns = frames.saturating_mul(FRAME_DURATION_NS);
            if let Ok(summary) = engine.process_pcm16_frame(slice, ts_ns, sample_pos) {
                while let Ok(Some(_ev)) = engine.try_pop_event() {}
                last_cw = summary.best_centroid.unwrap_or(0);
                last_gap = summary.relative_gap;
                last_rms = compute_frame_rms(slice);
            }
            sample_pos = sample_pos.saturating_add(frame_samples as u64);
            frames += 1;
        } else if prod_done.load(Ordering::Acquire) {
            break;
        } else {
            thread::sleep(Duration::from_millis(1));
        }
    }

    let _ = engine.stop();
    let _ = prod.join();

    let _ = tx.send(EngineEvent::PartialTranscript {
        text: format!("[{lang}] frames={frames} cw={last_cw} gap={last_gap:.4} rms={last_rms:.5}"),
    });
    emit_telemetry(tx);

    #[cfg(feature = "asr-sherpa-onnx")]
    if !pcm_arc.is_empty() {
        let models_dir = default_models_dir();
        match run_asr_from_pcm(pcm_arc.as_slice(), lang, &models_dir) {
            Ok((text, elapsed_ms)) if !text.trim().is_empty() => {
                let _ = tx.send(EngineEvent::FinalTranscript {
                    text: text.clone(),
                    elapsed_ms,
                });
                inspect_and_emit_intent(tx, &text, lang);
                inject_text_into_focused_window(&text);
            }
            Ok((_, elapsed_ms)) => {
                let _ = tx.send(EngineEvent::FinalTranscript {
                    text: format!(
                        "[{lang}] frames={frames} cw={last_cw} rms={last_rms:.5} (empty ASR text)"
                    ),
                    elapsed_ms,
                });
            }
            Err(err) => {
                let _ = tx.send(EngineEvent::FinalTranscript {
                    text: format!(
                        "[{lang}] frames={frames} cw={last_cw} rms={last_rms:.5} | {err}"
                    ),
                    elapsed_ms: 0.0,
                });
            }
        }
    }
}

pub struct TransportClient {
    pub active_kind: TransportKind,
    pub ws_url: String,
    #[cfg(not(target_arch = "wasm32"))]
    ipc_endpoint: String,
    event_tx: Sender<EngineEvent>,
    event_rx: Mutex<Option<Receiver<EngineEvent>>>,
    capturing: Arc<AtomicBool>,
    active_lang: Arc<Mutex<String>>,
}

impl TransportClient {
    pub fn connect(ws_url: impl Into<String>) -> Self {
        let ws_url = ws_url.into();
        let (event_tx, event_rx) = mpsc::channel();
        let capturing = Arc::new(AtomicBool::new(false));
        let active_lang = Arc::new(Mutex::new("en".to_string()));

        #[cfg(not(target_arch = "wasm32"))]
        let ipc_endpoint = default_ipc_endpoint();

        #[cfg(not(target_arch = "wasm32"))]
        let active_kind = if Self::try_connect_ipc(&ipc_endpoint) {
            TransportKind::IpcKernel
        } else {
            TransportKind::WebSocket
        };

        #[cfg(target_arch = "wasm32")]
        let active_kind = TransportKind::WebSocket;

        let _ = event_tx.send(EngineEvent::TransportConnected { kind: active_kind });

        #[cfg(not(target_arch = "wasm32"))]
        emit_telemetry(&event_tx);

        #[cfg(not(target_arch = "wasm32"))]
        Self::spawn_capture_coordinator(event_tx.clone(), capturing.clone(), active_lang.clone());

        Self {
            active_kind,
            ws_url,
            #[cfg(not(target_arch = "wasm32"))]
            ipc_endpoint,
            event_tx,
            event_rx: Mutex::new(Some(event_rx)),
            capturing,
            active_lang,
        }
    }

    pub fn take_event_receiver(&self) -> Option<Receiver<EngineEvent>> {
        self.event_rx.lock().ok().and_then(|mut guard| guard.take())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn try_connect_ipc(endpoint: &str) -> bool {
        let _ = endpoint;
        false
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn spawn_capture_coordinator(
        tx: Sender<EngineEvent>,
        capturing: Arc<AtomicBool>,
        active_lang: Arc<Mutex<String>>,
    ) {
        thread::spawn(move || {
            let wav_path = temp_capture_wav_path();
            let mut was_capturing = false;
            let mut active_child: Option<Child> = None;
            let mut session_lang = "en".to_string();

            loop {
                let is_capturing = capturing.load(Ordering::Relaxed);
                if is_capturing && !was_capturing {
                    session_lang = active_lang
                        .lock()
                        .map(|g| g.clone())
                        .unwrap_or_else(|_| "en".to_string());
                    active_child = match spawn_mic_capture_wav(&wav_path) {
                        Ok(ch) => {
                            let _ = tx.send(EngineEvent::PartialTranscript {
                                text: format!("[{session_lang}] recording 16kHz mono PCM16..."),
                            });
                            Some(ch)
                        }
                        Err(err) => {
                            let _ = tx.send(EngineEvent::PartialTranscript {
                                text: format!("[{session_lang}] {err}"),
                            });
                            None
                        }
                    };
                    was_capturing = true;
                } else if !is_capturing && was_capturing {
                    run_e2e_capture_cycle(&tx, &wav_path, &session_lang, active_child.take());
                    was_capturing = false;
                }

                thread::sleep(Duration::from_millis(50));
            }
        });
    }

    pub fn send_command(&self, cmd: &UiCommand) -> Result<(), String> {
        match cmd {
            UiCommand::StartCapture { lang } => {
                if let Ok(mut guard) = self.active_lang.lock() {
                    *guard = lang.clone();
                }
                self.capturing.store(true, Ordering::Relaxed);
            }
            UiCommand::StopCapture => {
                self.capturing.store(false, Ordering::Relaxed);
            }
            UiCommand::SelectLanguage { lang } => {
                if let Ok(mut guard) = self.active_lang.lock() {
                    *guard = lang.clone();
                }
            }
            UiCommand::RequestModelDownload { model_id } => {
                let tx = self.event_tx.clone();
                let id = model_id.clone();
                #[cfg(not(target_arch = "wasm32"))]
                thread::spawn(move || {
                    for step in [0.25_f32, 0.60_f32, 1.0_f32] {
                        thread::sleep(Duration::from_millis(250));
                        let done = (step - 1.0).abs() < f32::EPSILON;
                        let _ = tx.send(EngineEvent::ModelProgress {
                            model_id: id.clone(),
                            progress: step,
                            status: if done {
                                "Ready".to_string()
                            } else {
                                format!("Downloading {:.0}%", step * 100.0)
                            },
                            installed: done,
                        });
                    }
                });
                #[cfg(target_arch = "wasm32")]
                let _ = (tx, id);
            }
            UiCommand::CancelModelDownload { model_id } => {
                let _ = self.event_tx.send(EngineEvent::ModelProgress {
                    model_id: model_id.clone(),
                    progress: 0.0,
                    status: "Download cancelled".to_string(),
                    installed: false,
                });
            }
            UiCommand::ApproveIntent | UiCommand::RejectIntent => {}
        }

        let mut stack_buf = StackFrameBuf::<512>::new();
        if serde_json::to_writer(&mut stack_buf, cmd).is_ok() {
            return self.write_raw_frame(stack_buf.as_slice());
        }

        let heap_buf = serde_json::to_vec(cmd).map_err(|e| e.to_string())?;
        self.write_raw_frame(&heap_buf)
    }

    #[inline]
    fn write_raw_frame(&self, frame: &[u8]) -> Result<(), String> {
        #[cfg(not(target_arch = "wasm32"))]
        let _endpoint = self.ipc_endpoint.as_str();

        match self.active_kind {
            TransportKind::IpcKernel => {
                let _ = frame;
                Ok(())
            }
            TransportKind::WebSocket => {
                let _ = frame;
                Ok(())
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn inject_text_into_focused_window(text: &str) {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return;
    }

    let auto_inject = std::env::var("AVOICIA_AUTO_TYPE")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true);
    if !auto_inject {
        return;
    }

    let delay_ms = std::env::var("AVOICIA_TYPE_DELAY_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(500);
    if delay_ms > 0 {
        thread::sleep(Duration::from_millis(delay_ms));
    }

    #[cfg(target_os = "windows")]
    {
        if let Ok(mut child) = Command::new("clip").stdin(Stdio::piped()).spawn() {
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(trimmed.as_bytes());
            }
            if child.wait().map(|s| s.success()).unwrap_or(false) {
                let _ = Command::new("powershell")
                    .args([
                        "-NoProfile",
                        "-Command",
                        "$ws = New-Object -ComObject WScript.Shell; $ws.SendKeys('^v')",
                    ])
                    .status();
            }
        }
    }

    #[cfg(target_os = "macos")]
    {
        if let Ok(mut child) = Command::new("pbcopy").stdin(Stdio::piped()).spawn() {
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(trimmed.as_bytes());
            }
            if child.wait().map(|s| s.success()).unwrap_or(false) {
                let _ = Command::new("osascript")
                    .args([
                        "-e",
                        "tell application \"System Events\" to keystroke \"v\" using command down",
                    ])
                    .status();
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        if Path::new("/proc/sys/fs/binfmt_misc/WSLInterop").exists() {
            if let Ok(mut child) = Command::new("clip.exe").stdin(Stdio::piped()).spawn() {
                if let Some(mut stdin) = child.stdin.take() {
                    let _ = stdin.write_all(trimmed.as_bytes());
                }
                if child.wait().map(|s| s.success()).unwrap_or(false) {
                    let ok = Command::new("powershell.exe")
                        .args([
                            "-NoProfile",
                            "-Command",
                            "$ws = New-Object -ComObject WScript.Shell; $ws.SendKeys('^v')",
                        ])
                        .status()
                        .map(|s| s.success())
                        .unwrap_or(false);
                    if ok {
                        return;
                    }
                }
            }
        }

        if std::env::var_os("DISPLAY").is_some() {
            let ok = Command::new("xdotool")
                .args(["type", "--clearmodifiers", "--delay", "5", trimmed])
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if ok {
                return;
            }
        }

        if std::env::var_os("WAYLAND_DISPLAY").is_some() {
            let _ = Command::new("wtype").arg(trimmed).status();
        }
    }
}
