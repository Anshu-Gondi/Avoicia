// examples/live_voice_e2e.rs
// Captures live mic audio (or converts an input audio file) -> 16 kHz mono PCM 16-bit WAV,
// streams PCM 16-bit chunks through a pre-allocated SPSC ring, runs C DSP + VQ via
// `kinetib_voice::engine::VoiceEngine`, and runs streaming or offline ASR via
// `kinetib_voice::asr::backend` (`asr-sherpa-onnx`) plus intent/prompt inspection.

use anyhow::{bail, ensure, Context, Result};
#[cfg(feature = "asr-sherpa-onnx")]
use kinetib_voice::asr::backend::{
    create_backend, AsrBackendConfig, AsrError, BackendTranscript, SherpaOfflineDolphinConfig,
    SherpaOfflineNemoCtcConfig, SherpaOnlineTransducerConfig, TranscriptKind, ASR_FRAME_SAMPLES,
    ASR_SAMPLE_RATE_HZ,
};
use kinetib_voice::engine::{EngineConfig, VoiceEngine};
use kinetib_voice::fin_voice_codebooks::FIN_VOICE_CODEBOOK_FVCB;
use kinetib_voice::intent::classify_intent;
use kinetib_voice::prompt::build_prompt_draft;
use kinetib_voice::transcript::{clean_transcript, CleanupPolicy, TranscriptLanguage};
use std::env;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

const RING_SLOTS: usize = 64;
const RING_MASK: usize = RING_SLOTS - 1;
const FRAME_CAP: usize = 1024;
const FRAME_DURATION_NS: u64 = 20_000_000; // 20 ms at 16 kHz (320 samples)

#[derive(Debug, Clone, Copy, Default)]
struct ProcMemoryKb {
    rss_kb: u64,
    hwm_kb: u64,
}

fn read_proc_memory_kb() -> Option<ProcMemoryKb> {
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

fn kb_to_mib(kb: u64) -> f64 {
    kb as f64 / 1024.0
}

fn log_mem(stage: &str) {
    if let Some(mem) = read_proc_memory_kb() {
        println!(
            "[MEM] stage={stage} rss_mib={:.2} hwm_mib={:.2}",
            kb_to_mib(mem.rss_kb),
            kb_to_mib(mem.hwm_kb)
        );
    } else {
        println!("[MEM] stage={stage} rss_mib=na hwm_mib=na");
    }
}

#[repr(align(64))]
struct AlignedSlot {
    samples: [i16; FRAME_CAP],
    len: usize,
}

#[repr(align(64))]
struct SpscPcmQueue {
    head: AtomicUsize,
    tail: AtomicUsize,
    slots: Box<[AlignedSlot]>,
}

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

fn transcode_file_to_pcm16_wav(input: &Path, wav_out: &Path) -> Result<()> {
    let status = Command::new("ffmpeg")
        .args(["-y", "-v", "error", "-i"])
        .arg(input)
        .args([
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
        .status()
        .context("failed to run ffmpeg")?;
    ensure!(status.success(), "ffmpeg failed with status {status}");
    Ok(())
}

/// Interactive microphone capture: press Enter to start speaking, then press Enter again to stop.
/// Uses PulseAudio (`default`) via ffmpeg; adjust input device if your WSL/Linux setup uses another source.
fn record_mic_to_pcm16_wav(wav_out: &Path) -> Result<()> {
    println!(
        "Embedded .fvcb blob size: {} bytes",
        FIN_VOICE_CODEBOOK_FVCB.len()
    );
    println!("Press ENTER to start speaking...");
    let mut line = String::new();
    io::stdin().read_line(&mut line)?;

    let mut child = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "pulse",
            "-i",
            "default",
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
        .spawn()
        .context("failed to start ffmpeg microphone capture (-f pulse -i default)")?;

    println!("Recording (16 kHz mono PCM16)... Speak now, then press ENTER to stop.");
    io::stdout().flush()?;
    line.clear();
    io::stdin().read_line(&mut line)?;

    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(b"q\n");
    }
    let status = child
        .wait()
        .context("failed while waiting for ffmpeg mic capture")?;
    ensure!(status.success(), "ffmpeg mic capture exited with {status}");
    Ok(())
}

fn read_wav_pcm16_mono(path: &Path) -> Result<(u32, Vec<i16>)> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut buf = Vec::new();
    file.read_to_end(&mut buf)?;
    ensure!(
        buf.len() >= 44 && &buf[0..4] == b"RIFF" && &buf[8..12] == b"WAVE",
        "invalid WAV"
    );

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

    ensure!(
        audio_fmt == 1 && ch == 1 && bps == 16,
        "expected PCM 16-bit mono WAV"
    );
    let raw = pcm_bytes.context("missing WAV data chunk")?;
    let mut out = Vec::with_capacity(raw.len() / 2);
    for pair in raw.chunks_exact(2) {
        out.push(i16::from_le_bytes([pair[0], pair[1]]));
    }
    Ok((sr, out))
}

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
    if rms.is_finite() {
        rms
    } else {
        0.0
    }
}

#[cfg(feature = "asr-sherpa-onnx")]
fn resolve_remote_or_local_file(spec: &str, cache_subdir: &str) -> Result<PathBuf> {
    if !(spec.starts_with("https://") || spec.starts_with("http://")) {
        return Ok(PathBuf::from(spec));
    }

    let raw_name = spec
        .split('/')
        .next_back()
        .and_then(|s| s.split('?').next())
        .filter(|s| !s.is_empty())
        .context("could not extract file name from URL")?;

    let cache_dir = PathBuf::from("/tmp/kinetib_voice_models").join(cache_subdir);
    fs::create_dir_all(&cache_dir)?;
    let dest = cache_dir.join(raw_name);
    if dest.is_file() {
        return Ok(dest);
    }

    println!("Downloading {spec} -> {}", dest.display());
    let curl_ok = Command::new("curl")
        .args(["-fSL", "--progress-bar", "-o"])
        .arg(&dest)
        .arg(spec)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);

    if !curl_ok {
        let wget_status = Command::new("wget")
            .args(["-q", "--show-progress", "-O"])
            .arg(&dest)
            .arg(spec)
            .status()
            .context("failed to download model file with curl or wget")?;
        ensure!(
            wget_status.success(),
            "wget failed with status {wget_status}"
        );
    }

    Ok(dest)
}

#[cfg(feature = "asr-sherpa-onnx")]
fn run_streaming_transducer_asr(
    pcm: &[i16],
    encoder: &str,
    decoder: &str,
    joiner: &str,
    tokens: &str,
) -> Result<String> {
    log_mem("before_streaming_backend_init");
    let cfg = SherpaOnlineTransducerConfig::new(encoder, decoder, joiner, tokens);
    let mut backend = create_backend(AsrBackendConfig::SherpaOnnxOnlineTransducer(cfg))
        .map_err(|e| anyhow::anyhow!("failed to create SherpaOnlineTransducer: {e}"))?;
    log_mem("after_streaming_backend_init");

    let mut latest_text = String::new();
    let mut sink = |item: BackendTranscript<'_>| {
        match item.kind {
            TranscriptKind::Partial => print!("\r[ASR partial] {}", item.text),
            TranscriptKind::Final => println!("\r[ASR final]   {}", item.text),
        }
        let _ = io::stdout().flush();
        latest_text = item.text.to_owned();
        Ok(())
    };

    let mut pad_frame = [0_i16; ASR_FRAME_SAMPLES];
    for chunk in pcm.chunks(ASR_FRAME_SAMPLES) {
        if chunk.len() == ASR_FRAME_SAMPLES {
            backend
                .push_audio(chunk, ASR_SAMPLE_RATE_HZ, &mut sink)
                .map_err(|e| anyhow::anyhow!("push_audio failed: {e}"))?;
        } else {
            pad_frame.fill(0);
            pad_frame[..chunk.len()].copy_from_slice(chunk);
            backend
                .push_audio(&pad_frame, ASR_SAMPLE_RATE_HZ, &mut sink)
                .map_err(|e| anyhow::anyhow!("push_audio (tail) failed: {e}"))?;
        }
    }

    backend
        .finish(&mut sink)
        .map_err(|e| anyhow::anyhow!("finish failed: {e}"))?;
    log_mem("after_asr_infer");

    drop(backend);
    log_mem("after_backend_drop");

    Ok(latest_text)
}

#[cfg(feature = "asr-sherpa-onnx")]
fn run_offline_backend_asr(pcm: &[i16], cfg: AsrBackendConfig) -> Result<String> {
    log_mem("before_offline_backend_init");
    let mut backend = create_backend(cfg)
        .map_err(|e| anyhow::anyhow!("failed to create offline backend: {e}"))?;
    log_mem("after_offline_backend_init");

    let mut final_text = String::new();
    let mut sink = |item: BackendTranscript<'_>| -> Result<(), AsrError> {
        if matches!(item.kind, TranscriptKind::Final) && !item.text.is_empty() {
            println!("[ASR final]   {}", item.text);
            let _ = io::stdout().flush();
            final_text = item.text.to_owned();
        }
        Ok(())
    };

    let mut pad_frame = [0_i16; ASR_FRAME_SAMPLES];
    for chunk in pcm.chunks(ASR_FRAME_SAMPLES) {
        if chunk.len() == ASR_FRAME_SAMPLES {
            backend
                .push_audio(chunk, ASR_SAMPLE_RATE_HZ, &mut sink)
                .map_err(|e| anyhow::anyhow!("offline push_audio failed: {e}"))?;
        } else {
            pad_frame.fill(0);
            pad_frame[..chunk.len()].copy_from_slice(chunk);
            backend
                .push_audio(&pad_frame, ASR_SAMPLE_RATE_HZ, &mut sink)
                .map_err(|e| anyhow::anyhow!("offline push_audio (tail) failed: {e}"))?;
        }
    }

    backend
        .finish(&mut sink)
        .map_err(|e| anyhow::anyhow!("offline finish failed: {e}"))?;
    log_mem("after_asr_infer");

    drop(backend);
    log_mem("after_backend_drop");

    Ok(final_text)
}

fn inspect_transcript_accuracy(raw_text: &str, lang: &str) -> Result<()> {
    if raw_text.trim().is_empty() {
        println!("[INTENT] Skipped (empty transcript)");
        return Ok(());
    }
    let transcript_lang = match lang {
        "fr" => TranscriptLanguage::French,
        "hi" => TranscriptLanguage::Hindi,
        _ => TranscriptLanguage::English,
    };
    let cleaned = clean_transcript(raw_text, transcript_lang, CleanupPolicy::Conservative)
        .map_err(|e| anyhow::anyhow!("clean_transcript failed: {e}"))?;
    let intent = classify_intent(cleaned.cleaned(), cleaned.language())
        .map_err(|e| anyhow::anyhow!("classify_intent failed: {e}"))?;
    let draft = build_prompt_draft(&cleaned, &intent)
        .map_err(|e| anyhow::anyhow!("build_prompt_draft failed: {e}"))?;

    println!(
        "[INTENT] cleaned={:?} kind={:?} decision={:?} conf={:.3} mode={:?}",
        cleaned.cleaned(),
        intent.kind,
        intent.decision,
        intent.confidence,
        draft.mode()
    );
    Ok(())
}

fn main() -> Result<()> {
    // Usage:
    //   live_voice_e2e <input.mp3|mic> <en|fr|hi> <codebook_size> <encoder> <decoder> <joiner> <tokens>
    //   live_voice_e2e <input.mp3|mic> <en|fr|hi> <codebook_size> <nemo-ctc|dolphin> <model_url_or_path> <tokens_url_or_path>
    let args: Vec<String> = env::args().collect();
    if args.len() < 4 {
        bail!(
            "usage:\n  live_voice_e2e <input.mp3|mic> <en|fr|hi> <codebook_size> <encoder> <decoder> <joiner> <tokens>\n  live_voice_e2e <input.mp3|mic> <en|fr|hi> <codebook_size> <nemo-ctc|dolphin> <model_url_or_path> <tokens_url_or_path>"
        );
    }

    let source_arg = args[1].as_str();
    let lang = args[2].as_str();
    ensure!(
        matches!(lang, "en" | "fr" | "hi"),
        "unsupported language: {lang}"
    );
    let _codebook_size: usize = args[3].parse().context("invalid codebook_size")?;

    log_mem("baseline");

    let engine_cfg = EngineConfig {
        event_capacity: 128,
        ..EngineConfig::default()
    };

    // Validate engine & ABI once up front before capture.
    let probe_engine = VoiceEngine::new(engine_cfg)
        .map_err(|e| anyhow::anyhow!("failed to initialize VoiceEngine: {e}"))?;
    let abi = probe_engine.native_abi();
    let frame_samples = (abi.frame_samples as usize).min(FRAME_CAP);
    drop(probe_engine);

    let wav_path = PathBuf::from("/tmp/kinetib_e2e_16k_mono.wav");

    let t0 = Instant::now();
    if source_arg == "mic" || source_arg == "--mic" {
        record_mic_to_pcm16_wav(&wav_path)?;
    } else {
        transcode_file_to_pcm16_wav(Path::new(source_arg), &wav_path)?;
    }

    let (sr, pcm) = read_wav_pcm16_mono(&wav_path)?;
    ensure!(
        sr == abi.sample_rate_hz,
        "WAV sample rate {sr} != ABI {}",
        abi.sample_rate_hz
    );
    let pcm = Arc::new(pcm);

    let prod_done = Arc::new(AtomicBool::new(false));
    let queue = Arc::new(SpscPcmQueue::new());

    let prod_pcm = Arc::clone(&pcm);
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

    let cons_q = Arc::clone(&queue);
    let cons_flag = Arc::clone(&prod_done);
    let lang_owned = lang.to_owned();
    let cons = thread::spawn(move || -> Result<(u64, usize, f32, f32)> {
        let mut engine = VoiceEngine::new(engine_cfg)
            .map_err(|e| anyhow::anyhow!("VoiceEngine::new failed on consumer thread: {e}"))?;
        engine
            .select_language(&lang_owned)
            .map_err(|e| anyhow::anyhow!("select_language({lang_owned}) failed: {e}"))?;
        engine
            .start()
            .map_err(|e| anyhow::anyhow!("engine.start() failed: {e}"))?;

        let mut scratch_pcm = [0_i16; FRAME_CAP];
        let mut pad_pcm = [0_i16; FRAME_CAP];
        let mut frames = 0_u64;
        let mut last_cw = 0_usize;
        let mut last_gap = 0.0_f32;
        let mut last_rms = 0.0_f32;
        let mut sample_pos = 0_u64;

        loop {
            if let Some(n) = cons_q.pop(&mut scratch_pcm) {
                let slice = if n == frame_samples {
                    &scratch_pcm[..frame_samples]
                } else {
                    pad_pcm[..frame_samples].fill(0);
                    let copy_n = n.min(frame_samples);
                    pad_pcm[..copy_n].copy_from_slice(&scratch_pcm[..copy_n]);
                    &pad_pcm[..frame_samples]
                };

                let ts_ns = frames.saturating_mul(FRAME_DURATION_NS);
                let summary = engine
                    .process_pcm16_frame(slice, ts_ns, sample_pos)
                    .map_err(|e| anyhow::anyhow!("process_pcm16_frame failed: {e}"))?;

                // Drain feature and quantization events from the native queue.
                while let Some(_event) = engine
                    .try_pop_event()
                    .map_err(|e| anyhow::anyhow!("try_pop_event failed: {e}"))?
                {}

                last_cw = summary.best_centroid.unwrap_or(0);
                last_gap = summary.relative_gap;
                last_rms = compute_frame_rms(slice);
                sample_pos = sample_pos.saturating_add(frame_samples as u64);
                frames += 1;
            } else if cons_flag.load(Ordering::Acquire) {
                break;
            } else {
                thread::sleep(Duration::from_millis(1));
            }
        }

        engine
            .stop()
            .map_err(|e| anyhow::anyhow!("engine.stop() failed: {e}"))?;
        Ok((frames, last_cw, last_gap, last_rms))
    });

    let (frames_quantized, last_codeword, last_gap, last_rms) = cons
        .join()
        .map_err(|_| anyhow::anyhow!("consumer thread panicked"))??;
    prod.join()
        .map_err(|_| anyhow::anyhow!("producer thread panicked"))?;

    println!(
        "[E2E] lang={lang} sr={sr}Hz prep_ms={:.2} frames={frames_quantized} last_codeword={last_cw} last_gap={last_gap:.4} last_rms={last_rms:.5}",
        t0.elapsed().as_secs_f64() * 1000.0,
        last_cw = last_codeword
    );
    log_mem("after_dsp_vq");

    #[cfg(feature = "asr-sherpa-onnx")]
    if args.len() >= 8 {
        let t_asr = Instant::now();
        let transcript =
            run_streaming_transducer_asr(pcm.as_slice(), &args[4], &args[5], &args[6], &args[7])?;
        println!(
            "[ASR] elapsed_ms={:.2} transcript=\"{transcript}\"",
            t_asr.elapsed().as_secs_f64() * 1000.0
        );
        inspect_transcript_accuracy(&transcript, lang)?;
    } else if args.len() >= 7 {
        let kind_arg = args[4].as_str();
        ensure!(
            matches!(kind_arg, "nemo-ctc" | "dolphin"),
            "unsupported offline backend kind: {kind_arg} (expected nemo-ctc or dolphin)"
        );
        let model_path = resolve_remote_or_local_file(&args[5], kind_arg)?;
        let tokens_path = resolve_remote_or_local_file(&args[6], kind_arg)?;
        let backend_cfg = if kind_arg == "dolphin" {
            AsrBackendConfig::SherpaOnnxOfflineDolphin(SherpaOfflineDolphinConfig::new(
                model_path,
                tokens_path,
            ))
        } else {
            AsrBackendConfig::SherpaOnnxOfflineNemoCtc(SherpaOfflineNemoCtcConfig::new(
                model_path,
                tokens_path,
            ))
        };
        let t_asr = Instant::now();
        let transcript = run_offline_backend_asr(pcm.as_slice(), backend_cfg)?;
        println!(
            "[ASR] elapsed_ms={:.2} transcript=\"{transcript}\"",
            t_asr.elapsed().as_secs_f64() * 1000.0
        );
        inspect_transcript_accuracy(&transcript, lang)?;
    }

    log_mem("exit");
    Ok(())
}
