//! ASR thread.
//!
//! Owns the Sherpa-ONNX backend (400-980 MiB of model memory) and runs
//! `avoicia-core`'s deterministic transcript -> intent -> prompt chain on the
//! final text. The intent chain is not reimplemented here; it calls the
//! functions exposed by `avoicia-core`.

use crate::messages::{AsrMsg, EventSender};
use avoicia_ipc::protocol::EngineEvent;
use crossbeam_channel::Receiver;
use std::time::Duration;

pub fn asr_thread_main(asr_rx: Receiver<AsrMsg>, ev_tx: EventSender) {
    let mut active_lang: String = "en".to_string();
    let mut backend: Option<Box<dyn avoicia_core::asr::backend::AsrBackend>> = None;

    loop {
        let msg = match asr_rx.recv_timeout(Duration::from_millis(50)) {
            Ok(m) => m,
            Err(crossbeam_channel::RecvTimeoutError::Timeout) => continue,
            Err(crossbeam_channel::RecvTimeoutError::Disconnected) => return,
        };
        match msg {
            AsrMsg::SetLanguage { lang } => {
                active_lang = lang;
                // Release the previous model's memory now rather than waiting
                // for the next Transcribe. `take()` moves the Box out and
                // `drop` frees it, which also silences the dead-store warning.
                drop(backend.take());
            }
            AsrMsg::Transcribe { pcm } => {
                // Lazy backend creation on first Transcribe.
                if backend.is_none() {
                    match create_backend_for(&active_lang) {
                        Ok(b) => backend = Some(b),
                        Err(err) => {
                            let _ = ev_tx.send(EngineEvent::KernelError {
                                message: format!("ASR backend init failed: {err}"),
                            });
                            continue;
                        }
                    }
                }

                let t0 = std::time::Instant::now();
                let mut final_text = String::new();
                if let Some(ref mut b) = backend {
                    let mut sink = |item: avoicia_core::asr::backend::BackendTranscript<'_>| {
                        if matches!(item.kind, avoicia_core::asr::backend::TranscriptKind::Final)
                            && !item.text.is_empty()
                        {
                            final_text = item.text.to_owned();
                        }
                        Ok(())
                    };
                    // Push PCM in ASR_FRAME_SAMPLES chunks, pad the tail.
                    let mut pad = [0_i16; avoicia_core::asr::backend::ASR_FRAME_SAMPLES];
                    for chunk in pcm.chunks(avoicia_core::asr::backend::ASR_FRAME_SAMPLES) {
                        let slice: &[i16] = if chunk.len() == pad.len() {
                            chunk
                        } else {
                            pad.fill(0);
                            pad[..chunk.len()].copy_from_slice(chunk);
                            &pad
                        };
                        let _ = b.push_audio(
                            slice,
                            avoicia_core::asr::backend::ASR_SAMPLE_RATE_HZ,
                            &mut sink,
                        );
                    }
                    let _ = b.finish(&mut sink);
                }
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

                // Emit the final transcript first, so the UI shows the text
                // even if the intent chain rejects it.
                let _ = ev_tx.send(EngineEvent::FinalTranscript {
                    text: final_text.clone(),
                    elapsed_ms,
                });

                // Run avoicia-core's deterministic intent chain. No model
                // calls, no financial authorization -- classification only.
                if !final_text.trim().is_empty() {
                    if let Some(intent_ev) = run_intent_chain(&final_text, &active_lang) {
                        let _ = ev_tx.send(intent_ev);
                    }
                }
            }
            AsrMsg::Shutdown => {
                drop(backend.take());
                return;
            }
        }
    }
}

/// Run avoicia-core's deterministic transcript -> intent -> prompt chain.
///
/// Returns the `EngineEvent::IntentResult` to surface to the UI, or `None`
/// if cleanup or classification fails (the transcript is still shown; the
/// intent is simply unresolved). Never authorizes a mutation.
fn run_intent_chain(raw_text: &str, lang: &str) -> Option<EngineEvent> {
    use avoicia_core::intent::classify_intent;
    use avoicia_core::prompt::build_prompt_draft;
    use avoicia_core::transcript::{CleanupPolicy, TranscriptLanguage, clean_transcript};

    let transcript_lang = match lang {
        "fr" => TranscriptLanguage::French,
        "hi" => TranscriptLanguage::Hindi,
        _ => TranscriptLanguage::English,
    };

    let cleaned = clean_transcript(raw_text, transcript_lang, CleanupPolicy::Conservative).ok()?;
    let intent = classify_intent(cleaned.cleaned(), cleaned.language()).ok()?;

    // Build the draft so the control-plane interface validates the workflow
    // and status, matching the example's chain. The draft is not an approval.
    let _draft = build_prompt_draft(&cleaned, &intent);

    // Preserve the requires_approval derivation used by
    // avoicia-ui/src/transport.rs so the UI sees the same event shape.
    let decision_str = format!("{:?}", intent.decision);
    let requires_approval = decision_str.contains("Confirm") || decision_str.contains("Approval");

    Some(EngineEvent::IntentResult {
        kind: format!("{:?}", intent.kind),
        decision: decision_str,
        confidence: intent.confidence,
        requires_approval,
    })
}

fn create_backend_for(
    lang: &str,
) -> std::result::Result<Box<dyn avoicia_core::asr::backend::AsrBackend>, String> {
    use avoicia_core::asr::backend::*;
    let models_dir = std::env::var("AVOICIA_MODEL_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| std::path::PathBuf::from("sherpa_onnx_asr_model"));
    match lang {
        "fr" => {
            let base = models_dir.join("sherpa-onnx-streaming-zipformer-fr-2023-04-14");
            let cfg = SherpaOnlineTransducerConfig::new(
                base.join("encoder-epoch-29-avg-9-with-averaged-model.onnx"),
                base.join("decoder-epoch-29-avg-9-with-averaged-model.onnx"),
                base.join("joiner-epoch-29-avg-9-with-averaged-model.onnx"),
                base.join("tokens.txt"),
            );
            create_backend(AsrBackendConfig::SherpaOnnxOnlineTransducer(cfg))
                .map_err(|e| e.to_string())
        }
        "hi" => {
            let dolphin = models_dir.join("dolphin/model.int8.onnx");
            let cfg = if dolphin.is_file() {
                AsrBackendConfig::SherpaOnnxOfflineDolphin(SherpaOfflineDolphinConfig::new(
                    dolphin,
                    models_dir.join("dolphin/tokens.txt"),
                ))
            } else {
                AsrBackendConfig::SherpaOnnxOfflineNemoCtc(SherpaOfflineNemoCtcConfig::new(
                    models_dir.join("nemo-ctc/indicconformer-hi.int8.onnx"),
                    models_dir.join("nemo-ctc/indicconformer-tokens.txt"),
                ))
            };
            create_backend(cfg).map_err(|e| e.to_string())
        }
        _ => {
            let base = models_dir.join("sherpa-onnx-streaming-zipformer-en-2023-06-26");
            let cfg = SherpaOnlineTransducerConfig::new(
                base.join("encoder-epoch-99-avg-1-chunk-16-left-128.onnx"),
                base.join("decoder-epoch-99-avg-1-chunk-16-left-128.onnx"),
                base.join("joiner-epoch-99-avg-1-chunk-16-left-128.onnx"),
                base.join("tokens.txt"),
            );
            create_backend(AsrBackendConfig::SherpaOnnxOnlineTransducer(cfg))
                .map_err(|e| e.to_string())
        }
    }
}
