//! ASR thread.
//!
//! Owns the Sherpa-ONNX backend (400-980 MiB of model memory) and runs
//! `avoicia-core`'s deterministic transcript -> intent -> prompt chain on the
//! final text. The intent chain is not reimplemented here; it calls the
//! functions exposed by `avoicia-core`.
//!
//! Confirm-and-extract flow (`IntentKind::MakeList`):
//!   Transcribe -> FinalTranscript -> classify -> NeedsConfirmation
//!     -> park the cleaned transcript in `pending_list`
//!     -> DROP the ASR backend (the confirm step is a known idle window;
//!        list extraction is pure text and needs no model)
//!   Approve -> extract_list_items -> stream_list_items -> ListItem* + ListComplete
//!   Reject  -> discard the pending transcript
//!   Next Transcribe -> backend is None -> create_backend_for (reload)
//!
//! Continue-capture flow:
//!   `AsrMsg::Continue { sep }` sets `last_result.continue_mode`. The next
//!   `Transcribe` appends its cleaned text to `last_result.transcript` with
//!   `sep`, emits `FinalTranscript { appended: true }` with the combined
//!   text, re-runs the intent chain on the combined transcript, and rebuilds
//!   `pending_list` if the combined intent is still `MakeList`. Single-shot:
//!   the continue flag clears after the next Transcribe.

use crate::messages::{AsrMsg, EventSender};
use avoicia_ipc::protocol::{ContinueSep, EngineEvent};
use crossbeam_channel::Receiver;
use std::time::Duration;

/// The cleaned transcript parked between "kernel asked" and "user decided".
/// `Transcript` is `Clone` and bounded to 2 KiB by `clean_transcript`.
struct PendingList {
    transcript: avoicia_core::transcript::Transcript,
    draft_id: u64,
}

/// The last completed result, held so a `Continue` capture can append to it.
/// Cleared by any fresh `Transcribe` (that isn't a continue) or by `Reject`.
struct LastResult {
    transcript: avoicia_core::transcript::Transcript,
    intent_kind: avoicia_core::intent::IntentKind,
    /// Set by `AsrMsg::Continue { sep }`. Consumed on the next `Transcribe`.
    continue_mode: bool,
    /// The separator the UI chose for the pending continue. Only meaningful
    /// while `continue_mode` is true.
    continue_sep: ContinueSep,
}

pub fn asr_thread_main(asr_rx: Receiver<AsrMsg>, ev_tx: EventSender) {
    let mut active_lang: String = "en".to_string();
    let mut backend: Option<Box<dyn avoicia_core::asr::backend::AsrBackend>> = None;
    let mut pending_list: Option<PendingList> = None;
    let mut last_result: Option<LastResult> = None;
    let mut next_draft_id: u64 = 1;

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
            AsrMsg::Continue { sep } => {
                // Enter continue mode. If there is no last_result (e.g. the
                // user tapped Continue before any capture completed), the
                // flag is simply not set and the next Transcribe runs fresh.
                if let Some(last) = last_result.as_mut() {
                    last.continue_mode = true;
                    last.continue_sep = sep;
                }
            }
            AsrMsg::Transcribe { pcm } => {
                // Decide continue vs. fresh BEFORE running ASR, so the
                // fresh-capture path can clear pending_list first.
                let continuing = last_result.as_ref().map_or(false, |lr| lr.continue_mode);

                // A new non-continue utterance supersedes any un-resolved
                // pending draft. A continuing utterance reuses the pending
                // draft's transcript as the base for the re-classification.
                if !continuing {
                    pending_list = None;
                }

                // Lazy backend creation on first Transcribe, and reload after
                // an unload-on-approval.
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

                if continuing {
                    // ── Continue path ─────────────────────────────────────
                    // Append the new cleaned text to last_result.transcript
                    // with the separator the UI chose. Then re-classify on
                    // the combined transcript and emit fresh events.
                    let Some(last) = last_result.as_ref() else {
                        // continue_mode was set but last_result was cleared
                        // in between (e.g. by a Reject). Fall back to fresh.
                        let _ = ev_tx.send(EngineEvent::FinalTranscript {
                            text: final_text.clone(),
                            elapsed_ms,
                            appended: false,
                        });
                        continue;
                    };

                    let sep_str = match last.continue_sep {
                        ContinueSep::Comma => ", ",
                        ContinueSep::Space => " ",
                    };

                    // Clean the new utterance with the same language policy.
                    let transcript_lang = match active_lang.as_str() {
                        "fr" => avoicia_core::transcript::TranscriptLanguage::French,
                        "hi" => avoicia_core::transcript::TranscriptLanguage::Hindi,
                        _ => avoicia_core::transcript::TranscriptLanguage::English,
                    };
                    let new_cleaned = avoicia_core::transcript::clean_transcript(
                        &final_text,
                        transcript_lang,
                        avoicia_core::transcript::CleanupPolicy::Conservative,
                    );
                    let combined = match new_cleaned {
                        Ok(new_tr) if !new_tr.cleaned().is_empty() => {
                            // Append helper from cleanup.rs: joins raw and
                            // cleaned with `sep`, preserving language.
                            last.transcript.append(new_tr.cleaned(), sep_str)
                        }
                        _ => {
                            // Empty or failed clean — nothing to append.
                            // Emit the previous transcript unchanged with
                            // appended: false so the UI doesn't think it
                            // changed.
                            let _ = ev_tx.send(EngineEvent::FinalTranscript {
                                text: last.transcript.cleaned().to_string(),
                                elapsed_ms,
                                appended: false,
                            });
                            // Clear continue_mode so a retry doesn't re-enter
                            // this path with an empty append.
                            if let Some(last_mut) = last_result.as_mut() {
                                last_mut.continue_mode = false;
                            }
                            continue;
                        }
                    };

                    // Emit the combined transcript. The UI replaces the
                    // transcript string (it's the full combined text), and
                    // the `appended: true` flag lets it label/animate the
                    // event as a continuation.
                    let _ = ev_tx.send(EngineEvent::FinalTranscript {
                        text: combined.cleaned().to_string(),
                        elapsed_ms,
                        appended: true,
                    });

                    // Re-run the intent chain on the combined transcript.
                    if let Some((intent_ev, cleaned, kind, is_make_list)) =
                        run_intent_chain_on_transcript(&combined, next_draft_id)
                    {
                        if is_make_list {
                            pending_list = Some(PendingList {
                                transcript: cleaned.clone(),
                                draft_id: next_draft_id,
                            });
                            next_draft_id = next_draft_id.wrapping_add(1);
                            drop(backend.take());
                        } else {
                            pending_list = None;
                        }
                        let _ = ev_tx.send(intent_ev);

                        // Update last_result to the combined transcript so
                        // another Continue chains. Single-shot: clear the
                        // continue_mode flag.
                        if let Some(last_mut) = last_result.as_mut() {
                            last_mut.transcript = combined;
                            last_mut.intent_kind = kind;
                            last_mut.continue_mode = false;
                        }
                    } else {
                        // Re-classify failed (empty transcript or classify
                        // error). Clear continue_mode and keep the last
                        // transcript so a later Continue can still append.
                        if let Some(last_mut) = last_result.as_mut() {
                            last_mut.transcript = combined;
                            last_mut.continue_mode = false;
                        }
                    }
                } else {
                    // ── Fresh capture path ────────────────────────────────
                    let _ = ev_tx.send(EngineEvent::FinalTranscript {
                        text: final_text.clone(),
                        elapsed_ms,
                        appended: false,
                    });

                    if !final_text.trim().is_empty() {
                        if let Some((intent_ev, cleaned, kind, is_make_list)) =
                            run_intent_chain(&final_text, &active_lang, next_draft_id)
                        {
                            if is_make_list {
                                pending_list = Some(PendingList {
                                    transcript: cleaned.clone(),
                                    draft_id: next_draft_id,
                                });
                                next_draft_id = next_draft_id.wrapping_add(1);
                                // Unload the ASR model while waiting for
                                // approval: the confirm step is a known
                                // idle point, and the list extraction is
                                // pure text (no model).
                                drop(backend.take());
                            } else {
                                pending_list = None;
                            }
                            let _ = ev_tx.send(intent_ev);

                            // Park last_result so a Continue can append.
                            last_result = Some(LastResult {
                                transcript: cleaned,
                                intent_kind: kind,
                                continue_mode: false,
                                continue_sep: ContinueSep::Space, // default
                            });
                        } else {
                            // Intent chain failed — keep a transcript for
                            // continuation but mark the intent Unknown.
                            last_result = None;
                        }
                    } else {
                        // Empty transcript — clear last_result so a stray
                        // Continue doesn't append to stale text.
                        last_result = None;
                    }
                }
            }
            AsrMsg::Approve { draft_id } => {
                let Some(pending) = pending_list.take() else {
                    // Nothing pending — stale approval, ignore.
                    continue;
                };
                if let Some(requested) = draft_id {
                    if requested != pending.draft_id {
                        // Stale approval for a superseded draft. Re-park
                        // rather than drop it.
                        pending_list = Some(pending);
                        continue;
                    }
                }
                emit_list(&ev_tx, &pending.transcript, pending.draft_id);
                // Keep last_result as-is: a Continue after ListComplete
                // appends to the same transcript, which is the point of
                // the list continuation feature.
            }
            AsrMsg::Reject { draft_id } => {
                if let Some(pending) = pending_list.as_ref() {
                    if draft_id.map_or(true, |id| id == pending.draft_id) {
                        pending_list = None;
                    }
                }
                // Clear last_result so a subsequent Continue can't resurrect
                // the rejected draft.
                last_result = None;
            }
            AsrMsg::ClearTranscript => {
                // Drop the pending list and the last-result transcript. A later
                // Continue won't append to stale text — `continue_mode` on a missing
                // `last_result` is a no-op, so the next capture runs fresh.
                pending_list = None;
                last_result = None;
                // Backend stays loaded: clearing the UI shouldn't force a reload on
                // the next capture.
            }
            AsrMsg::Shutdown => {
                drop(backend.take());
                return;
            }
        }
    }
}

/// Stream the extracted list items token-by-token over the event channel.
///
/// Emits `ListItem { index, text: cumulative_prefix, done }` for each token,
/// then one `ListComplete { count, truncated }`. The UI replaces row `index`'s
/// text with each cumulative prefix rather than appending.
fn emit_list(
    ev_tx: &EventSender,
    transcript: &avoicia_core::transcript::Transcript,
    draft_id: u64,
) {
    use avoicia_core::transcript::{extract_list_items, stream_list_items};

    let ex = extract_list_items(transcript);
    if ex.items.is_empty() {
        let _ = ev_tx.send(EngineEvent::ListComplete {
            count: 0,
            truncated: false,
        });
        return;
    }

    // `stream_list_items` takes a callback and yields cumulative prefixes;
    // clone the sender for the closure (Sender is cheap to clone).
    let list_tx = ev_tx.clone();
    stream_list_items(&ex.items, |index, text, is_last| {
        let _ = list_tx.send(EngineEvent::ListItem {
            index,
            text: text.to_string(),
            done: is_last,
        });
    });

    let _ = ev_tx.send(EngineEvent::ListComplete {
        count: ex.items.len() as u32,
        truncated: ex.truncated,
    });
    let _ = draft_id; // reserved for future draft correlation in ListComplete
}

/// Run avoicia-core's deterministic transcript -> intent -> prompt chain on
/// a raw utterance. Returns `(event, cleaned, kind, is_make_list)`:
/// - `event` is the `EngineEvent::IntentResult` to surface to the UI.
/// - `cleaned` is parked for the `MakeList` approve path.
/// - `kind` is stored on `last_result.intent_kind` for continuation.
/// - `is_make_list` is true when kind == MakeList and requires_approval —
///   the caller parks the transcript and unloads the backend.
///
/// Returns `None` if cleanup or classification fails (the transcript is
/// still shown; the intent is simply unresolved). Never authorizes a mutation.
fn run_intent_chain(
    raw_text: &str,
    lang: &str,
    draft_id: u64,
) -> Option<(
    EngineEvent,
    avoicia_core::transcript::Transcript,
    avoicia_core::intent::IntentKind,
    bool,
)> {
    use avoicia_core::intent::IntentKind;
    use avoicia_core::intent::classify_intent;
    use avoicia_core::transcript::{CleanupPolicy, TranscriptLanguage, clean_transcript};

    let transcript_lang = match lang {
        "fr" => TranscriptLanguage::French,
        "hi" => TranscriptLanguage::Hindi,
        _ => TranscriptLanguage::English,
    };

    let cleaned = clean_transcript(raw_text, transcript_lang, CleanupPolicy::Conservative).ok()?;
    let intent = classify_intent(cleaned.cleaned(), cleaned.language()).ok()?;

    let ev = build_intent_event(&intent, draft_id);
    let is_make_list = matches!(intent.kind, IntentKind::MakeList) && ev_requires_approval(&ev);
    Some((ev, cleaned, intent.kind, is_make_list))
}

/// Same as `run_intent_chain` but takes an already-cleaned `Transcript`.
/// Used by the continue path where the combined transcript is already built.
fn run_intent_chain_on_transcript(
    transcript: &avoicia_core::transcript::Transcript,
    draft_id: u64,
) -> Option<(
    EngineEvent,
    avoicia_core::transcript::Transcript,
    avoicia_core::intent::IntentKind,
    bool,
)> {
    use avoicia_core::intent::IntentKind;
    use avoicia_core::intent::classify_intent;

    let intent = classify_intent(transcript.cleaned(), transcript.language()).ok()?;

    let ev = build_intent_event(&intent, draft_id);
    let is_make_list = matches!(intent.kind, IntentKind::MakeList) && ev_requires_approval(&ev);
    Some((ev, transcript.clone(), intent.kind, is_make_list))
}

/// Build the `IntentResult` event from a classified intent. Shared by both
/// the fresh and continue paths.
fn build_intent_event(intent: &avoicia_core::intent::IntentResult, draft_id: u64) -> EngineEvent {
    use avoicia_core::intent::IntentKind;

    // Preserve the requires_approval derivation used by
    // avoicia-ui/src/transport.rs so the UI sees the same event shape.
    let decision_str = format!("{:?}", intent.decision);
    let requires_approval = decision_str.contains("Confirm") || decision_str.contains("Approval");
    let is_make_list = matches!(intent.kind, IntentKind::MakeList) && requires_approval;

    // `continuable` is true for MakeList (always) and for any intent whose
    // `missing_slots` is non-empty (a Continue can fill the missing slot).
    // Financial intents with all slots filled are NOT continuable — a
    // Continue there would be ambiguous (is it a second action or a slot
    // fill?).
    let continuable = is_make_list || !intent.missing_slots.is_empty();

    EngineEvent::IntentResult {
        kind: format!("{:?}", intent.kind),
        decision: decision_str,
        confidence: intent.confidence,
        requires_approval,
        draft_id: if is_make_list { Some(draft_id) } else { None },
        continuable,
    }
}

fn ev_requires_approval(ev: &EngineEvent) -> bool {
    matches!(
        ev,
        EngineEvent::IntentResult {
            requires_approval: true,
            ..
        }
    )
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
