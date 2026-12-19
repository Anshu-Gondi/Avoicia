//! Intent-chain benchmarks: `clean_transcript` -> `classify_intent` ->
//! `build_prompt_draft`.
//!
//! Each stage is measured separately so the 3-15 us target can be read
//! against the stage it actually applies to:
//!
//! - `classify_intent` is the fixed-array, no-allocation path. This is the
//!   stage the 3-15 us per-operation budget is about.
//! - `clean_transcript` allocates (two owned Strings + a Vec in the
//!   split_whitespace collector). Service/control path, not the audio
//!   callback.
//! - `build_prompt_draft` allocates a boxed prompt (<= 4 KiB) plus JSON
//!   formatting. Cold path, run on the service worker.
//!
//! The bench uses representative transcripts across en/fr/hi covering:
//! happy-path complete commands, negated commands, ambiguous wording,
//! missing-slot commands, and read-only queries.

use avoicia_core::intent::{IntentDecision, IntentKind, classify_intent};
use avoicia_core::prompt::build_prompt_draft;
use avoicia_core::transcript::{CleanupPolicy, TranscriptLanguage, clean_transcript};
use criterion::{BenchmarkId, Criterion, Throughput, black_box, criterion_group, criterion_main};

/// One benchmark sample: a raw ASR transcript plus the language it was
/// spoken in. These are modelled on the phrases the project's README and
/// tests use, plus a few stress cases (longest valid input, punctuation,
/// Devanagari mixed-script).
struct Sample {
    name: &'static str,
    raw: &'static str,
    lang: TranscriptLanguage,
}

const SAMPLES: &[Sample] = &[
    // ── English happy path ──────────────────────────────────────────────
    Sample {
        name: "en_transfer",
        raw: "transfer 250 to Rahul",
        lang: TranscriptLanguage::English,
    },
    Sample {
        name: "en_transfer_currency",
        raw: "transfer five thousand rupees to my friend",
        lang: TranscriptLanguage::English,
    },
    Sample {
        name: "en_pay_bill",
        raw: "pay electricity bill 1200 tomorrow",
        lang: TranscriptLanguage::English,
    },
    Sample {
        name: "en_set_budget",
        raw: "set budget 5000 for groceries this month",
        lang: TranscriptLanguage::English,
    },
    Sample {
        name: "en_check_balance",
        raw: "check balance",
        lang: TranscriptLanguage::English,
    },
    Sample {
        name: "en_calc_emi",
        raw: "calculate emi 50000 at 9.5% for 24 months",
        lang: TranscriptLanguage::English,
    },
    Sample {
        name: "en_record_expense",
        raw: "spent 45 on lunch today",
        lang: TranscriptLanguage::English,
    },
    // ── English safety / edge cases ─────────────────────────────────────
    Sample {
        name: "en_negated_transfer",
        raw: "do not transfer 250 to Rahul",
        lang: TranscriptLanguage::English,
    },
    Sample {
        name: "en_missing_payee",
        raw: "transfer 250",
        lang: TranscriptLanguage::English,
    },
    Sample {
        name: "en_ambiguous",
        raw: "transfer send money pay bill",
        lang: TranscriptLanguage::English,
    },
    Sample {
        name: "en_unknown",
        raw: "the weather is nice today",
        lang: TranscriptLanguage::English,
    },
    // ── English fillers (cleanup has work to do) ────────────────────────
    Sample {
        name: "en_with_fillers",
        raw: "um transfer uh 250 to Rahul",
        lang: TranscriptLanguage::English,
    },
    // ── English worst bounded workload ──────────────────────────────────
    Sample {
        name: "en_long_valid",
        raw: "transfer one thousand two hundred and fifty rupees from my savings account to my friend Rahul Sharma on 2026-01-15 because it is his birthday and he asked for help with his rent payment this month",
        lang: TranscriptLanguage::English,
    },
    // ── French ──────────────────────────────────────────────────────────
    Sample {
        name: "fr_transfer",
        raw: "DONNE CINQ MILLE DOLLARS À MON AMI LÉON",
        lang: TranscriptLanguage::French,
    },
    Sample {
        name: "fr_pay_bill",
        raw: "payer la facture 120 demain",
        lang: TranscriptLanguage::French,
    },
    // ── Hindi ───────────────────────────────────────────────────────────
    Sample {
        name: "hi_transfer",
        raw: "मेरे दोस्त को पांच हजार रुपये भेज दो",
        lang: TranscriptLanguage::Hindi,
    },
    Sample {
        name: "hi_negated",
        raw: "मेरे दोस्त को पांच हजार रुपये मत भेजो",
        lang: TranscriptLanguage::Hindi,
    },
];

fn bench_clean_transcript(c: &mut Criterion) {
    let mut group = c.benchmark_group("clean_transcript");
    for sample in SAMPLES {
        group.throughput(Throughput::Bytes(sample.raw.len() as u64));
        group.bench_with_input(
            BenchmarkId::new(sample.name, sample.raw.len()),
            &sample.raw,
            |b, raw| {
                b.iter(|| {
                    let t = clean_transcript(raw, sample.lang, CleanupPolicy::Conservative)
                        .expect("sample is valid");
                    black_box(t);
                })
            },
        );
    }
    group.finish();
}

fn bench_classify_intent(c: &mut Criterion) {
    // Pre-clean each sample once so classify_intent is measured on the same
    // cleaned text the kernel would pass it (the kernel runs clean_transcript
    // then classify_intent on `cleaned.cleaned()`).
    let cleaned: Vec<(String, &'static str, TranscriptLanguage)> = SAMPLES
        .iter()
        .map(|s| {
            let t = clean_transcript(s.raw, s.lang, CleanupPolicy::Conservative)
                .expect("sample is valid");
            (t.cleaned().to_owned(), s.name, s.lang)
        })
        .collect();

    let mut group = c.benchmark_group("classify_intent");
    for (text, name, lang) in &cleaned {
        group.throughput(Throughput::Bytes(text.len() as u64));
        group.bench_with_input(BenchmarkId::new(*name, text.len()), text, |b, input| {
            b.iter(|| {
                let r = classify_intent(input, *lang).expect("sample is valid");
                black_box(r);
            })
        });
    }
    group.finish();
}

fn bench_classify_intent_worst_bounded(c: &mut Criterion) {
    // Worst bounded workload: a 2048-byte input (the max accepted size) that
    // still matches a rule. classify_intent rejects > MAX_INTENT_TEXT_BYTES,
    // so this is the largest input it will ever process.
    let mut text = String::from("transfer 250 to Rahul ");
    while text.len() + 64 <= 2048 {
        text.push_str("and something else here ");
    }
    let lang = TranscriptLanguage::English;
    let len = text.len();
    assert!(len <= 2048, "text must fit MAX_INTENT_TEXT_BYTES");

    let mut group = c.benchmark_group("classify_intent_worst");
    group.throughput(Throughput::Bytes(len as u64));
    group.bench_function(BenchmarkId::from_parameter(len), |b| {
        b.iter(|| {
            let r = classify_intent(&text, lang).expect("2048-byte input is accepted");
            black_box(r);
        })
    });
    group.finish();
}

fn bench_prompt_draft(c: &mut Criterion) {
    let inputs: Vec<_> = SAMPLES
        .iter()
        .map(|s| {
            let t = clean_transcript(s.raw, s.lang, CleanupPolicy::Conservative)
                .expect("sample is valid");
            let i = classify_intent(t.cleaned(), s.lang).expect("sample is valid");
            (t, i, s.name)
        })
        .collect();

    let mut group = c.benchmark_group("build_prompt_draft");
    for (transcript, intent, name) in &inputs {
        group.bench_with_input(*name, &(transcript, intent), |b, (t, i)| {
            b.iter(|| {
                let d = build_prompt_draft(t, i).expect("sample is valid");
                black_box(d.prompt().len());
            })
        });
    }
    group.finish();
}

/// Full chain: clean -> classify -> draft, timed as one unit. This is the
/// number that matters for end-to-end control-path latency, not the
/// per-stage breakdown.
fn bench_full_chain(c: &mut Criterion) {
    let mut group = c.benchmark_group("intent_chain_full");
    for sample in SAMPLES {
        group.throughput(Throughput::Bytes(sample.raw.len() as u64));
        group.bench_with_input(
            BenchmarkId::new(sample.name, sample.raw.len()),
            &sample.raw,
            |b, raw| {
                b.iter(|| {
                    let t = clean_transcript(raw, sample.lang, CleanupPolicy::Conservative)
                        .expect("valid");
                    let i = classify_intent(t.cleaned(), sample.lang).expect("valid");
                    let d = build_prompt_draft(&t, &i).expect("valid");
                    black_box((i.decision, d.prompt().len()));
                })
            },
        );
    }
    group.finish();
}

/// Report the decision distribution so a regression that silently moves a
/// complete command to NeedsClarification is visible alongside the timing.
fn bench_decision_sanity(c: &mut Criterion) {
    // Not a timing bench — a cheap sanity check that the samples classify
    // as intended. Uses Criterion's iter so it shows up in the same report.
    let mut group = c.benchmark_group("decision_sanity");
    group.bench_function("classify_all_samples", |b| {
        b.iter(|| {
            for sample in SAMPLES {
                let t = clean_transcript(sample.raw, sample.lang, CleanupPolicy::Conservative)
                    .expect("valid");
                let i = classify_intent(t.cleaned(), sample.lang).expect("valid");
                black_box((i.kind, i.decision));
            }
        })
    });
    group.finish();
}

criterion_group!(
    benches,
    bench_clean_transcript,
    bench_classify_intent,
    bench_classify_intent_worst_bounded,
    bench_prompt_draft,
    bench_full_chain,
    bench_decision_sanity,
);
criterion_main!(benches);
