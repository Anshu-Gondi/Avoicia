//! Criterion benchmark for the full IPC hop:
//!   codec::encode -> Conn::send -> Conn::try_recv -> codec::decode
//!
//! Runs over the in-process fipc loopback on supported desktop targets, and
//! over the Unix-domain-socket backend elsewhere, because the bench imports
//! the same `Conn`/`Listener` re-exports the crate itself uses.
//!
//! Target from the benchmark table: <= 200-300 us max per IPC hop.

use std::sync::OnceLock;
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput, black_box, criterion_group, criterion_main};

use avoicia_ipc::codec;
use avoicia_ipc::protocol::EngineEvent;
use avoicia_ipc::{Conn, Listener};

/// Representative `EngineEvent` payloads, sized roughly 100 B and 500 B so the
/// bench covers the range called out in the benchmark table.
fn sample_events() -> Vec<(&'static str, EngineEvent)> {
    vec![
        (
            "intent_result_100b",
            EngineEvent::IntentResult {
                kind: "open_application".to_string(),
                decision: "approve".to_string(),
                confidence: 0.93,
                requires_approval: false,
                draft_id: None,
                continuable: false,
            },
        ),
        (
            "final_transcript_500b",
            EngineEvent::FinalTranscript {
                text: "the quick brown fox jumps over the lazy dog ".repeat(10),
                elapsed_ms: 1234.5,
                appended: false,
            },
        ),
    ]
}

/// Bring up a connected listener/client pair over whichever backend is
/// compiled for this target.
fn connected_pair() -> (Listener, Conn, Conn) {
    let listener = Listener::create().expect("create listener");

    // `Listener::accept` blocks until a client connects, and `Conn::connect`
    // blocks until the listener accepts. Run accept on a helper thread so the
    // two sides rendezvous.
    let accept_handle = std::thread::spawn(move || {
        let mut listener = listener;
        let server = listener
            .accept(Duration::from_secs(5))
            .expect("accept client");
        (listener, server)
    });

    let client = Conn::connect(Duration::from_secs(5)).expect("connect client");
    let (listener, server) = accept_handle.join().expect("accept thread");

    (listener, server, client)
}

/// Keep the pair alive across the whole benchmark. Dropping the listener would
/// tear down the channel and subsequent benches would see `Disconnected`.
static PAIR: OnceLock<(Listener, Conn, Conn)> = OnceLock::new();

fn pair() -> &'static (Listener, Conn, Conn) {
    PAIR.get_or_init(connected_pair)
}

fn bench_ipc_roundtrip(c: &mut Criterion) {
    // Resolve before any timing starts.
    let (_listener, server, client) = pair();

    let mut group = c.benchmark_group("avoicia_ipc/roundtrip");
    group.sample_size(50);

    for (label, event) in sample_events() {
        let frame = codec::encode(&event).expect("encode sample event");
        group.throughput(Throughput::Bytes(frame.len() as u64));

        // Synthetic: encode only.
        group.bench_function(BenchmarkId::new("encode", label), |b| {
            b.iter(|| {
                let bytes = codec::encode(black_box(&event)).expect("encode");
                black_box(bytes);
            });
        });

        // Synthetic: decode only.
        group.bench_function(BenchmarkId::new("decode", label), |b| {
            b.iter(|| {
                let decoded: EngineEvent = codec::decode(black_box(&frame)).expect("decode");
                black_box(decoded);
            });
        });

        // Full hop: encode -> send -> try_recv -> decode.
        // `try_recv` is non-blocking and a fresh frame is already on the wire
        // from the matching `send`, so it succeeds on the first poll for both
        // backends. The fallback to `recv_timeout` guards against a scheduling
        // race so the bench never silently measures "no frame".
        group.bench_function(BenchmarkId::new("roundtrip", label), |b| {
            b.iter(|| {
                let bytes = codec::encode(black_box(&event)).expect("encode");
                client.send(&bytes).expect("send");
                let received = match server.try_recv().expect("try_recv") {
                    Some(frame) => frame,
                    None => server
                        .recv_timeout(Duration::from_millis(50))
                        .expect("recv after try_recv missed"),
                };
                let decoded: EngineEvent = codec::decode(black_box(&received)).expect("decode");
                black_box(decoded);
            });
        });
    }

    group.finish();
}

criterion_group!(benches, bench_ipc_roundtrip);
criterion_main!(benches);
