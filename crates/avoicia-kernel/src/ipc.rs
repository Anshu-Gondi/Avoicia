//! IPC send helper. Encodes an `EngineEvent` with postcard and writes it to
//! the UI connection.

use anyhow::Result;
use avoicia_ipc::Conn;
use avoicia_ipc::codec;
use avoicia_ipc::protocol::EngineEvent;

#[inline]
pub fn send_event(conn: &Conn, ev: &EngineEvent) -> Result<()> {
    let frame =
        codec::encode(ev).map_err(|e| anyhow::anyhow!("failed to encode EngineEvent: {e}"))?;
    conn.send(&frame)
        .map_err(|e| anyhow::anyhow!("IPC send failed: {e}"))
}
