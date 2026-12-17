//! postcard-based frame encoding and decoding.
//!
//! `postcard` uses varint encoding for integers and length prefixes, which
//! keeps small structured messages compact. The wire format is stable as of
//! postcard 1.0. Both sides must use the same Rust type definitions, since
//! field names are not stored on the wire.

use serde::{Serialize, de::DeserializeOwned};

use crate::{IpcError, MAX_FRAME_SIZE, Result};

/// Encode a value into a frame. Returns `FrameTooLarge` if the encoded
/// output exceeds `MAX_FRAME_SIZE`.
pub fn encode<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    let bytes = postcard::to_stdvec(value)?;
    if bytes.len() > MAX_FRAME_SIZE {
        return Err(IpcError::FrameTooLarge);
    }
    Ok(bytes)
}

/// Decode a frame into a value. The frame must be a complete postcard
/// encoding of `T`; trailing bytes are rejected.
pub fn decode<T: DeserializeOwned>(frame: &[u8]) -> Result<T> {
    let (value, remainder) = postcard::take_from_bytes::<T>(frame)?;
    if !remainder.is_empty() {
        return Err(IpcError::Transport(format!(
            "{} trailing bytes after postcard frame",
            remainder.len()
        )));
    }
    Ok(value)
}
