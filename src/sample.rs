//! EIRE instrument/sample headers and zero-allocation signed PCM views.
//!
//! The Thumb note-on routine reads a 124-byte (`0x7C`) instrument header:
//! the signed 8-bit PCM data follows immediately at `instrument + 0x7C`.
//! Verified header fields are:
//! - `+0..+4`: `length: u32` (PCM length in samples)
//! - `+4..+8`: `loop_start: u32` (loop start offset in samples)
//! - `+8..+12`: `loop_length: u32` (0 if unlooped, else loop length in samples)
//! - `+12`: envelope/volume byte copied to the voice
//! - `+13`: pan byte, decoded by the driver as `(byte >> 1) - 64`
//! - `+14`: signed pitch-offset byte
//! - `+15`: auxiliary byte copied to the voice

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use crate::error::{Error, Result};

/// Size of a native EIRE instrument header in bytes (`0x7C`).
pub const ENGINE_SW_HEADER_SIZE: usize = 124;

/// Loop playback mode for an EIRE sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum EngineSwLoopMode {
    /// One-shot sample; at the end the voice is marked finished.
    #[default]
    None,
    /// Forward loop; on reaching the end the position wraps by `loop_length`.
    Forward,
}

/// Parsed prefix of the 124-byte native EIRE instrument header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EngineSwSampleHeader {
    /// PCM length in samples.
    pub length: u32,
    /// Loop start offset in samples.
    pub loop_start: u32,
    /// Loop length in samples (0 if unlooped).
    pub loop_length: u32,
    /// Envelope/volume byte at `+12`.
    pub vol_default: u8,
    /// Pan value decoded as `(byte >> 1) - 64`, in `-64..=63`.
    pub pan_default: i8,
    /// Signed pitch-offset byte at `+14`.
    pub pitch_offset: i8,
    /// Auxiliary byte at `+15`.
    pub aux: u8,
}

impl EngineSwSampleHeader {
    /// Parse an EIRE instrument header from `data` (at least 16 bytes are
    /// inspected; a full header is [`ENGINE_SW_HEADER_SIZE`] bytes).
    pub fn parse(data: &[u8]) -> Result<Self> {
        if data.len() < 16 {
            return Err(Error::UnexpectedEof);
        }
        let length = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        let loop_start = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
        let loop_length = u32::from_le_bytes([data[8], data[9], data[10], data[11]]);
        if loop_length > length {
            return Err(Error::InvalidLoopRange {
                loop_length,
                pcm_length: length as usize,
            });
        }
        Ok(Self {
            length,
            loop_start,
            loop_length,
            vol_default: data[12],
            pan_default: ((data[13] >> 1) as i16 - 64) as i8,
            pitch_offset: data[14] as i8,
            aux: data[15],
        })
    }

    /// Loop mode implied by this header (`Forward` iff `loop_length > 0`).
    #[inline]
    #[must_use]
    pub const fn loop_mode(&self) -> EngineSwLoopMode {
        if self.loop_length > 0 {
            EngineSwLoopMode::Forward
        } else {
            EngineSwLoopMode::None
        }
    }
}

/// Borrowed zero-allocation view of an EIRE signed 8-bit PCM sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EngineSwSampleView<'a> {
    /// Sample identifier.
    pub id: u32,
    /// Base playback frequency in Hz.
    pub base_freq: u32,
    /// Default volume byte.
    pub vol_default: u8,
    /// Default pan in `-64..=64`.
    pub pan_default: i8,
    /// Loop mode.
    pub loop_mode: EngineSwLoopMode,
    /// Loop length in samples (0 if unlooped).
    pub loop_length: u32,
    /// Signed 8-bit PCM samples as laid out in ROM.
    pub pcm_i8: &'a [i8],
}

impl<'a> EngineSwSampleView<'a> {
    /// Wrap signed 8-bit PCM directly without heap allocation.
    #[must_use]
    pub const fn from_signed_pcm(id: u32, base_freq: u32, pcm_i8: &'a [i8]) -> Self {
        Self {
            id,
            base_freq,
            vol_default: 64,
            pan_default: 0,
            loop_mode: EngineSwLoopMode::None,
            loop_length: 0,
            pcm_i8,
        }
    }
}

/// Owned EIRE sample (`alloc` only).
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct EngineSwSample {
    /// Sample identifier.
    pub id: u32,
    /// Base playback frequency in Hz.
    pub base_freq: u32,
    /// Default volume byte.
    pub vol_default: u8,
    /// Default pan in `-64..=64`.
    pub pan_default: i8,
    /// Loop mode.
    pub loop_mode: EngineSwLoopMode,
    /// Loop length in samples.
    pub loop_length: u32,
    /// Owned signed 8-bit PCM.
    pub pcm_i8: Vec<i8>,
}

#[cfg(feature = "alloc")]
impl EngineSwSample {
    /// Parse an owned EIRE sample from a blob (124-byte header + PCM).
    pub fn parse_blob(id: u32, blob: &[u8]) -> Result<Self> {
        if blob.len() < ENGINE_SW_HEADER_SIZE {
            return Err(Error::UnexpectedEof);
        }
        let hdr = EngineSwSampleHeader::parse(blob)?;
        let payload = &blob[ENGINE_SW_HEADER_SIZE..];
        let pcm_len = (hdr.length as usize).min(payload.len());
        let pcm_i8: Vec<i8> = payload[..pcm_len].iter().map(|&b| b as i8).collect();
        let loop_length = hdr.loop_length.min(pcm_len as u32);
        let loop_mode = if loop_length > 0 {
            EngineSwLoopMode::Forward
        } else {
            EngineSwLoopMode::None
        };
        Ok(Self {
            id,
            base_freq: 0,
            vol_default: hdr.vol_default,
            pan_default: hdr.pan_default,
            loop_mode,
            loop_length,
            pcm_i8,
        })
    }

    /// Borrow this owned sample as a zero-allocation view.
    #[must_use]
    pub fn as_view(&self) -> EngineSwSampleView<'_> {
        EngineSwSampleView {
            id: self.id,
            base_freq: self.base_freq,
            vol_default: self.vol_default,
            pan_default: self.pan_default,
            loop_mode: self.loop_mode,
            loop_length: self.loop_length,
            pcm_i8: &self.pcm_i8,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_header_parse() {
        let mut blob = [0u8; ENGINE_SW_HEADER_SIZE + 4];
        blob[0..4].copy_from_slice(&4u32.to_le_bytes());
        blob[8..12].copy_from_slice(&2u32.to_le_bytes());
        blob[12] = 32;
        blob[13] = 128; // (128 >> 1) - 64 = 0
        blob[14] = (-2i8) as u8;
        blob[ENGINE_SW_HEADER_SIZE..].copy_from_slice(&[0, 127, 128, 255]);
        let hdr = EngineSwSampleHeader::parse(&blob).unwrap();
        assert_eq!(hdr.length, 4);
        assert_eq!(hdr.loop_length, 2);
        assert_eq!(hdr.loop_mode(), EngineSwLoopMode::Forward);
        assert_eq!(hdr.pan_default, 0);
        assert_eq!(hdr.pitch_offset, -2);
        #[cfg(feature = "alloc")]
        {
            let sample = EngineSwSample::parse_blob(7, &blob).unwrap();
            assert_eq!(sample.pcm_i8, alloc::vec![0, 127, -128, -1]);
        }
    }
}
