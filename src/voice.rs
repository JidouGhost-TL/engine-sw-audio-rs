//! EIRE voice/channel state mirroring the ARM IWRAM voice structure.
//!
//! The ARM mixer voice occupies three consecutive `0x4C`-byte blocks in the
//! channel array. Its mixing fields (relative to the Thumb voice base) are:
//! - `+0x30`: `loop_length` (loop length in samples)
//! - `+0x34`: `vol_right` (stereo right volume)
//! - `+0x38`: `vol_left` (stereo left / mono volume)
//! - `+0x3C`: sample end (modeled here by the PCM slice length)
//! - `+0x40`: `frac` (16-bit fractional phase, stored with `strh`)
//! - `+0x44`: `inc` (32-bit Q16.16 phase increment)
//! - `+0x48`: `pos` (sample position, a pointer in ARM)

use crate::sample::EngineSwLoopMode;

/// Which ARM handler a voice dispatches to in the mixer chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum EngineSwHandler {
    /// Forward-loop handler; wraps `pos` by `loop_length` at the end.
    Loop,
    /// One-shot handler; marks the voice finished at the end.
    OneShot,
    /// Silent handler; contributes nothing and chains to the next voice.
    #[default]
    Silent,
}

/// A single EIRE mixer voice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EngineSwVoice {
    /// ARM handler dispatch kind for this voice.
    pub handler: EngineSwHandler,
    /// Voice flags word (mirrors voice `+0x04`).
    pub flags: u16,
    /// Loop length in samples (voice `+0x30`).
    pub loop_length: u32,
    /// Right-channel volume (voice `+0x34`).
    pub vol_right: i32,
    /// Left-channel / mono volume (voice `+0x38`).
    pub vol_left: i32,
    /// Sample position in samples (voice `+0x48` as an index).
    pub pos: usize,
    /// 16-bit fractional phase (voice `+0x40`).
    pub frac: u16,
    /// Q16.16 phase increment (voice `+0x44`).
    pub inc: u32,
    /// Set when a one-shot voice has crossed its end in the current call.
    pub finished: bool,
    /// Whether the voice contributes to the mix.
    pub active: bool,
}

impl Default for EngineSwVoice {
    fn default() -> Self {
        Self::new()
    }
}

impl EngineSwVoice {
    /// Create a silent, inactive voice.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            handler: EngineSwHandler::Silent,
            flags: 0,
            loop_length: 0,
            vol_right: 0,
            vol_left: 0,
            pos: 0,
            frac: 0,
            inc: 0,
            finished: false,
            active: false,
        }
    }

    /// Create an active voice with raw ARM parameters.
    #[must_use]
    pub const fn with_raw_params(
        inc: u32,
        vol_left: i32,
        vol_right: i32,
        loop_mode: EngineSwLoopMode,
        loop_length: u32,
    ) -> Self {
        Self {
            handler: match loop_mode {
                EngineSwLoopMode::Forward => EngineSwHandler::Loop,
                EngineSwLoopMode::None => EngineSwHandler::OneShot,
            },
            flags: 0,
            loop_length,
            vol_right,
            vol_left,
            pos: 0,
            frac: 0,
            inc,
            finished: false,
            active: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_voice_defaults() {
        let v = EngineSwVoice::new();
        assert!(!v.active);
        assert_eq!(v.handler, EngineSwHandler::Silent);
        let v = EngineSwVoice::with_raw_params(
            0x1_0000,
            256,
            128,
            EngineSwLoopMode::Forward,
            8,
        );
        assert!(v.active);
        assert_eq!(v.handler, EngineSwHandler::Loop);
        assert_eq!(v.loop_length, 8);
    }
}
