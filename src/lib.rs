//! # engine-sw-audio
//!
//! Pure Rust, zero-dependency parser, software synthesizer, and byte-exact
//! golden-tested emulator for the **Engine Software / Bob Koon EIRE v2.0**
//! (`Evolving Interactive Rudimentary Engine - Version 2.0; Written by Bob
//! Koon`) GBA sound engine on the Game Boy Advance.
//!
//! EIRE powered *Wade Hixton's Counter Punch* and, in its bannerless form,
//! 64 further GBA titles identified by a full-corpus ARM mixer sweep.
//!
//! ## Features
//! - **Zero dependencies** in `[dependencies]`, `#![no_std]` compatible,
//!   `#![deny(unsafe_code)]`.
//! - **Dual synthesis pipelines**:
//!   - [`AccuracySynth`]: Bit-exact emulation of EIRE's ARM software mixer
//!     (signed 8-bit PCM, 16-bit fractional phase, handler-chain loop and
//!     one-shot semantics, and the runtime clamp LUT) across both
//!     discovered revisions ([`EngineSwVersion::V20Standard`] and
//!     [`EngineSwVersion::V20AltRegisters`]).
//!   - [`StudioSynth`]: 48,000 Hz `f32` high-fidelity renderer with a
//!     compile-time Lanczos-3 polyphase LUT, a general Lanczos-`a`
//!     fallback, and equal-power stereo panning.
//! - **Golden tested**: 1,728 / 1,728 bytes verified strictly byte-for-byte
//!   against headless `libmgba` ARM execution across both revisions.
//!
//! ## Quickstart
//! ```rust
//! use engine_sw_audio::{AccuracySynth, EngineSwLoopMode, EngineSwVoice};
//!
//! let pcm: &[i8] = &[0, 32, 64, 96, 127, 96, 64, 32];
//! let mut voice = EngineSwVoice::with_raw_params(
//!     0x0001_0000, // 1:1 pitch (Q16.16)
//!     256,         // vol_left
//!     256,         // vol_right
//!     EngineSwLoopMode::Forward,
//!     8,           // loop_length
//! );
//! let mut acc_l = [0i32; 64];
//! let mut acc_r = [0i32; 64];
//! AccuracySynth::mix_voice_stereo(pcm, &mut voice, &mut acc_l, &mut acc_r);
//! let mut out_l = [0i8; 64];
//! let mut out_r = [0i8; 64];
//! AccuracySynth::clamp_stereo(&acc_l, &acc_r, &mut out_l, &mut out_r);
//! assert!(out_l.iter().any(|&s| s != 0));
//! ```

#![cfg_attr(not(feature = "std"), no_std)]
#![deny(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod error;
pub mod freq;
pub mod sample;
pub mod synth;
pub mod version;
pub mod voice;

pub use error::{Error, Result};
pub use freq::{
    clamp_pan, compute_pitch_inc, freq_to_inc_q16, inc_q16_to_freq, mono_volume, note_to_freq_hz,
    rate_from_timer_reload, stereo_volumes, ENGINE_SW_MIX_RATE, ENGINE_SW_TIMER0_RELOAD,
    GBA_CLOCK_HZ,
};
#[cfg(feature = "alloc")]
pub use sample::EngineSwSample;
pub use sample::{
    EngineSwLoopMode, EngineSwSampleHeader, EngineSwSampleView, ENGINE_SW_HEADER_SIZE,
};
pub use synth::{clamp_acc_to_dma8, sqrt_f64, AccuracySynth, StudioSynth};
pub use version::EngineSwVersion;
pub use voice::{EngineSwHandler, EngineSwVoice};
