//! # engine-sw-audio
//!
//! Pure Rust, zero-dependency parser, tracker row decoder, WAV16/SF2 exporter,
//! software synthesizer, and byte-exact golden-tested emulator for the
//! **Engine Software / Bob Koon EIRE** GBA sound engine (both **Stereo EIRE v2.0**
//! and **Mono DirectSound A EIRE** builds).
//!
//! ## Features
//! - **Zero dependencies** in `[dependencies]`, `#![no_std]` compatible,
//!   `#![forbid(unsafe_code)]`, Rust 1.81 MSRV.
//! - **Unified Detection** ([`EngineSwVersion::detect_from_bytes`]):
//!   4-byte-aligned `chunks_exact(4)` single-`u32` pre-filtered detection across
//!   Stereo EIRE v2.0 ([`EngineSwVersion::V20Standard`], [`EngineSwVersion::V20AltRegisters`])
//!   and Mono DirectSound A EIRE ([`EngineSwVersion::Mono16Ch`], [`EngineSwVersion::Mono8Ch`]).
//! - **Zero-Allocation ROM Bank & Sequence Parsing** ([`EireRom`], [`decode_row`]):
//!   Parses `0x21 0x01` XM-derived music banks (124-byte instrument headers, 12-point
//!   envelopes, deduplicated bitmask-packed row pools, songs, and patterns) and
//!   12-byte contiguous SFX banks in `#![no_std]`.
//! - **Hardened WAV16 & SoundFont 2.04 Export** (`alloc` feature):
//!   Single-buffer SIMD-friendly [`export_wav`] and [`build_sf2`] with ROM-offset
//!   deduplication, `MAX_TOTAL_PCM_BYTES` (32 MiB) cap, and strict checked arithmetic.
//! - **Dual Synthesis Pipelines**:
//!   - [`AccuracySynth`]: Bit-exact emulation of EIRE's ARM software mixer
//!     (signed 8-bit PCM, 16-bit fractional phase, handler-chain loop and
//!     one-shot semantics, and the runtime clamp LUT), golden-tested byte-for-byte
//!     against headless `libmgba` ARM execution.
//!   - [`StudioSynth`]: 48,000 Hz `f32` high-fidelity renderer with a
//!     compile-time Lanczos-3 polyphase LUT, a general Lanczos-`a`
//!     fallback, and equal-power stereo panning.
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
//!
//! ## Tracker Row Decoding Quickstart
//! ```rust
//! use engine_sw_audio::{decode_row, KEY_OFF_NOTE};
//!
//! // 4 channels: bitmask is 3 bytes (MSB-first, 5 bits/channel).
//! // Ch 0: note=49 (C-4), inst=1; Ch 2: note=KEY_OFF_NOTE.
//! let encoded = [0xC0, 0x20, 0x00, 49, 1, KEY_OFF_NOTE];
//! let row = decode_row(&encoded, 4).expect("valid packed row");
//! assert_eq!(row.active_cells()[0].note, 49);
//! assert_eq!(row.active_cells()[0].instrument, 1);
//! assert!(row.active_cells()[2].is_key_off());
//! ```

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod bank;
pub mod error;
#[cfg(feature = "alloc")]
pub mod export;
pub mod freq;
pub mod sample;
pub mod seq;
pub mod synth;
pub mod version;
pub mod voice;

/// GBA ROM base address in the ARM7TDMI memory map.
pub const GBA_ROM_BASE: u32 = 0x0800_0000;

/// Native XM C-4 (note 49 / MIDI 60) base sample rate in Hz (`pitch_table[49 * 128]`).
pub const BASE_SAMPLE_RATE_HZ: u32 = 8_363;

/// MIDI root key corresponding to XM note 49 (Middle C).
pub const ROOT_KEY: u8 = 60;

pub use bank::{
    parse_mono_rom, EireRom, EnvelopeHeader, EnvelopePoint, MusicBankSummary, MusicSample,
    MusicSampleHeader, MusicSampleIter, PatternIter, PatternSummary, SfxBankSummary, SfxEntry,
    SfxSample, SongSummary, MAX_MUSIC_BANKS, MAX_SFX_BANKS, MUSIC_BANK_MAGIC, SAMPLE_HEADER_SIZE,
    SFX_ENTRY_SIZE,
};
pub use error::{Error, Result};
#[cfg(feature = "alloc")]
pub use export::{
    build_sf2, export_music_sample_wav, export_sfx_sample_wav, export_wav, MAX_SAMPLE_BYTES,
    MAX_TOTAL_PCM_BYTES, MAX_WAV_SAMPLE_RATE,
};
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
pub use seq::{bitmask_len, decode_row, PackedRow, TrackerCell, KEY_OFF_NOTE, MAX_CHANNELS};
pub use synth::{clamp_acc_to_dma8, sqrt_f64, AccuracySynth, StudioSynth};
pub use version::{
    detect_mono_details, EngineSwVersion, MonoDetection, PLAY_OFFSET_DELTA, SIG_MONO_INIT,
    SIG_PITCH_TABLE, SIG_SONG_LOAD,
};
pub use voice::{EngineSwHandler, EngineSwVoice};
