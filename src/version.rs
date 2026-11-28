//! Engine Software / Bob Koon EIRE engine revision detection and mixer variant metadata.
//!
//! Two architectural families of the EIRE GBA audio driver are supported:
//!
//! 1. **Stereo EIRE v2.0** (dual DirectSound FIFO A+B, `3 × 0x4C`-byte voice chain):
//!    - [`EngineSwVersion::V20Standard`]: contiguous ARM stereo+mono mixers and
//!      Thumb pitch/volume calculator with envelope volume in `r5`.
//!    - [`EngineSwVersion::V20AltRegisters`]: relocated mono mixer and Thumb
//!      pitch/volume calculator with envelope volume in `r6`.
//! 2. **Mono DirectSound A EIRE** (single DirectSound FIFO A, `SOUNDCNT_H = 0x0B0C`,
//!    `1 × 0x4C`-byte voice stride):
//!    - [`EngineSwVersion::Mono16Ch`]: 16-channel mono mixer build (`cmp r5, #0x10` /
//!      `mov r0, #0x10`).
//!    - [`EngineSwVersion::Mono8Ch`]: 8-channel mono mixer build (`cmp r5, #0x04` /
//!      `mov r0, #0x08`, max 4 music + 4 SFX).

/// Distinct EIRE ARM/Thumb mixer revisions found across GBA ROMs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[non_exhaustive]
pub enum EngineSwVersion {
    /// Standard Stereo EIRE v2.0: contiguous ARM stereo+mono mixers and
    /// the Thumb pitch/volume calculator with envelope volume in `r5`.
    #[default]
    V20Standard,
    /// Alternate-register Stereo EIRE v2.0: relocated mono mixer and the
    /// Thumb pitch/volume calculator with envelope volume in `r6`.
    V20AltRegisters,
    /// Mono DirectSound A EIRE, 16-channel build (`cmp r5, #0x10` / `mov r0, #0x10`).
    Mono16Ch,
    /// Mono DirectSound A EIRE, 8-channel build (`cmp r5, #0x04` / `mov r0, #0x08`).
    Mono8Ch,
}

/// Detailed detection result for a Mono DirectSound A EIRE ROM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MonoDetection {
    /// Detected Mono EIRE variant ([`EngineSwVersion::Mono16Ch`] or [`EngineSwVersion::Mono8Ch`]).
    pub version: EngineSwVersion,
    /// ROM file offset of the mono DirectSound hardware initializer (`SIG_MONO_INIT`).
    pub init_offset: usize,
    /// ROM file offset of the song loader (`SIG_SONG_LOAD`, at `init_offset + 0x1FC`).
    pub play_offset: usize,
    /// ROM file offset of the 128-subtone/semitone `u16` pitch table (`SIG_PITCH_TABLE`).
    pub pitch_table_offset: usize,
}

/// ARM stereo mixer prologue signature (`stmfd` + literal load + `ldm`).
const STEREO_MIXER_SIGNATURE: [u8; 16] = [
    0xf6, 0x4f, 0x2d, 0xe9, 0x3c, 0x10, 0x9f, 0xe5, 0x3c, 0x00, 0x91, 0xe8, 0x00, 0x60, 0x93, 0xe0,
];

/// First `u32` word of [`STEREO_MIXER_SIGNATURE`].
const STEREO_MIXER_WORD0: u32 = u32::from_le_bytes([0xf6, 0x4f, 0x2d, 0xe9]);

/// Thumb calculator signature for [`EngineSwVersion::V20Standard`].
#[cfg(test)]
const CALC_STANDARD_SIGNATURE: [u8; 8] = [0x70, 0xb5, 0x03, 0x1c, 0x9e, 0x88, 0x08, 0x20];

/// Thumb calculator signature for [`EngineSwVersion::V20AltRegisters`].
const CALC_ALT_SIGNATURE: [u8; 8] = [0xf0, 0xb5, 0x03, 0x1c, 0x9d, 0x88, 0x08, 0x27];

/// First `u32` word of [`CALC_ALT_SIGNATURE`].
const CALC_ALT_WORD0: u32 = u32::from_le_bytes([0xf0, 0xb5, 0x03, 0x1c]);

/// First `u16` halfword of [`CALC_ALT_SIGNATURE`] (for 2-byte-aligned Thumb fallback).
const CALC_ALT_HALF0: u16 = u16::from_le_bytes([0xf0, 0xb5]);

/// 28-byte Thumb signature of the mono DirectSound A initializer
/// (`push {r4-r7, lr}; sub sp, #8; ...`).
pub const SIG_MONO_INIT: [u8; 28] = [
    0xF0, 0xB5, 0x82, 0xB0, 0x29, 0x4F, 0x38, 0x8A, 0x01, 0x26, 0x06, 0x40, 0x00, 0x2E, 0x49, 0xD1,
    0x00, 0x96, 0x27, 0x4D, 0x27, 0x4C, 0x68, 0x46, 0x29, 0x1C, 0x22, 0x1C,
];

/// First `u32` word of [`SIG_MONO_INIT`].
const SIG_MONO_INIT_WORD0: u32 = u32::from_le_bytes([0xF0, 0xB5, 0x82, 0xB0]);

/// 32-byte Thumb signature of the Mono EIRE song loader
/// (`push {r4-r6, lr}; mov r4, r0; mov r6, r1; ...`).
pub const SIG_SONG_LOAD: [u8; 32] = [
    0x70, 0xB5, 0x04, 0x1C, 0x0E, 0x1C, 0x80, 0x22, 0x52, 0x00, 0x32, 0x40, 0x00, 0x2A, 0x02, 0xD1,
    0x42, 0x48, 0xC2, 0x71, 0x04, 0x60, 0x42, 0x4B, 0x19, 0x88, 0x01, 0x20, 0x08, 0x40, 0x00, 0x28,
];

/// Fixed byte delta from [`SIG_MONO_INIT`] to [`SIG_SONG_LOAD`] across observed builds.
pub const PLAY_OFFSET_DELTA: usize = 0x1FC;

/// Opening 10 `u16` little-endian entries of the 128-subtone/semitone frequency table:
/// `[493, 493, 493, 494, 494, 494, 494, 494, 495, 495]`.
pub const SIG_PITCH_TABLE: [u8; 20] = [
    0xED, 0x01, 0xED, 0x01, 0xED, 0x01, 0xEE, 0x01, 0xEE, 0x01, 0xEE, 0x01, 0xEE, 0x01, 0xEE, 0x01,
    0xEF, 0x01, 0xEF, 0x01,
];

/// First `u32` word of [`SIG_PITCH_TABLE`].
const SIG_PITCH_TABLE_WORD0: u32 = u32::from_le_bytes([0xED, 0x01, 0xED, 0x01]);

/// Offset from `init_offset` back to `cmp r5, #max_music_ch` inside `set_music_channels`.
const VARIANT_CHECK_BACK_OFFSET: usize = 0x314;

/// Minimum ROM length required for Mono DirectSound EIRE detection.
const MIN_MONO_ROM_LEN: usize = 0x1000;

/// Find a 4-byte-aligned pattern in `data` using a single-`u32` word pre-filter.
#[inline]
fn find_aligned4(data: &[u8], first_word: u32, needle: &[u8]) -> Option<usize> {
    if needle.len() < 4 || needle.len() > data.len() {
        return None;
    }
    for (idx, chunk) in data.chunks_exact(4).enumerate() {
        let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if word == first_word {
            let off = idx.checked_mul(4)?;
            let end = off.checked_add(needle.len())?;
            if data.get(off..end) == Some(needle) {
                return Some(off);
            }
        }
    }
    None
}

/// Check whether `CALC_ALT_SIGNATURE` appears at any 2-byte-aligned Thumb offset in `data`,
/// scanning 4 bytes at a time.
#[inline]
fn contains_calc_alt(data: &[u8]) -> bool {
    let needle = &CALC_ALT_SIGNATURE;
    if data.len() < needle.len() {
        return false;
    }
    for (idx, chunk) in data.chunks_exact(4).enumerate() {
        let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if word == CALC_ALT_WORD0 {
            if let Some(off) = idx.checked_mul(4) {
                if let Some(end) = off.checked_add(needle.len()) {
                    if data.get(off..end) == Some(&needle[..]) {
                        return true;
                    }
                }
            }
        }
        if (word >> 16) as u16 == CALC_ALT_HALF0 {
            if let Some(off) = idx.checked_mul(4).and_then(|o| o.checked_add(2)) {
                if let Some(end) = off.checked_add(needle.len()) {
                    if data.get(off..end) == Some(&needle[..]) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Classify a Mono DirectSound EIRE build (`Mono16Ch` vs `Mono8Ch`) from the
/// channel-limit opcodes at `init_offset - 0x314`.
#[inline]
fn classify_mono_variant(rom: &[u8], init_offset: usize) -> EngineSwVersion {
    let Some(base) = init_offset.checked_sub(VARIANT_CHECK_BACK_OFFSET) else {
        return EngineSwVersion::Mono16Ch;
    };
    let Some(end) = base.checked_add(8) else {
        return EngineSwVersion::Mono16Ch;
    };
    let Some(bytes) = rom.get(base..end) else {
        return EngineSwVersion::Mono16Ch;
    };
    let cmp_op = u16::from_le_bytes([bytes[0], bytes[1]]);
    let mov_total = u16::from_le_bytes([bytes[6], bytes[7]]);
    match (cmp_op, mov_total) {
        (0x2D04, 0x2008) => EngineSwVersion::Mono8Ch,
        _ => EngineSwVersion::Mono16Ch,
    }
}

/// Scan `rom` for the Mono DirectSound A EIRE driver and return detailed offsets and variant.
///
/// Uses 4-byte-aligned `chunks_exact(4)` single-`u32` pre-filtering across all three
/// independent binary anchors (`SIG_MONO_INIT`, `SIG_SONG_LOAD` at `+0x1FC`, and
/// `SIG_PITCH_TABLE`).
#[must_use]
pub fn detect_mono_details(rom: &[u8]) -> Option<MonoDetection> {
    if rom.len() < MIN_MONO_ROM_LEN {
        return None;
    }

    let mut pitch_off_cache: Option<Option<usize>> = None;

    for (idx, chunk) in rom.chunks_exact(4).enumerate() {
        let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if word != SIG_MONO_INIT_WORD0 {
            continue;
        }
        let init_off = idx.checked_mul(4)?;
        let init_end = init_off.checked_add(SIG_MONO_INIT.len())?;
        if rom.get(init_off..init_end) != Some(&SIG_MONO_INIT[..]) {
            continue;
        }
        let play_off = init_off.checked_add(PLAY_OFFSET_DELTA)?;
        let play_end = play_off.checked_add(SIG_SONG_LOAD.len())?;
        if rom.get(play_off..play_end) != Some(&SIG_SONG_LOAD[..]) {
            continue;
        }
        let pitch_off = match pitch_off_cache {
            Some(cached) => cached,
            None => {
                let found = find_aligned4(rom, SIG_PITCH_TABLE_WORD0, &SIG_PITCH_TABLE);
                pitch_off_cache = Some(found);
                found
            }
        };
        if let Some(pitch_table_offset) = pitch_off {
            let version = classify_mono_variant(rom, init_off);
            return Some(MonoDetection {
                version,
                init_offset: init_off,
                play_offset: play_off,
                pitch_table_offset,
            });
        }
    }
    None
}

impl EngineSwVersion {
    /// Voice structure stride in bytes in the ARM mixer channel array (`0x4C`).
    #[inline]
    #[must_use]
    pub const fn voice_stride_bytes(self) -> usize {
        76
    }

    /// Number of `0x4C`-byte blocks the ARM chain advances per musical voice.
    ///
    /// Stereo EIRE v2.0 advances three blocks per musical voice; Mono DirectSound A
    /// EIRE stores one `0x4C`-byte block per voice (`16 * 0x4C` or `8 * 0x4C`).
    #[inline]
    #[must_use]
    pub const fn blocks_per_voice(self) -> usize {
        match self {
            Self::V20Standard | Self::V20AltRegisters => 3,
            Self::Mono16Ch | Self::Mono8Ch => 1,
        }
    }

    /// Maximum total mixer channels supported by this build variant.
    #[inline]
    #[must_use]
    pub const fn max_channels(self) -> u8 {
        match self {
            Self::V20Standard | Self::V20AltRegisters | Self::Mono16Ch => 16,
            Self::Mono8Ch => 8,
        }
    }

    /// Whether this revision is a Mono DirectSound A EIRE build.
    #[inline]
    #[must_use]
    pub const fn is_mono(self) -> bool {
        matches!(self, Self::Mono16Ch | Self::Mono8Ch)
    }

    /// Whether this revision uses the alternate Thumb register allocation.
    #[inline]
    #[must_use]
    pub const fn uses_alt_thumb_registers(self) -> bool {
        matches!(self, Self::V20AltRegisters)
    }

    /// Right shift applied by the runtime clamp LUT index (`acc >> 6`).
    #[inline]
    #[must_use]
    pub const fn clamp_index_shift(self) -> u32 {
        6
    }

    /// Detect the EIRE mixer revision directly from a GBA ROM image.
    ///
    /// Checks Stereo EIRE v2.0 first (anchored on the 4-byte-aligned 16-byte ARM
    /// stereo mixer prologue, preserving 100% compatibility with Stereo EIRE ROMs),
    /// then checks Mono DirectSound A EIRE (`Mono16Ch` / `Mono8Ch`).
    #[must_use]
    pub fn detect_from_bytes(data: &[u8]) -> Option<Self> {
        if find_aligned4(data, STEREO_MIXER_WORD0, &STEREO_MIXER_SIGNATURE).is_some() {
            if contains_calc_alt(data) {
                return Some(Self::V20AltRegisters);
            }
            return Some(Self::V20Standard);
        }
        detect_mono_details(data).map(|d| d.version)
    }

    /// Return the file offset of the ARM stereo mixer, if present.
    #[must_use]
    pub fn mixer_offset(data: &[u8]) -> Option<usize> {
        find_aligned4(data, STEREO_MIXER_WORD0, &STEREO_MIXER_SIGNATURE)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_version_parameters() {
        assert_eq!(EngineSwVersion::V20Standard.voice_stride_bytes(), 76);
        assert_eq!(EngineSwVersion::V20Standard.blocks_per_voice(), 3);
        assert_eq!(EngineSwVersion::Mono16Ch.blocks_per_voice(), 1);
        assert_eq!(EngineSwVersion::Mono8Ch.blocks_per_voice(), 1);
        assert_eq!(EngineSwVersion::Mono16Ch.max_channels(), 16);
        assert_eq!(EngineSwVersion::Mono8Ch.max_channels(), 8);
        assert!(!EngineSwVersion::V20Standard.is_mono());
        assert!(!EngineSwVersion::V20AltRegisters.is_mono());
        assert!(EngineSwVersion::Mono16Ch.is_mono());
        assert!(EngineSwVersion::Mono8Ch.is_mono());
        assert!(!EngineSwVersion::V20Standard.uses_alt_thumb_registers());
        assert!(EngineSwVersion::V20AltRegisters.uses_alt_thumb_registers());
        assert_eq!(EngineSwVersion::V20Standard.clamp_index_shift(), 6);
    }

    #[test]
    fn test_detect_from_signatures() {
        let mut standard = [0u8; 64];
        standard[8..24].copy_from_slice(&STEREO_MIXER_SIGNATURE);
        standard[32..40].copy_from_slice(&CALC_STANDARD_SIGNATURE);
        assert_eq!(
            EngineSwVersion::detect_from_bytes(&standard),
            Some(EngineSwVersion::V20Standard)
        );
        assert_eq!(EngineSwVersion::mixer_offset(&standard), Some(8));

        let mut alt = [0u8; 64];
        alt[8..24].copy_from_slice(&STEREO_MIXER_SIGNATURE);
        alt[34..42].copy_from_slice(&CALC_ALT_SIGNATURE); // 2-byte aligned Thumb
        assert_eq!(
            EngineSwVersion::detect_from_bytes(&alt),
            Some(EngineSwVersion::V20AltRegisters)
        );

        assert_eq!(EngineSwVersion::detect_from_bytes(&[0u8; 64]), None);
        assert_eq!(EngineSwVersion::detect_from_bytes(&[]), None);
    }

    #[test]
    fn test_detect_mono_signatures() {
        let mut rom = [0u8; 0x1200];
        let init_off = 0x0800;
        let var_off = init_off - VARIANT_CHECK_BACK_OFFSET;
        rom[var_off..var_off + 2].copy_from_slice(&0x2D10u16.to_le_bytes());
        rom[var_off + 6..var_off + 8].copy_from_slice(&0x2010u16.to_le_bytes());
        rom[init_off..init_off + SIG_MONO_INIT.len()].copy_from_slice(&SIG_MONO_INIT);
        let play_off = init_off + PLAY_OFFSET_DELTA;
        rom[play_off..play_off + SIG_SONG_LOAD.len()].copy_from_slice(&SIG_SONG_LOAD);
        rom[0x0C00..0x0C00 + SIG_PITCH_TABLE.len()].copy_from_slice(&SIG_PITCH_TABLE);

        assert_eq!(
            EngineSwVersion::detect_from_bytes(&rom),
            Some(EngineSwVersion::Mono16Ch)
        );
        let det = detect_mono_details(&rom).unwrap();
        assert_eq!(det.version, EngineSwVersion::Mono16Ch);
        assert_eq!(det.init_offset, init_off);
        assert_eq!(det.play_offset, play_off);
        assert_eq!(det.pitch_table_offset, 0x0C00);

        // Switch to 8-channel variant opcodes.
        rom[var_off..var_off + 2].copy_from_slice(&0x2D04u16.to_le_bytes());
        rom[var_off + 6..var_off + 8].copy_from_slice(&0x2008u16.to_le_bytes());
        assert_eq!(
            EngineSwVersion::detect_from_bytes(&rom),
            Some(EngineSwVersion::Mono8Ch)
        );
    }
}
