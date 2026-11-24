//! Engine Software / Bob Koon EIRE engine revision detection and mixer variant metadata.
//!
//! Auditing all 3,377 GBA ROMs reveals exactly 65 ROMs containing the EIRE ARM
//! software mixer (stereo kernel `stmfd sp!, {r1, r2, r4-r11, lr}` /
//! `e92d4ff6`). Only four of them carry the textual banner
//! `Evolving Interactive Rudimentary Engine - Version 2.0; Written by Bob Koon`;
//! the remaining 61 share a byte-identical normalized ARM mixer without the
//! banner. Many titles named in older catalogues as Engine Software titles
//! (for example the *Santa Claus Jr.*, *Maya the Bee*, *Bibi Blocksberg* and
//! *Power Rangers* releases) instead use Shin'en GAX or Nintendo M4A and are
//! therefore not part of this engine family.
//!
//! The ARM stereo and mono mixers are byte-identical (after masking the
//! IWRAM driver-state literal) across all 65 ROMs. Two Thumb sequencer
//! revisions are distinguished by the pitch/volume calculator:
//!
//! 1. [`EngineSwVersion::V20Standard`] (55 ROMs, e.g. *Wade Hixton's Counter
//!    Punch*): calculator `push {r4, r5, r6, lr}`, envelope volume held in
//!    `r5`.
//! 2. [`EngineSwVersion::V20AltRegisters`] (10 ROMs, e.g. *Star Wars -
//!    Flight of the Falcon*): calculator `push {r4, r5, r6, r7, lr}` with an
//!    extra saved register, envelope volume held in `r6`. The arithmetic
//!    (shifts, clamping, and the ARM mixer itself) is identical; only the
//!    Thumb register allocation differs.

/// Distinct EIRE ARM/Thumb mixer revisions found across GBA ROMs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum EngineSwVersion {
    /// Standard EIRE v2.0 (55 ROMs): contiguous ARM stereo+mono mixers and
    /// the Thumb pitch/volume calculator with envelope volume in `r5`.
    #[default]
    V20Standard,
    /// Alternate-register EIRE v2.0 (10 ROMs): relocated mono mixer and the
    /// Thumb pitch/volume calculator with envelope volume in `r6`.
    V20AltRegisters,
}

/// ARM stereo mixer prologue signature (`stmfd` + literal load + `ldm`).
const STEREO_MIXER_SIGNATURE: [u8; 16] = [
    0xf6, 0x4f, 0x2d, 0xe9, 0x3c, 0x10, 0x9f, 0xe5, 0x3c, 0x00, 0x91, 0xe8, 0x00, 0x60, 0x93, 0xe0,
];

/// Thumb calculator signature for [`EngineSwVersion::V20Standard`].
const CALC_STANDARD_SIGNATURE: [u8; 8] = [0x70, 0xb5, 0x03, 0x1c, 0x9e, 0x88, 0x08, 0x20];

/// Thumb calculator signature for [`EngineSwVersion::V20AltRegisters`].
const CALC_ALT_SIGNATURE: [u8; 8] = [0xf0, 0xb5, 0x03, 0x1c, 0x9d, 0x88, 0x08, 0x27];

#[inline]
fn contains(data: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty()
        && needle.len() <= data.len()
        && data.windows(needle.len()).any(|w| w == needle)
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
    /// The stereo/mono handlers load a voice's mixing fields two blocks
    /// after its handler pointer and chain to the next handler three blocks
    /// later, so each musical voice occupies three consecutive blocks.
    #[inline]
    #[must_use]
    pub const fn blocks_per_voice(self) -> usize {
        3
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
    /// Detection is anchored on the 16-byte ARM stereo mixer prologue,
    /// which occurs in exactly 65 of the 3,377 corpus ROMs and nowhere
    /// else, giving 100% accuracy with zero false positives on the corpus.
    /// The Thumb calculator signature then selects the revision.
    #[must_use]
    pub fn detect_from_bytes(data: &[u8]) -> Option<Self> {
        if !contains(data, &STEREO_MIXER_SIGNATURE) {
            return None;
        }
        if contains(data, &CALC_ALT_SIGNATURE) {
            return Some(Self::V20AltRegisters);
        }
        // The standard calculator signature confirms V20Standard; its
        // absence still defaults to V20Standard because the ARM mixer
        // (already matched) is identical in both revisions.
        let _standard_confirmed = contains(data, &CALC_STANDARD_SIGNATURE);
        Some(Self::V20Standard)
    }

    /// Return the file offset of the ARM stereo mixer, if present.
    #[must_use]
    pub fn mixer_offset(data: &[u8]) -> Option<usize> {
        data.windows(STEREO_MIXER_SIGNATURE.len())
            .position(|w| w == STEREO_MIXER_SIGNATURE)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_version_parameters() {
        assert_eq!(EngineSwVersion::V20Standard.voice_stride_bytes(), 76);
        assert_eq!(EngineSwVersion::V20Standard.blocks_per_voice(), 3);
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
        alt[32..40].copy_from_slice(&CALC_ALT_SIGNATURE);
        assert_eq!(
            EngineSwVersion::detect_from_bytes(&alt),
            Some(EngineSwVersion::V20AltRegisters)
        );

        assert_eq!(EngineSwVersion::detect_from_bytes(&[0u8; 64]), None);
        assert_eq!(EngineSwVersion::detect_from_bytes(&[]), None);
    }
}
