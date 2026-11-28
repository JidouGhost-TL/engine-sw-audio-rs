//! Zero-allocation `#![no_std]` ROM bank parser for Mono DirectSound A EIRE
//! music banks (`0x21 0x01`) and 12-byte SFX banks.
//!
//! Parsed samples wire directly into [`crate::AccuracySynth`] (via
//! [`MusicSampleHeader::to_voice`] / [`SfxSample::to_voice`]) and
//! [`crate::StudioSynth`] (via [`MusicSample::to_engine_sample`] /
//! [`SfxSample::to_engine_sample`]).

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use crate::error::{Error, Result};
use crate::freq::freq_to_inc_q16;
#[cfg(feature = "alloc")]
use crate::sample::EngineSwSample;
use crate::sample::{EngineSwLoopMode, EngineSwSampleHeader, ENGINE_SW_HEADER_SIZE};
use crate::seq::{decode_row, PackedRow};
use crate::version::{detect_mono_details, EngineSwVersion, MonoDetection};
use crate::voice::EngineSwVoice;
#[cfg(feature = "alloc")]
use crate::BASE_SAMPLE_RATE_HZ;
use crate::GBA_ROM_BASE;

/// Maximum number of music banks indexed per ROM.
pub const MAX_MUSIC_BANKS: usize = 8;

/// Maximum number of SFX banks indexed per ROM.
pub const MAX_SFX_BANKS: usize = 8;

/// Magic/version prefix of a music bank (`0x21, 0x01`).
pub const MUSIC_BANK_MAGIC: [u8; 2] = [0x21, 0x01];

/// Byte size of an XM-derived music sample/instrument header (`0x7C` = 124 bytes).
pub const SAMPLE_HEADER_SIZE: usize = ENGINE_SW_HEADER_SIZE;

/// Byte size of a single SFX table entry (`offset: u32`, `length: u32`, `sample_rate: u32`).
pub const SFX_ENTRY_SIZE: usize = 12;

/// Maximum plausible single sample length (2 MiB).
const MAX_SAMPLE_LEN: u32 = 0x0020_0000;

/// Maximum plausible SFX bank count.
const MAX_SFX_COUNT: usize = 1024;

/// Minimum plausible SFX sample rate in Hz.
const MIN_SFX_RATE_HZ: u32 = 4_000;

/// Maximum plausible SFX sample rate in Hz.
const MAX_SFX_RATE_HZ: u32 = 48_000;

/// Maximum GBA ROM address space (32 MiB).
const MAX_GBA_ROM_BYTES: usize = 0x0200_0000;

/// Upper bound on total SFX entry validation steps per ROM scan to prevent crafted-input DoS.
const MAX_SFX_SCAN_STEPS: usize = 65_536;

/// Single breakpoint in a 12-point volume or panning envelope.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct EnvelopePoint {
    /// Tick position of this breakpoint.
    pub tick: u16,
    /// Envelope value at this breakpoint (`0..=64`).
    pub value: u16,
}

/// 52-byte XM envelope block (4-byte header + 12 `(tick, value)` points).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct EnvelopeHeader {
    /// Number of active points (`0..=12`, `0` = envelope disabled).
    pub num_points: u8,
    /// Sustain point index (`0xFF` = disabled).
    pub sustain_point: u8,
    /// Loop start point index (`0xFF` = disabled).
    pub loop_start: u8,
    /// Loop end point index.
    pub loop_end: u8,
    /// Breakpoint array (only `0..num_points as usize` are active).
    pub points: [EnvelopePoint; 12],
}

/// Parsed `0x7C`-byte music sample/instrument header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MusicSampleHeader {
    /// Sample payload length in bytes.
    pub pcm_len: u32,
    /// Loop start offset in bytes.
    pub loop_start: u32,
    /// Loop length in bytes (`0` = one-shot / non-looping).
    pub loop_len: u32,
    /// Default volume (`0..=64`).
    pub default_volume: u8,
    /// Raw default panning byte (`0..=255`; driver decodes as `(byte >> 1) - 64`).
    pub default_panning: u8,
    /// Signed finetune (`-128..=127`, 1/128th of a semitone).
    pub finetune: i8,
    /// Signed relative note offset in semitones.
    pub relative_note: i8,
    /// Fadeout decrement per tick on Key-Off.
    pub fadeout: u32,
    /// Volume envelope (`+0x14..+0x48`).
    pub volume_envelope: EnvelopeHeader,
    /// Panning envelope (`+0x48..+0x7C`).
    pub panning_envelope: EnvelopeHeader,
}

impl MusicSampleHeader {
    /// Returns `true` if this sample has a non-zero loop length.
    #[inline]
    #[must_use]
    pub const fn is_looped(&self) -> bool {
        self.loop_len != 0
    }

    /// Loop playback mode implied by this header.
    #[inline]
    #[must_use]
    pub const fn loop_mode(&self) -> EngineSwLoopMode {
        if self.loop_len != 0 {
            EngineSwLoopMode::Forward
        } else {
            EngineSwLoopMode::None
        }
    }

    /// Decoded signed pan value in `-64..=63`, matching `(default_panning >> 1) - 64`.
    #[inline]
    #[must_use]
    pub const fn decoded_pan(&self) -> i8 {
        ((self.default_panning >> 1) as i16 - 64) as i8
    }

    /// Convert to the common 16-byte prefix [`EngineSwSampleHeader`].
    #[inline]
    #[must_use]
    pub const fn to_sample_header(&self) -> EngineSwSampleHeader {
        EngineSwSampleHeader {
            length: self.pcm_len,
            loop_start: self.loop_start,
            loop_length: self.loop_len,
            vol_default: self.default_volume,
            pan_default: self.decoded_pan(),
            pitch_offset: self.finetune,
            aux: self.relative_note as u8,
        }
    }

    /// Build an active [`EngineSwVoice`] configured for [`crate::AccuracySynth::mix_voice_mono`].
    #[inline]
    #[must_use]
    pub const fn to_voice(&self, inc_q16: u32, mono_vol: i32) -> EngineSwVoice {
        EngineSwVoice::with_raw_params(inc_q16, mono_vol, 0, self.loop_mode(), self.loop_len)
    }
}

/// Borrowed music sample (header + signed 8-bit PCM payload).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MusicSample<'a> {
    /// Sample index within its music bank (`0..sample_count`).
    pub index: u8,
    /// ROM file offset of the `0x7C`-byte sample header.
    pub header_offset: usize,
    /// ROM file offset of the signed 8-bit PCM payload (`header_offset + 0x7C`).
    pub pcm_offset: usize,
    /// Parsed sample/instrument header.
    pub header: MusicSampleHeader,
    /// Raw signed 8-bit PCM payload slice.
    pub pcm: &'a [u8],
}

impl<'a> MusicSample<'a> {
    /// Copy the raw PCM payload into a signed `i8` slice without heap allocation.
    ///
    /// Returns the number of samples copied (`self.pcm.len().min(dst.len())`).
    #[must_use]
    pub fn copy_pcm_i8(&self, dst: &mut [i8]) -> usize {
        let n = self.pcm.len().min(dst.len());
        for (&b, out) in self.pcm[..n].iter().zip(dst[..n].iter_mut()) {
            *out = b as i8;
        }
        n
    }

    /// Convert this music sample into an owned [`EngineSwSample`] ready for
    /// [`crate::StudioSynth`] (via [`EngineSwSample::as_view`]) or [`crate::AccuracySynth`].
    #[cfg(feature = "alloc")]
    #[must_use]
    pub fn to_engine_sample(&self) -> EngineSwSample {
        let pcm_i8: Vec<i8> = self.pcm.iter().map(|&b| b as i8).collect();
        let loop_length = self
            .header
            .loop_len
            .min(u32::try_from(pcm_i8.len()).unwrap_or(u32::MAX));
        let loop_mode = if loop_length > 0 {
            EngineSwLoopMode::Forward
        } else {
            EngineSwLoopMode::None
        };
        EngineSwSample {
            id: u32::from(self.index),
            base_freq: BASE_SAMPLE_RATE_HZ,
            vol_default: self.header.default_volume,
            pan_default: self.header.decoded_pan(),
            loop_mode,
            loop_length,
            pcm_i8,
        }
    }
}

/// Summary of a single pattern within a song.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PatternSummary {
    /// Pattern index (`0..num_patterns`).
    pub index: u8,
    /// ROM file offset of the pattern header (`u16 num_rows`, `u16 reserved`, `u32 row_offsets[]`).
    pub rom_offset: usize,
    /// Number of rows in this pattern (`1..=256`).
    pub num_rows: u16,
}

/// Summary of a single song within a music bank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SongSummary {
    /// Song index within its music bank (`0..song_count`).
    pub index: u8,
    /// ROM file offset of the song header.
    pub rom_offset: usize,
    /// Number of music channels (`1..=16`).
    pub num_channels: u8,
    /// Number of order-table entries (`1..=255`).
    pub song_length: u8,
    /// Order-table restart position on song loop.
    pub restart_position: u8,
    /// Number of sequential patterns (`1..=255`).
    pub num_patterns: u8,
    /// Initial speed (ticks per row).
    pub default_speed: u8,
    /// Initial tempo (BPM).
    pub default_bpm: u8,
    /// ROM file offset where the sequential pattern list begins.
    pub patterns_offset: usize,
}

/// Summary of a discovered music bank (`0x21 0x01` header).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MusicBankSummary {
    /// ROM file offset of the music bank base (`bank_ptr`).
    pub rom_offset: usize,
    /// Number of music samples/instruments (`1..=255`).
    pub sample_count: u8,
    /// Number of songs (`1..=255`).
    pub song_count: u8,
    /// Relative offset (from `rom_offset`) where the deduplicated packed row pool starts.
    pub row_pool_start: usize,
    /// Relative offset (from `rom_offset`) where the deduplicated packed row pool ends (`song_offsets[0]`).
    pub row_pool_end: usize,
    /// Total PCM bytes across all samples in this bank.
    pub total_pcm_bytes: usize,
}

/// Parsed 12-byte SFX table entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SfxEntry {
    /// Offset of the PCM payload relative to the SFX bank base.
    pub offset: u32,
    /// Length of the PCM payload in bytes.
    pub length: u32,
    /// Native playback sample rate in Hz.
    pub sample_rate: u32,
}

/// Borrowed SFX sample (entry metadata + signed 8-bit PCM payload).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SfxSample<'a> {
    /// SFX index within its bank (`0..sample_count`).
    pub index: usize,
    /// ROM file offset of the signed 8-bit PCM payload.
    pub pcm_offset: usize,
    /// Parsed 12-byte SFX entry.
    pub entry: SfxEntry,
    /// Raw signed 8-bit PCM payload slice.
    pub pcm: &'a [u8],
}

impl<'a> SfxSample<'a> {
    /// Build an active one-shot [`EngineSwVoice`] configured for [`crate::AccuracySynth::mix_voice_mono`].
    #[inline]
    #[must_use]
    pub const fn to_voice(&self, mix_rate: u32, mono_vol: i32) -> EngineSwVoice {
        let inc = freq_to_inc_q16(self.entry.sample_rate, mix_rate);
        EngineSwVoice::with_raw_params(inc, mono_vol, 0, EngineSwLoopMode::None, 0)
    }

    /// Copy the raw PCM payload into a signed `i8` slice without heap allocation.
    ///
    /// Returns the number of samples copied (`self.pcm.len().min(dst.len())`).
    #[must_use]
    pub fn copy_pcm_i8(&self, dst: &mut [i8]) -> usize {
        let n = self.pcm.len().min(dst.len());
        for (&b, out) in self.pcm[..n].iter().zip(dst[..n].iter_mut()) {
            *out = b as i8;
        }
        n
    }

    /// Convert this SFX sample into an owned [`EngineSwSample`] ready for
    /// [`crate::StudioSynth`] (via [`EngineSwSample::as_view`]) or [`crate::AccuracySynth`].
    #[cfg(feature = "alloc")]
    #[must_use]
    pub fn to_engine_sample(&self) -> EngineSwSample {
        let pcm_i8: Vec<i8> = self.pcm.iter().map(|&b| b as i8).collect();
        EngineSwSample {
            id: u32::try_from(self.index).unwrap_or(u32::MAX),
            base_freq: self.entry.sample_rate,
            vol_default: 64,
            pan_default: 0,
            loop_mode: EngineSwLoopMode::None,
            loop_length: 0,
            pcm_i8,
        }
    }
}

/// Summary of a discovered SFX bank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SfxBankSummary {
    /// ROM file offset of the SFX bank base.
    pub rom_offset: usize,
    /// Number of SFX entries (`entry[0].offset / 12`).
    pub sample_count: usize,
    /// Total PCM bytes across all SFX entries in this bank.
    pub total_pcm_bytes: usize,
}

/// Zero-allocation O(1)-per-item iterator over music samples in a music bank.
#[derive(Debug, Clone)]
pub struct MusicSampleIter<'a> {
    rom: &'a [u8],
    cur: usize,
    index: u8,
    count: u8,
}

impl<'a> Iterator for MusicSampleIter<'a> {
    type Item = MusicSample<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.count {
            return None;
        }
        let header_offset = self.cur;
        let header = parse_sample_header(self.rom, header_offset)?;
        let pcm_offset = header_offset.checked_add(SAMPLE_HEADER_SIZE)?;
        let pcm_end = pcm_offset.checked_add(header.pcm_len as usize)?;
        let pcm = self.rom.get(pcm_offset..pcm_end)?;
        let step = ((header.pcm_len as usize).checked_add(0x7F)?) & !3usize;
        self.cur = header_offset.checked_add(step)?;
        let idx = self.index;
        self.index = self.index.saturating_add(1);
        Some(MusicSample {
            index: idx,
            header_offset,
            pcm_offset,
            header,
            pcm,
        })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = usize::from(self.count.saturating_sub(self.index));
        (rem, Some(rem))
    }
}

/// Zero-allocation O(1)-per-item iterator over sequential patterns in a song.
#[derive(Debug, Clone)]
pub struct PatternIter<'a> {
    rom: &'a [u8],
    cur: usize,
    index: u8,
    count: u8,
}

impl<'a> Iterator for PatternIter<'a> {
    type Item = PatternSummary;

    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.count {
            return None;
        }
        let rom_offset = self.cur;
        let num_rows = read_u16(self.rom, rom_offset)?;
        let next_cur = rom_offset
            .checked_add(4)?
            .checked_add((num_rows as usize).checked_mul(4)?)?;
        self.cur = next_cur;
        let idx = self.index;
        self.index = self.index.saturating_add(1);
        Some(PatternSummary {
            index: idx,
            rom_offset,
            num_rows,
        })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = usize::from(self.count.saturating_sub(self.index));
        (rem, Some(rem))
    }
}

/// Parsed Mono DirectSound A EIRE audio view over a GBA ROM slice.
#[derive(Debug, Clone)]
pub struct EireRom<'a> {
    rom: &'a [u8],
    detection: MonoDetection,
    music_banks: [Option<MusicBankSummary>; MAX_MUSIC_BANKS],
    music_bank_count: usize,
    sfx_banks: [Option<SfxBankSummary>; MAX_SFX_BANKS],
    sfx_bank_count: usize,
}

impl<'a> EireRom<'a> {
    /// Detects and parses all Mono DirectSound A EIRE music banks and SFX banks from `rom`.
    pub fn parse(rom: &'a [u8]) -> Result<Self> {
        let detection = detect_mono_details(rom).ok_or(Error::NotDetected)?;
        Self::parse_with_detection(rom, detection)
    }

    /// Parses all Mono DirectSound A EIRE music banks and SFX banks using a precomputed
    /// [`MonoDetection`] result (avoids rescanning driver signatures).
    pub fn parse_with_detection(rom: &'a [u8], detection: MonoDetection) -> Result<Self> {
        let mut music_banks = [None; MAX_MUSIC_BANKS];
        let mut music_bank_count = 0usize;
        scan_music_banks(rom, &mut music_banks, &mut music_bank_count);

        let mut sfx_banks = [None; MAX_SFX_BANKS];
        let mut sfx_bank_count = 0usize;
        scan_sfx_banks(rom, &mut sfx_banks, &mut sfx_bank_count);

        if music_bank_count == 0 && sfx_bank_count == 0 {
            return Err(Error::NoBanksFound);
        }

        Ok(Self {
            rom,
            detection,
            music_banks,
            music_bank_count,
            sfx_banks,
            sfx_bank_count,
        })
    }

    /// Returns the detailed Mono EIRE detection result.
    #[inline]
    #[must_use]
    pub const fn detection(&self) -> MonoDetection {
        self.detection
    }

    /// Returns the detected [`EngineSwVersion`] (`Mono16Ch` or `Mono8Ch`).
    #[inline]
    #[must_use]
    pub const fn version(&self) -> EngineSwVersion {
        self.detection.version
    }

    /// Returns the number of discovered music banks.
    #[inline]
    #[must_use]
    pub const fn music_bank_count(&self) -> usize {
        self.music_bank_count
    }

    /// Returns the summary for music bank `bank_idx`, if in bounds.
    #[inline]
    #[must_use]
    pub fn music_bank(&self, bank_idx: usize) -> Option<MusicBankSummary> {
        if bank_idx >= self.music_bank_count {
            return None;
        }
        self.music_banks[bank_idx]
    }

    /// Returns the number of discovered SFX banks.
    #[inline]
    #[must_use]
    pub const fn sfx_bank_count(&self) -> usize {
        self.sfx_bank_count
    }

    /// Returns the summary for SFX bank `bank_idx`, if in bounds.
    #[inline]
    #[must_use]
    pub fn sfx_bank(&self, bank_idx: usize) -> Option<SfxBankSummary> {
        if bank_idx >= self.sfx_bank_count {
            return None;
        }
        self.sfx_banks[bank_idx]
    }

    /// Returns the total number of music songs across all music banks.
    #[must_use]
    pub fn total_songs(&self) -> usize {
        let mut total = 0usize;
        for i in 0..self.music_bank_count {
            if let Some(b) = self.music_banks[i] {
                total = total.saturating_add(b.song_count as usize);
            }
        }
        total
    }

    /// Returns the total number of music samples across all music banks.
    #[must_use]
    pub fn total_music_samples(&self) -> usize {
        let mut total = 0usize;
        for i in 0..self.music_bank_count {
            if let Some(b) = self.music_banks[i] {
                total = total.saturating_add(b.sample_count as usize);
            }
        }
        total
    }

    /// Returns the total number of SFX samples across all SFX banks.
    #[must_use]
    pub fn total_sfx_samples(&self) -> usize {
        let mut total = 0usize;
        for i in 0..self.sfx_bank_count {
            if let Some(b) = self.sfx_banks[i] {
                total = total.saturating_add(b.sample_count);
            }
        }
        total
    }

    /// Returns an O(1)-per-item iterator over all music samples in music bank `bank_idx`.
    #[must_use]
    pub fn music_samples(&self, bank_idx: usize) -> Option<MusicSampleIter<'a>> {
        let bank = self.music_bank(bank_idx)?;
        let cur = bank
            .rom_offset
            .checked_add(4)?
            .checked_add((bank.song_count as usize).checked_mul(4)?)?;
        Some(MusicSampleIter {
            rom: self.rom,
            cur,
            index: 0,
            count: bank.sample_count,
        })
    }

    /// Extracts music sample `sample_idx` from music bank `bank_idx`.
    #[must_use]
    pub fn music_sample(&self, bank_idx: usize, sample_idx: usize) -> Option<MusicSample<'a>> {
        self.music_samples(bank_idx)?.nth(sample_idx)
    }

    /// Returns the summary for song `song_idx` in music bank `bank_idx`.
    #[must_use]
    pub fn song(&self, bank_idx: usize, song_idx: usize) -> Option<SongSummary> {
        let bank = self.music_bank(bank_idx)?;
        if song_idx >= bank.song_count as usize {
            return None;
        }
        let off_pos = bank
            .rom_offset
            .checked_add(4)?
            .checked_add(song_idx.checked_mul(4)?)?;
        let rel_off = read_u32(self.rom, off_pos)? as usize;
        let song_off = bank.rom_offset.checked_add(rel_off)?;
        let hdr = self.rom.get(song_off..song_off.checked_add(8)?)?;
        let song_length = hdr[1];
        let aligned_orders = ((song_length as usize).checked_add(3)?) & !3usize;
        let patterns_offset = song_off.checked_add(8)?.checked_add(aligned_orders)?;
        Some(SongSummary {
            index: u8::try_from(song_idx).ok()?,
            rom_offset: song_off,
            num_channels: hdr[0],
            song_length,
            restart_position: hdr[2],
            num_patterns: hdr[3],
            default_speed: hdr[4],
            default_bpm: hdr[5],
            patterns_offset,
        })
    }

    /// Returns the order table slice (`song_length` pattern indices) for `song`.
    #[must_use]
    pub fn song_orders(&self, song: SongSummary) -> Option<&'a [u8]> {
        let start = song.rom_offset.checked_add(8)?;
        let end = start.checked_add(song.song_length as usize)?;
        self.rom.get(start..end)
    }

    /// Returns an O(1)-per-item iterator over all patterns in `song`.
    #[must_use]
    pub fn patterns(&self, song: SongSummary) -> PatternIter<'a> {
        PatternIter {
            rom: self.rom,
            cur: song.patterns_offset,
            index: 0,
            count: song.num_patterns,
        }
    }

    /// Returns the summary for pattern `pat_idx` of `song`.
    #[must_use]
    pub fn pattern(&self, song: SongSummary, pat_idx: usize) -> Option<PatternSummary> {
        if pat_idx >= song.num_patterns as usize {
            return None;
        }
        self.patterns(song).nth(pat_idx)
    }

    /// Decodes row `row_idx` of `pattern` in `song` from music bank `bank_idx`.
    ///
    /// Returns:
    /// - `None` if `row_idx`, `bank_idx`, or row data is out of bounds or malformed,
    /// - `Some(None)` if the row offset is `0` (an empty row),
    /// - `Some(Some(PackedRow))` if the row is present and decoded.
    #[must_use]
    pub fn decode_pattern_row(
        &self,
        bank_idx: usize,
        song: SongSummary,
        pattern: PatternSummary,
        row_idx: usize,
    ) -> Option<Option<PackedRow>> {
        if row_idx >= pattern.num_rows as usize {
            return None;
        }
        let bank = self.music_bank(bank_idx)?;
        let roff_pos = pattern
            .rom_offset
            .checked_add(4)?
            .checked_add(row_idx.checked_mul(4)?)?;
        let rel_row = read_u32(self.rom, roff_pos)? as usize;
        if rel_row == 0 {
            return Some(None);
        }
        let abs_row = bank.rom_offset.checked_add(rel_row)?;
        let pool_end = bank.rom_offset.checked_add(bank.row_pool_end)?;
        let row_slice = self.rom.get(abs_row..pool_end)?;
        let decoded = decode_row(row_slice, song.num_channels)?;
        Some(Some(decoded))
    }

    /// Extracts SFX sample `sfx_idx` from SFX bank `bank_idx`.
    #[must_use]
    pub fn sfx_sample(&self, bank_idx: usize, sfx_idx: usize) -> Option<SfxSample<'a>> {
        let bank = self.sfx_bank(bank_idx)?;
        if sfx_idx >= bank.sample_count {
            return None;
        }
        let entry_pos = bank
            .rom_offset
            .checked_add(sfx_idx.checked_mul(SFX_ENTRY_SIZE)?)?;
        let offset = read_u32(self.rom, entry_pos)?;
        let length = read_u32(self.rom, entry_pos.checked_add(4)?)?;
        let sample_rate = read_u32(self.rom, entry_pos.checked_add(8)?)?;
        let pcm_offset = bank.rom_offset.checked_add(offset as usize)?;
        let pcm_end = pcm_offset.checked_add(length as usize)?;
        let pcm = self.rom.get(pcm_offset..pcm_end)?;
        Some(SfxSample {
            index: sfx_idx,
            pcm_offset,
            entry: SfxEntry {
                offset,
                length,
                sample_rate,
            },
            pcm,
        })
    }
}

/// Convenience function to detect and parse a Mono DirectSound A EIRE ROM.
pub fn parse_mono_rom(rom: &[u8]) -> Result<EireRom<'_>> {
    EireRom::parse(rom)
}

fn scan_music_banks(
    rom: &[u8],
    out: &mut [Option<MusicBankSummary>; MAX_MUSIC_BANKS],
    count: &mut usize,
) {
    let n = rom.len();
    if n < 0x100 {
        return;
    }
    let mut word_idx = 0usize;
    let max_words = (n - 0x100) / 4;
    let chunks = rom.chunks_exact(4);
    let mut skip_until_word = 0usize;

    for chunk in chunks {
        if word_idx > max_words || *count >= MAX_MUSIC_BANKS {
            break;
        }
        let cur_word = word_idx;
        word_idx = word_idx.saturating_add(1);
        if cur_word < skip_until_word {
            continue;
        }
        if chunk[0] != MUSIC_BANK_MAGIC[0]
            || chunk[1] != MUSIC_BANK_MAGIC[1]
            || chunk[2] == 0
            || chunk[3] == 0
        {
            continue;
        }
        let Some(off) = cur_word.checked_mul(4) else {
            break;
        };
        if let Some(summary) = validate_music_bank(rom, off) {
            out[*count] = Some(summary);
            *count += 1;
            let next_pos = off.saturating_add(summary.row_pool_end);
            let aligned_next = next_pos.saturating_add(3) & !3usize;
            skip_until_word = aligned_next / 4;
        }
    }
}

fn validate_music_bank(rom: &[u8], off: usize) -> Option<MusicBankSummary> {
    let n = rom.len();
    let hdr = rom.get(off..off.checked_add(4)?)?;
    if hdr[0] != MUSIC_BANK_MAGIC[0] || hdr[1] != MUSIC_BANK_MAGIC[1] {
        return None;
    }
    let sample_count = hdr[2];
    let song_count = hdr[3];
    if sample_count == 0 || song_count == 0 {
        return None;
    }

    let hdr_end = 4usize.checked_add((song_count as usize).checked_mul(4)?)?;
    let min_smp_bytes = (sample_count as usize).checked_mul(SAMPLE_HEADER_SIZE)?;
    let s0 = read_u32(rom, off.checked_add(4)?)? as usize;
    if (s0 & 3) != 0 || s0 < hdr_end.checked_add(min_smp_bytes)? || off.checked_add(s0)? >= n {
        return None;
    }

    // Walk all sequential 0x7C-byte sample headers + aligned PCM payloads.
    let mut cur = off.checked_add(hdr_end)?;
    let s0_abs = off.checked_add(s0)?;
    let mut total_pcm = 0usize;
    for _ in 0..sample_count {
        let sh = parse_sample_header(rom, cur)?;
        if sh.pcm_len > MAX_SAMPLE_LEN {
            return None;
        }
        if sh.loop_len != 0 && sh.loop_start.checked_add(sh.loop_len)? > sh.pcm_len {
            return None;
        }
        if sh.default_volume > 64
            || sh.volume_envelope.num_points > 12
            || sh.panning_envelope.num_points > 12
        {
            return None;
        }
        let step = ((sh.pcm_len as usize).checked_add(0x7F)?) & !3usize;
        cur = cur.checked_add(step)?;
        total_pcm = total_pcm.checked_add(sh.pcm_len as usize)?;
        if cur > s0_abs {
            return None;
        }
    }
    if total_pcm == 0 {
        return None;
    }
    let row_pool_start = cur.checked_sub(off)?;
    let row_pool_end = s0;

    // Validate all song headers, order tables, and pattern row offsets.
    let mut prev_so = 0usize;
    for j in 0..(song_count as usize) {
        let so_pos = off.checked_add(4)?.checked_add(j.checked_mul(4)?)?;
        let so = read_u32(rom, so_pos)? as usize;
        if (so & 3) != 0 || (j > 0 && so <= prev_so) {
            return None;
        }
        prev_so = so;
        let song_off = off.checked_add(so)?;
        let sh = rom.get(song_off..song_off.checked_add(8)?)?;
        let ch = sh[0];
        let slen = sh[1];
        let npat = sh[3];
        let spd = sh[4];
        let bpm = sh[5];
        if ch == 0 || ch > 16 || slen == 0 || npat == 0 || spd == 0 || spd > 64 || bpm < 32 {
            return None;
        }
        let orders_start = song_off.checked_add(8)?;
        let orders_end = orders_start.checked_add(slen as usize)?;
        let orders = rom.get(orders_start..orders_end)?;
        if orders.iter().any(|&o| o >= npat) {
            return None;
        }
        let aligned_orders = ((slen as usize).checked_add(3)?) & !3usize;
        let mut pat_cur = orders_start.checked_add(aligned_orders)?;
        for _ in 0..npat {
            let nrows = read_u16(rom, pat_cur)? as usize;
            if nrows == 0 || nrows > 256 {
                return None;
            }
            let pat_rows_base = pat_cur.checked_add(4)?;
            let pat_end = pat_rows_base.checked_add(nrows.checked_mul(4)?)?;
            if pat_end > n {
                return None;
            }
            for r in 0..nrows {
                let ro_pos = pat_rows_base.checked_add(r.checked_mul(4)?)?;
                let ro = read_u32(rom, ro_pos)? as usize;
                if ro != 0 && (ro < row_pool_start || ro >= row_pool_end) {
                    return None;
                }
            }
            pat_cur = pat_end;
        }
    }

    Some(MusicBankSummary {
        rom_offset: off,
        sample_count,
        song_count,
        row_pool_start,
        row_pool_end,
        total_pcm_bytes: total_pcm,
    })
}

/// Linear-time O(N) SFX bank scanner using inverted 4-byte-aligned ROM pointer discovery.
///
/// Every retail SFX bank is referenced by a 4-byte-aligned literal-pool pointer
/// (`GBA_ROM_BASE + offset`). Scanning the ROM once for valid in-bounds 4-byte-aligned
/// ROM pointers and validating each candidate directly avoids O(N²) worst-case behavior
/// and `off as u32` truncation.
fn scan_sfx_banks(
    rom: &[u8],
    out: &mut [Option<SfxBankSummary>; MAX_SFX_BANKS],
    count: &mut usize,
) {
    let max_len = rom.len().min(MAX_GBA_ROM_BYTES);
    let min_bank_size = 4 * SFX_ENTRY_SIZE;
    if max_len < min_bank_size {
        return;
    }
    let Some(max_off_u32) = u32::try_from(max_len - min_bank_size).ok() else {
        return;
    };
    let Some(max_ptr) = GBA_ROM_BASE.checked_add(max_off_u32) else {
        return;
    };

    let mut steps_used = 0usize;
    let mut recent_failed = [usize::MAX; 8];
    let mut recent_idx = 0usize;

    for chunk in rom.chunks_exact(4) {
        if *count >= MAX_SFX_BANKS || steps_used >= MAX_SFX_SCAN_STEPS {
            break;
        }
        let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if word < GBA_ROM_BASE || word > max_ptr {
            continue;
        }
        let target_off = (word - GBA_ROM_BASE) as usize;
        if (target_off & 3) != 0 {
            continue;
        }
        if recent_failed.contains(&target_off) {
            continue;
        }
        let mut already_found = false;
        for existing in out.iter().take(*count).flatten() {
            if existing.rom_offset == target_off {
                already_found = true;
                break;
            }
        }
        if already_found {
            continue;
        }

        if let Some((summary, _end_rel)) = validate_sfx_bank(rom, target_off, &mut steps_used) {
            out[*count] = Some(summary);
            *count += 1;
        } else {
            recent_failed[recent_idx] = target_off;
            recent_idx = (recent_idx + 1) & 7;
        }
    }

    // Sort discovered SFX banks deterministically by ascending ROM offset.
    let found = *count;
    for i in 1..found {
        let mut j = i;
        while j > 0 {
            let swap = match (out[j - 1], out[j]) {
                (Some(a), Some(b)) => a.rom_offset > b.rom_offset,
                _ => false,
            };
            if swap {
                out.swap(j - 1, j);
                j -= 1;
            } else {
                break;
            }
        }
    }
}

fn validate_sfx_bank(
    rom: &[u8],
    off: usize,
    steps_used: &mut usize,
) -> Option<(SfxBankSummary, usize)> {
    let n = rom.len();
    let e0_off = read_u32(rom, off)? as usize;
    let e0_len = read_u32(rom, off.checked_add(4)?)?;
    let e0_rate = read_u32(rom, off.checked_add(8)?)?;
    if !(4 * SFX_ENTRY_SIZE..=MAX_SFX_COUNT * SFX_ENTRY_SIZE).contains(&e0_off)
        || e0_off % SFX_ENTRY_SIZE != 0
        || e0_len == 0
        || e0_len > MAX_SAMPLE_LEN
        || !(MIN_SFX_RATE_HZ..=MAX_SFX_RATE_HZ).contains(&e0_rate)
    {
        return None;
    }
    let cnt = e0_off / SFX_ENTRY_SIZE;
    let mut prev_end = e0_off.checked_add(e0_len as usize)?;
    if off.checked_add(prev_end)? > n {
        return None;
    }
    let mut total_pcm = e0_len as usize;
    for i in 1..cnt {
        *steps_used = steps_used.saturating_add(1);
        if *steps_used > MAX_SFX_SCAN_STEPS {
            return None;
        }
        let pos = off.checked_add(i.checked_mul(SFX_ENTRY_SIZE)?)?;
        let ioff = read_u32(rom, pos)? as usize;
        let ilen = read_u32(rom, pos.checked_add(4)?)?;
        let irate = read_u32(rom, pos.checked_add(8)?)?;
        if ioff != prev_end
            || ilen == 0
            || ilen > MAX_SAMPLE_LEN
            || !(MIN_SFX_RATE_HZ..=MAX_SFX_RATE_HZ).contains(&irate)
        {
            return None;
        }
        prev_end = ioff.checked_add(ilen as usize)?;
        if off.checked_add(prev_end)? > n {
            return None;
        }
        total_pcm = total_pcm.checked_add(ilen as usize)?;
    }
    if total_pcm <= 64 {
        return None;
    }
    Some((
        SfxBankSummary {
            rom_offset: off,
            sample_count: cnt,
            total_pcm_bytes: total_pcm,
        },
        prev_end,
    ))
}

fn parse_sample_header(rom: &[u8], off: usize) -> Option<MusicSampleHeader> {
    let b = rom.get(off..off.checked_add(SAMPLE_HEADER_SIZE)?)?;
    let pcm_len = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let loop_start = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
    let loop_len = u32::from_le_bytes([b[8], b[9], b[10], b[11]]);
    let default_volume = b[12];
    let default_panning = b[13];
    let finetune = b[14] as i8;
    let relative_note = b[15] as i8;
    let fadeout = u32::from_le_bytes([b[16], b[17], b[18], b[19]]);
    let vol_bytes: &[u8; 52] = b[0x14..0x48].try_into().ok()?;
    let pan_bytes: &[u8; 52] = b[0x48..0x7C].try_into().ok()?;
    let volume_envelope = parse_envelope(vol_bytes);
    let panning_envelope = parse_envelope(pan_bytes);
    Some(MusicSampleHeader {
        pcm_len,
        loop_start,
        loop_len,
        default_volume,
        default_panning,
        finetune,
        relative_note,
        fadeout,
        volume_envelope,
        panning_envelope,
    })
}

fn parse_envelope(slice: &[u8; 52]) -> EnvelopeHeader {
    let mut env = EnvelopeHeader {
        num_points: slice[0],
        sustain_point: slice[1],
        loop_start: slice[2],
        loop_end: slice[3],
        points: [EnvelopePoint::default(); 12],
    };
    for i in 0..12 {
        let base = 4 + i * 4;
        env.points[i] = EnvelopePoint {
            tick: u16::from_le_bytes([slice[base], slice[base + 1]]),
            value: u16::from_le_bytes([slice[base + 2], slice[base + 3]]),
        };
    }
    env
}

#[inline]
fn read_u16(rom: &[u8], off: usize) -> Option<u16> {
    let b = rom.get(off..off.checked_add(2)?)?;
    Some(u16::from_le_bytes([b[0], b[1]]))
}

#[inline]
fn read_u32(rom: &[u8], off: usize) -> Option<u32> {
    let b = rom.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}
