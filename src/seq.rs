//! Bitmask-packed XM-derived tracker row decoder for EIRE music banks.
//!
//! Each non-empty pattern row in the deduplicated row pool begins with a bitmask of
//! `ceil(num_channels * 5 / 8)` bytes, read MSB-first (`0x80 >> bit`). For each channel
//! `0..num_channels`, five consecutive bits indicate whether the corresponding byte is
//! present in the payload immediately following the bitmask:
//! - bit 0: `note` (`0` = none, `1..=96` = XM note, `0x61` (`'a'`) = key-off)
//! - bit 1: `instrument` (`0` = none, `1..=255` = 1-based music sample index)
//! - bit 2: `volume` (XM volume column: `0x10..=0x50` set volume, `0x60..=0x9F` slides,
//!   `0xC0..=0xEF` panning)
//! - bit 3: `effect` (XM effect command `0x00..=0x1F`, or callback if `> 0x1F`)
//! - bit 4: `effect_param` (effect parameter byte)

/// Maximum number of music channels supported by the engine.
pub const MAX_CHANNELS: usize = 16;

/// Special note value (`0x61` / ASCII `'a'`) representing XM Key-Off.
pub const KEY_OFF_NOTE: u8 = 0x61;

/// Decoded tracker cell for a single channel on one row.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct TrackerCell {
    /// Note number (`0` = empty, `1..=96` = XM note where `49` = C-4, `0x61` = Key-Off).
    pub note: u8,
    /// 1-based instrument/sample index (`0` = unchanged/empty).
    pub instrument: u8,
    /// XM volume column byte (`0` = empty).
    pub volume: u8,
    /// XM effect type (`0` = none).
    pub effect: u8,
    /// XM effect parameter byte.
    pub effect_param: u8,
}

impl TrackerCell {
    /// Returns `true` if all five fields are zero.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.note == 0
            && self.instrument == 0
            && self.volume == 0
            && self.effect == 0
            && self.effect_param == 0
    }

    /// Returns `true` if this cell triggers an XM Key-Off (`note == 0x61`).
    #[inline]
    #[must_use]
    pub const fn is_key_off(self) -> bool {
        self.note == KEY_OFF_NOTE
    }
}

/// Fixed-capacity decoded row containing up to [`MAX_CHANNELS`] tracker cells.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PackedRow {
    /// Number of active channels decoded (`0..=MAX_CHANNELS`).
    pub num_channels: u8,
    /// Decoded channel cells (only `cells[0..num_channels as usize]` are active).
    pub cells: [TrackerCell; MAX_CHANNELS],
    /// Total encoded bytes consumed from the row pool (bitmask + payload).
    pub encoded_len: usize,
}

impl PackedRow {
    /// Returns a slice of the active channel cells for this row.
    #[inline]
    #[must_use]
    pub fn active_cells(&self) -> &[TrackerCell] {
        let n = (self.num_channels as usize).min(MAX_CHANNELS);
        &self.cells[..n]
    }
}

/// Computes the bitmask length in bytes for `num_channels`: `ceil(num_channels * 5 / 8)`.
#[inline]
#[must_use]
pub const fn bitmask_len(num_channels: u8) -> usize {
    ((num_channels as usize) * 5 + 7) >> 3
}

/// Decodes a single bitmask-packed row from `row_data` for `num_channels` (`1..=16`).
///
/// Returns `None` if `num_channels == 0`, `num_channels > MAX_CHANNELS`, or `row_data`
/// is truncated before all flagged payload bytes can be read.
#[must_use]
pub fn decode_row(row_data: &[u8], num_channels: u8) -> Option<PackedRow> {
    let ch_count = num_channels as usize;
    if ch_count == 0 || ch_count > MAX_CHANNELS {
        return None;
    }

    let mask_bytes = bitmask_len(num_channels);
    if row_data.len() < mask_bytes {
        return None;
    }

    let mut mask_idx = 0usize;
    let mut bit_mask: u8 = 0x80;
    let mut payload_idx = mask_bytes;
    let mut cells = [TrackerCell::default(); MAX_CHANNELS];

    for cell in cells.iter_mut().take(ch_count) {
        let mut fields = [0u8; 5];
        for slot in &mut fields {
            let m = *row_data.get(mask_idx)?;
            if (m & bit_mask) != 0 {
                *slot = *row_data.get(payload_idx)?;
                payload_idx = payload_idx.checked_add(1)?;
            }
            if bit_mask <= 1 {
                bit_mask = 0x80;
                mask_idx = mask_idx.checked_add(1)?;
            } else {
                bit_mask >>= 1;
            }
        }
        *cell = TrackerCell {
            note: fields[0],
            instrument: fields[1],
            volume: fields[2],
            effect: fields[3],
            effect_param: fields[4],
        };
    }

    Some(PackedRow {
        num_channels,
        cells,
        encoded_len: payload_idx,
    })
}
